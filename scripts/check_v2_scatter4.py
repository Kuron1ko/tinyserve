"""Compare grouped history promotions with scatter4 disabled and enabled.

python -B scripts/check_v2_scatter4.py --output artifacts/scatter4.json

Both arms use PageTransfers.submit_history_batch and the same group size,
stream, H2D count and completion events. Two pages are a negative control.
"""
import argparse
import json
from pathlib import Path
import platform
import random
from statistics import median
import sys
import time

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pd.page_copy import LayerPageCopier
from pd.v2_storage import PageTransfers

LAYERS = 28
PAGE = (256, 2, 128)
SIZES = (2, 4, 8, 16)
ARMS = ("page", "slab")


def enqueue(path, ids, hosts):
    return [path.submit_history_batch(ids[i:i+4], hosts[i:i+4], to_host=False)
            for i in range(0, len(ids), 4)]


def verify(paths, ids, hosts):
    # Independent oracle reads raw bytes. It checks both KV planes of every
    # allocated page, including slot zero and all untouched physical pages.
    source = torch.stack([h.view(torch.int16) for h in hosts]).cuda()
    index = torch.tensor(ids, device="cuda", dtype=torch.long)
    gold = torch.empty_like(paths["page"].caches[0], dtype=torch.int16)
    for tag, path in paths.items():
        for layer in path.caches:
            layer.view(torch.int16).fill_(-1234)
        torch.cuda.synchronize()
        enqueue(path, ids, hosts)[-1].synchronize()
        for j, layer in enumerate(path.caches):
            gold.fill_(-1234)
            gold.index_copy_(1, index, source[:, j].transpose(0, 1))
            if not torch.equal(layer.view(torch.int16), gold):
                raise AssertionError(f"Incorrect destination/guard in {tag} layer {j}, ids={ids}")
        if not torch.equal(source.cpu(), torch.stack([h.view(torch.int16) for h in hosts])):
            raise AssertionError("Host input unexpectedly changed")
    return dict(ids=ids, all_cache_bytes=len(paths["page"].caches)*gold.numel()*2,
                both_arms_bit_exact=True, untouched_pages_included=True)


def trial(path, ids, hosts, markers):
    start, end = markers
    calls = path.scatter4_calls
    start.record(path.stream)
    t0 = time.perf_counter_ns()
    cpu = time.thread_time_ns()
    fences = enqueue(path, ids, hosts)
    cpu = time.thread_time_ns() - cpu
    queued = time.perf_counter_ns()
    end.record(path.stream)
    end.synchronize()
    done = time.perf_counter_ns()
    if path.scatter4_calls - calls != (len(ids)//4 if path.scatter4 else 0):
        raise RuntimeError("Unexpected number of four-page scatters")
    if not all(f.query() for f in fences):
        raise RuntimeError("Incomplete task after same-stream timing fence")
    return dict(submit_us=(queued-t0)/1000, thread_us=cpu/1000, stream_us=1000*start.elapsed_time(end),
                wall_us=(done-t0)/1000)


def summarize(pairs):
    row = {}
    for k in ("submit_us", "thread_us", "stream_us", "wall_us"):
        vals = [(p["page"][k], p["slab"][k]) for p in pairs]
        shifts = [100*(b/a-1) for a, b in vals]
        result = dict(paired_pct=median(shifts), improved=sum(b < a for a, b in vals), pairs=len(vals))
        for i, arm in enumerate(ARMS):
            x = sorted(v[i] for v in vals)
            result[arm+"_p50"] = median(x)
            result[arm+"_p95"] = x[(95*len(x)+99)//100-1]
            result[arm+"_first_pct"] = median(shifts[i::2])
        row[k] = result
    return row


@torch.inference_mode()
def run(args):
    if args.pool < 17 or args.warmup < 2 or args.repeats < 4 or args.repeats % 2:
        raise ValueError("Require pool>=17, warmup>=2 and even repeats>=4")
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    caches = [torch.empty((2, args.pool+1, *PAGE), device="cuda", dtype=torch.bfloat16)
              for _ in range(LAYERS)]
    copier = LayerPageCopier(caches)
    paths = dict(page=PageTransfers(caches, copier=copier),
                 slab=PageTransfers(caches, copier=copier, scatter4=True))
    if paths["page"].scatter4 or not paths["slab"].scatter4:
        raise RuntimeError("Failed to configure both scatter4 arms")
    base = paths["page"]
    paths["slab"].stream = base.stream
    sources = [base.host_page() for _ in range(max(SIZES))]
    for h in sources:
        h.view(torch.int16).random_(-32768, 32768)
    assert all(h.is_pinned() and h.is_contiguous() for h in sources)
    assert base.page_bytes == 7 * 2**20
    markers = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    results = {}
    for n in SIZES:
        ids = rng.sample(range(1, args.pool+1), n)
        check = verify(paths, ids, sources[:n])
        results[n] = dict(check=check, pages=n, bytes=n*base.page_bytes, tasks=(n+3)//4,
                          dma_per_arm=n, launches=dict(page=n, slab=n//4 + n%4), trials=[])
        for i in range(args.warmup):
            for arm in ARMS:
                trial(paths[arm], ids, sources[:n], markers)
    # Vary the number of tasks within each sweep to spread any clock drift.
    for pair in range(args.repeats):
        order = ARMS if pair%2 == 0 else ARMS[::-1]
        for n in rng.sample(SIZES, len(SIZES)):
            ids = rng.sample(range(1, args.pool+1), n)
            host_ids = rng.sample(range(len(sources)), n)
            hosts = [sources[i] for i in host_ids]
            row = dict(pair=pair, order=order, ids=ids, hosts=host_ids)
            for arm in order:
                row[arm] = trial(paths[arm], ids, hosts, markers)
            results[n]["trials"].append(row)
    for n, result in results.items():
        result["summary"] = summarize(result["trials"])
        # Validate a second, unseen mapping after the scratch reuse stress.
        last = result["trials"][-1]
        result["recheck"] = verify(paths, last["ids"], [sources[i] for i in last["hosts"]])
    return dict(gpu=torch.cuda.get_device_name(), platform=platform.platform(), torch=torch.__version__,
                triton=triton.__version__, cuda=torch.version.cuda, python=sys.version.split()[0],
                seed=args.seed, repeats=args.repeats, warmup=args.warmup, device=args.device,
                layers=LAYERS, dtype="bfloat16", page=PAGE, pool=args.pool, page_bytes=base.page_bytes,
                scratch_bytes={arm: sum(buf.nbytes for buf in path._scratch.values()) +
                               sum(buf.nbytes for buf, _ in path._scatter4_scratch.values())
                               for arm, path in paths.items()},
                protocol="Same stream, equal H2D count and one event per group (up to 4 pages). "
                         "Alternating page/slab order. Timed after full oracle and warmup. "
                         "submit_us is a host wall interval; thread_us is host-thread CPU. "
                         "stream_us uses CUDA events and includes submission gaps. "
                         "wall_us ends after stream completion. No concurrent Decode or IPC.",
                results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    for name, default in (("device", 0), ("pool", 96), ("repeats", 80), ("seed", 53), ("warmup", 8)):
        p.add_argument("--"+name, type=int, default=default)
    args = p.parse_args()
    data = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(data["gpu"], data["torch"], data["triton"])
    for n, result in data["results"].items():
        for k, s in result["summary"].items():
            print(f"{n:2} {k:10} {s['page_p50']:8.2f} -> {s['slab_p50']:8.2f} us "
                  f"paired {s['paired_pct']:+6.2f}%  improved {s['improved']}/{s['pairs']}")


if __name__ == "__main__":
    main()
