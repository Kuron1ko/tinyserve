"""Paired 28-layer KV page microbenchmark. Run with Triton 3.2.0 and a CUDA GPU."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean, median
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pd.v2_storage import PageTransfers


LAYERS, PAGE = 28, (256, 2, 128)
DIRECTIONS = ("writeback", "promotion")
MODES = ("copy_page", "single", "burst", "instrumented")


def trials(pool, pages, repeats, seed):
    """Pool counts usable physical pages. Page zero stays reserved."""
    if pages < 2 or pool <= pages or repeats < 2 or repeats % 2:
        raise ValueError("Require pool > pages >= 2 and an even repeats >= 2")
    rng = random.Random(seed)
    for pair in range(repeats):
        ids = rng.sample(range(1, pool + 1), pages)
        order = (False, True) if pair % 2 == 0 else (True, False)
        yield pair, ids, order


def summarize(samples):
    result = {}
    for mode in MODES:
        for direction in DIRECTIONS:
            group = [x for x in samples if x["mode"] == mode and x["direction"] == direction]
            values = {}
            for row in group:
                pair = values.setdefault(row["pair"], {})
                flag = row["cache_launcher"]
                if flag in pair:
                    raise ValueError("Duplicate measurement")
                pair[flag] = row
            stats = {}
            if not values or any(len(p) != 2 or p[False]["ids"] != p[True]["ids"] for p in values.values()):
                raise ValueError("Missing or unmatched pair")
            for key in ("submit_us", "wall_us", "stream_us"):
                if key == "stream_us" and mode != "instrumented":
                    continue
                # A single sample represents one trial. Use the mean page
                # submission cost in a burst, and its whole end-to-end wall.
                pairs = [(mean(p[False][key]), mean(p[True][key])) if key != "wall_us" else
                         (p[False][key], p[True][key]) for p in values.values()]
                changes = [100 * (b / a - 1) for a, b in pairs if a > 0]
                stats[key] = dict(off_p50=median(a for a, _ in pairs), on_p50=median(b for _, b in pairs),
                                  paired_pct=median(changes) if changes else None,
                                  improved=sum(b < a for a, b in pairs), pairs=len(pairs))
            result[f"{direction}_{mode}"] = stats
    return result


def verify(path, ids, hosts):
    """Independent reference, different source and destination IDs, guard pages included."""
    dev = path.caches[0].device
    expected = torch.randint(-32768, 32768, (len(ids), *path.shape),
                             dtype=torch.int16, device="cpu").view(path.dtype)
    for layer in path.caches:
        layer.fill_(-37)
    for page, source in zip(ids, expected):
        for layer, item in zip(path.caches, source):
            layer[:, page].copy_(item)
    for host in hosts:
        host.fill_(42)
    for page, host in zip(ids, hosts):
        done = path.submit_history(page, host, to_host=True)
    done.synchronize()
    for host, source in zip(hosts, expected):
        if not torch.equal(host.view(torch.int16), source.view(torch.int16)):
            raise AssertionError("Writeback changed KV contents")
    for layer in path.caches:
        layer.fill_(-37)
    torch.cuda.synchronize(dev)
    dest = ids[1:] + ids[:1]
    for page, host in zip(dest, hosts):
        done = path.submit_history(page, host, to_host=False)
    done.synchronize()
    # Check all layers and physical pages, including zero and unselected pages.
    for j, layer in enumerate(path.caches):
        ref = torch.full_like(layer, -37, device="cpu")
        for page, source in zip(dest, expected):
            ref[:, page].copy_(source[j])
        if not torch.equal(layer.cpu().view(torch.int16), ref.view(torch.int16)):
            raise AssertionError("Promotion changed destination or guard pages")


def trial(path, mode, to_host, pages, hosts, scratch, markers):
    """Only instrumented adds timing markers beyond the production completion fences."""
    copier = path.copier
    ids = pages[:1] if mode in ("copy_page", "single") else pages
    before = copier.launcher_hits
    submits = []
    fences = []
    measured = mode == "instrumented"
    if measured:
        markers[0].record(path.stream)
    start = time.perf_counter_ns()
    if mode == "copy_page":
        # Current stream, one gather/scatter only. No pinned host copy.
        copier.copy_page(ids[0], scratch, gather=to_host)
        submits.append((time.perf_counter_ns() - start) / 1000)
        done = torch.cuda.current_stream(scratch.device).record_event()
    else:
        for j, page in enumerate(ids):
            begin = time.perf_counter_ns()
            done = path.submit_history(page, hosts[j], to_host=to_host)
            submits.append((time.perf_counter_ns() - begin) / 1000)
            fences.append(done)  # retain per-page events through completion
            if measured:
                markers[j + 1].record(path.stream)
    (markers[-1] if measured else done).synchronize()
    wall = (time.perf_counter_ns() - start) / 1000
    hits = copier.launcher_hits - before
    if hits != (len(ids) if copier.cache_launcher else 0):
        raise RuntimeError(f"Unexpected warm launcher hits {hits} on {len(ids)} pages")
    spans = [1000 * a.elapsed_time(b) for a, b in zip(markers, markers[1:])] if measured else []
    return dict(direction=DIRECTIONS[0 if to_host else 1], mode=mode, ids=ids,
                cache_launcher=copier.cache_launcher, launcher_hits=hits, submit_us=submits,
                wall_us=wall, stream_us=spans)


@torch.inference_mode()
def benchmark(pool=32, pages=8, repeats=40, seed=47, device=0, warmup=4):
    plan = list(trials(pool, pages, repeats, seed))
    if warmup < 1:
        raise ValueError("At least one warmup is required")
    import triton
    from pd.page_copy import LayerPageCopier

    torch.cuda.set_device(device)
    torch.manual_seed(seed)
    shape = (2, pool + 1, *PAGE)
    caches = [torch.empty(shape, device=f"cuda:{device}", dtype=torch.bfloat16) for _ in range(LAYERS)]
    paths = {flag: PageTransfers(caches, copier=LayerPageCopier(caches, cache_launcher=flag))
             for flag in (False, True)}
    if not paths[True].copier.cache_launcher:
        raise RuntimeError(f"Cached launcher unavailable on Triton {triton.__version__}")
    hosts = [paths[False].host_page() for _ in range(pages)]
    assert all(host.is_pinned() for host in hosts)
    scratch = caches[0].new_zeros(paths[False].shape)
    markers = [torch.cuda.Event(enable_timing=True) for _ in range(pages + 1)]
    for marker in markers:
        marker.record()
    torch.cuda.synchronize(device)
    for path in paths.values():
        verify(path, plan[0][1], hosts)
    samples = []
    for mode in MODES:
        for to_host in (True, False):
            for j in range(warmup):
                for path in paths.values():
                    trial(path, mode, to_host, plan[j % repeats][1], hosts, scratch, markers)
            for pair, ids, order in plan:
                for position, flag in enumerate(order):
                    record = trial(paths[flag], mode, to_host, ids, hosts, scratch, markers)
                    samples.append(dict(pair=pair, position=position, **record))
    for path in paths.values():
        verify(path, plan[-1][1], hosts)
    return dict(gpu=torch.cuda.get_device_name(device), device=device, torch=torch.__version__,
                triton=triton.__version__, cuda=torch.version.cuda, shape=[LAYERS, *shape],
                page_bytes=paths[False].page_bytes, dtype="bfloat16", pool=pool, pages=pages,
                seed=seed, repeats=repeats, warmup=warmup, verified_before_and_after=True,
                notes=["copy_page measures the launch without DMA. Other modes call PageTransfers.submit_history.",
                       "submit_us and stream_us list per-page times. wall_us includes the final fence per trial.",
                       "instrumented stream spans include launch gaps, kernel and DMA, not isolated GPU busy time.",
                       "Summary medians use per-trial means for page measurements and total wall for each trial."],
                summary=summarize(samples), samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    for name, default in (("pool", 32), ("pages", 8), ("repeats", 40), ("warmup", 4),
                          ("seed", 47), ("device", 0)):
        parser.add_argument("--" + name, type=int, default=default)
    args = vars(parser.parse_args())
    output = args.pop("output")
    result = benchmark(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
