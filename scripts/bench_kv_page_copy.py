"""Compare byte-identical layer and fused KV copy paths with the production wire shape."""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pd.page_copy import LayerPageCopier
from pd.transport import pack_pages, unpack_pages
from pd.v2_storage import PageTransfers


def timing(fn):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    begin = time.perf_counter()
    result = fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end), 1000 * (time.perf_counter() - begin), result


@torch.inference_mode()
def host_benchmark(caches, repeats, rng):
    """Time the controller's enqueue work separately from waiting for the last event."""
    paths = {"layer": PageTransfers(caches),
             "triton": PageTransfers(caches, copier=LayerPageCopier(caches))}
    pages = list(range(1, 17))
    hosts = [paths["layer"].host_page() for _ in pages]
    reference = pack_pages(caches, pages).cpu()
    samples = {}
    for to_host, direction in [(True, "writeback"), (False, "promotion")]:
        def burst(transfer):
            t0 = time.perf_counter()
            for page, host in zip(pages, hosts):
                done = transfer.copy(page, host, to_host=to_host)
            queued = time.perf_counter()
            done.synchronize()
            return [1000 * (queued - t0), 1000 * (time.perf_counter() - t0)]

        for path in paths.values():
            if not to_host:
                for layer in caches:
                    layer[:, 1:17].zero_()
                torch.cuda.synchronize()
            burst(path)
            actual = torch.stack(hosts, dim=2) if to_host else pack_pages(caches, pages).cpu()
            if not torch.equal(actual, reference):
                raise AssertionError(f"Incorrect {direction} contents")
        times = {name: [] for name in paths}
        for _ in range(repeats):
            for name in rng.sample(list(paths), len(paths)):
                times[name].append(burst(paths[name]))
        for name, values in times.items():
            item = dict(pages=len(pages), enqueue_p50_ms=statistics.median(v[0] for v in values),
                        wall_p50_ms=statistics.median(v[1] for v in values))
            print(direction, name, item, flush=True)
            samples[direction + "_" + name] = dict(**item, samples_ms=values)
    return samples


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", action="store_true", help="Also compare pinned host transfers")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("At least two samples are required")
    torch.manual_seed(47)
    rng = random.Random(47)
    device = torch.device("cuda")
    shape = (2, 37, 256, 2, 128)
    src = [torch.randn(shape, dtype=torch.bfloat16, device=device) for _ in range(28)]
    dst = [torch.empty_like(t) for t in src]
    reader, writer = LayerPageCopier(src), LayerPageCopier(dst)
    result = {}
    for n in (1, 2, 4, 8):
        source_ids, dest_ids = rng.sample(range(shape[1]), n), rng.sample(range(shape[1]), n)
        expected = pack_pages(src, source_ids)
        for t in dst:
            t.fill_(-37)
        wire = reader.pack(source_ids)
        if not torch.equal(wire, expected):
            raise AssertionError("Gather changed payload")
        writer.unpack(dest_ids, wire)
        for i, t in enumerate(dst):
            ref = torch.full_like(t, -37)
            ref[:, dest_ids] = expected[i]
            if not torch.equal(t, ref):
                raise AssertionError("Scatter or untouched page mismatch")
        ops = {"layer_pack": lambda: pack_pages(src, source_ids), "triton_pack": lambda: reader.pack(source_ids),
               "layer_unpack": lambda: unpack_pages(dst, dest_ids, expected),
               "triton_unpack": lambda: writer.unpack(dest_ids, expected)}
        for f in ops.values():
            for _ in range(5):
                f()
        torch.cuda.synchronize()
        times = {k: [] for k in ops}
        for _ in range(args.repeats):
            order = list(ops)
            rng.shuffle(order)
            for key in order:
                span, wall, _result = timing(ops[key])
                times[key].append([span, wall])
        result[n] = dict(bytes=wire.nbytes, exact=True, samples_ms=times,
                         wall_p50_ms={k: statistics.median(s[1] for s in v) for k,v in times.items()})
    if args.host:
        result["host"] = host_benchmark(src, args.repeats, rng)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(model_shape=[28,*shape], gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, cuda=torch.version.cuda, seed=47, results=result), indent=2))
    for n, r in result.items():
        if n != "host":
            print(n, r["wall_p50_ms"], flush=True)


if __name__ == "__main__":
    main()
