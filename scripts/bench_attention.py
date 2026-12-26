"""Fixed-shape attention microbenchmark; excludes model, scheduling and KV transport."""
import argparse
import json
from functools import partial
from pathlib import Path
import statistics
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from test_paged_attention import make_case, dense_oracle
from paged_attention import paged_attention
from serve import torch_ref_attention


def measure(fn, case, repeats):
    q, k, v, meta, _ = case
    call = lambda: fn(q, k, v, meta, q.shape[-1] ** -0.5)
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profile:
        call()
        torch.cuda.synchronize()
    kernels = [e for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return {"wall_median_ms": statistics.median(times), "kernel_count": len(kernels), "repeats": repeats}


def compare_decode(case, repeats, min_context=None):
    """Time both backends on identical data, alternating execution order."""
    q, k, v, meta, dense = case
    args = (q, k, v, meta, q.shape[-1] ** -.5)
    calls = {"triton": partial(paged_attention, *args),
             "triton_split_decode": partial(paged_attention, *args, split_decode=True, split_min_context=min_context)}
    reference = dense_oracle(q, meta, dense)
    inner = 16
    graphs = {}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for name, call in calls.items():
        torch.testing.assert_close(call().float(), reference, atol=8e-3, rtol=2e-2)
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(inner):
                call()
        graphs[name] = graph
    samples = {name: {"eager_wall_us": [], "graph_gpu_us": []} for name in calls}
    names = tuple(calls)
    for trial in range(repeats):
        order = names if trial % 2 == 0 else names[::-1]
        for name in order:
            torch.cuda.synchronize()
            tic = time.perf_counter()
            calls[name]()
            torch.cuda.synchronize()
            samples[name]["eager_wall_us"].append((time.perf_counter() - tic) * 1e6)
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name]["graph_gpu_us"].append(start.elapsed_time(end) * 1000 / inner)
    result = {}
    for metric in ("eager_wall_us", "graph_gpu_us"):
        old, new = (samples[name][metric] for name in names)
        result[metric] = {"triton_median": statistics.median(old), "split_median": statistics.median(new),
                          "median_paired_speedup": statistics.median(a/b for a, b in zip(old, new)),
                          "split_faster_pairs": sum(b < a for a, b in zip(old, new))}
    return dict(repeats=repeats, calls_per_graph=inner, timings=result, paired_samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", default="artifacts/attention_bench.json")
    parser.add_argument("--compare-split-decode", action="store_true",
                        help="Compare Triton decode paths on short, long, and mixed contexts")
    parser.add_argument("--split-min-context", type=int,
                        help="Override production threshold for a kernel study (257 reproduces unconditional splitting)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    rows = []
    cases = [("decode_b1", [(1, 1100)]), ("decode_b6", [(1, 1100)] * 6),
             ("decode_b16", [(1, 1100)] * 16), ("mixed_b4", [(1, 1100), (17, 273), (256, 512), (64, 1024)])]
    if args.compare_split_decode:
        contexts = {"short": (410,), "long": (2400,), "mixed": (410, 380, 510, 2010, 390, 2400, 380, 495)}
        cases = [(f"{name}_b{batch}", [(1, lens[i % len(lens)]) for i in range(batch)])
                 for batch in (1, 4, 8, 16) for name, lens in contexts.items() if batch != 1 or name != "mixed"]
    with torch.inference_mode():
        for label, spec in cases:
            case = make_case(spec)
            if args.compare_split_decode:
                row = {"case": label, "spec": spec, **compare_decode(case, args.repeats, args.split_min_context)}
                rows.append(row)
                print(label, json.dumps(row["timings"]), flush=True)
                continue
            q, k, v, meta, dense = case
            actual = paged_attention(q, k, v, meta, q.shape[-1] ** -0.5)
            torch.testing.assert_close(actual.float(), dense_oracle(q, meta, dense), atol=8e-3, rtol=2e-2)
            row = {"case": label, "spec": spec, "torch": measure(torch_ref_attention, case, args.repeats),
                   "triton": measure(paged_attention, case, args.repeats)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    report = {"scope": "attention only; eager wall includes launch and completion sync; graph GPU uses CUDA events",
              "device": torch.cuda.get_device_name(args.device), "torch": torch.__version__,
              "split_min_context_override": args.split_min_context, "cases": rows}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
