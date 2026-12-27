"""Time split Decode attention plus merge inside a 16K CUDA graph.

python scripts/check_v2_decode_tiles.py --output decode_tiles.json

Rows are real Decode context lengths, including this step's KV. Values are
synthetic. Each layer reads separate storage to avoid timing a single hot page
pool. Timing excludes JIT, graph construction, model projections and scheduling.
"""
import argparse
import json
from pathlib import Path
import platform
from statistics import median
import sys
from unittest.mock import patch

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.bench_v2_prefill_tiles import compare_outputs
from tests.test_paged_attention import dense_oracle, make_case


# fixedProgress01/fixed01/s0/D, decode_batch IDs and request prompt length
# plus the number of Decode appearances through that batch, in row order.
CASES = {
    "short_1": (108, (2222,)),
    "short_2": (153, (2267, 742)),
    "mixed_3": (146, (2260, 2891, 735)),
    "mixed_5": (202, (791, 3965, 7074, 2645, 1519)),
    "long_1": (2320, (16258,)),
    "long_2": (1358, (13631, 9766)),
    "long_3": (729, (5372, 12277, 3680)),
    "long_4": (1392, (9800, 2260, 7888, 2528)),
}


def check_dispatch(pa, args, enabled):
    with patch.object(pa, "_paged_decode") as kernel, patch.object(pa, "_merge_decode_parts"):
        pa.paged_attention(*args, split_decode=True)
        grid, = kernel.__getitem__.call_args.args
        settings = kernel.__getitem__.return_value.call_args.kwargs
        if (grid != (args[0].shape[0], 12, 32) or settings["PART_TOKENS"] != 512
                or settings["BN"] != 64 or settings["PAGE_ALIGNED"] != enabled):
            raise AssertionError(f"Unexpected split Decode launch {grid} {settings}")


@torch.inference_mode()
def measure(lengths, layers, rounds, repeats):
    import paged_attention as pa

    width = next(n for n in (1, 2, 4, 8, 16) if n >= len(lengths))
    spec = [(1, n) for n in lengths] + [(1, 1)] * (width - len(lengths))
    q, k, v, meta, dense = make_case(spec)
    q = q.contiguous()
    meta.max_seq_len = 16384
    # Exactly 64 columns as in the service, with poison after the valid
    # prefix. Padded rows use only the reserved null page.
    table = meta.block_table.new_full((width, 64), k.shape[0] + 100)
    cols = min(64, meta.block_table.shape[1])
    table[:, :cols] = meta.block_table[:, :cols]
    table[len(lengths):] = 0
    meta.block_table = table
    k[0].zero_()
    v[0].zero_()
    for kd, vd in dense[len(lengths):]:
        kd.zero_()
        vd.zero_()
    reference = dense_oracle(q, meta, dense)
    inputs = [(q.clone(), k.clone(), v.clone(), meta, 128 ** -.5) for _ in range(layers)]
    graphs, outputs = [], []
    for enabled in (False, True):
        meta.decode_tiles = enabled
        check_dispatch(pa, inputs[0], enabled)
        for _ in range(3):
            pa.paged_attention(*inputs[0], split_decode=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = [pa.paged_attention(*args, split_decode=True) for args in inputs]
        graphs.append(graph)
        outputs.append(out)
        graph.replay()
    before, after = (torch.stack(side) for side in outputs)
    checks = compare_outputs(before, after, reference.expand_as(before))

    # Warm both graphs, alternating the first variant in each timed pair.
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    for _ in range(5):
        for graph in graphs:
            graph.replay()
    torch.cuda.synchronize()
    times = [[], []]
    for i in range(rounds):
        for side in (i % 2, 1 - i % 2):
            graph = graphs[side]
            graph.replay()
            start.record()
            for _ in range(repeats):
                graph.replay()
            stop.record()
            stop.synchronize()
            times[side].append(1000 * start.elapsed_time(stop) / (layers * repeats))
    off, on = times
    checks["stable_replay"] = all(torch.equal(torch.stack(side).view(torch.uint8), saved.view(torch.uint8))
                                  for side, saved in zip(outputs, (before, after)))
    return dict(lengths=lengths, graph_width=width, checks=checks,
                live_parts_per_head=sum((n + 511) // 512 for _, n in spec),
                total_parts_per_head=width * 32, off_median_us=median(off), on_median_us=median(on),
                paired_pct=median(100 * (b / a - 1) for a, b in zip(off, on)),
                improved=sum(b < a for a, b in zip(off, on)),
                off_round_us=off, on_round_us=on)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output", type=Path)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--layers", type=int, default=28)
    args = p.parse_args()
    if args.rounds < 2 or args.rounds % 2 or min(args.repeats, args.layers) < 1:
        p.error("Need even rounds >= 2, repeats and layers >= 1")
    import triton
    torch.cuda.set_device(args.device)
    report = dict(gpu=torch.cuda.get_device_name(), device=args.device,
                  capability=torch.cuda.get_device_capability(), python=platform.python_version(),
                  torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                  seed=17, dtype="bfloat16", q_heads=12, kv_heads=2, head_dim=128, page=256,
                  max_seq_len=16384, parts=32, partition_tokens=512, tile=64,
                  rounds=args.rounds, repeats=args.repeats, layers=args.layers,
                  timing="CUDA Event per-layer mean in microseconds over graph replays, attention plus merge.",
                  cases={})
    for name, (batch_id, lengths) in CASES.items():
        case = measure(lengths, args.layers, args.rounds, args.repeats)
        report["cases"][name] = dict(batch_id=batch_id, **case)
        print(name, f"{case['off_median_us']:.3f} -> {case['on_median_us']:.3f} us",
              f"{case['paired_pct']:+.2f}% ({case['improved']}/{args.rounds})", case["checks"], flush=True)
    report["bitwise_equal"] = all(c["checks"]["bitwise_equal"] and c["checks"]["stable_replay"]
                                  for c in report["cases"].values())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not report["bitwise_equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
