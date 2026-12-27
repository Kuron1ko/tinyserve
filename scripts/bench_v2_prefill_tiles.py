"""Compare default and page-aligned Triton Prefill on the same scattered KV pages."""
import argparse
import json
from pathlib import Path
import platform
from statistics import median
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_paged_attention import dense_oracle, make_case


CASES = {
    "single": [(1024, 10000)],
    "pair": [(512, 4096), (512, 8000)],
    "mixed": [(127, 7698), (51, 5060), (512, 512), (303, 5239)],
    "short": [(128, 11001)],
}


def compare_outputs(off, on, reference):
    for actual in (off, on):
        torch.testing.assert_close(actual.float(), reference, atol=8e-3, rtol=2e-2)
    delta = (on.float() - off.float()).abs()
    changed = (off.view(torch.int16) != on.view(torch.int16)).sum().item()
    return dict(bitwise_equal=changed == 0, changed_elements=changed, elements=off.numel(),
                max_abs_diff=delta.max().item(), mean_abs_diff=delta.mean().item(),
                off_oracle_max_abs=(off.float() - reference).abs().max().item(),
                on_oracle_max_abs=(on.float() - reference).abs().max().item())


def check_dispatch(call, enabled):
    """Check actual specialization outside timed sections, even on bit-exact outputs."""
    import paged_attention as pa
    with patch.object(pa, "_paged_prefill") as kernel:
        call()
        args = kernel.__getitem__.return_value.call_args.kwargs
        if (args.get("PAGE_ALIGNED", False) != enabled or args["BN"] != 64
                or args["BM"] != (32 if enabled else 16)
                or args["num_warps"] != 4 or enabled and args["num_stages"] != 2):
            raise AssertionError(f"Unexpected prefill launch {args}")
        return args


def summary(pairs):
    off = median(p["off"] for p in pairs)
    on = median(p["on"] for p in pairs)
    return dict(off_median_us=off, on_median_us=on, speedup=off / on,
                paired_pct=median(100 * (p["on"] / p["off"] - 1) for p in pairs),
                improved_pairs=sum(p["on"] < p["off"] for p in pairs))


@torch.inference_mode()
def measure(spec, repeats, warmup, inner):
    from paged_attention import paged_attention
    q, k, v, meta, dense = make_case(spec)
    def call():
        return paged_attention(q, k, v, meta, q.shape[-1] ** -.5, split_decode=True)

    cold, out, launch = {}, {}, {}
    for flag in ("off", "on"):
        meta.prefill_tiles = flag == "on"
        torch.cuda.synchronize()
        t = time.perf_counter()
        out[flag] = call()
        torch.cuda.synchronize()
        cold[flag] = 1000 * (time.perf_counter() - t)
        launch[flag] = check_dispatch(call, flag == "on" and meta.max_query_len >= 256)
    accuracy = compare_outputs(out["off"], out["on"], dense_oracle(q, meta, dense))
    if not launch["on"].get("PAGE_ALIGNED", False) and not accuracy["bitwise_equal"]:
        raise AssertionError("Short query fallback changed output")
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    end.record()
    for i in range(warmup):
        for meta.prefill_tiles in (False, True):
            call()
    torch.cuda.synchronize()
    pairs = []
    for i in range(repeats):
        order = ("off", "on") if i % 2 == 0 else ("on", "off")
        sample = dict(first=order[0])
        for label in order:
            meta.prefill_tiles = label == "on"
            begin.record()
            for _ in range(inner):
                call()
            end.record()
            end.synchronize()
            sample[label] = 1000 * begin.elapsed_time(end) / inner
        pairs.append(sample)
    return dict(spec=spec, first_call_wall_ms=cold, launch=launch, accuracy=accuracy,
                **summary(pairs), paired_event_us=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--inner", type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2 or min(args.warmup, args.inner) < 1:
        parser.error("Need even repeats >= 2, warmup and inner >= 1")
    import triton
    torch.cuda.set_device(args.device)
    report = dict(gpu=torch.cuda.get_device_name(), device=args.device,
                  capability=torch.cuda.get_device_capability(), python=platform.python_version(),
                  torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                  seed=17, dtype="bfloat16", q_heads=12, kv_heads=2, head_dim=128, page=256,
                  repeats=args.repeats, warmup=args.warmup, inner=args.inner,
                  timing="CUDA event span per eager call. First calls exclude input generation, may reuse JIT cache.",
                  cases={})
    for name, spec in CASES.items():
        row = report["cases"][name] = measure(spec, args.repeats, args.warmup, args.inner)
        print(name, json.dumps({k:v for k,v in row.items() if k != "paired_event_us"}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
