"""Cross-check split Decode tiles or QKV fusion at each disagreement shape.

python scripts/check_v2_decode_tile_shapes.py --plan shapes.json --output cross.json

Use a plan exported by check_v2_fixed_outputs.py. Each *individual* shape
is replayed twice. No equality is assumed between different batch shapes.
"""
import argparse
from collections import Counter
import contextlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import token_digest
from scripts import check_v2_trace_rows as rows
from scripts.check_v2_fixed_outputs import check_plan
from scripts.prepare_v2_rope_rows import save
from scripts.run_v2_matrix import read
from scripts.v2_fixed_plans import DECODE_SWITCHES


class _Dispatch:
    """Observe the actual Triton specialization recorded in each CUDA graph."""

    def __init__(self, kernel, enabled, capturing):
        self.kernel = kernel
        self.enabled = enabled
        self.capturing = capturing
        self.calls = Counter()

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def checked(*args, **kwargs):
            if (len(grid) != 3 or grid[2] != 32 or kwargs.get("PART_TOKENS") != 512
                    or kwargs.get("BN") != 64 or kwargs.get("PAGE_ALIGNED") != self.enabled):
                raise RuntimeError("Unexpected split Decode dispatch")
            if self.capturing():
                self.calls[grid[0]] += 1
            return launch(*args, **kwargs)

        return checked


def cross_mode(cases, switch):
    """Hold the other graph specialization constant in both arms."""
    if switch not in DECODE_SWITCHES:
        raise ValueError("Unsupported Decode graph switch")
    other, = (k for k in DECODE_SWITCHES if k != switch)
    modes = {c.get(other, 0) for c in cases.values()}
    if len(modes) != 1:
        raise ValueError(f"Mixed {other} settings for {switch} comparison")
    return {other: bool(modes.pop()), switch: True}


def capture(runner, switch="decode_tiles"):
    import torch
    import paged_attention as pa

    graphs = {}
    for flag in (0, 1):
        setattr(runner.cfg, switch, bool(flag))
        runner.graphs = {}
        probe = _Dispatch(pa._paged_decode, runner.cfg.decode_tiles, torch.cuda.is_current_stream_capturing)
        with patch.object(pa, "_paged_decode", probe):
            runner.capture_cuda_graphs()
        if not runner.graphs or probe.calls != {b: len(runner.model.layers) for b in runner.graphs}:
            raise RuntimeError("Missing captured split Decode kernel")
        graphs[flag] = runner.graphs
    # Graphs retain their capture-time choices. Eager P uses the same path
    # in both arms, including final chunks consisting of just one token.
    runner.cfg.decode_tiles = False
    runner.cfg.decode_qkv = False
    return graphs


def compare(runner, graphs, inputs, case, switch="decode_tiles"):
    results = []
    for flag in (0, 1):
        runner.graphs = graphs[flag]
        before = runner.decode_graph_replays
        result = rows.replay(runner, inputs, case, "prefill", prefill_tiles=True)
        if (runner.decode_graph_replays - before != len(case["decode"])
                or len(result["tokens"]) != len(case["decode"])+1
                or not all(result[k] for k in ("logits", "p_kv", "d_kv"))):
            raise RuntimeError("Incomplete graph replay or missing target hashes")
        results.append(result)
    diff = [k for k in ("tokens", "logits", "p_kv", "d_kv") if results[0][k] != results[1][k]]
    original = results[case.get(switch, 0)]
    return diff, token_digest(original["tokens"]) == case["expected_sha256"]


def verify(plan, model, workload):
    check_plan(plan)
    switch = "decode_qkv" if plan["switch"] == "decode_qkv" else "decode_tiles"
    cases = {name: case for name, case in plan["cases"].items() if case["decode"]}
    report = dict(switch=plan["switch"], compared=switch, plan_sha256=plan["plan_sha256"],
                  shapes=len(plan["cases"]), without_decode=len(plan["cases"])-len(cases),
                  decode_shapes=len(cases), steps_per_kernel=sum(len(c["decode"]) for c in cases.values()),
                  substituted_d_pages=sum(c.get("substituted_d_pages", 0) for c in cases.values()),
                  matching_shapes=0, mismatches={}, reproduced=0, unreproduced=[],
                  scope="Target token IDs and hashes of logits, prompt KV and final valid KV through "
                        "the first divergence. Filler peers and reconstructed prefixes. No online "
                        "copies, resident D bytes or scheduling. First-token-only shapes skipped.")
    if not cases:
        return report
    import torch
    from scripts.check_v2_rope import select
    from serve import Config, ModelRunner

    inputs = rows.prompts(workload, cases)
    for case in cases.values():
        rows.validate(case, inputs)
    torch.set_num_threads(1)
    with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
        runner = ModelRunner(Config(model=str(model), attention_backend="triton_split_decode",
                                    fused_rope=True, use_cuda_graphs=True, **cross_mode(cases, switch),
                                    block_size=rows.PAGE, max_model_len=16384, max_num_seqs=16,
                                    max_num_batched_tokens=1024, gpu_memory_utilization=.8))
        runner.allocate_kv_cache()
        select(runner, True, {}, rms=True)
        graphs = capture(runner, switch)
        for name, case in cases.items():
            diff, reproduced = compare(runner, graphs, inputs, case, switch)
            if diff:
                report["mismatches"][name] = diff
            else:
                report["matching_shapes"] += 1
            if reproduced:
                report["reproduced"] += 1
            else:
                report["unreproduced"].append(name)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    p.add_argument("--workload", type=Path, default=Path("artifacts/frozen/evaluation.jsonl"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = verify(read(args.plan), args.model, args.workload)
    save(args.output, report)
    print(json.dumps(report))
    if report["mismatches"] or report["unreproduced"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
