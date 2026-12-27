"""Compare Decode tiles or QKV fusion for selected fixed-arrival requests.

Export with --roots run01 run23 --export-plan samples.json
Add --switch decode_qkv to compare QKV with the recorded tile setting.
Optionally replace all eight defaults with one or more --sample ROUND:VARIANT:INDEX
(e.g. --sample 1:B:15 --sample 6:D:0). A round of 6 denotes suite fixed06.
Replay with --plan samples.json --model models/Qwen2.5-1.5B
    --workload artifacts/frozen/evaluation.jsonl --output report.json

These are sample shapes, independent of the paired mismatches in
check_v2_decode_tile_shapes.py. Only full transfers and at least two Decode
steps are accepted. Peers are fillers and no resident D pages are substituted.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import token_digest
from scripts import check_v2_trace_rows as rows
from scripts.analyze_v2 import read_rows
from scripts.check_v2_decode_tile_shapes import capture, compare, cross_mode
from scripts.check_v2_fixed_outputs import decode_mode
from scripts.compare_v2_fixed import DEFAULT
from scripts.prepare_v2_rope_rows import TILES, _check_shape, save
from scripts.run_v2_matrix import next_attempt, read
from scripts.v2_fixed_plans import DECODE_SWITCHES


PICKS = ((1, "B", 15), (6, "B", 15), (1, "C", 15), (1, "B", 37),
         (6, "B", 37), (1, "C", 6), (6, "D", 6), (6, "D", 0))


def sample(text):
    rnd, variant, index = text.split(":")
    rnd, index = int(rnd), int(index)
    if rnd < 1 or variant not in DEFAULT or index < 0:
        raise ValueError("Expected a positive round, A/B0/B/C/D and a nonnegative index")
    return rnd, variant, index


def _case(folder, index, mode):
    targets = [r for r in read_rows(folder / "results.jsonl") if r["index"] == index]
    if len(targets) != 1:
        raise ValueError(f"Expected exactly one client row at index {index} in {folder}")
    r = targets[0]
    expected = r.get("output_token_ids") or []
    if (not r["ok"] or len(expected) < 3 or len(expected) != r["requested_output_tokens"]
            or r["output_sha256"] != token_digest(expected)):
        raise ValueError(f"Incomplete original output at index {index} in {folder}")
    case = rows.trace(folder, r["session_id"], r["turn"], len(expected)-1,
                      shared_source=True, substitute_prefix=False)
    if case.pop("expected") != expected or case["turns"][-1]["digest"] != r["input_sha256"]:
        raise ValueError("Trace does not match client row")
    return dict(case, expected_sha256=r["output_sha256"], **dict(zip(DECODE_SWITCHES, mode)),
                input_tokens=r["prompt_tokens"], target_index=index)


def export(roots, picks=PICKS, switch="decode_tiles"):
    suites, cases, plans = {}, {}, set()
    for root in roots:
        matrix = read(root / "matrix.json")
        if not matrix.get("fixed_arrivals"):
            raise ValueError(f"Expected fixed arrivals at {root}")
        for s in matrix["suites"]:
            if s["name"] in suites:
                raise ValueError("Duplicate round in replay roots")
            suites[s["name"]] = root, decode_mode(matrix)

    for i, variant, index in picks:
        rnd = f"fixed{i:02d}"
        name = f"{rnd}/{variant}/index{index}"
        if rnd not in suites or name in cases or variant not in DEFAULT or index < 0:
            raise ValueError(f"Invalid or duplicate sample {name}")
        root, mode = suites[rnd]
        folder, ok = next_attempt(root / rnd / "s0" / variant, True)
        if not ok:
            raise ValueError(f"No successful replay for {name}")
        run, cfg = read(folder / "run.json"), read(folder / "reset.json")["config"]
        _check_shape(cfg, TILES)
        if (run["failed"] or (run["suite"], run["seed"], run["variant"]) != (rnd, 0, variant)
                or cfg["variant"] != variant or cfg.get(TILES) != 1 or decode_mode(cfg) != mode):
            raise ValueError(f"Unexpected run/configuration at {folder}")
        plans.add(run["plan_sha256"])
        cases[name] = _case(folder, index, mode)
    if len(plans) != 1:
        raise ValueError("Select at least one sample, all from the same plan")
    plan = dict(kind="selected_complete_rows", plan_sha256=plans.pop(), cases=cases, switch=switch)
    check_plan(plan)
    return plan


def check_plan(plan):
    if (plan.get("kind") != "selected_complete_rows" or not plan.get("cases")
            or plan.get("switch", "decode_tiles") not in DECODE_SWITCHES
            or not re.fullmatch("[0-9a-f]{64}", plan.get("plan_sha256", ""))):
        raise ValueError("Expected a complete selected-row plan")
    modes = set()
    for name, case in plan["cases"].items():
        mode = decode_mode(case)
        if ("decode_tiles" not in case or any(type(x) is not int or x not in (0, 1) for x in mode)
                or case.get("substituted_d_pages")
                or len(case["decode"]) < 2 or not name.endswith(f'/index{case["target_index"]}')
                or not re.fullmatch("[0-9a-f]{64}", case.get("expected_sha256", ""))):
            raise ValueError(f"Expected actual multi-step rows without substituted D pages in {name}")
        modes.add(mode)
    if len(modes) != 1:
        raise ValueError("Mixed original Decode settings")


def verify(plan, model, workload):
    check_plan(plan)
    if not model.is_dir():
        raise ValueError("Use locally available weights")
    cases = plan["cases"]
    switch = plan.get("switch", "decode_tiles")
    inputs = rows.prompts(workload, cases)
    for case in cases.values():
        rows.validate(case, inputs)
        if case["input_tokens"] != len(inputs[case["turns"][-1]["digest"]]):
            raise ValueError("Incorrect target input length")

    import torch
    import triton
    from scripts.check_v2_rope import select
    from serve import Config, ModelRunner

    torch.set_num_threads(1)
    results = {}
    with torch.inference_mode():
        runner = ModelRunner(Config(model=str(model), attention_backend="triton_split_decode",
                                    fused_rope=True, use_cuda_graphs=True, **cross_mode(cases, switch),
                                    block_size=rows.PAGE, max_model_len=16384, max_num_seqs=16,
                                    max_num_batched_tokens=1024, gpu_memory_utilization=.65))
        runner.allocate_kv_cache()
        select(runner, True, {}, rms=True)
        graphs = capture(runner, switch)
        for name, case in cases.items():
            diff, original = compare(runner, graphs, inputs, case, switch)
            results[name] = dict(input_tokens=case["input_tokens"], steps=len(case["decode"]),
                                 batch_counts=Counter(map(len, case["decode"])),
                                 restarts=case.get("decode_restarts", []), kernel_differences=diff,
                                 expected_sha256=case["expected_sha256"], reproduced=original)
            print(name, "steps", len(case["decode"]), "kernel diffs", diff, "original", original, flush=True)
    return dict(plan_sha256=plan["plan_sha256"], compared=switch,
                gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                triton=triton.__version__, cuda=torch.version.cuda, model_directory=model.name,
                shapes=len(cases), matching_shapes=sum(not c["kernel_differences"] for c in results.values()),
                reproduced=sum(c["reproduced"] for c in results.values()),
                steps_per_kernel=sum(c["steps"] for c in results.values()), substitutions=0,
                scope="Selected complete recorded rows. Compare target token IDs, logits, "
                      "prompt and final valid KV hashes. Filler peers, reconstructed P prefixes, "
                      "no transport, resident D bytes or wall-clock scheduling.",
                cases=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export-plan", type=Path)
    group.add_argument("--plan", type=Path)
    parser.add_argument("--roots", nargs=2, type=Path, metavar=("ROOT01", "ROOT23"))
    parser.add_argument("--sample", action="append", type=sample, metavar="ROUND:VARIANT:INDEX")
    parser.add_argument("--switch", choices=DECODE_SWITCHES)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    parser.add_argument("--workload", type=Path, default=Path("artifacts/frozen/evaluation.jsonl"))
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args(argv)
    if opts.export_plan:
        if not opts.roots or opts.output:
            parser.error("Use --roots ROOT01 ROOT23 with --export-plan")
        save(opts.export_plan, export(opts.roots, opts.sample or PICKS, opts.switch or "decode_tiles"))
    else:
        if not opts.output or opts.roots or opts.sample or opts.switch:
            parser.error("Use --plan with --output and no export options")
        report = verify(read(opts.plan), opts.model, opts.workload)
        save(opts.output, report)
        print(json.dumps({k: v for k, v in report.items() if k != "cases"}))
        if report["matching_shapes"] != report["shapes"] or report["reproduced"] != report["shapes"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
