"""Replay each fixed-arrival output mismatch up to the first different token.

Local: --switch reuse_evicted_pages --off old01 old23 --on new01 new23
       --source closed/results.jsonl --export-plan shapes.json
Adjacent versions: --adjacent fixed01 fixed23 --source closed/results.jsonl
                   --export-plan shapes.json
GPU:   --plan shapes.json --model models/Qwen2.5-1.5B
       --workload artifacts/frozen/evaluation.jsonl --output report.json

The frozen schedule is verified at export. Replay uses its recorded P and D
batch shapes with filler peers, not wall-clock waits, transport or cache policy.
Resident D pages are substituted from P and explicitly counted.
"""
import argparse
import contextlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import token_digest
from scripts import check_v2_trace_rows as rows
from scripts.analyze_v2 import read_rows
from scripts.compare_v2_fixed import build as fixed
from scripts.compare_v2_fixed_io import DEFAULT, FIXED_SWITCHES, build
from scripts.prepare_v2_rope_rows import TILES, _check_shape, save
from scripts.run_v2_matrix import next_attempt, read
from scripts.v2_fixed_plans import DECODE_SWITCHES, HISTORY_MASK

ARMS = ("off", "on")
MODE = "packed_prefill+prefill_tiles+fused_rope+fused_rms"


def mismatches(folders):
    for folder in folders:
        cfg = read(folder / "reset.json")["config"]
        _check_shape(cfg, TILES)
        if cfg.get(TILES) != 1:
            raise ValueError("Expected wide prefill tiles on both sides")
    left, right = [{r["client_id"]: r for r in read_rows(f / "results.jsonl")} for f in folders]
    for key in sorted(left):
        a, b = left[key], right[key]
        if a["output_sha256"] == b["output_sha256"]:
            continue
        x, y = a["output_token_ids"], b["output_token_ids"]
        if (a["turn"] != b["turn"] or len(x) != len(y) or a["input_sha256"] != b["input_sha256"]
                or a["planned_arrival_s"] != b["planned_arrival_s"]):
            raise ValueError("Unpaired requests")
        steps = next(i for i, (u, v) in enumerate(zip(x, y)) if u != v)
        pair = {}
        for arm, folder, tokens in zip(ARMS, folders, (x, y)):
            case = rows.trace(folder, key.rsplit("-", 1)[0], a["turn"], steps,
                              shared_source=True, substitute_prefix=True)
            if case.pop("expected") != tokens[:steps+1] or case["turns"][-1]["digest"] != a["input_sha256"]:
                raise ValueError("Ambiguous trace row")
            cfg = read(folder / "reset.json")["config"]
            pair[arm] = dict(case, expected_sha256=token_digest(tokens[:steps+1]),
                             **{k: cfg.get(k, 0) for k in (*DECODE_SWITCHES, HISTORY_MASK)})
        yield pair


def collect(off, on, source, switch):
    audited = build(off, on, source, switch)
    roots = [{s["name"]: p for p in side for s in read(p / "matrix.json")["suites"]} for side in (off, on)]
    cases = {}
    for v in DEFAULT:
        count = 0
        for name in sorted(roots[0]):
            folders = [next_attempt(r[name] / name / "s0" / v, True)[0] for r in roots]
            for i, pair in enumerate(mismatches(folders)):
                count += 1
                for arm in ARMS:
                    cases[f"{name}/{v}/{i}/{arm}"] = pair[arm]
        if count != audited["versions"][v]["greedy"]["mismatches"]:
            raise ValueError("Incomplete mismatch export")
    return dict(mode=MODE, switch=switch, plan_sha256=audited["plan_sha256"], cases=cases)


def adjacent(roots, source):
    """Earlier version is off and later version is on, irrespective of execution order."""
    report = fixed(roots, source)
    cases = {}
    for label, group in report["pairs"].items():
        versions = label.split("->")
        for name, spec in report["rounds"].items():
            expected = group["mismatches"][name]
            if not expected:
                continue
            base = Path(spec["root"]) / name / "s0"
            folders = [next_attempt(base / v, True)[0] for v in versions]
            exported = list(mismatches(folders))
            if len(exported) != len(expected):
                raise ValueError("Incomplete adjacent version mismatch export")
            for i, pair in enumerate(exported):
                for arm in ARMS:
                    cases[f"{name}/{'-'.join(versions)}/{i}/{arm}"] = pair[arm]
    return dict(mode=MODE, switch="fixed_versions", plan_sha256=report["plan_sha256"], cases=cases)


def check_plan(plan):
    if plan["mode"] != MODE or plan["switch"] not in (*FIXED_SWITCHES, "growth_preemption", "fixed_versions"):
        raise ValueError("Wrong generation mode or switch")
    cases = plan["cases"]
    for name, case in cases.items():
        base, arm = name.rsplit("/", 1)
        peer = cases.get(base + ("/on" if arm == "off" else "/off"))
        for key in (*DECODE_SWITCHES, HISTORY_MASK):
            flag = case.get(key, 0)
            expected = int(arm == "on") if plan["switch"] == key else (peer or {}).get(key, 0)
            if type(flag) is not int or flag not in (0, 1) or flag != expected:
                raise ValueError(f"Mismatched {key} mode in paired traces")
        if (arm not in ARMS or not peer or len(peer["decode"]) != len(case["decode"])
                or case["turns"][-1]["digest"] != peer["turns"][-1]["digest"]
                or case["expected_sha256"] == peer["expected_sha256"]):
            raise ValueError("Missing or invalid paired shapes")


def decode_mode(case):
    return tuple(case.get(k, 0) for k in DECODE_SWITCHES)


def capture_modes(runner, cases):
    """All QKV storage must already be stable before capturing the first graph."""
    graphs = {}
    for mode in sorted({decode_mode(c) for c in cases.values() if c["decode"]}):
        for key, flag in zip(DECODE_SWITCHES, mode):
            setattr(runner.cfg, key, bool(flag))
        runner.graphs = {}
        runner.capture_cuda_graphs()
        graphs[mode] = runner.graphs
    # Both switches are D-only. In particular, one-token P chunks stay eager.
    for key in DECODE_SWITCHES:
        setattr(runner.cfg, key, False)
    return graphs


def verify(plan, model, workload):
    check_plan(plan)
    cases = plan["cases"]
    report = dict(mode=MODE, switch=plan["switch"], plan_sha256=plan["plan_sha256"],
                  pairs=len(cases)//2, shapes=len(cases), reproduced=0, unreproduced=[],
                  substituted_d_pages=sum(c.get("substituted_d_pages", 0) for c in cases.values()),
                  substituted_shapes=sum("substituted_d_pages" in c for c in cases.values()),
                  scope="Recorded shapes with filler peers. Resident D bytes, scheduling and copies not tested.")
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
                                    decode_qkv=any(c.get("decode_qkv", 0) for c in cases.values()),
                                    fused_rope=True, use_cuda_graphs=True,
                                    block_size=rows.PAGE, max_model_len=16384, max_num_seqs=16,
                                    max_num_batched_tokens=1024, gpu_memory_utilization=.8))
        runner.allocate_kv_cache()
        select(runner, True, {}, rms=True)
        graphs = capture_modes(runner, cases)
        for name, case in cases.items():
            runner.graphs = graphs.get(decode_mode(case), {})
            runner.cfg.prefill_history_mask = bool(case.get(HISTORY_MASK, 0))
            before = runner.decode_graph_replays
            result = rows.replay(runner, inputs, case, "prefill", prefill_tiles=True)
            if runner.decode_graph_replays - before != len(case["decode"]):
                raise RuntimeError("Incomplete graph replay")
            if token_digest(result["tokens"]) != case["expected_sha256"]:
                report["unreproduced"].append(name)
            else:
                report["reproduced"] += 1
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--switch", choices=FIXED_SWITCHES)
    for arm in ARMS:
        p.add_argument("--" + arm, nargs=2, type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--adjacent", nargs=2, type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    p.add_argument("--workload", type=Path, default=Path("artifacts/frozen/evaluation.jsonl"))
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--export-plan", type=Path)
    out.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    parts = args.off, args.on, args.source, args.switch
    if args.plan:
        if any(parts) or args.adjacent or args.export_plan:
            p.error("--plan takes only the GPU replay options")
        plan = read(args.plan)
    elif args.adjacent:
        if not args.source or args.off or args.on or args.switch:
            p.error("--adjacent requires --source and excludes --off, --on and --switch")
        plan = adjacent(args.adjacent, args.source)
    else:
        if not all(parts):
            p.error("Require --off, --on, --source and --switch")
        plan = collect(*parts)
    if args.export_plan:
        check_plan(plan)
        save(args.export_plan, plan)
        print("shapes", len(plan["cases"]))
    else:
        report = verify(plan, args.model, args.workload)
        save(args.output, report)
        print(json.dumps(report))
        if report["unreproduced"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
