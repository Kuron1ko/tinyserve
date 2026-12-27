"""Replay both recorded shapes through the first differing RoPE or L2 LRU greedy token.

Local: prepare_v2_rope_rows.py ropeOff01 ropeOn01 --also-pair ropeOff23 ropeOn23
       --export-plan shapes.json --export-expected expected.json
   or: prepare_v2_rope_rows.py lru01 --l2-lru --export-plan shapes.json --export-expected expected.json
GPU:   prepare_v2_rope_rows.py --plan shapes.json --output replay.json
Local: prepare_v2_rope_rows.py --report replay.json --expected expected.json

Peer rows are independent fillers. Resident D prefixes, if any, are replaced
with the reconstructed P prefix. This checks the operator at fixed shapes,
not transport, resident bytes or the original scheduling decisions.
"""
import argparse
import contextlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import check_v2_trace_rows as rows
from scripts.compare_v2_trials import compare
from scripts.run_v2_matrix import read


def _check_shape(cfg):
    if (cfg["input_staging"] != "prefill" or cfg["attention_backend"] != "triton_split_decode"
            or cfg["decode_execution"] != "graph" or not cfg["overlap_schedule"] or cfg["block_size"] != rows.PAGE
            or (cfg["max_num_seqs"], cfg["max_model_len"], cfg["max_batched_tokens"]) != (16, 16384, 1024)):
        raise ValueError("Expected the audited graph and input settings")


def _add_rows(cases, version, seed, folders, mismatches, *, l2_lru=False):
    if not mismatches:
        return
    left, right = [{r["client_id"]: r for r in map(json.loads, (p / "results.jsonl").read_bytes().splitlines())}
                   for p in folders]
    for client in mismatches:
        a, b = left[client], right[client]
        old, new = a["output_token_ids"], b["output_token_ids"]
        if not old or len(old) != len(new) or a["turn"] != b["turn"]:
            raise ValueError(f"Unpaired requests for {client}")
        step = next(i for i, (x, y) in enumerate(zip(old, new)) if x != y)
        prefix = client.rsplit("-", 1)[0]
        for folder, arm, tokens in zip(folders, ("off", "on"), (old, new)):
            base = f"{version}/s{seed}/{prefix[:6]}-{a['turn']}"
            # The final path component always denotes the recorded RoPE operator.
            # LRU changes only the eviction policy. Both sides ran fused RoPE.
            name = f"l2_lru/{base}/lru_{arm}/on" if l2_lru else f"{base}/{arm}"
            case = rows.trace(folder, prefix, a["turn"], step, shared_source=True, substitute_prefix=True)
            if name in cases or case["expected"] != tokens[:step+1]:
                raise ValueError(f"Ambiguous request in {name}")
            cases[name] = case


def collect_lru(root):
    from scripts.compare_v2_recency import compare as compare_triplet

    trial = compare_triplet(root, l2_lru=True)
    _check_shape(trial["settings"])
    cases = {}
    for seed, mismatches in trial["pairs"]["off->on"]["mismatches"].items():
        folders = [root / trial["seeds"][seed][arm]["directory"] for arm in ("off", "on")]
        _add_rows(cases, "D", seed, folders, mismatches, l2_lru=True)
    return cases


def collect(pairs):
    trial = compare(*pairs[0], "gpu", allow=["fused_rope"], also_pairs=pairs[1:])
    sources = {seed: pair["roots"] for pair in trial.get("pairs", []) for seed in pair["seeds"]}
    cases = {}
    for version, item in trial["versions"].items():
        if item["changes"] != {"fused_rope": [0, 1]}:
            raise ValueError("Expected matched RoPE off/on runs")
        _check_shape(item["settings"][0])
        for seed, pair in item["seeds"].items():
            folders = [Path(root) / pair[side]["directory"]
                       for root, side in zip(sources.get(seed, pairs[0]), ("before", "after"))]
            _add_rows(cases, version, seed, folders, pair["mismatches"])
    return cases


def mode(cases):
    if any(name.startswith("l2_lru/") for name in cases):
        if not all(name.startswith("l2_lru/D/") and name.endswith(("/lru_off/on", "/lru_on/on"))
                   for name in cases):
            raise ValueError("L2 LRU samples require D and fused RoPE for both arms")
        return "l2_lru"
    return "fused_rope"


def verify(cases, model, workload):
    import torch
    from scripts.check_v2_rope import select
    from serve import Config, ModelRunner

    inputs = rows.prompts(workload, cases)
    for case in cases.values():
        rows.validate(case, inputs)
    torch.set_num_threads(1)
    report = {name: dict(substituted_d_pages=case.get("substituted_d_pages", 0)) for name, case in cases.items()}
    with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
        runner = ModelRunner(Config(model=str(model), attention_backend="triton_split_decode",
                                    block_size=rows.PAGE, max_model_len=16384, max_num_seqs=16,
                                    max_num_batched_tokens=1024, gpu_memory_utilization=.8))
        runner.allocate_kv_cache()
        for fused, arm in enumerate(("off", "on")):
            select(runner, bool(fused), {})
            if any(c["decode"] for c in cases.values()):
                runner.capture_cuda_graphs()
            for name, case in cases.items():
                start = runner.decode_graph_replays
                report[name][arm] = rows.replay(runner, inputs, case, "prefill")
                if runner.decode_graph_replays - start != len(case["decode"]):
                    raise RuntimeError(f"Missing D graph replay in {name}/{arm}")
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, mode=mode(cases), cases=report)


def summarize(report, expected=None):
    cases = report["cases"]
    if not cases or (expected is not None and cases.keys() != expected.keys()):
        raise ValueError("Missing cases or unexpected request labels")
    source = mode(cases)
    if report.get("mode", source) != source:
        raise ValueError("Replay mode does not match sample labels")
    result = dict(mode=source, shapes=len(cases), substituted=sum(bool(c["substituted_d_pages"]) for c in cases.values()),
                  operator_mismatches=[name for name, c in cases.items() if c["off"] != c["on"]])
    if expected is not None:
        result["unreproduced"] = [name for name, c in cases.items()
                                   if c[name.rsplit("/", 1)[1]]["tokens"] != expected[name]]
    return result


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="*", type=Path)
    p.add_argument("--l2-lru", action="store_true", help="Export only the D off/on disagreements in one lru matrix")
    p.add_argument("--also-pair", type=Path, nargs=2, action="append", default=[])
    for flag in ("export-plan", "export-expected", "plan", "output", "report", "expected"):
        p.add_argument("--" + flag, type=Path)
    p.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    p.add_argument("--workload", type=Path, default=Path("artifacts/frozen/evaluation.jsonl"))
    args = p.parse_args(argv)
    if args.roots or args.l2_lru:
        if not args.export_plan or args.plan or args.report:
            p.error("Provide a matrix and --export-plan")
        if args.l2_lru:
            if len(args.roots) != 1 or args.also_pair:
                p.error("--l2-lru requires exactly one matrix")
            cases = collect_lru(args.roots[0])
        else:
            if len(args.roots) != 2:
                p.error("Provide OFF ON and --export-plan")
            cases = collect([args.roots, *args.also_pair])
        rows.export_plan(args.export_plan, cases)
        if args.export_expected:
            save(args.export_expected, {k: v["expected"] for k, v in cases.items()})
        print(f"{len(cases)//2} divergent requests, {len(cases)} shapes")
        return
    if args.report and not args.plan:
        report = read(args.report)
    elif args.plan and args.output and not args.report and args.model.is_dir():
        cases = read(args.plan)
        if not cases:
            p.error("No differing requests to replay")
        report = verify(cases, args.model, args.workload)
        save(args.output, report)
    else:
        p.error("Provide --report or --plan with a local model and --output")
    summary = summarize(report, read(args.expected) if args.expected else None)
    print(json.dumps(summary))
    if summary["operator_mismatches"]:
        raise SystemExit("Fixed-shape KV, logits or greedy tokens differ")


if __name__ == "__main__":
    main()
