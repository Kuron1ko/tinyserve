"""Replay both recorded shapes through the first differing greedy token.

Local: prepare_v2_rope_rows.py ropeOff01 ropeOn01 --also-pair ropeOff23 ropeOn23
       --export-plan shapes.json --export-expected expected.json
   or: prepare_v2_rope_rows.py --rms rmsOff01 rmsOn01 --also-pair rmsOff23 rmsOn23
       --export-plan shapes.json --export-expected expected.json
   or: prepare_v2_rope_rows.py --resume-kv resumeLow01 resumeHigh01 --also-pair resumeLow23 resumeHigh23
       --export-plan shapes.json --export-expected expected.json
   or: prepare_v2_rope_rows.py lru01 --l2-lru --export-plan shapes.json --export-expected expected.json
GPU:   prepare_v2_rope_rows.py --plan shapes.json --output replay.json
Local: prepare_v2_rope_rows.py --report replay.json --expected expected.json

Peer rows are independent fillers. Resident D prefixes, if any, are replaced
with the reconstructed P prefix. The resume experiment runs both fused kernels
once per observed shape. Fixed-shape checks cannot validate transport, resident
bytes or the original scheduling decisions.
"""
import argparse
import contextlib
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import check_v2_trace_rows as rows
from scripts.compare_v2_trials import compare
from scripts.run_v2_matrix import read


RESUME = "resume_kv_bytes"
RESUME_VALUES = [128 << 20, 224 << 20]
RESUME_LABELS = ("128MiB", "224MiB")


def _check_shape(cfg, *, rms=False, resume_kv=False):
    if resume_kv and (cfg.get("fused_rope"), cfg.get("fused_rms")) != (1, 1):
        raise ValueError("Resume replay requires fused_rope=1 and fused_rms=1")
    if rms and cfg.get("fused_rope") != 1:
        raise ValueError("RMSNorm replay requires fused_rope=1 in both arms")
    if not (rms or resume_kv) and cfg.get("fused_rms", 0) != 0:
        raise ValueError("RoPE and L2 LRU replay require fused_rms=0")
    if (cfg["input_staging"] != "prefill" or cfg["attention_backend"] != "triton_split_decode"
            or cfg["decode_execution"] != "graph" or not cfg["overlap_schedule"] or cfg["block_size"] != rows.PAGE
            or (cfg["max_num_seqs"], cfg["max_model_len"], cfg["max_batched_tokens"]) != (16, 16384, 1024)):
        raise ValueError("Expected the audited graph and input settings")


def _add_rows(cases, version, seed, folders, mismatches, *, l2_lru=False, rms=False, resume_kv=False):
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
        arms = RESUME_LABELS if resume_kv else ("off", "on")
        for folder, arm, tokens in zip(folders, arms, (old, new)):
            base = f"{version}/s{seed}/{prefix[:6]}-{a['turn']}"
            # Resume labels identify the recorded threshold, not a kernel switch.
            name = f"l2_lru/{base}/lru_{arm}/on" if l2_lru else f"{base}/{arm}"
            if rms:
                name = "fused_rms/" + name
            elif resume_kv:
                name = f"{RESUME}/{name}"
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


def collect(pairs, *, rms=False, resume_kv=False):
    if rms and resume_kv:
        raise ValueError("RMSNorm and resume trials must be separate")
    switch = RESUME if resume_kv else "fused_rms" if rms else "fused_rope"
    if resume_kv:
        for pair in pairs:
            low, high = (read(root / "matrix.json") for root in pair)
            if ([low.pop(RESUME, None), high.pop(RESUME, None)] != RESUME_VALUES or low != high
                    or low.get("fused_rope") != 1 or low.get("fused_rms") != 1):
                raise ValueError("Expected identical fused_rope=1 fused_rms=1 matrices except "
                                 "resume_kv_bytes (128 MiB then 224 MiB)")
    elif rms:
        for pair in pairs:
            for arm, root in enumerate(pair):
                cfg = read(root / "matrix.json")
                if cfg.get("fused_rope") != 1 or cfg.get("fused_rms") != arm:
                    raise ValueError("Expected fused_rope=1 and explicit fused_rms off/on matrices")
    trial = compare(*pairs[0], "gpu", allow=[switch], also_pairs=pairs[1:])
    sources = {seed: pair["roots"] for pair in trial.get("pairs", []) for seed in pair["seeds"]}
    cases = {}
    for version, item in trial["versions"].items():
        if item["changes"] != {switch: RESUME_VALUES if resume_kv else [0, 1]}:
            raise ValueError(f"Expected matched {switch} {'low/high' if resume_kv else 'off/on'} runs")
        _check_shape(item["settings"][0], rms=rms, resume_kv=resume_kv)
        for seed, pair in item["seeds"].items():
            folders = [Path(root) / pair[side]["directory"]
                       for root, side in zip(sources.get(seed, pairs[0]), ("before", "after"))]
            _add_rows(cases, version, seed, folders, pair["mismatches"], rms=rms, resume_kv=resume_kv)
    return cases


def mode(cases):
    for source, title, arms in (("fused_rms", "RMSNorm", ("off", "on")), (RESUME, "resume", RESUME_LABELS)):
        if not any(name.startswith(source + "/") for name in cases):
            continue
        for name in cases:
            if not re.fullmatch(source + r"/(?:A|B0|B|C1|C|D)/s-?\d+/[\w-]{1,6}-\d+/(?:"
                                + "|".join(arms) + ")", name):
                raise ValueError(f"Invalid or mixed {title} sample labels")
            base, arm = name.rsplit("/", 1)
            if base + "/" + (arms[1] if arm == arms[0] else arms[0]) not in cases:
                raise ValueError(f"Missing {title} counterpart for {name}")
        return source
    if any(name.startswith("l2_lru/") for name in cases):
        if not all(name.startswith("l2_lru/D/") and name.endswith(("/lru_off/on", "/lru_on/on"))
                   for name in cases):
            raise ValueError("L2 LRU samples require D and fused RoPE for both arms")
        return "l2_lru"
    return "fused_rope"


def verify(cases, model, workload):
    source = mode(cases)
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
        for arm in (("fused",) if source == RESUME else ("off", "on")):
            if source in ("fused_rms", RESUME):
                select(runner, arm != "off", {}, rms=True)
            else:
                select(runner, arm == "on", {})
            if any(c["decode"] for c in cases.values()):
                runner.capture_cuda_graphs()
            for name, case in cases.items():
                start = runner.decode_graph_replays
                report[name][arm] = rows.replay(runner, inputs, case, "prefill")
                if runner.decode_graph_replays - start != len(case["decode"]):
                    raise RuntimeError(f"Missing D graph replay in {name}/{arm}")
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, mode=source, cases=report)


def summarize(report, expected=None):
    cases = report["cases"]
    if not cases or (expected is not None and cases.keys() != expected.keys()):
        raise ValueError("Missing cases or unexpected request labels")
    source = mode(cases)
    if report.get("mode", source) != source or (source in ("fused_rms", RESUME) and "mode" not in report):
        raise ValueError("Replay mode does not match sample labels")
    if source == RESUME and any("fused" not in c or "off" in c or "on" in c for c in cases.values()):
        raise ValueError("Resume replay requires a single fused result per shape")
    result = dict(mode=source, shapes=len(cases), substituted=sum(bool(c["substituted_d_pages"]) for c in cases.values()),
                  operator_mismatches=None if source == RESUME else
                  [name for name, c in cases.items() if c["off"] != c["on"]])
    if expected is not None:
        if source in ("fused_rms", RESUME):
            first, second = RESUME_LABELS if source == RESUME else ("off", "on")
            for name in cases:
                if name.endswith("/" + first):
                    a, b = expected[name], expected[name.removesuffix(first) + second]
                    if not a or not b or a[:-1] != b[:-1] or a[-1] == b[-1]:
                        raise ValueError(f"Expected samples must stop at the first divergence for {name}")
        result["unreproduced"] = [name for name, c in cases.items()
                                   if c["fused" if source == RESUME else name.rsplit("/", 1)[1]]["tokens"]
                                   != expected[name]]
    return result


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="*", type=Path)
    switches = p.add_mutually_exclusive_group()
    switches.add_argument("--l2-lru", action="store_true", help="Export only D off/on disagreements in one lru matrix")
    switches.add_argument("--rms", action="store_true", help="Toggle RMSNorm with RoPE fused in both arms")
    switches.add_argument("--resume-kv", action="store_true", help="Replay 128/224 MiB with both kernels fused")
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
                p.error("Provide two matrices and --export-plan")
            cases = collect([args.roots, *args.also_pair], rms=args.rms, resume_kv=args.resume_kv)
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
        if args.rms and mode(cases) != "fused_rms":
            p.error("--rms requires an RMSNorm plan")
        if args.resume_kv and mode(cases) != RESUME:
            p.error("--resume-kv requires a resume plan")
        report = verify(cases, args.model, args.workload)
        save(args.output, report)
    else:
        p.error("Provide --report or --plan with a local model and --output")
    summary = summarize(report, read(args.expected) if args.expected else None)
    if args.rms and summary["mode"] != "fused_rms":
        p.error("--rms requires an RMSNorm report")
    if args.resume_kv and summary["mode"] != RESUME:
        p.error("--resume-kv requires a resume report")
    print(json.dumps(summary))
    if summary["operator_mismatches"]:
        raise SystemExit("Fixed-shape KV, logits or greedy tokens differ")
    if summary["mode"] == RESUME and summary.get("unreproduced"):
        raise SystemExit("Fixed-shape greedy tokens differ from the recorded resume trial")


if __name__ == "__main__":
    main()
