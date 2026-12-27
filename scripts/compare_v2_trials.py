"""Pair complete, same-version trials by seed. Example calls:

compare_v2_trials.py ref23 opt23 --suite gpu --versions A B0 D
compare_v2_trials.py wait01 --suite 'expand{seed}off' --after-suite 'expand{seed}on'
    --allow-setting recovery_wait_weight
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import token_digest
from scripts.analyze_v2 import _stalls, read_rows
from scripts.compare_v2_latency import METRICS, aggregate, build
from scripts.run_v2_matrix import read


def _select(root, pattern, versions):
    commands = {read(p)["devices"] for p in (root / "servers").glob("*/command.json")}
    if len(commands) != 1 or not all(commands):
        raise ValueError(f"Missing or ambiguous physical devices in {root}")
    matrix = read(root / "matrix.json")
    selected = {}
    for suite in matrix["suites"]:
        for seed in suite.get("seeds", [0]):
            if suite["name"] == pattern.replace("{seed}", str(seed)):
                selected[seed] = suite
    if not selected:
        raise ValueError(f"No suite matches {pattern} in {root}")
    order = versions or next(iter(selected.values()))["variants"]
    if not versions and any(set(s["variants"]) != set(order) for s in selected.values()):
        raise ValueError("Version set changes between seeds")
    data = build([root], order, {s["name"] for s in selected.values()})
    return commands.pop(), {seed: data[s["name"]]["runs"][seed] for seed, s in selected.items()}


def _inspect(root, run):
    folder = root / run["directory"]
    if run["requests"] != run["succeeded"]:
        raise ValueError(f"Require all requests to succeed for greedy comparison in {folder}")
    report = read(folder / "results.summary.json")
    entries = {r["client_id"]: r for r in read(folder / "results.plan.json")["entries"]}
    outputs, ids = {}, {}
    for row in read_rows(folder / "results.jsonl"):
        key = row["client_id"]
        if any(row[k] != v for k, v in entries[key].items()):
            raise ValueError(f"Request differs from plan in {folder}: {key}")
        outputs[key] = row["output_sha256"]
        ids[key] = row["request_id"]
        tokens = row.get("output_token_ids")
        if (not outputs[key] or (report["config"].get("save_token_ids") and tokens is None)
                or tokens is not None and (len(tokens) != row["requested_output_tokens"]
                                           or token_digest(tokens) != outputs[key])):
            raise ValueError(f"Invalid greedy output in {folder}: {key}")
    settings = read(folder / "reset.json")["config"]
    events = read_rows(folder / "events.jsonl")
    if next(events, {}).get("config") != settings:
        raise ValueError(f"Trace and reset settings differ in {folder}")
    stalls, dispatched = [], {}
    for event in events:
        if event["kind"] == "request":
            dispatched[event["client_id"]] = event["rid"]
        elif event["kind"] == "stall":
            stalls.append(event)
    if dispatched != ids or any(e["rid"] not in ids.values() for e in stalls):
        raise ValueError(f"Trace and client requests differ in {folder}")
    stat = _stalls(stalls, len(ids), max((e["time"] for e in stalls), default=0))
    if stat["unfinished_stalls"] or stat["unfinished_resumes"]:
        raise ValueError(f"Unfinished pause in {folder}")
    metrics = dict(run, pause_to_progress_p50_ms=stat["closed_stall_ms"]["p50"],
                   pauses=stat["pauses"], protected=stat["protected_requests"])
    return metrics, outputs, settings, (report["workload"], report["slo"], report["plan_sha256"])


def compare(before, after, suite, after_suite=None, versions=None, allow=()):
    after_suite = after_suite or suite
    if before.resolve() == after.resolve() and suite == after_suite:
        raise ValueError("Select two different trials")
    devices, left = _select(before, suite, versions)
    other, right = _select(after, after_suite, versions)
    if devices != other or left.keys() != right.keys():
        raise ValueError("Different physical devices or seeds")
    if set(allow) & {"variant", "devices", "model"}:
        raise ValueError("Cannot allow a different version, device or model")
    results = {}
    for seed, group in left.items():
        if group.keys() != right[seed].keys():
            raise ValueError(f"Different versions for seed {seed}")
        for v, run in group.items():
            if (before / run["directory"]).resolve() == (after / right[seed][v]["directory"]).resolve():
                raise ValueError(f"Identical trial for {v} seed {seed}")
            a, x, cfg_a, plan_a = _inspect(before, run)
            b, y, cfg_b, plan_b = _inspect(after, right[seed][v])
            if plan_a != plan_b or x.keys() != y.keys():
                raise ValueError(f"Workload, SLO or plan mismatch for {v} seed {seed}")
            changes = {k: [cfg_a.get(k), cfg_b.get(k)] for k in sorted(cfg_a.keys() | cfg_b.keys())
                       if k not in cfg_a or k not in cfg_b or cfg_a[k] != cfg_b[k]}
            if changes.keys() - set(allow):
                raise ValueError(f"Unexpected service setting differences: {changes}")
            item = results.setdefault(v, dict(settings=[cfg_a, cfg_b], changes=changes, seeds={}))
            if item["settings"] != [cfg_a, cfg_b]:
                raise ValueError(f"Service settings vary between seeds for {v}")
            item["seeds"][seed] = dict(before=a, after=b, requests=len(x),
                                       mismatches=sorted(k for k in x if x[k] != y[k]))
    for item in results.values():
        seeds = item["seeds"]
        item["metrics"] = {k: aggregate(k, {s: (r["before"][k], r["after"][k]) for s, r in seeds.items()})
                           for k in (*METRICS, "pause_to_progress_p50_ms") if k != "success_rate"}
        item["greedy_total"] = sum(r["requests"] for r in seeds.values())
        item["greedy_matches"] = item["greedy_total"] - sum(len(r["mismatches"]) for r in seeds.values())
        for k in ("pauses", "protected"):
            item[k] = [sum(r[side][k] for r in seeds.values()) for side in ("before", "after")]
    return dict(devices=devices, roots=[str(before), str(after)], versions=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", nargs="?", type=Path)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--after-suite")
    parser.add_argument("--versions", nargs="+")
    parser.add_argument("--allow-setting", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = compare(args.before, args.after or args.before, args.suite, args.after_suite,
                     args.versions, args.allow_setting)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for version, row in report["versions"].items():
        print(f"{version} greedy {row['greedy_matches']}/{row['greedy_total']}  "
              f"pauses {row['pauses']}  protected {row['protected']}  changes {row['changes']}")
        for name, m in row["metrics"].items():
            values = [f"{m[k]:9.3f}" if m[k] is not None else "        -" for k in ("before", "after", "paired_pct")]
            print(f"{name:25} {values[0]} -> {values[1]}  {values[2]}%  improved {m['improved']}/{m['n']}")


if __name__ == "__main__":
    main()
