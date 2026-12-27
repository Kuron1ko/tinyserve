"""Check a repeated D original-page reuse experiment on the same host.

Each --block names four matrices in time order ON, OFF, OFF, ON.
Repeat --block for other physical GPU pairs with disjoint seeds.
Only reuse_evicted_pages may change. The unit of replication is a seed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2_prefetch import Prefetch
from scripts.audit_v2_runs import audit_round, read, records
from scripts.compare_v2_latency import DEFAULT, HIGHER, METRICS, aggregate
from scripts.compare_v2_trials import compare

FLAG = "reuse_evicted_pages"
NAMES = ("on_first", "off_second", "off_third", "on_last")
KEYS = tuple(k for k in METRICS if k != "success_rate") + ("itl_p50_ms",)


def balanced(key, sample):
    """Average log ratios within seed. Never treat the repeat as a new seed."""
    if not sample or any(len(xs) != 4 or any(x is None or not isfinite(x) or x <= 0 for x in xs)
                         for xs in sample.values()):
        raise ValueError(f"Require four positive finite measurements per seed for {key}")
    pairs = {s: (sqrt(b * c), sqrt(a * d)) for s, (a, b, c, d) in sample.items()}
    sign = 1 if key in HIGHER else -1
    result = aggregate(key, pairs)
    result["both_improved"] = sum(sign * (a - b) > 0 and sign * (d - c) > 0
                                  for a, b, c, d in sample.values())
    result["first_pct"] = median(100 * (a / b - 1) for a, b, _, _ in sample.values())
    result["reverse_pct"] = median(100 * (d / c - 1) for _, _, c, d in sample.values())
    return result


def check_sequence(states):
    if len(states) != 4 or [r["reset"].get(FLAG) for r in states] != [1, 0, 0, 1]:
        raise ValueError("Expected ON, OFF, OFF, ON settings in order")
    if any(len({r[k] for r in states}) != 1 for k in ("plan_sha256", "seed", "variant")):
        raise ValueError("Mismatched replay plan, seed or variant")
    if (any(r["start_unix_ns"] >= r["end_unix_ns"] for r in states)
            or any(a["end_unix_ns"] >= b["start_unix_ns"] for a, b in zip(states, states[1:]))):
        raise ValueError("Expected four disjoint runs in chronological order")


def traffic(events):
    """D payloads only. Releasing before the next batch is measured in event order."""
    tracker = Prefetch()
    counts = Counter(total_copy_bytes=0, elided_prefetch_evicted_before_next_batch=0,
                     confirmed_elided_prefetch=0, confirmed_elided_demand=0)
    # Track an elided promotion until its first confirmed use or L1 eviction.
    # A provisional lease alone can be returned without ever reaching a grant.
    pending = {}
    batch = 0
    for e in events:
        if e.get("role") != "D":
            continue
        kind = e["kind"]
        if kind == "decode_batch":
            batch += 1
        elif kind in ("cache_move", "stage_copy"):
            counts["total_copy_bytes"] += e["bytes"]
            if kind == "cache_move" and e.get("copy_elided"):
                pending[e["page"]] = (e["key"], e["reason"], batch)
        elif kind == "cache_evict" and e["level"] == 1:
            prior = pending.pop(e["page"], None)
            if prior == (e["key"], "prefetch", batch):
                counts["elided_prefetch_evicted_before_next_batch"] += 1
        tracker.observe(e)
        if kind in ("cache_lookup", "recover"):
            for page, (_, action) in tracker.pins[e["rid"]].items():
                if action == "hit" and page in pending:
                    _, reason, _ = pending.pop(page)
                    counts["confirmed_elided_" + reason] += 1
    counts.update(tracker.finish([]))
    del counts["started_during_stage_wait"]  # stage windows are not reconstructed here
    counts["demand_bytes"] = counts["promotion_bytes"] - counts["prefetch_bytes"]
    return counts


def inspect_run(folder, run, reference):
    summary = read(folder / "results.summary.json")
    client = {k: v for k, v in summary["config"].items() if k != "output"}
    identity = (summary["workload"], summary["slo"], client)
    if not client.get("save_token_ids") or reference.setdefault("identity", identity) != identity:
        raise ValueError(f"Need identical workload, SLO and client with saved IDs in {folder}")
    audit, errors = audit_round(folder)
    if errors:
        raise ValueError(f"Audit failed in {folder}: {errors[:3]}")
    counts = traffic(records(folder / "events.jsonl"))
    if counts["promotion_elided_pages"] != audit["verified_reuse_events"]:
        raise ValueError(f"Inconsistent elided copy count in {folder}")
    counts["reuse_within_50ms"] = audit["reuse_within_50ms"]
    outputs, gaps = {}, []
    for row in records(folder / "results.jsonl"):
        times = row["token_times_s"]
        gaps.extend((b - a) * 1000 for a, b in zip(times, times[1:]))
        outputs[row["client_id"]] = row["output_sha256"]
    run["itl_p50_ms"] = median(gaps)
    return counts, outputs


def summarize(seeds):
    """Values for each seed are chronological. Off and on totals include both passes."""
    metrics = {k: balanced(k, {s: [r[k] for r in rows] for s, rows in seeds.items()}) for k in KEYS}
    totals, matches = {}, Counter()
    for name, indexes in (("off", (1, 2)), ("on", (0, 3))):
        counts = Counter()
        for rows in seeds.values():
            for i in indexes:
                counts.update(rows[i]["traffic"])
        totals[name] = dict(counts)
    for rows in seeds.values():
        matches["requests_per_position"] += len(rows[0]["outputs"])
        for key, i, j in (("first", 0, 1), ("reverse", 2, 3), ("off_repeat", 1, 2), ("on_repeat", 0, 3)):
            x, y = rows[i]["outputs"], rows[j]["outputs"]
            if x.keys() != y.keys():
                raise ValueError("Changed client IDs across runs")
            matches[key] += sum(x[c] == y[c] for c in x)
        for row in rows:
            del row["outputs"]
    return dict(metrics=metrics, greedy_matches=dict(matches), totals=totals, seeds=seeds)


def analyze(blocks, suite="gpu", versions=DEFAULT):
    """Use the existing paired plan, settings, greedy and physical card checks in both orders."""
    def paired(i, j):
        pairs = [(block[i], block[j]) for block in blocks]
        return compare(*pairs[0], suite, versions=versions, allow=[FLAG], also_pairs=pairs[1:])

    def layout(report):
        if "pairs" in report:
            return [(p["devices"], p["seeds"]) for p in report["pairs"]]
        return [(report["devices"], sorted(report["versions"][versions[0]]["seeds"]))]

    first, reverse = paired(1, 0), paired(2, 3)
    cards = layout(first)
    if cards != layout(reverse):
        raise ValueError("Changed cards or seed sets between repeats")
    for block in blocks:
        if any(read(block[i] / "matrix.json") != read(block[j] / "matrix.json")
               for i, j in ((0, 3), (1, 2))):
            raise ValueError("Changed matrix between repeats")

    result = {}
    plans = {}
    for variant in versions:
        v, w = first["versions"][variant], reverse["versions"][variant]
        if v["settings"] != w["settings"] or v["changes"] != {FLAG: [0, 1]}:
            raise ValueError(f"{variant}: unexpected service settings across the two passes")
        seeds = {}
        for block, (_, selected) in zip(blocks, cards):
            for seed in selected:
                left, right = v["seeds"][seed], w["seeds"][seed]
                runs = left["after"], left["before"], right["before"], right["after"]
                if plans.setdefault(seed, runs[0]["plan_sha256"]) != runs[0]["plan_sha256"]:
                    raise ValueError("Changed arrival plan across versions")
                folders = [root / run["directory"] for root, run in zip(block, runs)]
                check_sequence([read(f / "run.json") for f in folders])
                rows, reference = [], {}
                for f, run in zip(folders, runs):
                    counts, outputs = inspect_run(f, run, reference)
                    rows.append(dict(traffic=dict(counts), outputs=outputs, **{k: run[k] for k in KEYS}))
                seeds[seed] = rows
        result[variant] = summarize(seeds)
    adjacent = {}
    for a, b in zip(versions, versions[1:]):
        x, y = result[a]["seeds"], result[b]["seeds"]
        # Compare versions within each switch state, preserving both repetitions.
        adjacent[f"{a}->{b}"] = {
            name: {k: balanced(k, {s: [y[s][i][k], x[s][i][k], x[s][j][k], y[s][j][k]]
                                   for s in x}) for k in KEYS}
            for name, i, j in (("on", 0, 3), ("off", 1, 2))
        }
    return dict(order=NAMES, suite=suite, cards=cards, blocks=[list(map(str, block)) for block in blocks],
                versions=result, adjacent=adjacent)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", nargs=4, type=Path, action="append", required=True,
                        metavar=("ON1", "OFF1", "OFF2", "ON2"))
    parser.add_argument("--suite", default="gpu")
    parser.add_argument("--versions", nargs="+", default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = analyze(args.block, args.suite, args.versions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Version metric first% reverse% balanced% improved_seeds both_orders")
    for variant, v in report["versions"].items():
        for key, m in v["metrics"].items():
            print(variant, key, *(f"{m[x]:+.2f}" for x in ("first_pct", "reverse_pct", "paired_pct")),
                  f"{m['improved']}/{m['n']}", m["both_improved"])


if __name__ == "__main__":
    main()
