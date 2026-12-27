"""Check a repeated D original-page reuse experiment on the same host.

Each --block names four matrices in time order ON, OFF, OFF, ON.
Repeat --block for other physical GPU pairs with disjoint seeds.
Alternatively pass --demand ROOT ... for alternating, prefetch-disabled pairs.
Only reuse_evicted_pages may change. The unit of replication is a seed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isfinite, prod, sqrt
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import analyze_v2_polling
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


def check_sequence(states, order=(1, 0, 0, 1)):
    if tuple(r["reset"].get(FLAG) for r in states) != order:
        raise ValueError(f"Expected reuse settings {order} in order")
    if any(len({r[k] for r in states}) != 1 for k in ("plan_sha256", "seed", "variant")):
        raise ValueError("Mismatched replay plan, seed or variant")
    if (any(r["start_unix_ns"] >= r["end_unix_ns"] for r in states)
            or any(a["end_unix_ns"] >= b["start_unix_ns"] for a, b in zip(states, states[1:]))):
        raise ValueError("Expected disjoint runs in chronological order")


def traffic(events, *, grants=None):
    """D payloads only. Releasing before the next batch is measured in event order."""
    tracker = Prefetch()
    counts = Counter(total_copy_bytes=0, elided_prefetch_evicted_before_next_batch=0,
                     confirmed_elided_prefetch=0, confirmed_elided_demand=0)
    # Track an elided promotion until its first confirmed use or L1 eviction.
    # A provisional lease alone can be returned without ever reaching a grant.
    pending, resident = {}, {}
    batch = 0
    for e in events:
        if e.get("role") != "D":
            if e.get("role") == "P" and e["kind"] == "cache_move" and e["reason"] == "prefetch":
                counts["p_prefetched"] += 1
            continue
        kind = e["kind"]
        if kind == "decode_batch":
            batch += 1
        elif kind in ("cache_move", "stage_copy"):
            counts["total_copy_bytes"] += e["bytes"]
            if kind == "cache_move" and e["direction"] == "L2->L1" and e["page"] in resident:
                raise ValueError("History page overwritten before L1 eviction")
            if kind == "cache_move" and e.get("copy_elided"):
                resident[e["page"]] = e["key"]
                pending[e["page"]] = (e["key"], e["reason"], batch)
        elif kind == "cache_evict" and e["level"] == 1:
            if resident.pop(e["page"], e["key"]) != e["key"]:
                raise ValueError("Eviction differs from reattached prefix")
            prior = pending.pop(e["page"], None)
            if prior == (e["key"], "prefetch", batch):
                counts["elided_prefetch_evicted_before_next_batch"] += 1
        tracker.observe(e)
        if kind == "cache_lookup" and grants is not None:
            # Count every grant that still uses the same L1 residency, even
            # when an earlier reader has already confirmed that promotion.
            rid = e["rid"]
            if rid in grants:
                raise ValueError("Duplicate D lookup")
            hits = [p for p, (_, action) in tracker.pins[rid].items() if action == "hit"]
            reused = Counter()
            for page, key, level in zip(hits, e["keys"], e["levels"]):
                if page in resident:
                    if resident[page] != key:
                        raise ValueError("Reattached page differs from granted prefix")
                    reused[level] += 1
            grants[rid] = dict(l1=e["l1_pages"], l2=e["l2_pages"],
                               reused_l1=reused[1], reused_l2=reused[2])
        if kind in ("cache_lookup", "recover"):
            for page, (_, action) in tracker.pins[e["rid"]].items():
                if action == "hit" and page in pending:
                    _, reason, _ = pending.pop(page)
                    counts["confirmed_elided_" + reason] += 1
    counts.update(tracker.finish([]))
    del counts["started_during_stage_wait"]  # stage windows are not reconstructed here
    counts["demand_bytes"] = counts["promotion_bytes"] - counts["prefetch_bytes"]
    return counts


def inspect_run(folder, run, reference, *, demand_only=False, poll_pages=None):
    summary = read(folder / "results.summary.json")
    client = {k: v for k, v in summary["config"].items() if k != "output"}
    identity = (summary["workload"], summary["slo"], client)
    if not client.get("save_token_ids") or reference.setdefault("identity", identity) != identity:
        raise ValueError(f"Need identical workload, SLO and client with saved IDs in {folder}")
    audit, errors = audit_round(folder)
    if errors:
        raise ValueError(f"Audit failed in {folder}: {errors[:3]}")
    grants = {}
    counts = traffic(records(folder / "events.jsonl"), grants=grants)
    p_prefetched = counts.pop("p_prefetched", 0)
    if demand_only and (counts["prefetched"] or p_prefetched):
        raise ValueError(f"Unexpected prefetch in {folder}")
    if counts["promotion_elided_pages"] != audit["verified_reuse_events"]:
        raise ValueError(f"Inconsistent elided copy count in {folder}")
    counts["reuse_within_50ms"] = audit["reuse_within_50ms"]
    outputs, gaps, requests = {}, [], {}
    for row in records(folder / "results.jsonl"):
        times = row["token_times_s"]
        gaps.extend((b - a) * 1000 for a, b in zip(times, times[1:]))
        outputs[row["client_id"]] = row["output_sha256"]
        if row["request_id"] not in grants:
            raise ValueError(f"Missing confirmed D lookup in {folder}")
        requests[row["client_id"]] = dict(grants[row["request_id"]], ttft_ms=times[0] * 1000)
    result = dict(traffic=dict(counts), outputs=outputs, grants=requests, itl_p50_ms=median(gaps),
                  **{k: run[k] for k in KEYS if k != "itl_p50_ms"})
    if poll_pages is not None:
        result["polling"] = analyze_v2_polling.probe(folder, poll_pages, run["itl_p99_ms"])
    return result


def request_summary(seeds, off, on):
    """Compare each request with itself. Class membership is descriptive, not causal."""
    samples = []
    n_faster = n_exposed = n_tails = n_tail_exposed = n_exposed_grants = 0
    for rows in seeds.values():
        for i in on:
            grants = rows[i]["grants"]
            n_exposed_grants += sum(bool(g["reused_l1"] or g["reused_l2"]) for g in grants.values())
            # Linear P99 interpolation can involve either one or two endpoints.
            lower, remainder = divmod(99 * (len(grants) - 1), 100)
            ordered = sorted(grants, key=lambda c: (grants[c]["ttft_ms"], c))
            for cid in ordered[lower:lower + 1 + bool(remainder)]:
                n_tails += 1
                n_tail_exposed += bool(grants[cid]["reused_l1"] or grants[cid]["reused_l2"])
        for cid in rows[0]["grants"]:
            a = [rows[i]["grants"][cid]["ttft_ms"] for i in off]
            b = [rows[i]["grants"][cid]["ttft_ms"] for i in on]
            if min(a + b) <= 0:
                raise ValueError("Need positive request TTFT for paired ratios")
            ratio = (prod(b) / prod(a)) ** (1 / len(off))
            samples.append(100 * (ratio - 1))
            n_faster += ratio < 1
            n_exposed += any(rows[i]["grants"][cid]["reused_l1"] or rows[i]["grants"][cid]["reused_l2"]
                             for i in on)
    return dict(paired_requests=len(samples), faster=n_faster, median_ttft_pct=median(samples),
                used_reattached_page=n_exposed, on_grants=len(samples) * len(on),
                on_grants_using_reattached=n_exposed_grants, p99_endpoints=n_tails,
                endpoints_using_reattached=n_tail_exposed)


def summarize(seeds, *, repeated=True):
    """Aggregate one alternating pair or two opposite-order pairs per seed."""
    if repeated:
        off, on = (1, 2), (0, 3)
        comparisons = (("first", 0, 1), ("reverse", 2, 3), ("off_repeat", 1, 2), ("on_repeat", 0, 3))
        measure = balanced
    else:
        off, on = (0,), (1,)
        comparisons = (("first", 0, 1),)
        measure = aggregate
    metrics = {k: measure(k, {s: [r[k] for r in rows] for s, rows in seeds.items()}) for k in KEYS}
    totals, matches = {}, Counter()
    for name, indexes in (("off", off), ("on", on)):
        counts = Counter()
        for rows in seeds.values():
            for i in indexes:
                counts.update(rows[i]["traffic"])
        totals[name] = dict(counts)
    for rows in seeds.values():
        matches["requests_per_position"] += len(rows[0]["outputs"])
        for key, i, j in comparisons:
            x, y = rows[i]["outputs"], rows[j]["outputs"]
            if x.keys() != y.keys():
                raise ValueError("Changed client IDs across runs")
            matches[key] += sum(x[c] == y[c] for c in x)
        for row in rows:
            del row["outputs"]
    report = dict(metrics=metrics, greedy_matches=dict(matches), totals=totals, seeds=seeds,
                  request_summary=request_summary(seeds, off, on))
    if any("polling" in r for rows in seeds.values() for r in rows):
        report["polling"] = analyze_v2_polling.summary(seeds, repeated=repeated)
    return report


def layout(report, versions):
    if "pairs" in report:
        return [(p["devices"], p["seeds"]) for p in report["pairs"]]
    return [(report["devices"], sorted(report["versions"][versions[0]]["seeds"]))]


def analyze(blocks, suite="gpu", versions=DEFAULT, *, poll_pages=None):
    """Use the existing paired plan, settings, greedy and physical card checks in both orders."""
    def paired(i, j):
        pairs = [(block[i], block[j]) for block in blocks]
        return compare(*pairs[0], suite, versions=versions, allow=[FLAG], also_pairs=pairs[1:])

    first, reverse = paired(1, 0), paired(2, 3)
    cards = layout(first, versions)
    if cards != layout(reverse, versions):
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
                reference = {}
                seeds[seed] = [inspect_run(f, run, reference, poll_pages=poll_pages)
                               for f, run in zip(folders, runs)]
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


def analyze_demand(roots, versions=DEFAULT, *, poll_pages=None):
    """Same host, matched arms per seed. No speculative promotions on either worker."""
    pairs = [(root, root) for root in roots]
    report = compare(*pairs[0], "demand{seed}off", "demand{seed}on", versions, [FLAG], also_pairs=pairs[1:])
    cards = layout(report, versions)
    result, plans = {}, {}
    for variant in versions:
        v = report["versions"][variant]
        if v["changes"] != {FLAG: [0, 1]} or v["settings"][0].get("prefetch_k") != 0:
            raise ValueError(f"{variant}: expected only reuse toggled and prefetch_k=0")
        seeds = {}
        for root, (_, selected) in zip(roots, cards):
            for seed in selected:
                pair = v["seeds"][seed]
                runs = pair["before"], pair["after"]
                if plans.setdefault(seed, runs[0]["plan_sha256"]) != runs[0]["plan_sha256"]:
                    raise ValueError("Changed arrival plan across versions")
                folders = [root / run["directory"] for run in runs]
                a, b = [read(f / "run.json") for f in folders]
                if a["options"]["variants"] != b["options"]["variants"]:
                    raise ValueError("Version ordering changed within seed")
                if seed % 2:
                    a, b = b, a
                check_sequence([a, b], (seed % 2, 1 - seed % 2))
                reference = {}
                seeds[seed] = [inspect_run(f, run, reference, demand_only=True, poll_pages=poll_pages)
                               for f, run in zip(folders, runs)]
        result[variant] = summarize(seeds, repeated=False)
    adjacent = {}
    for a, b in zip(versions, versions[1:]):
        x, y = result[a]["seeds"], result[b]["seeds"]
        adjacent[f"{a}->{b}"] = {
            name: {k: aggregate(k, {s: (x[s][i][k], y[s][i][k]) for s in x}) for k in KEYS}
            for i, name in enumerate(("off", "on"))
        }
    return dict(order=["off", "on"], suite="demand", cards=cards, roots=list(map(str, roots)),
                versions=result, adjacent=adjacent)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--block", nargs=4, type=Path, action="append", metavar=("ON1", "OFF1", "OFF2", "ON2"))
    mode.add_argument("--demand", nargs="+", type=Path, metavar="ROOT")
    parser.add_argument("--suite")
    parser.add_argument("--poll-pages", type=int, help="Offline D polling sensitivity after N physical demand copies")
    parser.add_argument("--versions", nargs="+", default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.demand and args.suite:
        parser.error("--demand requires the predefined demand{seed}off/on suites")
    if args.poll_pages is not None and args.poll_pages < 1:
        parser.error("--poll-pages must be positive")
    report = (analyze_demand(args.demand, args.versions, poll_pages=args.poll_pages) if args.demand
              else analyze(args.block, args.suite or "gpu", args.versions, poll_pages=args.poll_pages))
    if args.poll_pages is not None:
        report["poll_pages"] = args.poll_pages
        report["poll_model"] = ("Offline only. Shift D emission at first eligible in-group pin, keeping later "
                                "batches fixed. Delay keys are assumed ms past runner_end, not GPU timings. "
                                "Client delivery delays held constant subject to in-order delivery.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.demand:
        print("Version metric paired% improved_seeds")
    else:
        print("Version metric first% reverse% balanced% improved_seeds both_orders")
    for variant, v in report["versions"].items():
        for key, m in v["metrics"].items():
            if args.demand:
                print(variant, key, f"{m['paired_pct']:+.2f}", f"{m['improved']}/{m['n']}")
                continue
            print(variant, key, *(f"{m[x]:+.2f}" for x in ("first_pct", "reverse_pct", "paired_pct")),
                  f"{m['improved']}/{m['n']}", m["both_improved"])


if __name__ == "__main__":
    main()
