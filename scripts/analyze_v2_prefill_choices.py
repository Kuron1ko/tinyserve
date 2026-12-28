"""Audit the P worker's two possible leaf orders on one live candidate set.

One vote per observed selection, not per page saved. Repeated or speculative
choices are possible. A five-second next demand is a confirmed P lookup,
including a miss. This is diagnostic evidence, never a latency benchmark.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import _bind, read_rows
from scripts.compare_v2_fixed import check_plan, dispatch
from scripts.run_v2_matrix import check_launch_settings, read


WINDOW = 5.


def choices(events, version, end):
    if version not in ("C", "D") or not math.isfinite(end):
        raise ValueError("Expected one complete C or D replay")
    policy = "scored" if version == "D" else "lru"
    history = {}
    arrivals, lookups = {}, set()
    demand = defaultdict(list)
    decisions = []
    retired, selected = {}, set()
    for e in events:
        kind, t = e["kind"], e["time"]
        if kind == "request" and e["role"] == "global":
            if e["rid"] in arrivals:
                raise ValueError("Repeated submission")
            arrivals[e["rid"]] = t
        if e["role"] != "P":
            if kind == "p_leaf_choice":
                raise ValueError("Unexpected D diagnostic")
            continue
        if kind == "location":
            slot = (e["level"], e["key"])
            generation = e["replica_version"]
            if e["present"]:
                if slot in history or (*slot, generation) in retired:
                    raise ValueError("Duplicate live copy or reused generation")
                history[slot] = generation
            else:
                if history.pop(slot, None) != generation:
                    raise ValueError("Retired the wrong generation")
                retired[(*slot, generation)] = t
        elif kind == "cache_lookup" and e.get("reason", "demand") == "demand":
            rid = e["rid"]
            if rid in lookups:
                raise ValueError("Repeated lookup")
            lookups.add(rid)
            for key in e["keys"][:e["limit"]]:
                demand[key].append((t, rid))
        elif kind == "p_leaf_choice":
            level = e["level"]
            n = e["candidates"]
            if (level not in (1, 2) or not 0 <= e["selection_s"] <= t or
                    type(n) is not int or n < 1 or n == 1 and e["lru"] != e["scored"]
                    or e["picked"] != e[policy]):
                raise ValueError("Inconsistent selection")
            for key in ("lru", "scored"):
                if history.get((level, e[key])) != e[key+"_version"]:
                    raise ValueError("Candidate was not live")
            selected.add((level, e["picked"], e[policy+"_version"]))
            decisions.append(e)
        elif kind == "cache_evict" and (e["level"], e["key"], e["version"]) not in selected:
            raise ValueError("A P eviction had no observed selection")
    if not decisions or not lookups or lookups != arrivals.keys():
        raise ValueError("Incomplete diagnostic")
    for uses in demand.values():
        uses.sort()
        if any(arrivals[r] > t for t, r in uses):
            raise ValueError("Lookup before submission")
    stats = {f"L{level}": Counter() for level in (1, 2)}
    # A repeated alternative can appear in many consecutive comparisons.
    # Count it only once per physical generation and next request as well.
    targets = defaultdict(set)
    survivors = defaultdict(set)
    for e in decisions:
        level, t = e["level"], e["selection_s"]
        row = stats[f"L{level}"]
        row["selections"] += 1
        if t + WINDOW > end:
            row["censored"] += 1
            continue
        row["observed"] += 1
        if e["lru"] == e["scored"]:
            row["agree"] += 1
            continue
        row["different"] += 1
        future = {}
        for key in ("lru", "scored"):
            uses = demand[e[key]]
            i = bisect_right(uses, t, key=lambda x: x[0])
            if i < len(uses) and uses[i][0] <= t + WINDOW:
                future[key] = uses[i]
        if len(future) != 1:
            row["both" if future else "neither"] += 1
            continue
        hot, (when, rid) = next(iter(future.items()))
        label = hot + "_only"
        row[label] += 1
        row[label+"_submitted"] += int(arrivals[rid] <= t)
        slot = (level, e[hot], e[hot+"_version"])
        targets[level, label].add((*slot, rid))
        if retired.get(slot, math.inf) > when:
            survivors[level, label].add((*slot, rid))
    for level in (1, 2):
        row = stats[f"L{level}"]
        for name in ("lru_only", "scored_only"):
            row[name+"_unique"] = len(targets[level, name])
            row[name+"_survived"] = len(survivors[level, name])
    return stats


def build(roots, source):
    common = {}
    runs = {}
    totals = {v: {lvl: Counter() for lvl in ("L1", "L2")} for v in ("C", "D")}
    for root in roots:
        cfg, audit = read(root/"matrix.json"), read(root/"audit.json")
        server, = (root/"servers").glob("*/command.json")
        launch = read(server)
        card = launch["devices"]
        if (card not in ("0,1", "2,3") or card in runs or not cfg.get("audit_prefill_choices")
                or "scripts/check_v2_prefill_choices.py" not in launch["command"]
                or audit["findings"] or audit["counts"]["failed"]):
            raise ValueError("Expected distinct device pairs and audited diagnostic traces")
        suite, = cfg["suites"]
        if sorted(suite["variants"]) != ["C", "D"] or suite["seeds"] != [0]:
            raise ValueError("Expected both variants at seed 0")
        runs[card] = {}
        for v in suite["variants"]:
            folder = root/suite["name"]/"s0"/v/"attempt_001"
            effective = read(folder/"reset.json")["config"]
            check_launch_settings(cfg, effective)
            plan = read(folder/"results.plan.json")
            check_plan(plan, source)
            rows = list(read_rows(folder/"results.jsonl"))
            summary = read(folder/"results.summary.json")
            if (effective["variant"] != v or not all(r["ok"] for r in rows)
                    or len(rows) != len(plan["entries"])):
                raise ValueError("Wrong variant or incomplete run")
            dispatch(plan, rows, summary["duration_s"])
            sig = (summary["plan_sha256"], {k: x for k, x in effective.items() if k != "variant"})
            if common.setdefault("settings", sig) != sig:
                raise ValueError("Changed replay plan or service configuration")
            raw = list(read_rows(folder/"events.jsonl"))
            _, _, _, end = _bind(raw, rows)
            counts = choices(raw[1:], v, end)
            runs[card][v] = counts
            for lvl, group in counts.items():
                totals[v][lvl].update(group)
    if len(runs) != 2:
        raise ValueError("Expected two card pairs")
    return dict(plan_sha256=common["settings"][0], window_s=WINDOW, totals=totals, runs=runs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roots", type=Path, nargs=2)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = build(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf-8")
