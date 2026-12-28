r"""Audit two adjacent turns of one session in B, C and D on a fixed schedule.

python scripts/analyze_v2_return_pair.py dir01 dir23 --source closed/results.jsonl \
    --pair 25 26 --output return.json

Indices are replay indices, not arrival ranks. Times are ms. Forward wall sums
only batches containing that request, including co-batched peers and launch
gaps. P span also includes the time between those batches. Neither is GPU
busy time. Evictions are events, not necessarily unique or permanent misses.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_first_token import mean, split
from scripts.analyze_v2_prefix_lifetime import classify
from scripts.compare_v2_fixed import build as fixed
from scripts.run_v2_matrix import next_attempt


VERSIONS = ("B", "C", "D")
TURNS = ("first", "second")


def prefix_history(events, keys, arrival, walk, lookup, released, session):
    """Observe the initial lease and each L2 removal after the prior P release."""
    live = {1: {}, 2: {}}
    seen, removals, pending = Counter(), [], {}
    positions = {key: i for i, key in enumerate(keys)}
    if len(positions) != len(keys):
        raise ValueError("Duplicate prefix key")
    marks, snapshots = [arrival, walk, lookup["time"]], []

    def capture(t):
        while len(snapshots) < 3 and marks[len(snapshots)] <= t:
            snapshots.append([(int(k in live[1]) + 2*int(k in live[2]), seen[k]) for k in keys])

    for e in events:
        kind, key = e["kind"], e.get("key")
        if key not in positions or kind not in ("location", "cache_evict"):
            continue
        t, level = e["time"], e["level"]
        capture(t)
        copies = live[level]
        if kind == "cache_evict":
            if copies.get(key) != e["version"] or (key, level) in pending:
                raise ValueError("Stale P eviction")
            pending[key, level] = e
        elif e["present"]:
            if key in copies or e["version"] != e["replica_version"]:
                raise ValueError("Duplicate P publication")
            copies[key] = e["replica_version"]
            seen[key] += 1
        else:
            decision = pending.pop((key, level), None)
            if not decision or copies.pop(key, None) != e["replica_version"]:
                raise ValueError("Unpaired or stale P replica removal")
            if level == 2 and released <= t < walk:
                removals.append(dict(page=positions[key], replica_version=e["replica_version"], removed_s=t,
                                     phase="before_return" if t < arrival else "queued",
                                     after_release_ms=1000*(t-released), until_return_ms=1000*(arrival-t),
                                     until_walk_ms=1000*(walk-t), last_p_copy=key not in live[1],
                                     score=decision["score"], reason=decision["reason"],
                                     session_recorded=session in decision["session"]))
    if pending:
        raise ValueError("Unfinished P eviction")
    capture(float("inf"))
    inventory = classify(snapshots[0], snapshots[1], lookup["levels"][:len(keys)], snapshots[2])
    for e in removals:
        e["at_walk"] = inventory["outcomes"][e["page"]]
    return inventory["counts"], removals


def analyze(rows, events, pair):
    rows = [r for r in rows if r["index"] in pair]
    selected = {r["index"]: r for r in rows}
    if len(rows) != 2 or len(selected) != 2:
        raise ValueError("Need two distinct request indices")
    a, b = [selected[i] for i in pair]
    if (not a["session_id"] or a["session_id"] != b["session_id"]
            or b["turn"] != a["turn"]+1 or a["client_id"] not in b["depends_on"]):
        raise ValueError("Expected adjacent dependent turns of one session")
    events = list(events)
    stages = split(rows, events)
    p = [e for e in events if e.get("role") == "P"]
    arrivals = {e["rid"]: e for e in events if e["kind"] == "request"}
    d_hits = {e["rid"]: len(e["levels"]) for e in events
              if e.get("role") == "D" and e["kind"] == "cache_lookup"}
    out = {}
    for label, r in zip(TURNS, (a, b)):
        rid, sid = r["request_id"], r["session_id"]
        own = [e for e in p if e.get("rid") == rid]
        lookup, = [e for e in own if e["kind"] == "cache_lookup"]
        steps = [e for e in own if e["kind"] == "prefill_step"]
        arrival = arrivals[rid]["time"]
        walk = next((e["time"] for e in own if e["kind"] == "cache_ref"
                     and e["action"] == "hit" and not e.get("recheck")), lookup["time"])
        if (lookup["session"] != sid or arrivals[rid]["session"] != sid
                or arrivals[rid]["turn"] != r["turn"] or not arrival <= walk <= lookup["time"]):
            raise ValueError("Inconsistent P session or first-pin clock")
        span = stages[r["index"]]
        prev = lookup["time"]
        for e in steps:
            if not prev <= e["start_s"] <= e["time"]:
                raise ValueError("Overlapping or invalid P forward clocks")
            prev = e["time"]
        wall = sum(1000*(e["time"] - e["start_s"]) for e in steps)
        out[label] = dict(ttft_ms=span["ttft"], p_hits=span["p_hits"], d_hits=d_hits[rid],
                          p_l1=lookup["l1_pages"], p_l2=lookup["l2_pages"],
                          p_rechecked=span["p_hits"]-len(lookup["levels"]),
                          to_walk_ms=1000*(walk-arrival), confirm_ms=1000*(lookup["time"]-walk),
                          to_lookup_ms=span["to_lookup"], p_span_ms=span["prefill_span"],
                          forward_wall_ms=wall, between_ms=span["prefill_span"]-wall,
                          steps=len(steps), forward_tokens=sum(e["tokens"] for e in steps),
                          late_grant_ms=span["late_grant"], handoff_ms=span["handoff"],
                          outside_ms=span["outside"])
        if label == "first":
            start = arrival
            previous = lookup["keys"]
            released, = [e["time"] for e in own if e["kind"] == "state" and e["state"] == "done"]
    keys = []
    for old, new in zip(previous, lookup["keys"][:lookup["limit"]]):
        if old != new:
            break
        keys.append(old)
    if arrival < start or len(keys) > b["reusable_pages"]:
        raise ValueError("Invalid adjacent-turn history")
    counts, removals = prefix_history(p, keys, arrival, walk, lookup, released, sid)
    out.update(first_p_done_s=released, second_submit_s=arrival, second_walk_s=walk,
               arrival_interval_ms=1000*(arrival-start), release_to_return_ms=1000*(arrival-released),
               shared_prefix=counts, l2_removals=removals)
    return out


def summarize(runs):
    stats = {side: mean([r[side] for r in runs]) for side in TURNS}
    evictions = [e for run in runs for e in run["l2_removals"]]
    before = [e for e in evictions if e["phase"] == "before_return"]
    totals = Counter()
    for run in runs:
        totals.update(run["shared_prefix"])
    stats.update(shared_prefix_totals=dict(totals),
                 median_arrival_interval_ms=median(r["arrival_interval_ms"] for r in runs),
                 median_release_to_return_ms=median(r["release_to_return_ms"] for r in runs),
                 overlapping_turns=sum(r["release_to_return_ms"] < 0 for r in runs),
                 l2_before_return=len(before), last_copy_before_return=sum(e["last_p_copy"] for e in before),
                 l2_queued=len(evictions)-len(before),
                 missing_session=sum(not e["session_recorded"] for e in evictions),
                 median_until_return_ms=median(e["until_return_ms"] for e in before) if before else None)
    return stats


def build(roots, source, pair=(25, 26)):
    report = fixed(roots, source)
    rounds, identity = {}, None
    for name, spec in sorted(report["rounds"].items()):
        rounds[name] = dict(devices=spec["devices"])
        for version in VERSIONS:
            folder, ok = next_attempt(Path(spec["root"])/name/"s0"/version, True)
            if not ok or report["runs"][name][version]["d_preemptions"]:
                raise ValueError("Expected uninterrupted fixed replays")
            rows = list(read_rows(folder/"results.jsonl"))
            result = analyze(rows, read_rows(folder/"events.jsonl"), pair)
            ids = {r["index"]: r for r in rows}
            selected = [(ids[i]["session_id"], ids[i]["turn"], ids[i]["client_id"]) for i in pair]
            if identity is not None and selected != identity:
                raise ValueError("Selected turns differ across runs")
            identity = selected
            rounds[name][version] = result
    versions = {v: summarize([r[v] for r in rounds.values()]) for v in VERSIONS}
    changes = {}
    for x, y in zip(VERSIONS, VERSIONS[1:]):
        delta = changes[f"{x}->{y}"] = {}
        for side in TURNS:
            left, right = versions[x][side], versions[y][side]
            delta[side] = {k: right[k]-left[k] for k in left}
            delta[side]["slower_rounds"] = sum(r[y][side]["ttft_ms"] > r[x][side]["ttft_ms"]
                                                for r in rounds.values())
    return dict(plan_sha256=report["plan_sha256"], source_plan_sha256=report["source_plan_sha256"],
                pair=pair, session_id=identity[0][0], turns=[k[1] for k in identity],
                rounds=rounds, versions=versions, mean_deltas=changes,
                note="Forward wall includes peers. Shared-prefix inventory is at first walk. "
                     "Absolute _s clocks are monotonic seconds within a trial. Intervals are in ms. "
                     "Last copy refers to both published layers on P only.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--pair", nargs=2, type=int, default=(25, 26), metavar=("FIRST", "SECOND"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(args.roots, args.source, args.pair)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Session", report["session_id"], "turns", report["turns"])
    for label, delta in report["mean_deltas"].items():
        for index, side in zip(report["pair"], TURNS):
            m = delta[side]
            print(f"{label} #{index} TTFT {m['ttft_ms']:+.2f} ms, P pages {m['p_hits']:+.1f}, "
                  f"forward wall {m['forward_wall_ms']:+.2f} ms, slower {m['slower_rounds']}/{len(report['rounds'])}")


if __name__ == "__main__":
    main()
