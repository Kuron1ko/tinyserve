"""Pair C and D by seed and audit eligible same-session P pages.

Global request and worker location events use the same host monotonic clock.
The P walk is observed at its first retained demand pin (on a zero hit, the
synchronous lookup). Confirmation can follow DMA. Only confirmed leases count
as hits. A visible contiguous suffix beyond the lease is classified as partial
promotion, without inferring a particular resource limit from the trace.
The six outcomes partition each request at the walk. For pages absent both
times, never_published and previously_evicted refer to history before arrival.
arrival_* are the separate initial inventory. added_waiting counts pages absent
on arrival and visible at the walk, not redundant L2-to-L1 promotions.

python scripts/analyze_v2_prefix_lifetime.py dir01 dir23 --output lifetime.json
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import digest, encode
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_prefix_gap import replay as validate_prefix
from scripts.compare_v2_latency import build as load_matrix
from scripts.run_v2_matrix import read


OUTCOMES = ("never_published", "previously_evicted", "lost_waiting",
            "broken_chain", "partial_promotion", "confirmed")


def classify(arrival, walk, levels, final):
    """Each snapshot stores (visible level mask, lifetime publication count)."""
    n = len(arrival)
    if len(walk) != n or len(final) != n or len(levels) > n:
        raise ValueError("Mismatched snapshot lengths")
    c = Counter(dict.fromkeys(OUTCOMES, 0), total=n, hit_l1=0, hit_l2=0, added_then_hit=0,
                partial_l1=0, partial_l2_only=0, partial_zero_hit=0)
    labels, gap = [], None
    for i, ((before, ever), (now, published), (end, _)) in enumerate(zip(arrival, walk, final)):
        c["arrival_visible"] += bool(before)
        c["arrival_evicted"] += int(not before and bool(ever))
        c["arrival_never"] += int(not before and not ever)
        c["added_waiting"] += int(not before and bool(now))
        c["transient_waiting"] += int(not before and not now and published > ever)
        c["added_during_confirmation"] += int(not now and bool(end))
        c["lost_during_confirmation"] += int(bool(now) and not end)
        if i < len(levels):
            if not now & levels[i] or not end & 1:
                raise ValueError("Confirmed P lease missing at walk or confirmation")
            state = "confirmed"
            c[f"hit_l{levels[i]}"] += 1
            c["added_then_hit"] += not before
        elif not now:
            state = "lost_waiting" if before else "previously_evicted" if ever else "never_published"
            gap = gap or state
        elif gap:
            state = "broken_chain"
            c["broken_by_" + gap] += 1
        else:
            if i == len(levels) and now & 1:
                raise ValueError("Unexplained contiguous L1 miss at P walk")
            state = "partial_promotion"
            c["partial_l1" if now & 1 else "partial_l2_only"] += 1
            c["partial_zero_hit"] += not levels
        c[state] += 1
        labels.append(state)
    if (sum(c[k] for k in OUTCOMES) != n or c["confirmed"] != len(levels)
            or c["arrival_visible"] + c["arrival_evicted"] + c["arrival_never"] != n
            or c["arrival_visible"] + c["added_waiting"] - c["lost_waiting"]
            != c["confirmed"] + c["broken_chain"] + c["partial_promotion"]):
        raise ValueError("Page partition does not balance")
    return dict(counts=c, outcomes=labels)


def replay(events, entries, results, block):
    # Validate both workers' location versions, leases, session history, plan
    # and output completeness in original worker FIFO order before time joins.
    events, results = list(events), list(results)
    audited = validate_prefix(events, entries, results, block)
    plans = {r["request_id"]: r for r in results}
    eligible, ordered = {}, []
    last = -math.inf
    for e in events:
        kind, rid = e["kind"], e.get("rid")
        if kind in ("preempt_done", "recover"):
            raise ValueError("Expected an uninterrupted replay")
        if kind == "request":
            if e["role"] != "global":
                raise ValueError("Not a global arrival")
        elif e.get("role") == "P" and kind in ("location", "cache_ref", "cache_lookup", "prefill_step"):
            if e["time"] < last:
                raise ValueError("Reordered P clock")
            last = e["time"]
            if kind == "cache_lookup" and e.get("reason", "demand") == "demand":
                target = min(plans[rid]["reusable_pages"], e["limit"])
                eligible[rid] = e["keys"][:target]
                if len(set(eligible[rid])) != target:
                    raise ValueError("Invalid reusable P page keys")
        else:
            continue
        if not math.isfinite(e["time"]):
            raise ValueError("Non-finite clock")
        ordered.append(e)

    visible, published = Counter(), Counter()
    arrival, walk, progress, requests = {}, {}, {}, {}
    pins = defaultdict(set)
    totals = Counter()

    def snapshot(rid):
        return [(visible[k], published[k]) for k in eligible[rid]]

    # Global writes and P metadata packets may reach disk out of time order.
    # For simultaneous timestamps use the state just before the P operation.
    for e in sorted(ordered, key=lambda e: (e["time"], e["kind"] != "request")):
        kind, rid, t = e["kind"], e.get("rid"), e["time"]
        if kind == "location":
            key = e["key"]
            if e["present"]:
                visible[key] |= e["level"]
                published[key] += 1
            else:
                visible[key] &= ~e["level"]
        elif kind == "request":
            arrival[rid] = t, snapshot(rid)
        elif kind == "cache_ref" and rid in plans and rid not in progress:
            page = e["page"], e["version"]
            if e["action"] == "hit":
                if not pins[rid]:
                    walk[rid] = t, snapshot(rid)
                pins[rid].add(page)
            elif e["action"] == "release":
                pins[rid].discard(page)
                if not pins[rid]:
                    walk.pop(rid, None)
        elif kind == "cache_lookup" and e.get("reason", "demand") == "demand":
            end = snapshot(rid)
            start, observed = walk.get(rid, (t, end))
            if rid not in arrival or start < arrival[rid][0]:
                raise ValueError("P walk predates global arrival")
            at, before = arrival[rid]
            result = classify(before, observed, e["levels"][:len(end)], end)
            client = plans[rid]["client_id"]
            requests[client] = dict(result, prefix_sha256=digest(encode(eligible[rid])),
                                    wait_ms=1000*(start-at), confirm_ms=1000*(t-start))
            totals.update(result["counts"])
            progress[rid] = e["matched_tokens"]
        elif kind == "prefill_step":
            if progress.get(rid) != e["start"] or e["tokens"] <= 0:
                raise ValueError("Discontinuous P forward")
            progress[rid] += e["tokens"]
    if (any(progress.get(rid) != row["prompt_tokens"] for rid, row in plans.items())
            or any(totals[k] != audited["counts"]["P"][k] for k in ("total", "confirmed"))):
        raise ValueError("Incomplete P forward or inconsistent prefix totals")
    return dict(counts=totals, requests=requests)


def pair_pages(c, d):
    if c.keys() != d.keys():
        raise ValueError("Unpaired clients")
    transitions = Counter()
    for client, row in c.items():
        if row["prefix_sha256"] != d[client]["prefix_sha256"]:
            raise ValueError("Different reusable P keys across versions")
        for before, after in zip(row["outcomes"], d[client]["outcomes"], strict=True):
            transitions[f"{before}->{after}"] += 1
    return transitions


def build(roots):
    matrix = load_matrix(roots, ("C", "D"), ["gpu"], merge_seeds=True)["gpu"]
    totals = {k: Counter() for k in ("C", "D", "transitions")}
    seeds = {}
    for seed, runs in matrix["runs"].items():
        root = Path(matrix["roots_by_seed"][seed])
        cards = {read(p)["devices"] for p in (root / "servers").glob("*/command.json")}
        if len(cards) != 1 or not all(cards):
            raise ValueError(f"Missing or ambiguous physical devices in {root}")
        pair = seeds[seed] = dict(root=str(root), devices=cards.pop(), plan_sha256=runs["C"]["plan_sha256"])
        for version, run in runs.items():
            folder = root / run["directory"]
            events = read_rows(folder / "events.jsonl")
            head = next(events, {})
            cfg = read(folder / "reset.json")["config"]
            if (head.get("kind") != "config" or head.get("config") != cfg or cfg["variant"] != version
                    or run["plan_sha256"] != pair["plan_sha256"]):
                raise ValueError(f"Wrong trace or plan in {folder}")
            entries = read(folder / "results.plan.json")["entries"]
            pair[version] = replay(events, entries, read_rows(folder / "results.jsonl"), cfg["block_size"])
            totals[version].update(pair[version]["counts"])
        pair["transitions"] = pair_pages(pair["C"]["requests"], pair["D"]["requests"])
        totals["transitions"].update(pair["transitions"])
    return dict(unit="eligible same-session whole P pages", partition=OUTCOMES, seeds=seeds,
                totals=totals, note=__doc__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build(args.roots)
    data = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data + "\n", encoding="utf-8")
        print(json.dumps(report["totals"]))
    else:
        print(data)


if __name__ == "__main__":
    main()
