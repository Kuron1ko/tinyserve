"""Audit P L2 last-copy evictions during global submission to P prefix lookup.

The queue starts at global request time, not when IPC reaches the worker. Only
already submitted, unqueried prompts count, including cross-session keys.
Per-deletion lower bounds use the observed tree and aggregate idle counts.
Different decisions may have the same alternative. A positive count does not
prove a different eviction would save a hit or improve latency.

python scripts/analyze_v2_queued_leaves.py dir01 dir23 --output leaves.json
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_prefix_lifetime import replay as lifetime
from scripts.compare_v2_latency import build as load_matrix
from scripts.run_v2_matrix import read


def lower_bound(gpu, host, parents, idle, hits, queued):
    # Even a still-unpublished L2 child under writeback has an L1 source.
    # Exclude any such parent, all queued prompts and known P hit leases.
    nonleaves = {parents[k] for k in gpu | host}
    pinned = hits & host
    remaining_busy = len(host) - idle - len(pinned)
    if remaining_busy < 0 or idle < 1:
        raise ValueError("Inconsistent L2 idle count or hit leases")
    # Charge every remaining non-idle page against our candidate set.
    return max(0, len(host - nonleaves - queued - pinned) - remaining_busy)


def replay(events, entries, results, block):
    events, results = list(events), list(results)
    audit = lifetime(events, entries, results, block)
    clients = {r["request_id"]: r["client_id"] for r in results}
    # The lookup exposes the immutable input keys, not a prediction of hits.
    prompts = {e["rid"]: e["keys"][:e["limit"]] for e in events if e["kind"] == "cache_lookup"
               and e["role"] == "P" and e.get("reason", "demand") == "demand"}
    kinds = {"cache_idle", "location", "cache_evict", "cache_ref", "cache_lookup"}
    ordered = [e for e in events if e["kind"] == "request" or
               (e.get("role") == "P" and e["kind"] in kinds)]
    times = [e["time"] for e in ordered if e["role"] == "P"]
    if times != sorted(times) or not all(map(math.isfinite, times)):
        raise ValueError("Reordered P metadata")
    live, parents, pending = {1: {}, 2: {}}, {}, {}
    waiting, active, pins = set(), {}, Counter()
    idle, last, decisions, losses = 0, {}, [], []
    for e in sorted(ordered, key=lambda e: (e["time"], e["kind"] != "request")):
        kind, rid, key, level = e["kind"], e.get("rid"), e.get("key"), e.get("level")
        if kind == "request":
            waiting.add(rid)
        elif kind == "cache_idle" and level == 2:
            if abs(e["pages"] - idle) != 1 or e["pages"] < 0:
                raise ValueError("Incomplete L2 idle trace")
            idle = e["pages"]
        elif kind == "location":
            if parents.setdefault(key, e["parent"]) != e["parent"]:
                raise ValueError("Radix parent changed")
            if e["present"]:
                live[level][key] = e["replica_version"]
            elif pending.pop((key, level), None) != live[level].pop(key):
                raise ValueError("Missing eviction")
        elif kind == "cache_evict":
            if (live[level].get(key) != e["version"] or (key, level) in pending
                    or bool(e["page"]) != (key in live[1])):
                raise ValueError("Stale eviction")
            pending[key, level] = e["version"]
            if key in live[3-level]:
                continue
            queued = set().union(*(prompts[r] for r in waiting))
            if key not in queued:
                continue
            bound = None
            if level == 2:
                bound = lower_bound(live[1].keys(), live[2].keys(), parents, idle, set(active.values()), queued)
            last[key] = dict(time=e["time"], level=level, version=e["version"], reason=e["reason"],
                             alternatives_min=bound, losses=[])
            decisions.append(last[key])
        elif kind in ("cache_ref", "cache_lookup"):
            if kind == "cache_ref":
                lease = rid, e["page"], e["version"]
                if e["action"] == "release":
                    active.pop(lease, None)
                if e["action"] != "hit":
                    continue
                active[lease] = prompts[rid][pins[rid]]
                pins[rid] += 1
            elif e.get("reason", "demand") != "demand":
                continue
            elif pins[rid] != len(e["levels"]):
                raise ValueError("Expected a single P lookup attempt")
            if rid not in waiting:
                continue
            waiting.remove(rid)
            client = clients[rid]
            for i, outcome in enumerate(audit["requests"][client]["outcomes"]):
                if outcome == "lost_waiting":
                    decision = last[prompts[rid][i]]
                    decision["losses"].append(dict(client_id=client, index=i))
                    losses.append(decision)
    if (waiting or pending or active or idle != len(live[2])
            or len(losses) != audit["counts"]["lost_waiting"]):
        raise ValueError("Incomplete P trace or unmatched losses")
    l2 = [d for d in decisions if d["level"] == 2]
    affected = [d for d in l2 if d["losses"]]
    counts = dict(lost_waiting_pages=len(losses), lost_l2_pages=sum(len(d["losses"]) for d in l2),
                  certified_l2_pages=sum(len(d["losses"]) for d in l2 if d["alternatives_min"]),
                  queued_l2_evictions=len(l2), certified_queued_evictions=sum(bool(d["alternatives_min"]) for d in l2),
                  loss_events=len(affected), certified_loss_events=sum(bool(d["alternatives_min"]) for d in affected))
    return dict(counts=counts, decisions=decisions)


def build(roots):
    versions = ("C", "D")
    matrix = load_matrix(roots, versions, ["gpu"], merge_seeds=True)["gpu"]
    totals, seeds = {v: Counter() for v in versions}, {}
    for seed, runs in matrix["runs"].items():
        root = Path(matrix["roots_by_seed"][seed])
        cards = {read(p)["devices"] for p in (root / "servers").glob("*/command.json")}
        if len(cards) != 1 or not all(cards):
            raise ValueError(f"Missing or ambiguous devices in {root}")
        pair = seeds[seed] = dict(root=str(root), devices=cards.pop(), plan_sha256=runs["C"]["plan_sha256"])
        for v, run in runs.items():
            folder = root / run["directory"]
            path, state = folder / "events.jsonl", read(folder / "run.json")
            with path.open("rb") as f:
                size = path.stat().st_size - len(f.readline())
            if size != state["trace_stop"] - state["trace_start"]:
                raise ValueError(f"Trace size changed in {folder}")
            events = read_rows(path)
            head = next(events, {})
            cfg = read(folder / "reset.json")["config"]
            if head.get("kind") != "config" or head.get("config") != cfg or cfg["variant"] != v:
                raise ValueError(f"Wrong trace in {folder}")
            entries = read(folder / "results.plan.json")["entries"]
            pair[v] = replay(events, entries, read_rows(folder / "results.jsonl"), cfg["block_size"])
            totals[v].update(pair[v]["counts"])
    return dict(totals=totals, seeds=seeds, note=__doc__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = build(args.roots)
    data = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data + "\n", encoding="utf-8")
        print(json.dumps(payload["totals"]))
    else:
        print(data)
