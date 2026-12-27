"""When did a five-second eviction error occur relative to its next request?

Only complete fixed-arrival rounds are eligible. Count each eviction once,
even if the request eventually hits after a reload. Separately count unique
(lookup, page position) misses after the final observed local copy was dropped.
Visibility is based on published replicas on the same worker, never remote KV.
Split those misses by presence at confirmed lookup, not the provisional check.
Neither group proves an eviction caused a miss or a recomputation. Arrival is
the global request event. On D, after_arrival ends at wait_reserve. Exclusive
means sole GPU holder from grant until promotion allocation, not H2D completion.
Blocking time is observed overlap with the reserve head, not recoverable time.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import analyze_v2 as metrics
from scripts.analyze_v2_reserve_gates import partition
from scripts.compare_v2_fixed import build as fixed
from scripts.run_v2_matrix import next_attempt

WINDOW_S = 5.0
ROLES = ("P", "D")
LAYERS = ("P1", "P2", "D1", "D2")
STAGES = ("before_arrival", "after_arrival", "after_d_enqueue")


def visibility(events, *, at_lookup=None):
    """Replay worker FIFO order, including locations omitted by metrics._bind."""
    live, pending, last_copy = {}, set(), {}
    for e in events:
        if (at_lookup is not None and e["kind"] == "cache_lookup"
                and e.get("reason", "demand") == "demand"):
            role, rid = e["role"], e["rid"]
            for pos, key in enumerate(e["keys"][:e.get("limit")]):
                at_lookup[role, rid, pos] = (role, key, 1) in live or (role, key, 2) in live
        if e["kind"] not in ("cache_evict", "location"):
            continue
        role, key, level = e["role"], e["key"], e["level"]
        ref = role, key, level
        stamp = (*ref, e["version"])
        if role not in ROLES or level not in (1, 2):
            raise ValueError("Unexpected cache tier")
        if e["kind"] == "cache_evict":
            if live.get(ref) != stamp[-1] or stamp in last_copy:
                raise ValueError("Unmatched eviction")
            last_copy[stamp] = (role, key, 3-level) not in live
            pending.add(stamp)
        elif e["present"]:
            if ref in live or e["replica_version"] != e["version"] or stamp in last_copy:
                raise ValueError("Invalid replica publication")
            live[ref] = e["replica_version"]
        else:
            removed = (*ref, e["replica_version"])
            if live.pop(ref, None) != removed[-1] or removed not in pending:
                raise ValueError("Invalid replica removal")
            pending.remove(removed)
    if pending:
        raise ValueError("Truncated replica history")
    return last_copy


def attribute(events, end, last_copy, *, at_lookup=None):
    """Use the same first strictly later confirmed lookup as analyze_v2._evictions."""
    arrivals, enqueue, seen = {}, {}, set()
    uses = defaultdict(list)
    for e in events:
        role, rid, t = e["role"], e.get("rid"), e["time"]
        if e["kind"] == "request":
            if rid in arrivals:
                raise ValueError("Duplicate request")
            arrivals[rid] = t
        elif role == "D" and e["kind"] == "state" and e["state"] == "wait_reserve":
            if rid in enqueue or rid not in arrivals or t < arrivals[rid]:
                raise ValueError("Invalid D enqueue time")
            enqueue[rid] = t
        elif e["kind"] == "cache_lookup" and e.get("reason", "demand") == "demand":
            if ((role, rid) in seen or rid not in arrivals or role not in ROLES
                    or (role == "D" and rid not in enqueue)):
                raise ValueError("Invalid lookup order")
            seen.add((role, rid))
            for pos, key in enumerate(e["keys"][:e.get("limit")]):
                uses[role, key].append((t, rid, pos, pos < len(e["levels"])))
    if not arrivals or seen != {(role, r) for role in ROLES for r in arrivals}:
        raise ValueError("Incomplete demand trace")

    groups = {g: Counter() for g in LAYERS}
    if at_lookup is not None:
        for counts in groups.values():
            counts.update(unique_absent_at_lookup=0, unique_republished_at_lookup=0)
    misses = {}
    for e in events:
        if e["kind"] != "cache_evict" or e["reason"] not in metrics.HISTORY_EVICTION_REASONS:
            continue
        t, role, key, level = (e[k] for k in ("time", "role", "key", "level"))
        g = role + str(level)
        row = groups[g]
        if t + WINDOW_S > end:
            row["censored"] += 1
            continue
        row["observed"] += 1
        seq = uses[role, key]
        i = bisect_right(seq, t, key=lambda x: x[0])
        if i == len(seq) or seq[i][0] > t + WINDOW_S:
            continue
        _, rid, pos, hit = seq[i]
        row["wrong"] += 1
        stage = ("before_arrival" if t < arrivals[rid] else
                 "after_d_enqueue" if role == "D" and enqueue[rid] <= t else "after_arrival")
        row[stage] += 1
        if hit:
            row["hit_at_next_lookup"] += 1
        if last_copy[role, key, level, e["version"]]:
            row["dropped_last"] += 1
            if not hit:
                row["last_then_miss"] += 1
                # Multiple uploads and drops can all point to the same demand.
                misses[role, rid, pos] = g
    for demand, g in misses.items():
        groups[g]["unique_misses"] += 1
        if at_lookup is not None:
            status = "unique_republished_at_lookup" if at_lookup[demand] else "unique_absent_at_lookup"
            groups[g][status] += 1
    return groups


def staged_pins(events, indices):
    """Audit the already granted GPU prefix of CPU landings.

    A key shared by L1 and L2 is not sufficient. Require a physical copy
    connecting the two *current* replica versions. Re-publication of either
    invalidates that evidence. This is a provenance check, not a byte test.
    """
    live = {1: {}, 2: {}}
    linked, lookups, pending, rows = {}, {}, {}, {}
    holders, watched = defaultdict(set), defaultdict(set)
    # Dict insertion order follows the token positions of the current lease.
    # A deferred grant releases its prior hits before attempting another lookup.
    held = defaultdict(dict)
    epoch = 0
    for e in events:
        if e.get("role") != "D":
            continue
        k, rid = e["kind"], e.get("rid")
        if k == "cache_ref":
            page = e["page"], e["version"]
            if e["action"] == "release":
                if rid not in holders[page] or page not in held[rid]:
                    raise ValueError("Release of unowned D page or stale generation")
                if rid in watched[page]:
                    raise ValueError("GPU prefix released before promotion")
                holders[page].remove(rid)
                del held[rid][page]
            else:
                if e["action"] != "allocate" and e["action"] != "hit":
                    raise ValueError("Unknown D page action")
                if page in held[rid]:
                    raise ValueError("Duplicate D page pin")
                holders[page].add(rid)
                held[rid][page] = e["action"]
                for other in watched[page]:
                    rows[indices[other]]["exclusive"] = False
            if len(holders[page]) != e["refs"]:
                raise ValueError("Invalid D physical references")
        elif k == "location":
            epoch += 1
            key, level = e["key"], e["level"]
            if e["version"] != epoch:
                raise ValueError("Missing D publication event")
            linked.pop(key, None)
            if e["present"]:
                if key in live[level] or e["replica_version"] != epoch:
                    raise ValueError("Invalid D publication")
                live[level][key] = epoch
            elif live[level].pop(key, None) != e["replica_version"]:
                raise ValueError("Invalid D removal")
        elif k == "cache_move":
            key = e["key"]
            target = {"L1->L2": 2, "L2->L1": 1}[e["direction"]]
            if live[target].get(key) != epoch or key not in live[3-target]:
                raise ValueError("Move does not connect two published copies")
            if e["bytes"] > 0 and e["bytes"] == e["logical_bytes"] and not e.get("copy_elided"):
                if type(e.get("page")) is not int or e["page"] <= 0:
                    raise ValueError("Invalid D transfer page")
                linked[key] = live[1][key], live[2][key], e["page"]
        elif k == "cache_lookup" and e.get("reason", "demand") == "demand":
            if rid in lookups or e.get("staged_l2_pages"):
                raise ValueError("Expected a single demand lookup without staged prefix reuse")
            lookups[rid] = e["keys"][:len(e["levels"])]
        elif k == "reserve_decision" and e["cpu_pages"]:
            keys = lookups[rid]
            if (rid in pending or indices[rid] in rows or e["layer"] != "cpu"
                    or e.get("staged_l2_pages") or len(keys) != e["locked_pages"] + e["restored_pages"]
                    or not all(key in live[1] for key in keys)):
                raise ValueError("Unexpected GPU prefix at CPU grant")
            stamps = {key: live[2].get(key) for key in keys}
            pages = list(held[rid])
            if len(pages) != len(keys) or any(action != "hit" for action in held[rid].values()):
                raise ValueError("Wrong physical GPU prefix pins")
            paired = 0
            for key, (page, _) in zip(keys, pages):
                if key in linked:
                    if linked[key] != (live[1][key], stamps[key], page):
                        raise ValueError("Transfer and held GPU prefix disagree")
                    paired += 1
            rows[indices[rid]] = dict(pages=len(keys), locked=e["locked_pages"],
                                      backed=sum(v is not None for v in stamps.values()),
                                      linked=paired, suffix=e["cpu_pages"])
            rows[indices[rid]]["exclusive"] = all(len(holders[p]) == 1 for p in pages)
            for p in pages:
                watched[p].add(rid)
            pending[rid] = stamps, pages
        elif k == "occupancy" and e["reason"] == "promotion":
            if rid not in pending or any(rid not in watched[p] for p in pending[rid][1]):
                raise ValueError("Missing or repeated promotion boundary")
            for p in pending[rid][1]:
                watched[p].remove(rid)
        elif k == "stage_copy" and e["direction"] == "L2->L1":
            if rid not in pending:
                raise ValueError("No CPU grant for promotion")
            stamps, pages = pending.pop(rid)
            if any(rid in watched[p] for p in pages):
                raise ValueError("Missing promotion boundary")
            rows[indices[rid]]["resident_until_copy"] = sum(
                v is not None and live[2].get(key) == v for key, v in stamps.items())
    if pending:
        raise ValueError("Incomplete staging transfer")
    return rows


def audit(folder):
    rows = list(metrics.read_rows(folder / "results.jsonl"))
    raw = list(metrics.read_rows(folder / "events.jsonl"))
    events, clients, _, end = metrics._bind(raw, rows)
    if len(rows) != len(clients) or not all(r["ok"] for r in rows):
        raise ValueError("Expected successful fixed replay")
    base, revisit = metrics._cache(events, clients, rows)
    layers = metrics._evictions(events, end, WINDOW_S, base)["layers"]
    at_lookup = {}
    last_copy = visibility(raw, at_lookup=at_lookup)
    counts = attribute(events, end, last_copy, at_lookup=at_lookup)
    for g, row in counts.items():
        ref = layers["L"+g[1]]["by_worker"][g[0]]
        if (any(row[k] != ref[k] for k in ("observed", "wrong", "censored")) or
                sum(row[k] for k in STAGES) != row["wrong"] or
                row["unique_absent_at_lookup"] + row["unique_republished_at_lookup"] != row["unique_misses"]):
            raise ValueError(f"Eviction window mismatch for {g} in {folder}")
    indices = {rid: row["index"] for rid, row in clients.items()}
    pins = staged_pins(raw, indices)
    cfg = raw[0]["config"]
    waits = partition(raw, indices, sorted(indices.values()), capacity=cfg["gpu_pages_d"],
                      floor=cfg["efloor_blocks"])
    for i, request in waits.items():
        for segment in request["segments"]:
            if segment["gate"] == "receiving" and segment["head"] == i:
                info = pins[segment["owner"]]
                if info.setdefault("follower", i) != i:
                    raise ValueError("Reservation head changed during a pinned reception")
                info["blocking_ms"] = info.get("blocking_ms", 0.) + segment["ms"]
    return dict(evictions=counts, staged_pins=pins, continuation=revisit["continuation"],
                **{k: revisit[k] for k in ("reusable_tokens", "saved_tokens",
                                           "saved_l1_tokens", "recomputed_tokens")})


def summarize(runs):
    out = {}
    for v in ("C", "D"):
        items = [pair[v] for pair in runs.values()]
        layers = {}
        for g in LAYERS:
            total = Counter()
            for item in items:
                total.update(item["evictions"][g])
            keys = ("observed", "wrong", "censored", *STAGES, "hit_at_next_lookup",
                    "dropped_last", "last_then_miss", "unique_misses",
                    "unique_absent_at_lookup", "unique_republished_at_lookup")
            layers[g] = {k: total[k] for k in keys}
            layers[g]["rate"] = metrics.ratio(total["wrong"], total["observed"])
        totals = {k: sum(row[k] for row in items) for k in
                  ("reusable_tokens", "saved_tokens", "saved_l1_tokens", "recomputed_tokens")}
        pinned = [p for item in items for p in item.get("staged_pins", {}).values() if p["pages"]]
        backed = [p for p in pinned if p["backed"] == p["pages"]]
        linked = [p for p in backed if p["linked"] == p["pages"]]
        unique = [p for p in linked if p["exclusive"]]
        disputed = [p for p in unique if "follower" in p]
        pins = dict(pinned=len(pinned), backed=len(backed), linked=len(linked),
                    exclusive=len(unique), disputed=len(disputed),
                    disputed_pages=sum(p["pages"] for p in disputed),
                    stable=sum(p["resident_until_copy"] == p["pages"] for p in disputed),
                    blocking_ms=sum(p["blocking_ms"] for p in disputed))
        out[v] = dict(evictions=layers, pins=pins, **totals,
                      reusable_hit_rate=metrics.ratio(totals["saved_tokens"], totals["reusable_tokens"]))
    return out


def build(roots, source):
    report = fixed(roots, source)
    runs = {}
    for name, spec in report["rounds"].items():
        runs[name] = {}
        for v in ("C", "D"):
            folder, done = next_attempt(Path(spec["root"]) / name / "s0" / v, True)
            if not done or report["runs"][name][v]["d_preemptions"]:
                raise ValueError("Expected complete fixed rounds without retraction")
            runs[name][v] = audit(folder)
    return dict(window_s=WINDOW_S, plan_sha256=report["plan_sha256"],
                totals=summarize(runs), runs=runs, scope=__doc__)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs=2)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    data = build(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(json.dumps(data["totals"]))


if __name__ == "__main__":
    main()
