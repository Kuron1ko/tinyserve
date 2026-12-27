"""Partition fixed-arrival C/D reservation waits using D controller events.

python scripts/analyze_v2_reserve_gates.py fixed01 fixed23 --source closed/results.jsonl \
    --indices 49 52 --output gates.json
"""
import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.compare_v2_fixed import build as fixed
from scripts.run_v2_matrix import next_attempt, read


GATES = ("staged", "receiving", "fifo", "unclassified")
NOTES = {
    "window": "D wait_reserve to reserve_decision in ms. Excludes the request's own later promotion.",
    "priority": "Exclusive labels in D admit order. The reserve head is recorded separately.",
    "staged": "Oldest D wait_promote to occupancy(reason=promotion). This marks GPU allocation, "
              "not H2D completion. Subsequent submission overhead can be in the next segment.",
    "capacity": "For staged owners holding GPU prefixes only. GPU pages minus unique pinned pages "
                "is an optimistic upper bound. Promotion is impossible while this is <= need + floor. "
                "Only the last release of a physical page raises the bound. Window times are relative "
                "to wait_reserve. Stop before the owner's promotion allocations. Per-request holdings "
                "can overlap. Crossing the bound does not establish actual availability.",
    "receiving": "No staged waiter. A CPU grant has both pending suffix pages and a pinned GPU prefix, "
                 "from reserve_decision to wait_promote. Includes P computation and transfer waits.",
    "fifo": "Neither gate above is visible and another request is the reserve head.",
    "unclassified": "Already the reserve head with no visible gate above. Includes the successful "
                    "reservation itself. No failed admission or page shortage is inferred.",
    "scope": "Observer time, not admit invocation counts, recoverable time or proof of causality. "
             "Only successful complete C/D traces without retraction or staged-prefix reuse.",
}


def _capacity(part, grant, refs, pins, capacity, floor, start_ms, release):
    """Accumulate physical impossibility only, before applying a page-ref change."""
    held = grant["locked_pages"] + grant["restored_pages"]
    if not held or len(refs[part["owner"]]) > held:
        # ensure() pins each successful promotion allocation before occupancy.
        return
    if capacity is None or floor is None:
        raise ValueError("Missing D capacity or floor")
    available = capacity - len(pins)
    threshold = grant["x"] - grant["restored_pages"] + floor
    if "capacity" not in part:
        part["capacity"] = dict(gpu_pages=capacity, floor=floor, need=threshold-floor,
                                initial_upper=available, initial_unique_pages=len(pins),
                                initial_holders={i: len(ps) for i, ps in refs.items() if ps},
                                insufficient_ms=0., windows=[], first_release=None)
    data = part["capacity"]
    if available > threshold:
        return
    windows, end_ms = data["windows"], part["end_ms"]
    if not windows or windows[-1]["released_by"] is not None:
        if end_ms == start_ms:
            return
        windows.append(dict(start_ms=start_ms, released_by=None))
    data["insufficient_ms"] += end_ms - start_ms
    windows[-1]["end_ms"] = end_ms
    if release is not None and available == threshold:
        windows[-1]["released_by"] = release
        if data["first_release"] is None:
            data["first_release"] = dict(index=release, at_ms=end_ms)


def partition(events, ids, indices, *, capacity=None, floor=None):
    """Replay one D trace. ids maps opaque request IDs to fixed plan indices."""
    if not indices or len(set(ids.values())) != len(ids) or not set(indices) <= set(ids.values()):
        raise ValueError("Missing or duplicate fixed request indices")
    waiting, staged = deque(), deque()
    pinned = None
    receiving, starts, grants = {}, {}, {}
    refs = defaultdict(set)
    pins = Counter()
    segments = {i: [] for i in indices}
    previous = -math.inf
    boundary = None

    def record(t, release=None):
        if not waiting:
            return
        head = waiting[0]
        for i in indices:
            if i not in starts or i in grants:
                continue
            if staged:
                gate, owner = "staged", staged[0]
            elif pinned is not None:
                gate, owner = "receiving", pinned
            elif i != head:
                gate, owner = "fifo", head
            else:
                gate, owner = "unclassified", None
            parts = segments[i]
            if not parts or (parts[-1]["gate"], parts[-1]["owner"], parts[-1]["head"]) != (gate, owner, head):
                if t == boundary:
                    continue
                parts.append(dict(gate=gate, owner=owner, head=head, start_ms=1000*(boundary-starts[i])))
            parts[-1]["end_ms"] = 1000*(t-starts[i])
            if gate == "staged":
                _capacity(parts[-1], grants[owner], refs, pins, capacity, floor, 1000*(boundary-starts[i]), release)

    for e in events:
        k = e["kind"]
        if k in ("reset", "fatal") or (k == "config" and e["config"].get("reuse_staged_prefix", 0)):
            raise ValueError("Expected one replay without staged-prefix reuse")
        if e.get("role") != "D":
            continue
        t, i = e["time"], ids.get(e.get("rid"))
        if not math.isfinite(t) or t < previous:
            raise ValueError("Reordered D events")
        previous = t
        if k in ("preempt_plan", "preempt_done", "recover") or e.get("stall_event") == "pause":
            raise ValueError("Retraction is outside the gate audit")
        if e.get("staged_l2_pages", 0):
            raise ValueError("Staged-prefix reuse is outside the gate audit")
        if k == "cache_ref":
            page = e["page"]
            if (e["action"] not in ("allocate", "hit", "release") or i is None
                    or (page in refs[i]) != (e["action"] == "release")):
                raise ValueError("Invalid page pin or release")
            if staged and waiting:
                record(t, i if e["action"] == "release" and pins[page] == 1 else None)
                boundary = t
            if e["action"] == "release":
                if i in receiving or i in staged:
                    raise ValueError("Pinned prefix released before promotion")
                refs[i].remove(page)
                pins[page] -= 1
                if not pins[page]:
                    del pins[page]
            else:
                refs[i].add(page)
                pins[page] += 1
            if e.get("refs", pins[page]) != pins[page] or (capacity is not None and len(pins) > capacity):
                raise ValueError("Inconsistent D physical page references")
            continue
        if k == "metrics":
            if e["wait_reserve"] != len(waiting) or e["wait_promote"] != len(staged) or e["retracted"]:
                raise ValueError("D metrics disagree with reconstructed queues")
            if (capacity is not None and e.get("total_kv_blocks", capacity) != capacity
                    or e.get("cache", {}).get("kv_refs", pins.total()) != pins.total()):
                raise ValueError("D metrics disagree with page accounting")
            continue
        if k == "state" and e["state"] in ("wait_reserve", "wait_promote"):
            change = e["state"]
        elif k == "reserve_decision":
            change = "grant"
        elif k == "occupancy" and e["reason"] == "promotion":
            change = "promote"
        else:
            continue
        if i is None:
            raise ValueError("Unknown D request")
        record(t)
        boundary = t
        if change == "wait_reserve":
            if i in starts:
                raise ValueError("Repeated reserve request")
            waiting.append(i)
            starts[i] = t
        elif change == "grant":
            if not waiting or waiting.popleft() != i or staged or pinned is not None:
                raise ValueError("Grant conflicts with the observed admission gates")
            fields = {k: e[k] for k in ("layer", "x", "cpu_pages", "locked_pages", "restored_pages")}
            grants[i] = dict(fields, wait_ms=1000*(t-starts[i]))
            if e["cpu_pages"]:
                held = e["locked_pages"] + e["restored_pages"]
                if e["layer"] != "cpu" or len(refs[i]) != held:
                    raise ValueError("CPU grant disagrees with GPU prefix pins")
                receiving[i] = held
                if held:
                    pinned = i
        elif change == "wait_promote":
            if i not in receiving or len(refs[i]) != receiving.pop(i):
                raise ValueError("No matching CPU reservation")
            if pinned == i:
                pinned = None
            staged.append(i)
        elif (not staged or staged.popleft() != i
              or e["delta"] != grants[i]["x"] - grants[i]["restored_pages"]):
            raise ValueError("Out-of-order or inconsistent promotion")
    if (waiting or staged or receiving or grants.keys() != set(ids.values())):
        raise ValueError("Incomplete reservation trace")
    result = {}
    for i, parts in segments.items():
        totals = dict.fromkeys(GATES, 0.)
        for s in parts:
            s["ms"] = s["end_ms"] - s["start_ms"]
            totals[s["gate"]] += s["ms"]
            if s["gate"] in ("receiving", "staged"):
                s["owner_grant"] = grants[s["owner"]]
        if not math.isclose(sum(totals.values()), grants[i]["wait_ms"], abs_tol=1e-7):
            raise ValueError("Reservation window does not balance")
        result[i] = dict(grant=grants[i], gate_ms=totals, segments=parts)
    return result


def summarize(rounds, index):
    waits = [r["grant"]["wait_ms"] for r in rounds.values()]
    out = {}
    for gate in GATES:
        by_owner, at_head = defaultdict(Counter), Counter()
        for name, row in rounds.items():
            for s in row["segments"]:
                if s["gate"] == gate:
                    if s["owner"] is not None:
                        by_owner[s["owner"]][name] += s["ms"]
                    if s["head"] == index:
                        at_head[name] += s["ms"]
        owners = [dict(index=i, rounds=sorted(d), affected_mean_ms=fmean(d.values()),
                       mean_ms=sum(d.values())/len(rounds)) for i, d in by_owner.items()]
        out[gate] = dict(mean_ms=fmean(r["gate_ms"][gate] for r in rounds.values()),
                         at_head_mean_ms=sum(at_head.values())/len(rounds),
                         owners=sorted(owners, key=lambda x: -x["mean_ms"]))
    return dict(rounds=len(waits), mean_ms=fmean(waits), median_ms=median(waits), max_ms=max(waits), gates=out)


def build(roots, source, indices=(49, 52)):
    if not indices or len(set(indices)) != len(indices) or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Expected unique nonnegative request indices")
    audit = fixed(roots, source)
    runs = {}
    for name, meta in sorted(audit["rounds"].items()):
        runs[name] = {}
        for version in ("C", "D"):
            folder, done = next_attempt(Path(meta["root"])/name/"s0"/version, True)
            run = audit["runs"][name][version]
            if not done or run["d_preemptions"] or run["d_pauses"]:
                raise ValueError("Expected a complete fixed run without retraction")
            cfg = read(folder/"reset.json")["config"]
            if cfg["variant"] != version or cfg.get("reuse_staged_prefix", 0):
                raise ValueError("Expected C/D without staged-prefix reuse")
            ids = {r["request_id"]: r["index"] for r in read_rows(folder/"results.jsonl")}
            if len(ids) != run["requests"] or set(ids.values()) != set(range(len(ids))):
                raise ValueError("Incomplete fixed request indices")
            runs[name][version] = partition(read_rows(folder/"events.jsonl"), ids, indices,
                                            capacity=cfg.get("gpu_pages_d"), floor=cfg.get("efloor_blocks"))
    versions = {v: {i: summarize({n: r[v][i] for n, r in runs.items()}, i) for i in indices} for v in ("C", "D")}
    return dict(plan_sha256=audit["plan_sha256"], source_plan_sha256=audit["source_plan_sha256"],
                devices={n: m["devices"] for n,m in audit["rounds"].items()},
                notes=NOTES, indices=indices, versions=versions, runs=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--indices", type=int, nargs="+", default=[49, 52])
    args = parser.parse_args(argv)
    data = build(args.roots, args.source, args.indices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
