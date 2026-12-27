"""Audit the immediate successor of a blocked D staging FIFO head, offline.

Only use successful fixed-arrival V2 runs without recovery. Each sampling method
counts a head once, preferring the first snapshot with sufficient pages.
No promotion, eviction, or scheduler decision is executed. Missing snapshots
never count as proof of absence. Snapshot chronology is worker-local.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.compare_v2_fixed import build
from scripts.run_v2_matrix import next_attempt, read


def identify_pages(events):
    """Map a published GPU replica to its page using its own lifetime only.

    The L1 add event lacks a physical ID. A matching eviction or move proves
    that ID retrospectively. Unresolved identities cannot add to the bound.
    """
    live, physical = {}, {}
    for e in events:
        kind = e["kind"]
        if kind == "location" and e["level"] == 1:
            k, epoch = e["key"], e["replica_version"]
            if e["present"]:
                if k in live:
                    raise ValueError("Double L1 publication")
                live[k] = epoch
            elif live.pop(k, None) != epoch:
                raise ValueError("Stale L1 retirement")
        elif kind == "cache_move" or (kind == "cache_evict" and e["level"] == 1):
            epoch = live[e["key"]]
            if (kind == "cache_evict" and epoch != e["version"]) or (
                    physical.setdefault(epoch, e["page"]) != e["page"]):
                raise ValueError("Changed physical page within one replica")
    return physical


def backed_leaves(gpu, host, refs, physical, *, optimistic=False):
    """Count a proven subset of pages reclaimable without writing to L2.

    Called only on snapshots without cache I/O. Remove a resident parent
    only once all its resident children can be removed. A CPU pin protects
    L2, not L1. This is the same leaf test as RadixKV._refresh.
    """
    children = Counter(parent for parent, _ in gpu.values())
    known = {k for k, (_, stamp) in gpu.items()
             if k in host and (not refs.get(physical[stamp], 0) if stamp in physical else optimistic)}
    leaves = [k for k in known if not children[k]]
    n = 0
    while leaves:
        k = leaves.pop()
        parent = gpu[k][0]
        children[parent] -= 1
        if not children[parent] and parent in known:
            leaves.append(parent)
        n += 1
    return n


def opportunity(head, following, floor, available, free, reclaimable):
    """The strict floor applies to available; ensure() needs actual free pages."""
    if available > head + floor or available <= following + floor:
        return None
    if free >= following:
        return "free"
    if free + reclaimable >= following:
        return "backed"
    return "unproven"


def busy_windows(events, guard_s=.00025):
    """Exclude in-flight history transfers from optional decode-boundary samples.

    The worker only logs copy completion. Widen the elapsed-time interval
    on both sides to account for the timestamp taken while logging it.
    """
    spans = sorted((e["time"] - e["elapsed_ms"]/1000 - guard_s, e["time"] + guard_s)
                   for e in events if e["kind"] == "cache_move")
    starts, ends = [], []
    for a, b in spans:
        if ends and a <= ends[-1]:
            ends[-1] = max(ends[-1], b)
        else:
            starts.append(a)
            ends.append(b)

    def busy(t):
        i = bisect_right(starts, t) - 1
        return i >= 0 and t <= ends[i]
    return busy


def observe(events, indices, floor, *, use_batches=False):
    total = next(e["total_kv_blocks"] for e in events if e["kind"] == "metrics")
    idle = 0
    busy = busy_windows(events) if use_batches else None
    physical = identify_pages(events)
    q, gpu, host, refs = deque(), {}, {}, {}
    needs, wait, start, done = {}, {}, {}, {}
    held, releases, writes_before = {}, [], {}
    before_grant, allocations = {}, Counter()
    writes = 0
    observations, staged = {}, set()
    check = Counter()
    previous, version = -1, 0
    for e in events:
        t, k, rid = e["time"], e["kind"], e.get("rid")
        if t < previous or k in ("preempt_plan", "recover", "error", "fatal"):
            raise ValueError("Need ordered successful non-preempted D trace")
        previous = t
        if k == "location":
            version += 1
            if e["version"] != version:
                raise ValueError("D directory events missing")
            table = gpu if e["level"] == 1 else host
            key, stamp = e["key"], e["replica_version"]
            if e["present"]:
                if key in table or stamp != version:
                    raise ValueError("Duplicate or stale directory add")
                table[key] = (e["parent"], stamp)
            elif table.pop(key)[1] != stamp:
                raise ValueError("Stale directory removal")
        elif k == "cache_idle" and e["level"] == 1:
            idle = e["pages"]
        elif k == "cache_ref":
            page = e["page"]
            if rid in wait and rid not in start:
                # ensure() pins all new pages immediately before occupancy.
                # Existing prefix pins, including the follower's, are in refs.
                if not q or q[0] != rid or e["action"] != "allocate" or refs.get(page, 0):
                    raise ValueError("Unexpected staged allocation")
                if rid not in before_grant:
                    upper = total - sum(n > 0 for n in refs.values())
                    # Some unpinned non-idle pages may still be in flight.
                    # Count all as free and allow unknown identities to be
                    # reclaimable. Even this optimistic budget can be short.
                    free_upper = upper - idle
                    backed_upper = min(idle, backed_leaves(gpu, host, refs, physical, optimistic=True))
                    if free_upper < 0:
                        raise ValueError("Idle pages exceed unreferenced capacity")
                    before_grant[rid] = upper, free_upper, backed_upper
                allocations[rid] += 1
            refs[page] = refs.get(page, 0) + (-1 if e["action"] == "release" else 1)
            if refs[page] != e["refs"] or refs[page] < 0:
                raise ValueError("Reference count mismatch")
        elif k == "cache_move" and e["direction"] == "L1->L2" and not e.get("copy_elided"):
            writes += 1
        elif k == "reserve_decision" and e["layer"] == "cpu":
            # Already restored and locked pages occupy destination slots.
            # A retained CPU prefix still needs a GPU allocation.
            needs[rid] = e["x"] - e["restored_pages"]
            held[rid] = e.get("locked_pages", 0) + e["restored_pages"]
        elif k == "state" and e["state"] == "wait_promote":
            if rid not in needs or rid in wait:
                raise ValueError("Invalid enqueue")
            q.append(rid)
            wait[rid] = t
        elif k == "occupancy" and e["reason"] == "promotion":
            if not q or q.popleft() != rid or needs[rid] != e["delta"]:
                raise ValueError("Not an unmodified FIFO execution")
            if rid in before_grant and allocations[rid] != needs[rid]:
                raise ValueError("Incomplete promotion page trace")
            start[rid] = t
            writes_before[rid] = writes
        elif k == "state" and e["state"] == "done" and rid in indices:
            if rid in needs:
                done[rid] = t
            # A bound, since an unreferenced page can still have a DMA pin.
            releases.append(dict(index=indices[rid], time=t, history_writes=writes,
                                 unreferenced=total - sum(n > 0 for n in refs.values())))
        elif k == "metrics" or (use_batches and k == "decode_batch"):
            if k == "metrics":
                c = e["cache"]
                check["metrics"] += 1
                if (e["wait_promote"] != len(q) or e["total_kv_blocks"] != total or
                        c["kv_refs"] != sum(refs.values()) or c["kv_gpu_idle"] != idle or
                        e["free_kv_blocks"] + idle != c["kv_gpu_available"]):
                    raise ValueError("Queue, references or idle count disagree with metrics")
                in_flight = c["kv_io"] or c["kv_pending"] or c["kv_evicting"]
                if not in_flight and total - sum(n > 0 for n in refs.values()) != c["kv_gpu_available"]:
                    raise ValueError("Unexplained page occupancy")
            else:
                in_flight = busy(t)
            if len(q) < 2 or (k == "metrics" and use_batches):
                continue
            a, b = q[0], q[1]
            staged.add(a)
            check["two_waiting"] += 1
            if in_flight:
                check["busy_skipped"] += 1
                continue
            available = total - sum(n > 0 for n in refs.values())
            free = available - idle
            if free < 0 or available > total:
                raise ValueError("Invalid physical state")
            if available > needs[a]+floor or available <= needs[b]+floor:
                continue
            reclaimable = backed_leaves(gpu, host, refs, physical)
            upper = min(idle, backed_leaves(gpu, host, refs, physical, optimistic=True))
            if reclaimable > upper:
                raise ValueError("Invalid leaf bound")
            kind = opportunity(needs[a], needs[b], floor, available, free, reclaimable)
            if kind:
                if kind == "unproven" and free + upper < needs[b]:
                    kind = "shortfall"
                check[kind] += 1
                # Keep only the first proven opportunity for each head.
                if (a not in observations or (observations[a]["kind"] in ("unproven", "shortfall")
                                              and kind in ("free", "backed"))):
                    observations[a] = dict(head=indices[a], follower=indices[b], kind=kind, time=t,
                                           head_pages=needs[a], follower_pages=needs[b], free=free,
                                           available=available, backed_lower_bound=reclaimable, backed_upper_bound=upper,
                                           shortage_pages=max(0, needs[b]-free-upper), other=b)
    if q or not needs.keys() == wait.keys() == start.keys() == done.keys() or any(refs.values()):
        raise ValueError("Incomplete staging lifecycle")
    for a, o in observations.items():
        b, t = o.pop("other"), o.pop("time")
        residence = done[b] - start[b]
        # If the follower still held its additional allocation at the original
        # head grant, would the strict capacity test even be possible? This
        # holds all other references fixed and ignores writeback/compute costs.
        upper, free, backed = before_grant.get(a, (None, None, None))
        combined = needs[a] + needs[b]
        o.update(upper_before_head=upper, free_upper_before_head=free, backed_upper_before_head=backed,
                 concurrent_margin_pages=None if upper is None else upper - combined - floor,
                 concurrent_reclaim_min=None if upper is None else max(0, combined-free),
                 concurrent_shortfall_min=None if upper is None else max(0, combined-free-backed))
        o.update(head_lead_ms=(wait[b]-wait[a])*1000, until_head_ms=(start[a]-t)*1000,
                 until_follower_ms=(start[b]-t)*1000, observed_residence_ms=residence*1000,
                 slack_ms=(start[a]-t-residence)*1000)
    queue = sorted(needs, key=wait.get)
    records = [dict(index=indices[r], enqueued=wait[r], promoted=start[r], done=done[r],
                    held_pages=held[r], need_pages=needs[r], history_writes=writes_before[r])
               for r in queue]
    return dict(staged=len(needs), sampled_heads=len(staged), snapshots=dict(check),
                candidates=list(observations.values()), releases=releases, requests=records)


def stats(runs):
    counts, pairs = Counter(), Counter()
    rows = []
    for x in runs.values():
        counts.update(x["snapshots"])
        rows.extend(x["candidates"])
    proven = [x for x in rows if x["kind"] in ("free", "backed")]
    for x in proven:
        pairs[f'{x["head"]}->{x["follower"]}'] += 1
    return dict(staged=sum(x["staged"] for x in runs.values()), snapshots=dict(counts),
                sampled_heads=sum(x["sampled_heads"] for x in runs.values()),
                candidates=len(proven), shortfall_heads=sum(x["kind"] == "shortfall" for x in rows),
                unproven_heads=sum(x["kind"] == "unproven" for x in rows),
                free=sum(x["kind"] == "free" for x in proven), pairs=dict(pairs),
                nonnegative_slack=sum(x["slack_ms"] >= 0 for x in proven),
                median_ms={k: median(x[k] for x in proven) if proven else None for k in
                           ("until_head_ms", "until_follower_ms", "observed_residence_ms", "slack_ms")})


def report(roots, source):
    ref = build(roots, source)
    runs, batches = defaultdict(dict), defaultdict(dict)
    for label, rnd in ref["rounds"].items():
        for v in ("B", "C", "D"):
            folder, ok = next_attempt(Path(rnd["root"]) / label / "s0" / v, True)
            if not ok:
                raise ValueError("Missing trial")
            cfg = read(folder / "reset.json")["config"]
            clients = list(read_rows(folder / "results.jsonl"))
            indices = {r["request_id"]: r["index"] for r in clients}
            events = [e for e in read_rows(folder / "events.jsonl") if e.get("role") == "D"]
            run = observe(events, indices, cfg["efloor_blocks"])
            run["devices"] = rnd["devices"]
            run["client"] = {}
            for row in clients:
                tokens = row["token_times_s"]
                tpot = 1000*(tokens[-1]-tokens[0])/(len(tokens)-1) if len(tokens) > 1 else None
                run["client"][row["index"]] = dict(ttft_ms=row["ttft_ms"], tpot_ms=tpot,
                                                  completion_ms=1000*row["completion_s"])
            runs[v][label] = run
            batch = observe(events, indices, cfg["efloor_blocks"], use_batches=True)
            batch.pop("requests")
            batch.pop("releases")
            batches[v][label] = batch
    return dict(plan_sha256=ref["plan_sha256"], versions={v: stats(r) for v, r in runs.items()}, runs=runs,
                batch_versions={v: stats(r) for v, r in batches.items()}, batch_runs=batches,
                note="Metrics without cache I/O. Separately, decode batches outside estimated copy windows. "
                     "Free or provably backed leaves only. "
                     "Slack reuses observed residence, not an estimate of actual latency savings. "
                     "With all other pins fixed, concurrent_margin_pages must be strictly positive "
                     "if the follower is still active. Concurrent reclaim and shortfall are minimum "
                     "page deficits with free pages alone or with backed leaves included, respectively. "
                     "Null indicates no allocation evidence.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("versions", "batch_versions")}))
