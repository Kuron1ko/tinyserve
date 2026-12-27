"""Measure D reserve FIFO pressure in completed, direct-GPU A/B0 replays.

python scripts/analyze_v2_fifo_pressure.py artifacts/opt/out/stageChain01 \
    artifacts/opt/out/stageChain23 --suites gpu --versions A B0 --output pressure.json

Only the head can receive a grant. Its target is the actual locked_pages + x,
including any capped headroom. Even if every unreferenced page were immediately
usable and every potential shared prefix available, admission requires
capacity - distinct_other_pins + shared_prefix > target + efloor.
The failed inequality measures a lower bound, not the cost of transferring KV.
Within those intervals owner_pressure counts distinct page-ms. Decode spans
the first runner_start to the final token, including gaps between GPU calls.
decode_only_blocked_ms counts time when those owners alone prevent admission.
queue_page_blocked_ms counts time behind another waiter when the same
optimistic test also rejects this waiter. queue_room_ms passes without sharing,
but may still require eviction. Neither metric predicts a revised schedule.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_v2_latency import build as load_matrix


def shared_upper_bound(wanted, owner, count):
    """Give the owner credit even for a matching suffix beyond its logged prompt."""
    limit = min(len(wanted), count)
    for i in range(min(len(owner), limit)):
        if wanted[i] != owner[i]:
            return i
    return limit


_PHASES = ("decode", "release", "launch", "first_to_decode", "handoff", "prefill", "unknown")
_MARKERS = ("prefill", "first", "first_decode", "start", "last")


def _phase(ts, t):
    if t < ts["prefill"]:
        return "prefill"
    if "first" not in ts:
        return "unknown"
    if t < ts["first"]:
        return "handoff"
    if t >= ts.get("last", math.inf):
        return "release"
    if "first_decode" not in ts:
        return "unknown"
    if t < ts["first_decode"]:
        return "first_to_decode"
    if "start" not in ts or "last" not in ts:
        return "unknown"
    return "launch" if t < ts["start"] else "decode"


def _attribute(counts, begin, end, others, stamps, shares, threshold):
    # Pins stay fixed in this interval. Split only at actual owner transitions.
    boundaries = sorted({begin, end} | {stamps[q][k] for q in others for k in _MARKERS
                                         if k in stamps[q] and begin < stamps[q][k] < end})
    for a, b in zip(boundaries, boundaries[1:]):
        ms = (b - a) * 1000
        grouped = defaultdict(set)
        decode_share = 0
        for q, pages in others.items():
            phase = _phase(stamps[q], a)
            grouped[phase].update(pages)
            if phase == "decode":
                decode_share = max(decode_share, shares[q])
        if len(grouped["decode"]) - decode_share >= threshold:
            counts["decode_only_blocked_ms"] += ms
        # A page pinned for decode remains occupied even if a second owner
        # is still receiving KV. Credit each page once in priority order.
        seen = set()
        for phase in _PHASES:
            if phase in grouped:
                counts[phase] += ms * len(grouped[phase] - seen)
                seen.update(grouped[phase])


def _pressure(counts):
    page_ms = {k: counts[k] for k in _PHASES}
    total = sum(page_ms.values())
    return dict(page_ms=page_ms, share_pct={k: 100 * x / total if total else None
                                            for k, x in page_ms.items()},
                decode_only_blocked_ms=counts["decode_only_blocked_ms"])


def analyze(events, clients, cfg):
    cap, floor = cfg["gpu_pages_d"], cfg["efloor_blocks"]
    if cfg["variant"] not in ("A", "B0") or cap <= 0 or floor < 0:
        raise ValueError("Expected an A/B0 trace with explicit D page capacity")
    labels = {rid: r["client_id"] for rid, r in clients.items()}
    if not clients or len(set(labels.values())) != len(labels):
        raise ValueError("Expected unique client IDs")
    # Lookups and target sizes are confirmed at grant time. Read them before
    # reconstructing earlier pressure, without assuming earlier residency.
    keys, target, timeline = {}, {}, []
    stamps, starts, first_steps = defaultdict(dict), {}, {}
    for e in events:
        kind, rid, role, t = e["kind"], e.get("rid"), e.get("role"), e["time"]
        if kind in ("fatal", "config", "reset", "preempt_plan", "recover", "stage_copy"):
            raise ValueError("Expected one complete replay without staging or retraction")
        if kind == "request":
            if labels.get(rid) != e["client_id"]:
                raise ValueError("Unknown client in trace")
            stamps[rid]["arrival"] = t
        elif role == "P" and kind == "prefill_step":
            stamps[rid]["prefill"] = t
        elif role == "D":
            if kind == "cache_lookup":
                keys[rid] = e["keys"]
            elif kind == "reserve_decision":
                if e["layer"] != "gpu" or rid in target:
                    raise ValueError("Expected one GPU grant per request")
                target[rid] = e["locked_pages"] + e["x"]
            elif kind == "cache_ref" or (kind == "state" and e["state"] in ("wait_reserve", "reserved")):
                timeline.append(e)
            elif kind == "state" and e["state"] == "commit":
                stamps[rid]["commit"] = t
            elif kind == "state" and e["state"] == "first_decode":
                stamps[rid]["first_decode"] = t
            elif kind == "token":
                if e["index"] == 0:
                    stamps[rid]["first"] = t
                if e.get("finished"):
                    stamps[rid]["last"] = t
            elif kind == "decode_step":
                # Only the first surviving row records batch timing.
                if "batch_id" in e and "runner_start" in e:
                    starts[e["batch_id"]] = e["runner_start"]
                first_steps.setdefault(rid, e)
    if keys.keys() != labels.keys() or target.keys() != labels.keys():
        raise ValueError("Incomplete D grants or prefix keys")
    if any("prefill" not in stamps[rid] for rid in labels):
        raise ValueError("Incomplete TTFT events")
    for rid, step in first_steps.items():
        start = step.get("runner_start", starts.get(step.get("batch_id")))
        if start is not None:
            stamps[rid]["start"] = start

    fifo, leases = deque(), defaultdict(set)
    behind, blocked = defaultdict(Counter), defaultdict(Counter)
    queue_blocked, queue_room = Counter(), Counter()
    pressure = defaultdict(Counter)
    last = 0.
    for e in timeline:
        t, rid = e["time"], e["rid"]
        if not math.isfinite(t) or t < last or rid not in labels:
            raise ValueError("Unknown request or reordered D trace")
        begin, last = last, t
        duration = (t - begin) * 1000
        if fifo and duration:
            head = fifo[0]
            # Ignore the head's own provisional pins. Multiple live requests
            # can reference the same (physical page, allocation generation).
            others = {q: pages for q, pages in leases.items() if q != head and pages}
            used = len(set().union(*others.values()))
            # A later waiter cannot have pins in the direct FIFO. Ignore the
            # head's provisional pins in its favour too. Test each candidate
            # separately, never assume all the candidates could run at once.
            for waiter in fifo:
                if waiter != head:
                    behind[waiter][labels[head]] += duration
                    gap = cap - used - target[waiter] - floor
                    if gap > 0:
                        queue_room[waiter] += duration
                    elif all(shared_upper_bound(keys[waiter], keys[q], len(pages)) <= -gap
                             for q, pages in others.items()):
                        queue_blocked[waiter] += duration
            shares = {q: shared_upper_bound(keys[head], keys[q], len(pages))
                      for q, pages in others.items()}
            share = max(shares.values(), default=0)
            if cap - used + share <= target[head] + floor:
                owners = tuple(sorted((labels[q], len(pages)) for q, pages in others.items()))
                blocked[head][used, share, owners] += duration
                _attribute(pressure[head], begin, t, others, stamps, shares,
                           cap - target[head] - floor)

        if e["kind"] == "cache_ref":
            page = (e["page"], e["version"])
            action = e["action"]
            if action == "release" and page in leases[rid]:
                leases[rid].remove(page)
            elif action in ("allocate", "hit") and page not in leases[rid]:
                leases[rid].add(page)
            else:
                raise ValueError("Invalid cache_ref lifecycle")
        elif e["state"] == "wait_reserve" and "wait" not in stamps[rid]:
            fifo.append(rid)
            stamps[rid]["wait"] = t
        elif e["state"] == "reserved" and fifo and fifo[0] == rid:
            fifo.popleft()
            stamps[rid]["grant"] = t
        else:
            raise ValueError("Invalid D FIFO order")
    if fifo or any(leases.values()):
        raise ValueError("Unfinished D reservations or references")

    rows = []
    for rid, client in clients.items():
        ts = stamps[rid]
        if not {"arrival", "prefill", "wait", "grant", "commit"} <= ts.keys():
            raise ValueError("Incomplete TTFT events")
        reserve = (ts["grant"] - ts["wait"]) * 1000
        queue = sum(behind[rid].values())
        ready = max(ts["prefill"], ts["grant"])
        top = None
        if blocked[rid]:
            (used, share, owners), ms = blocked[rid].most_common(1)[0]
            top = dict(duration_ms=ms, distinct_pages=used, shared_upper_pages=share,
                       owners=dict(owners))
        rows.append(dict(client_id=labels[rid], target_pages=target[rid],
                         ttft_ms=client["token_times_s"][0] * 1000,
                         to_d_ms=(ts["wait"] - ts["arrival"]) * 1000,
                         queue_ms=queue, head_ms=max(0., reserve - queue),
                         queue_page_blocked_ms=queue_blocked[rid], queue_room_ms=queue_room[rid],
                         head_page_blocked_ms=sum(blocked[rid].values()),
                         owner_pressure=_pressure(pressure[rid]),
                         top_occupancy=top, queued_behind_ms=dict(behind[rid]),
                         prefill_after_grant_ms=(ready - ts["grant"]) * 1000,
                         handoff_ms=(ts["commit"] - ready) * 1000))
    rows.sort(key=lambda r: (r["ttft_ms"], r["client_id"]))
    i, rem = divmod(99 * (len(rows) - 1), 100)
    tail = [dict(rows[i], weight=1 - rem / 100)]
    if rem:
        tail.append(dict(rows[i + 1], weight=rem / 100))
    return dict(requests=len(rows), capacity_pages=cap, efloor_pages=floor,
                cap_headroom=cfg.get("cap_headroom", 0),
                owner_pressure=_pressure(sum(pressure.values(), Counter())),
                ttft_p99_ms=sum(r["ttft_ms"] * r["weight"] for r in tail), tail=tail,
                by_head=sorted(rows, key=lambda r: -r["head_ms"]))


def build(roots, versions, suites=None, seeds=None):
    report = {}
    for root in roots:
        matrix = load_matrix([root], versions, suites, seeds)
        for name, suite in matrix.items():
            for seed, group in suite["runs"].items():
                for version, item in group.items():
                    folder = root / item["directory"]
                    with (folder / "results.jsonl").open("rb") as stream:
                        clients = {r["request_id"]: r for r in map(json.loads, stream)}
                    if len(clients) != item["requests"] or item["success_rate"] != 1:
                        raise ValueError(f"Incomplete replay in {folder}")
                    with (folder / "events.jsonl").open("rb") as stream:
                        header = json.loads(next(stream))
                        if header["kind"] != "config" or header["config"]["variant"] != version:
                            raise ValueError(f"Unexpected trace in {folder}")
                        run = analyze(map(json.loads, stream), clients, header["config"])
                    run.update(directory=str(folder), plan_sha256=item["plan_sha256"])
                    runs = report.setdefault(name, {}).setdefault(version, {})
                    if seed in runs:
                        raise ValueError("Repeated seed across roots. Compare separate reports.")
                    runs[seed] = run
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--versions", choices=("A", "B0"), nargs="+", default=["A", "B0"])
    parser.add_argument("--suites", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build(args.roots, args.versions, args.suites, args.seeds)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("suite version seed ttft_p99_ms longest_head_ms page_blocked_ms client_id")
    for name, versions in report.items():
        for version, runs in versions.items():
            for seed, run in runs.items():
                h = run["by_head"][0]
                print(name, version, seed, f"{run['ttft_p99_ms']:.2f}", f"{h['head_ms']:.2f}",
                      f"{h['head_page_blocked_ms']:.2f}", h["client_id"])


if __name__ == "__main__":
    main()
