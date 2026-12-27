r"""Split client ITL into an additive D timeline and a signed delivery delta.

python scripts/analyze_v2_intervals.py artifacts/opt/out/warm01 artifacts/opt/out/warm23 \
    --suites gpu --output artifacts/intervals.json --intervals artifacts/intervals.jsonl

Run on successful, reset-bounded matrices. Multiple roots pool disjoint seeds.
All times are wall times. No alignment of client and D clocks is required.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import distribution
from scripts.compare_v2_latency import build as load_matrix


PHASES = ("schedule", "queue", "runner", "post")
BURST = 100
NOTES = {
    "unit": "One adjacent token pair per request. Token index is zero-based for the later token.",
    "tail": "Largest ceil(1% of gaps), sorted separately by client or D ITL. Pooled by interval.",
    "client_delta": "Client ITL minus D ITL, signed change in delivery delay, not one-way latency.",
    "phases": "Previous D token -> decode_batch -> runner_start -> runner_end -> D token. "
              "Clip each phase to the token gap. Post includes CUDA completion, polling and earlier rows.",
    "runner_cpu": "Thread CPU time for the full runner span only. A partially hidden span has no CPU split.",
    "unattributed": "Incomplete batch timing leaves all four phases null. ITL still counts.",
    "overlap": "All D requests. Excludes zero-byte promotions. Movement spans through completion "
               "observation and can intersect multiple phases or requests. Ref burst >100 cache_ref. "
               "Overlap does not establish causation or measure DMA time.",
    "no_progress": "An explicit repeated pause before any new token after recovery.",
}


class Activity:
    """Index completed host moves by both endpoints, including late observations."""

    def __init__(self):
        self.refs = []
        self.owners = []
        self.spans = defaultdict(lambda: ([], []))

    def observe(self, e):
        kind, t = e["kind"], e["time"]
        if kind == "cache_ref":
            self.refs.append(t)
            self.owners.append(e.get("rid"))
            return
        if kind == "cache_move":
            # Reattaching an unchanged GPU page still emits a logical L2 hit.
            # Time until that event is observed need not include any host I/O.
            if e.get("copy_elided") and (e.get("bytes") != 0 or e.get("logical_bytes", 0) <= 0):
                raise ValueError("Invalid copy-elided movement size")
            if e.get("bytes") == 0:
                return
            name = "writeback" if e["direction"] == "L1->L2" else e["reason"]
        elif kind == "stage_copy":
            name = "stage_out" if e["direction"] == "L1->L2" else "stage_in"
        elif kind == "preempt_done" and e["writeback_pages"]:
            name = "snapshot"
        elif kind == "recover" and e["source"] == "host" and e["bytes"]:
            name = "restore"
        else:
            return
        ms = e["elapsed_ms"]
        if not math.isfinite(ms) or ms < 0:
            raise ValueError("Invalid host movement duration")
        if ms:
            starts, ends = self.spans[name]
            starts.append(t - ms / 1000)
            ends.append(t)

    def finish(self):
        # D events are in controller order, but transfers can finish out of order.
        for starts, _ in self.spans.values():
            starts.sort()

    def overlap(self, a, b):
        if b <= a:
            return {}
        # Require positive intersection. Count point events in (a, b] once.
        result = {}
        for name, (starts, ends) in self.spans.items():
            n = bisect_left(starts, b) - bisect_right(ends, a)
            if n:
                result[name] = n
        refs = bisect_right(self.refs, b) - bisect_right(self.refs, a)
        if refs:
            result["cache_ref"] = refs
        return result

    def burst_owners(self, a, b, clients):
        lo, hi = bisect_right(self.refs, a), bisect_right(self.refs, b)
        return dict(Counter(clients.get(rid, {}).get("client_id", rid) for rid in self.owners[lo:hi]))


@dataclass
class _Batch:
    number: int
    submit: float
    size: int
    timing: tuple | None = None


def analyze(events, clients, seed=0):
    """Join steps to submissions by batch ID, then to tokens in per-request step order."""
    activity = Activity()
    times = {rid: [] for rid in clients}
    pauses, repeats = Counter(), Counter()
    rows = []
    previous, batch_id = -math.inf, 0
    numbered = None
    pending, ready = defaultdict(dict), defaultdict(deque)
    for e in events:
        if e["kind"] == "reset":
            raise ValueError("Expected a single replay")
        if e.get("role") != "D":
            continue
        kind, t, rid = e["kind"], e["time"], e.get("rid")
        if not math.isfinite(t) or t < previous:
            raise ValueError("Invalid D event order")
        previous = t
        activity.observe(e)
        if kind == "decode_batch":
            members = set(e["rids"])
            if len(members) != e["batch"] or len(members) != len(e["rids"]) or not members <= times.keys():
                raise ValueError("Invalid D batch membership")
            if numbered is None:
                numbered = "batch_id" in e
            number = e.get("batch_id", batch_id + 1)
            if (numbered != ("batch_id" in e) or type(number) is not int or number <= batch_id):
                raise ValueError("Expected consistently numbered, increasing D batch IDs")
            if not numbered:  # Legacy logs have only one batch in flight.
                pending.clear()
                ready.clear()
            batch_id = number
            batch = _Batch(number, t, e["batch"])
            for member in members:
                pending[member][number] = batch
        elif kind == "decode_step":
            if bool(numbered) != ("batch_id" in e):
                raise ValueError("Missing or unexpected D step batch_id")
            batch = pending[rid].pop(e.get("batch_id", batch_id), None)
            if batch is None and not numbered and not ready[rid]:
                continue
            if batch is None or e.get("tokens", 1) != 1:
                raise ValueError("Expected one decode step per row")
            # poll_decode attaches timing to the first surviving row only.
            if e.get("runner_start") is not None and e.get("runner_end") is not None:
                start, end = e["runner_start"], e["runner_end"]
                if not batch.submit <= start <= end <= t or (batch.timing and batch.timing[:2] != (start, end)):
                    raise ValueError("Invalid shared runner timestamps")
                batch.timing = (start, end, e.get("runner_cpu_ms"))
            ready[rid].append(batch)
        elif kind == "stall" and e["stall_event"] == "pause":
            pauses[rid] += 1
            repeats[rid] += int(e["no_progress"])
        elif kind == "token":
            i = e["index"]
            if rid not in times or i != len(times[rid]) or i >= len(clients[rid]["token_times_s"]):
                raise ValueError(f"Unmatched or out-of-order token for {rid}")
            times[rid].append(t)
            if not i:
                continue
            client = clients[rid]
            ts, a = client["token_times_s"], times[rid][-2]
            gap, server = (ts[i] - ts[i-1]) * 1000, (t - a) * 1000
            if not math.isfinite(gap) or gap < 0:
                raise ValueError("Invalid client ITL")
            batch = ready[rid].popleft() if ready[rid] else None
            if batch is None:
                reason = "missing_step" if pending[rid] else "missing_batch"
                if len(pending[rid]) == 1:
                    batch = pending[rid].popitem()[1]
            else:
                reason = "missing_timing" if batch.timing is None else None
            row = dict(seed=seed, client_id=client["client_id"], token_index=i, first_to_second=i == 1,
                       preemptions=pauses.pop(rid, 0), no_progress=repeats.pop(rid, 0),
                       batch_id=batch.number if batch else None, batch_size=batch.size if batch else None,
                       client_ms=gap, d_ms=server, client_delta_ms=gap-server, unattributed=reason,
                       runner_cpu_ms=None, d_start_s=a, d_end_s=t)
            points = None
            if not reason:
                start, end, cpu = batch.timing
                if not numbered and batch.submit < a:
                    raise ValueError("D submission precedes the previous token")
                # Work completed before the preceding token cannot delay this gap.
                points = (a, max(a, batch.submit), max(a, start), max(a, end), t)
                if start >= a:
                    row["runner_cpu_ms"] = cpu
                elif end <= a and cpu is not None:
                    row["runner_cpu_ms"] = 0
            rows.append((row, points))

    if any(not ts or len(ts) != len(clients[rid]["token_times_s"]) for rid, ts in times.items()):
        raise ValueError("Incomplete D token history")
    activity.finish()
    for row, points in rows:
        row["overlap"] = activity.overlap(row["d_start_s"], row["d_end_s"])
        if row["overlap"].get("cache_ref", 0) > BURST:
            row["burst_owners"] = activity.burst_owners(row["d_start_s"], row["d_end_s"], clients)
        row["phase_overlap"] = {}
        for j, name in enumerate(PHASES):
            row[name+"_ms"] = None
            if points:
                a, b = points[j:j+2]
                row[name+"_ms"] = (b-a) * 1000
                counts = activity.overlap(a, b)
                if counts:
                    row["phase_overlap"][name] = counts
    return [row for row, _ in rows]


def component_table(rows):
    """Count gaps with an overlap, not the sum of their page counts."""
    fields = ("client", "d", "client_delta", *PHASES, "runner_cpu")
    timings = {name: distribution(r[name+"_ms"] for r in rows) for name in fields}
    overlap, by_phase = Counter(), {name: Counter() for name in PHASES}
    for r in rows:
        overlap.update(r["overlap"].keys())
        for name, counts in r["phase_overlap"].items():
            by_phase[name].update(counts.keys())
            if counts.get("cache_ref", 0) > BURST:
                by_phase[name]["ref_burst"] += 1
    overlap["ref_burst"] = sum(r["overlap"].get("cache_ref", 0) > BURST for r in rows)
    return dict(gaps=len(rows), batches=len({(r["seed"], r["batch_id"]) for r in rows if r["batch_id"] is not None}),
                first_to_second=sum(r["first_to_second"] for r in rows),
                preempted=sum(r["preemptions"] > 0 for r in rows),
                no_progress=sum(r["no_progress"] > 0 for r in rows),
                unattributed=dict(Counter(r["unattributed"] for r in rows if r["unattributed"])),
                ms=timings, overlapping_gaps=dict(overlap), phase_overlapping_gaps=by_phase)


def summarize(rows, top=5):
    result = dict(all=component_table(rows))
    n = math.ceil(len(rows) / 100)
    for key in ("client", "d"):
        ordered = sorted(rows, key=lambda r: r[key+"_ms"], reverse=True)
        result[key+"_tail"] = component_table(ordered[:n])
        result[key+"_worst"] = ordered[:top]
    return result


def build(roots, versions=None, suites=None, seeds=None, *, intervals=None, top=5):
    matrix = load_matrix(roots, versions, suites, seeds, merge_seeds=len(roots) > 1)
    result = {}
    for suite, group in matrix.items():
        result[suite] = {}
        for version in group["versions"]:
            runs, pooled = {}, []
            for seed, group_runs in group["runs"].items():
                run = group_runs[version]
                root = group["root"] if "root" in group else group["roots_by_seed"][seed]
                folder = Path(root) / run["directory"]
                with (folder / "results.jsonl").open("rb") as stream:
                    clients = {r["request_id"]: r for r in map(json.loads, stream)}
                if (version == "V1" or run["success_rate"] != 1 or len(clients) != run["requests"]
                        or not all(clients)):
                    raise ValueError(f"Expected successful V2 requests in {folder}")
                with (folder / "events.jsonl").open("rb") as stream:
                    header = json.loads(next(stream))
                    if header["kind"] != "config" or header["config"]["variant"] != version:
                        raise ValueError(f"Unexpected trace in {folder}")
                    rows = analyze(map(json.loads, stream), clients, seed)
                if intervals is not None:
                    for row in rows:
                        intervals.write(json.dumps(dict(suite=suite, version=version, **row), allow_nan=False)+"\n")
                runs[seed] = dict(directory=str(folder), plan_sha256=run["plan_sha256"], **summarize(rows, top))
                pooled.extend(rows)
            result[suite][version] = dict(pooled=summarize(pooled, top), runs=runs)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--suites", nargs="+")
    p.add_argument("--versions", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", help="Single matrix only")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--output", type=Path, help="JSON summaries, default stdout")
    p.add_argument("--intervals", type=Path, help="Optional JSONL with every interval")
    args = p.parse_args(argv)
    if args.top < 0:
        p.error("--top must be nonnegative")
    for path in (args.intervals, args.output):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
    with args.intervals.open("w", encoding="utf-8") if args.intervals else nullcontext() as stream:
        suites = build(args.roots, args.versions, args.suites, args.seeds, intervals=stream, top=args.top)
    text = json.dumps(dict(notes=NOTES, suites=suites), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
