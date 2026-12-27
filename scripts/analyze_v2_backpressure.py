"""Measure P admission and forward pauses from p_backpressure transitions.

Forward pauses overlap admission pauses. Only closed intervals contribute to
durations. A trace with no edges cannot distinguish an idle gate from a worker
predating this instrumentation. Maxima refer to switches, not the whole run.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.policy import Backpressure
from scripts.analyze_v2 import read_rows
from scripts.compare_v2_latency import DEFAULT, build as load_matrix
from scripts.run_v2_matrix import read


GATES = ("admission", "forward")


def transitions(events, high, low):
    """Check the worker's hysteresis and ignore sampled metrics and D events."""
    if not 0 <= low < high:
        raise ValueError("Invalid backpressure thresholds")
    pressure = Backpressure(high, low)
    previous, last = (False, False), -math.inf
    edges = []
    for event in events:
        if event["kind"] in ("config", "reset", "fatal"):
            raise ValueError("Trace contains multiple runs or a fatal worker error")
        if event["kind"] != "p_backpressure":
            continue
        t = event.get("time")
        pending = event.get("pending_kv_bytes")
        gates = tuple(event.get(k + "_paused") for k in GATES)
        counts = ("pending_kv_bytes", "waiting_admission", "pending_limit_bytes", "resume_kv_bytes")
        if (event.get("role") != "P" or type(t) not in (int, float) or not math.isfinite(t) or t < last
                or any(type(event.get(k)) is not int or event[k] < 0 for k in counts)
                or (event["pending_limit_bytes"], event["resume_kv_bytes"]) != (high, low)
                or any(type(g) is not bool for g in gates) or gates == previous
                or gates[0] != pressure.update(pending) or (gates[1] and not gates[0])):
            raise ValueError(f"Invalid p_backpressure transition at {t}")
        edges.append({k: event[k] for k in ("time", "admission_paused", "forward_paused",
                                            "pending_kv_bytes", "waiting_admission")})
        previous, last = gates, t
    return edges


def summarize(runs):
    """Each trace begins unpaused. Never close a pause with another seed's edge."""
    def gate(key):
        durations, unfinished = [], 0
        for edges in runs:
            start = None
            for edge in edges:
                if edge[key] and start is None:
                    start = edge["time"]
                elif not edge[key] and start is not None:
                    durations.append(1000 * (edge["time"] - start))
                    start = None
            unfinished += start is not None
        return dict(count=len(durations) + unfinished, closed=len(durations), unfinished=unfinished,
                    total_ms=math.fsum(durations), max_ms=max(durations, default=None))

    def peak(key):
        return max((edge[key] for edges in runs for edge in edges), default=None)

    return dict(switches=sum(map(len, runs)), max_pending_kv_bytes=peak("pending_kv_bytes"),
                max_waiting_admission=peak("waiting_admission"),
                **{k: gate(k + "_paused") for k in GATES})


def prefill_work(steps):
    """Count P forwards once per start time, including mixed-length batches.

    Only the query-length gate is known here. These counts do not establish
    what kernel ran, and an intermediate step can return before CUDA finishes.
    """
    tokens = long_tokens = long_batches = 0
    for lengths in steps.values():
        total = sum(lengths)
        tokens += total
        if max(lengths) >= 256:
            long_tokens += total
            long_batches += 1
    return dict(batches=len(steps), tokens=tokens, max_query_ge_256_batches=long_batches,
                max_query_ge_256_tokens=long_tokens)


def request_waits(events, clients, edges, *, steps=None):
    """Disjoint server intervals, with concurrent P work charged to D grant wait.

    Admission/forward overlaps are annotations. Never add them to the intervals.
    The alternate split at the final P step includes dispatch, other requests
    and backpressure on P. It overlaps grant latency and is not a GPU timer.
    These measurements require early reservations and no preemptions.
    """
    stamps = {r["request_id"]: {} for r in clients}
    if len(stamps) != len(clients) or not stamps or not all(r["ok"] for r in clients):
        raise ValueError("Expected unique completed requests")
    marks = {("P", "prefilling"): "admit", ("D", "wait_reserve"): "wait",
             ("D", "wait_promote"): "staged", ("D", "commit"): "commit"}
    for event in events:
        kind, role, rid = event["kind"], event.get("role"), event.get("rid")
        if kind in ("preempt_plan", "recover"):
            raise ValueError("Cannot assign repeated P/D intervals to one admission")
        if kind == "request":
            key = "entry"
        elif kind == "state":
            key = marks.get((role, event["state"]))
        elif role == "D" and kind == "reserve_decision":
            key = "grant"
        elif role == "P" and kind == "prefill_step":
            key = "prefill"
            if steps is not None:
                start, tokens = event["start_s"], event["tokens"]
                if not math.isfinite(start) or start > event["time"] or type(tokens) is not int or tokens <= 0:
                    raise ValueError("Invalid P batch event")
                steps.setdefault(start, []).append(tokens)
        elif role == "D" and kind == "token" and event["index"] == 0:
            key = "first"
        else:
            continue
        if key is None:
            continue
        if rid not in stamps or (key in stamps[rid] and key != "prefill"):
            raise ValueError(f"Unknown or duplicate {key} for {rid}")
        stamps[rid][key] = event["time"]
        if key == "grant":
            stamps[rid]["layer"] = event["layer"]
        elif key == "entry":
            stamps[rid]["client_id"] = event["client_id"]

    def overlap(start, end, gate):
        return 1000 * math.fsum(max(0, min(end, b["time"]) - max(start, a["time"]))
                                for a, b in zip(edges, edges[1:]) if a[gate + "_paused"])

    rows = {}
    for c in clients:
        label = c["client_id"]
        s = stamps[c["request_id"]]
        required = {"entry", "admit", "wait", "grant", "prefill", "commit", "first"}
        if (label in rows or s.get("client_id") != label or not required <= s.keys()
                or s["layer"] not in ("cpu", "gpu") or (s["layer"] == "cpu") != ("staged" in s)):
            raise ValueError(f"Incomplete server timeline for {label}")
        ready = max(s["prefill"], s["grant"])
        staged = s.get("staged", s["commit"])
        times = [s["entry"], s["admit"], s["wait"], s["grant"], ready, staged, s["commit"], s["first"]]
        if s["prefill"] < s["admit"] or times != sorted(times) or not all(map(math.isfinite, times)):
            raise ValueError(f"Invalid server chronology for {label}")
        keys = ("admission_ms", "reserve_dispatch_ms", "grant_ms", "prefill_after_grant_ms",
                "handoff_ms", "staging_ms", "commit_to_first_ms")
        rows[label] = dict(zip(keys, (1000 * (b-a) for a, b in zip(times, times[1:]))),
                           admitted_to_prefill_end_ms=1000*(s["prefill"]-s["admit"]),
                           prefill_end_to_first_ms=1000*(s["first"]-s["prefill"]),
                           admission_paused_ms=overlap(s["entry"], s["admit"], "admission"),
                           forward_paused_ms=overlap(s["admit"], s["prefill"], "forward"),
                           client_ttft_ms=1000 * c["token_times_s"][0], layer=s["layer"])
    return rows


def build(roots, suite="gpu", versions=DEFAULT, *, requests=False):
    matrix = load_matrix(roots, versions, [suite], merge_seeds=True)[suite]
    report = dict(suite=suite, roots_by_seed=matrix["roots_by_seed"], versions={},
                  unfinished_runs=[], note=__doc__)
    for version in matrix["versions"]:
        seeds = {}
        for seed, runs in matrix["runs"].items():
            folder = Path(matrix["roots_by_seed"][seed]) / runs[version]["directory"]
            cfg = read(folder / "reset.json")["config"]
            events = read_rows(folder / "events.jsonl")
            header = next(events, {})
            if header.get("kind") != "config" or header.get("config") != cfg or cfg["variant"] != version:
                raise ValueError(f"Wrong trace in {folder}")
            high, low = cfg["pending_kv_bytes"], cfg["resume_kv_bytes"]
            report.update(pending_limit_bytes=high, resume_kv_bytes=low)
            try:
                edges = transitions(events, high, low)
            except ValueError as exc:
                raise ValueError(f"{folder}: {exc}") from exc
            row = seeds[seed] = dict(**summarize([edges]), transitions=edges)
            if requests:
                steps = {}
                row["requests"] = request_waits(read_rows(folder / "events.jsonl"),
                                                list(read_rows(folder / "results.jsonl")), edges, steps=steps)
                row["prefill"] = prefill_work(steps)
            opened = [k for k in GATES if row[k]["unfinished"]]
            if opened:
                report["unfinished_runs"].append(dict(seed=seed, version=version, gates=opened))
        totals = summarize([row["transitions"] for row in seeds.values()])
        report["versions"][version] = dict(seeds=seeds, totals=totals)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--suite", default="gpu")
    parser.add_argument("--versions", nargs="+", default=DEFAULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--requests", action="store_true", help="Split TTFT for non-preempting 1P1D runs")
    args = parser.parse_args(argv)
    report = build(args.roots, args.suite, args.versions, requests=args.requests)
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data + "\n", encoding="utf-8")
    else:
        print(data)
    if report["unfinished_runs"]:
        print("Unfinished P pauses:", report["unfinished_runs"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
