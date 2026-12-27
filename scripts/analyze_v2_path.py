"""Inspect a single 1P1D Nsight Systems capture or a separate HTTP timing replay.

The CUDA and HTTP runs are independent. Do not subtract stages across runs.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import distribution


def output_path(rows, events):
    # Match the measured run, never arbitrary warm-up traffic from the server log.
    expected = {}
    for e in events:
        if e["kind"] == "token":
            key = (e["rid"], e["index"] + 1)
            if key in expected:
                raise ValueError("Duplicate token event")
            expected[key] = e["time"]
    if not expected:
        raise ValueError("No measured tokens")
    intervals = {"worker_to_reader": (0, 1), "unpack_and_trace": (1, 2),
                 "delivery_to_handler": (2, 3), "disconnect_check": (3, 4),
                 "format": (4, 5), "yield_resume": (5, 6), "worker_to_yield": (0, 5)}
    stamps = []
    for rid, index, start, *t in rows:
        if len(t) != 7 or not all(isfinite(x) for x in t) or t != sorted(t) or start > t[0]:
            raise ValueError("Inconsistent monotonic timestamps")
        if expected.pop((rid, index), None) != t[0]:
            raise ValueError("Wrong run or duplicate sample")
        stamps.append(t)
    if expected:
        raise ValueError("Missing output samples")
    return {name + "_ms": distribution(1e3 * (t[j] - t[i]) for t in stamps)
            for name, (i, j) in intervals.items()}


def client_tail(rows, clients):
    # Delays common to both adjacent tokens cancel out of ITL.
    by_token = {(r[0], r[1]): r for r in rows}
    gaps = []
    for client in clients:
        rid, times = client["request_id"], client["token_times_s"]
        for i in range(1, len(times)):
            a, b = by_token[rid, i], by_token[rid, i + 1]
            worker = b[3] - a[3]
            gaps.append(((times[i] - times[i-1]) * 1000, worker * 1000,
                         ((b[8] - a[8]) - worker) * 1000,
                         ((b[4] - a[4]) - worker) * 1000, i == 1))
    gaps.sort(key=lambda gap: gap[0], reverse=True)
    tail = gaps[:(len(gaps) + 99) // 100]
    keys = ("client_ms", "worker_ms", "delivery_delta_ms", "reader_delta_ms")
    return dict(intervals=len(gaps), selected=len(tail), first_to_second=sum(r[4] for r in tail),
                **{key: sum(g[i] for g in tail) / len(tail) for i, key in enumerate(keys) if tail})


def cuda_path(db):
    # Device 0 = P in the isolated two-device namespace. Identify P's
    # compute stream by its attention kernel, not a hard-coded stream ID.
    streams = db.execute("""
        SELECT globalPid, streamId, count(*), sum(end-start),
               sum(s.value LIKE '%paged_prefill%'),
               sum((s.value LIKE '%paged_prefill%')*(end-start))
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        WHERE deviceId=0 GROUP BY globalPid, streamId
        HAVING sum(s.value LIKE '%paged_prefill%')>0""").fetchall()
    if len(streams) != 1:
        raise ValueError("Expected one Triton paged prefill stream")
    pid, stream, kernels, total, calls, attention = streams[0]
    copies = db.execute("""
        SELECT r.globalTid, m.copyKind, count(*), sum(m.end-m.start), sum(m.bytes)
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
          ON r.correlationId=m.correlationId AND (r.globalTid >> 24 << 24)=m.globalPid
        WHERE m.globalPid=? AND m.streamId=? AND m.copyKind IN (1,2)
        GROUP BY r.globalTid, m.copyKind""", (pid, stream)).fetchall()
    if len({row[0] for row in copies}) != 1:
        raise ValueError("Ambiguous P submission thread")
    tid = copies[0][0]
    runtime = db.execute("""
        SELECT s.value, count(*), sum(r.end-r.start)
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id
        WHERE r.globalTid=? AND s.value LIKE 'cuda%Synchronize%'
        GROUP BY s.value""", (tid,))
    sync = {name: dict(count=n, host_ms=ns / 1e6) for name, n, ns in runtime}
    return dict(p_stream=stream, kernels=kernels, kernel_ms=total / 1e6,
                prefill_kernels=calls, prefill_ms=attention / 1e6,
                attention_pct=100 * attention / total, sync=sync,
                **{("h2d" if kind == 1 else "d2h"):
                   dict(count=n, gpu_ms=ns / 1e6, bytes=size)
                   for _, kind, n, ns, size in copies})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sqlite", type=Path)
    source.add_argument("--http", type=Path, nargs=2, metavar=("ROWS", "EVENTS"))
    args = parser.parse_args()
    if args.http:
        rows, events = args.http
        samples = json.loads(rows.read_text(encoding="utf8"))
        with events.open(encoding="utf8") as f:
            result = output_path(samples, map(json.loads, f))
        with events.with_name("results.jsonl").open(encoding="utf8") as f:
            result["slowest_one_percent_mean"] = client_tail(samples, map(json.loads, f))
    else:
        with closing(sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            result = cuda_path(db)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
