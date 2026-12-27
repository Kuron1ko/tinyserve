"""Correlate D-worker token gaps with history writeback and cache_ref events.

python scripts/analyze_v2_stalls.py artifacts/lab/limited --suites gpu --versions A B0 B D

The unit is one gap between two successive server token emissions for a request.
One batch can contribute multiple gaps. Writeback spans end at completion polling
and include scheduling and queueing. Overlap does not establish causation or
measure DMA time. Client ITL is measured separately by compare_v2_latency.py.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_v2_latency import build as load_matrix


def analyze(events, clients):
    """Stream a reset-bounded trace. Retain timestamps only, not event payloads."""
    tokens = {rid: [] for rid in clients}
    starts, ends, refs = [], [], []
    idle = 0
    for e in events:
        if e.get("role") != "D":
            continue
        kind, t = e["kind"], e["time"]
        if not math.isfinite(t):
            raise ValueError("Invalid D timestamp")
        if kind == "token":
            times = tokens.get(e["rid"])
            if times is None or e["index"] != len(times) or (times and t < times[-1]):
                raise ValueError(f"Unmatched or out-of-order D token for {e['rid']}")
            times.append(t)
        elif kind == "cache_ref":
            refs.append(t)
        elif kind == "cache_idle":
            idle += 1
        elif kind == "cache_move" and e["direction"] == "L1->L2":
            if not math.isfinite(e["elapsed_ms"]) or e["elapsed_ms"] < 0:
                raise ValueError("Invalid history writeback time")
            starts.append(t - e["elapsed_ms"] / 1000)
            ends.append(t)
    starts.sort()
    ends.sort()
    refs.sort()
    counts = Counter(requests=len(tokens), gaps=0, writebacks=len(starts), cache_ref=len(refs),
                     cache_idle=idle, slow=0, slow_writeback=0, slow_ref_burst=0,
                     slow_both=0, slow_ref_only=0, slow_neither=0, fast=0, fast_writeback=0)
    worst = None
    for rid, times in tokens.items():
        client_id, expected = clients[rid]
        if not times or len(times) != expected:
            raise ValueError(f"Incomplete D token history for {client_id}")
        for i, (a, b) in enumerate(zip(times, times[1:]), 1):
            counts["gaps"] += 1
            # Closed intervals intersect if the copy started by b and did not end before a.
            n = bisect_right(starts, b) - bisect_left(ends, a)
            count = bisect_right(refs, b) - bisect_left(refs, a)
            ms = (b - a) * 1000
            if worst is None or ms > worst["ms"]:
                worst = dict(client_id=client_id, token_index=i, ms=ms, writebacks=n, cache_ref=count)
            if b > a + .100:
                counts["slow"] += 1
                counts["slow_writeback"] += n > 0
                counts["slow_ref_burst"] += count > 100
                counts["slow_both"] += n > 0 and count > 100
                counts["slow_ref_only"] += n == 0 and count > 100
                counts["slow_neither"] += n == 0 and count <= 100
            elif b < a + .050:
                counts["fast"] += 1
                counts["fast_writeback"] += n > 0
    return dict(counts=dict(counts), worst=worst)


def build(roots, versions=None, suites=None, seeds=None):
    report = {}
    for name, group in load_matrix(roots, versions, suites, seeds).items():
        report[name] = {}
        for version in group["versions"]:
            runs, totals = {}, Counter()
            for seed, items in group["runs"].items():
                run = items[version]
                folder = Path(group["root"]) / run["directory"]
                with (folder / "results.jsonl").open("rb") as stream:
                    clients = {r["request_id"]: (r["client_id"], len(r["token_times_s"]))
                               for r in map(json.loads, stream)}
                if run["success_rate"] != 1 or not all(clients) or len(clients) != run["requests"]:
                    raise ValueError(f"Expected complete, successful requests in {folder}")
                with (folder / "events.jsonl").open("rb") as stream:
                    header = json.loads(next(stream))
                    if header["kind"] != "config" or header["config"]["variant"] != version:
                        raise ValueError(f"Wrong trace for {version} in {folder}")
                    runs[seed] = analyze(map(json.loads, stream), clients)
                totals.update(runs[seed]["counts"])
            report[name][version] = dict(totals=dict(totals), runs=runs)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+", help="Directories containing matrix.json")
    parser.add_argument("--suites", nargs="+")
    parser.add_argument("--versions", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = build(args.roots, args.versions, args.suites, args.seeds)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(unit="D worker request-token gap", slow_ms_gt=100, fast_ms_lt=50,
                       ref_burst_gt=100, writeback="history L1->L2 through polling, not DMA time",
                       suites=report)
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("D gaps: slow >100ms, fast <50ms, burst >100 cache_ref events.")
    print("WB = overlapping history writeback until completion poll, not DMA time.")
    print("suite version seeds slow/all WB/slow burst/slow both/slow burstOnly/slow WB/fast cache_ref cache_idle")
    for name, group in report.items():
        for version, data in group.items():
            c = data["totals"]
            print(name, version, len(data["runs"]), f"{c['slow']}/{c['gaps']}",
                  *(f"{c[k]}/{c['slow']}" for k in
                    ("slow_writeback", "slow_ref_burst", "slow_both", "slow_ref_only")),
                  f"{c['fast_writeback']}/{c['fast']}", c["cache_ref"], c["cache_idle"])


if __name__ == "__main__":
    main()
