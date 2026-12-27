"""Separate changes in request latency from shifts in submission times.

python scripts/compare_v2_sessions.py artifacts/opt/out/rmsOn01 artifacts/opt/out/rmsOn23 \
    --versions A B0 --output sessions.json

Times are client-relative milliseconds. A root spans its planned external arrival
through its last completion, including dependency waits. Replacing one observed TTFT
is a static sensitivity check. It does not reschedule that request or its successors.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import quantiles
from scripts.compare_v2_latency import aggregate, build


def timeline(rows):
    records = {r["client_id"]: r for r in rows}
    if len(records) != len(rows) or not records or not all(r["ok"] for r in rows):
        raise ValueError("Expected one successful record per request")
    requests, groups = {}, defaultdict(list)
    for cid, row in records.items():
        deps = [records[k]["completion_s"] for k in row["depends_on"]]
        due = row["root_arrival_s"]
        if "fixed_arrival_s" in row:
            due = row["fixed_arrival_s"]
        elif deps:
            due = max([deps[0] + row["dependency_wait_s"], *deps[1:]])
        send, done = row["actual_send_s"], row["completion_s"]
        ttft = row["token_times_s"][0]
        if (not math.isclose(due, row["planned_arrival_s"], abs_tol=1e-7)
                or not math.isclose(send + row["duration_s"], done, abs_tol=1e-7)
                or send + ttft > done + 1e-7):
            raise ValueError(f"Inconsistent dependency or client clock for {cid}")
        requests[cid] = dict(send_ms=send*1000, ttft_ms=ttft*1000,
                             first_ms=(send+ttft)*1000, end_ms=done*1000)
        groups[row["root_id"]].append(row)
    spans = {}
    for rid, group in groups.items():
        arrivals = {r["root_arrival_s"] for r in group}
        if len(arrivals) != 1:
            raise ValueError("Expected one external arrival per root")
        spans[rid] = (max(r["completion_s"] for r in group) - arrivals.pop()) * 1000
    return dict(requests=requests, roots=spans, mean_root_ms=mean(spans.values()),
                last=max(records, key=lambda k: records[k]["completion_s"]))


def compare(pairs):
    def metric(fn):
        samples = {s: (fn(a), fn(b)) for s, (a, b) in pairs.items()}
        return dict(aggregate("time", samples), delta_ms=median(b-a for a, b in samples.values()))

    first = next(iter(pairs.values()))[0]
    for pair in pairs.values():
        for side in pair:
            if any(side[k].keys() != first[k].keys() for k in ("requests", "roots")):
                raise ValueError("Different requests or roots across paired seeds")

    roots = {rid: metric(lambda r: r["roots"][rid]) for rid in first["roots"]}
    requests = {}
    for cid, fields in first["requests"].items():
        item = {k: metric(lambda r: r["requests"][cid][k]) for k in fields}
        samples = {}
        for seed, (a, b) in pairs.items():
            old = [r["ttft_ms"] for r in a["requests"].values()]
            replaced = [(a if k == cid else b)["requests"][k]["ttft_ms"] for k in first["requests"]]
            samples[seed] = quantiles(old)["p99"], quantiles(replaced)["p99"]
        item["replace_one_ttft_p99_ms"] = aggregate("time", samples)
        requests[cid] = item
    return dict(roots=roots, requests=requests, mean_root_ms=metric(lambda r: r["mean_root_ms"]),
                ttft_p99_ms=metric(lambda r: quantiles([v["ttft_ms"] for v in r["requests"].values()])["p99"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--versions", nargs=2, default=["A", "B0"])
    parser.add_argument("--suite", default="gpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = build(args.roots, args.versions, [args.suite], merge_seeds=True)[args.suite]
    pairs = {}
    for seed, runs in suite["runs"].items():
        if len({r["plan_sha256"] for r in runs.values()}) != 1:
            raise ValueError("Expected identical frozen plans")
        pairs[seed] = []
        for version in args.versions:
            folder = Path(suite["roots_by_seed"][seed]) / runs[version]["directory"]
            with (folder / "results.jsonl").open("rb") as f:
                pairs[seed].append(timeline(list(map(json.loads, f))))
    result = dict(versions=args.versions, pairs=pairs, summary=compare(pairs))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
