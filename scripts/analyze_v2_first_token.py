"""Attribute fixed-replay client TTFT to nonoverlapping server intervals.

Interpolate the stages of the requests at the client percentile. Taking a
percentile of each stage separately would combine different requests.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.compare_v2_fixed import build as fixed
from scripts.compare_v2_latency import DEFAULT
from scripts.run_v2_matrix import next_attempt


STAGES = ("to_lookup", "prefill_span", "late_grant", "handoff", "outside")


def split(rows, events):
    points = {r["request_id"]: {} for r in rows}
    for e in events:
        p = points.get(e.get("rid"))
        if p is None:
            continue
        kind = e["kind"]
        if kind == "request":
            p["arrival"] = e["time"]
            p["block_size"] = e.get("block_size")
        elif kind == "cache_lookup" and e["role"] == "P":
            p["lookup"] = e["time"]
            p["p_hits"] = len(e["levels"])
        elif kind == "prefill_reuse":
            p["p_hits"] += e["tokens"] // p["block_size"]
        elif kind == "prefill_step":
            p["prefill"] = e["time"]
        elif kind == "reserve_decision":
            p["grant"] = e["time"]
        elif kind == "token" and e["index"] == 0:
            p["first"] = e["time"]
    result = {}
    for r in rows:
        p = points[r["request_id"]]
        # Reservation can finish before prefill. Only its exposed part is
        # measured separately. The rest may overlap compute and transport.
        markers = [p["arrival"], p["lookup"], p["prefill"],
                   max(p["prefill"], p["grant"]), p["first"]]
        gaps = [(b - a) * 1000 for a, b in zip(markers, markers[1:])]
        ttft = r["token_times_s"][0] * 1000
        gaps.append(ttft - sum(gaps))
        if (min(gaps) < -1e-4 or not math.isclose(r["ttft_ms"], ttft, abs_tol=1e-4)
                or r["index"] in result):
            raise ValueError("Invalid TTFT timeline or duplicate index")
        result[r["index"]] = dict(zip(STAGES, gaps), ttft=ttft, p_hits=p["p_hits"])
    return result


def tail(requests):
    order = sorted(requests, key=lambda i: requests[i]["ttft"])
    pos = .99 * (len(order) - 1)
    i, j = order[int(pos)], order[math.ceil(pos)]
    a, b, fraction = requests[i], requests[j], pos - int(pos)
    return [i, j], {k: a[k] + fraction * (b[k] - a[k]) for k in a}


def mean(rows):
    return {key: fmean(r[key] for r in rows) for key in rows[0]}


def build(roots, source):
    report = fixed(roots, source)
    by_version, summaries = {}, {}
    for v in DEFAULT:
        runs, tails, frequency = [], [], Counter()
        for name, spec in sorted(report["rounds"].items()):
            folder, ok = next_attempt(Path(spec["root"]) / name / "s0" / v, True)
            expected = report["runs"][name][v]
            if not ok or expected["d_preemptions"]:
                raise ValueError("Expected completed runs without retraction")
            rows = list(read_rows(folder / "results.jsonl"))
            current = split(rows, read_rows(folder / "events.jsonl"))
            ids, stages = tail(current)
            if not math.isclose(stages["ttft"], expected["ttft_p99_ms"], abs_tol=1e-5):
                raise ValueError("Trace percentile differs from client")
            frequency.update(set(ids))
            runs.append(current)
            tails.append(stages)
        by_version[v] = runs
        summaries[v] = dict(mean=mean([x for r in runs for x in r.values()]),
                            p99=mean(tails), tail_rounds=frequency)
    pairs = {}
    for a, b in zip(DEFAULT, DEFAULT[1:]):
        left, right = by_version[a], by_version[b]
        rows = []
        for i in left[0]:
            deltas = [{k: y[i][k] - x[i][k] for k in x[i]} for x, y in zip(left, right)]
            rows.append(dict(index=i, slower=sum(r["ttft"] > 0 for r in deltas), **mean(deltas)))
        pairs[f"{a}->{b}"] = sorted(rows, key=lambda row: -row["ttft"])
    return dict(plan_sha256=report["plan_sha256"], versions=summaries, request_deltas=pairs,
                units="ms, except P hits in pages and counts. Arithmetic means over fixed rounds.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roots", type=Path, nargs=2)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    data = build(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
