r"""Compare ITL tails in a pair of audited fixed-arrival matrices.

python scripts/analyze_v2_delivery_tail.py visit01 visit23 --source closed/results.jsonl \
    --versions B0 B --ingress 42 10 --output delivery.json --intervals gaps.jsonl
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import quantiles
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_fixed_itl import intervals
from scripts.compare_v2_fixed import DEFAULT, build as fixed
from scripts.compare_v2_latency import aggregate
from scripts.run_v2_matrix import next_attempt, read


NOTES = {
    "threshold": "Strictly above the reference version's all-gap client P99 in the same round. "
                 "Counts pool adjacent token gaps. First is token 0 to 1, later is every subsequent gap.",
    "second": "D gap start minus the earliest global request event in that replay, in [s,s+1).",
    "record_order": "Count cache_* and location records between adjacent D token records for the "
                    "same request in file order. Concurrent gaps can count the same records. "
                    "Physical lines are one-based including config, excluding both token endpoints "
                    "from counts. This measures neither worker timestamps nor write duration.",
    "event_time": "P forward spans and D stage/history spans overlap the D gap in worker time. "
                  "Durations can include polling. These overlaps are correlations, not causal or GPU timings.",
    "ingress": "Zero-based request indices whose client send to global request window overlaps the "
               "client gap. Requires same-host perf_counter and monotonic clocks. Focus takes their union.",
    "delivery": "client_delta_ms is client ITL minus D ITL, a signed change in delivery delay. "
                "It includes IPC, logging, streaming and client scheduling.",
    "paired": "Means weight rounds equally. paired_pct is the median within-round percentage change.",
}
RECORDS = ("p_records", "d_records", "p_l1_watermark", "p_locations")
TIMINGS = ("client_ms", "d_ms", "client_delta_ms")


def measure(folder, name, threshold, expected, focus=()):
    """Read in trace order. Join worker and client intervals by request and token index."""
    summary = read(folder / "results.summary.json")
    epoch = summary["epoch_perf_counter_s"]
    plan = read(folder / "results.plan.json")["entries"]
    indices = {r["client_id"]: i for i, r in enumerate(plan)}
    clients = {r["request_id"]: r for r in read_rows(folder / "results.jsonl")}
    by_index = {indices[r["client_id"]]: r for r in clients.values()}
    if (len(by_index) != len(plan) or len(clients) != len(plan)
            or any(r.get("index", i) != i for i, r in by_index.items())):
        raise ValueError("Results differ from the fixed request indices")
    if not set(focus) <= by_index.keys():
        raise ValueError("Unknown ingress request index")
    requests, forwards, last, records = {}, [], {}, {}
    counter = Counter()

    def trace(stream):
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            event = json.loads(line)
            role, kind, rid = event.get("role"), event["kind"], event.get("rid")
            if role == "global" and kind == "request":
                sent = epoch + clients[rid]["actual_send_s"]
                if not math.isfinite(sent) or not sent <= event["time"]:
                    raise ValueError("Inconsistent client and server clocks")
                requests[indices[clients[rid]["client_id"]]] = (sent, event["time"])
            elif role == "P" and kind == "prefill_step" and rid in clients:
                forwards.append((event["start_s"], event["time"], indices[clients[rid]["client_id"]]))
            elif role in ("P", "D") and (kind.startswith("cache_") or kind == "location"):
                counter["p_records" if role == "P" else "d_records"] += 1
                if role == "P":
                    counter["p_locations"] += kind == "location"
                    counter["p_l1_watermark"] += (kind == "cache_evict" and event["level"] == 1
                                                  and event["reason"] == "watermark")
            elif role == "D" and kind == "token":
                current = tuple(counter[k] for k in RECORDS)
                if rid in last:
                    key = indices[clients[rid]["client_id"]], event["index"]
                    previous, before = last[rid]
                    records[key] = {k: b-a for k, a, b in zip(RECORDS, before, current)}
                    records[key].update(prev_token_line=previous, token_line=number)
                last[rid] = number, current
            yield event

    with (folder / "events.jsonl").open("rb") as stream:
        rows = intervals(trace(stream), clients, indices, name)
    if (requests.keys() != by_index.keys() or len(records) != len(rows) or not rows
            or quantiles(x["client_ms"] for x in rows)["p99"] != expected):
        raise ValueError("Missing requests, gaps or inconsistent audited ITL P99")
    origin = min(end for _, end in requests.values())
    for x in rows:
        i, t = x["index"], x["token_index"]
        a, b = x["d_start_s"], x["d_end_s"]
        start = requests[i][0]
        times = by_index[i]["token_times_s"]
        left, right = start + times[t-1], start + times[t]
        if a < requests[i][1] or a > left + 1e-5 or b > right + 1e-5:
            raise ValueError("D token times require a common client/server clock")
        x.update(records[i, t], second=math.floor(a-origin), client_start_s=left, client_end_s=right,
                 threshold_ms=threshold, client_over=x["client_ms"] > threshold,
                 d_over=x["d_ms"] > threshold)
        x["ingress"] = {k for k, (u, v) in requests.items() if u < right and left < v and u < v and left < right}
        x["p_forward"] = {k for u, v, k in forwards if u < b and a < v and u < v and a < b}
    return rows


def export(stream, rows, version, folder):
    keys = ("index", "token_index", "first_to_second", "batch_id", "batch_size", "second",
            "prev_token_line", "token_line", "d_start_s", "d_end_s", "client_start_s", "client_end_s",
            "threshold_ms", "client_over", "d_over", *TIMINGS, *RECORDS)
    for row in rows:
        item = {k: row[k] for k in keys}
        item.update(round=row["seed"], version=version, trace=str(folder / "events.jsonl"),
                    ingress=sorted(row["ingress"]), p_forward=sorted(row["p_forward"]),
                    activities=sorted(row["activities"]))
        stream.write(json.dumps(item, separators=(",", ":"), allow_nan=False) + "\n")


def tail_stats(tail):
    batches = {(x["seed"], x["batch_id"]) for x in tail if x["batch_id"] is not None}
    return dict(gaps=len(tail), rounds=len({x["seed"] for x in tail}), known_batches=len(batches),
                both_over=sum(x["d_over"] for x in tail),
                median={k: median(x[k] for x in tail) if tail else None for k in (*TIMINGS, *RECORDS)})


def describe(rows, focus):
    tail = [x for x in rows if x["client_over"]]
    ingress = [x for x in tail if x["ingress"] & focus]
    stage = [x for x in tail if x["activities"] & {"stage_out", "stage_in"}]
    return dict(gaps=len(rows), client_over=len(tail), d_over=sum(x["d_over"] for x in rows),
                tail=tail_stats(tail), with_p_watermark=sum(bool(x["p_l1_watermark"]) for x in tail),
                with_stage=len(stage), with_stage_and_history=sum("history" in x["activities"] for x in stage),
                with_ingress=sum(bool(x["ingress"]) for x in tail),
                ingress_focus=tail_stats(ingress),
                ingress_focus_p_watermark=tail_stats([x for x in ingress if x["p_l1_watermark"]]),
                by_request=dict(Counter(x["index"] for x in tail)),
                by_p_forward=dict(Counter(i for x in tail for i in x["p_forward"])),
                by_ingress=dict(Counter(i for x in tail for i in x["ingress"])))


def segments(rows):
    return dict(all=rows, first=[x for x in rows if x["first_to_second"]],
                later=[x for x in rows if not x["first_to_second"]])


def build(roots, source, versions=("B0", "B"), ingress=(), stream=None):
    if len(versions) != 2 or len(set(versions)) != 2 or set(versions) - set(DEFAULT):
        raise ValueError("Specify two distinct fixed versions")
    audit = fixed(roots, source)
    rounds, pooled = {}, defaultdict(list)
    for name, spec in sorted(audit["rounds"].items()):
        threshold = audit["runs"][name][versions[0]]["itl_p99_ms"]
        per_run = {}
        for version in versions:
            folder, done = next_attempt(Path(spec["root"]) / name / "s0" / version, True)
            if not done:
                raise ValueError("Incomplete fixed replay")
            rows = measure(folder, name, threshold, audit["runs"][name][version]["itl_p99_ms"], ingress)
            if stream is not None:
                export(stream, rows, version, folder)
            per_run[version] = {s: {k: quantiles(x[k] for x in group)["p99"] for k in ("client_ms", "d_ms")}
                                for s, group in segments(rows).items()}
            # Non-tail gaps only contribute to denominators and D exceedance
            # counts. Discard their heavyweight phase and batch metadata.
            pooled[version].extend(x if x["client_over"] else {
                k: x[k] for k in ("second", "first_to_second", "client_over", "d_over")
            } for x in rows)
        rounds[name] = dict(threshold_ms=threshold, devices=spec["devices"], p99=per_run)
    paired, totals = {}, {}
    for segment in ("all", "first", "later"):
        paired[segment] = {}
        for key in ("client_ms", "d_ms"):
            pairs = {n: tuple(r["p99"][v][segment][key] for v in versions) for n, r in rounds.items()}
            stats = aggregate(key, pairs)
            stats["round_pct"] = stats.pop("seed_pct")
            valid = [(l, r) for l, r in pairs.values() if l is not None and r is not None]
            if valid:
                stats.update(before_mean=fmean(a for a, _ in valid), after_mean=fmean(b for _, b in valid),
                             worsened=sum(b > a for a, b in valid))
            paired[segment][key] = stats
    focus = set(ingress)
    for v, rows in pooled.items():
        seconds = defaultdict(list)
        for x in rows:
            seconds[x["second"]].append(x)
        totals[v] = {s: describe(g, focus) for s, g in segments(rows).items()}
        totals[v]["by_second"] = {sec: {s: describe(g, focus) for s, g in segments(group).items()}
                                  for sec, group in sorted(seconds.items())}
    return dict(plan_sha256=audit["plan_sha256"], source_plan_sha256=audit["source_plan_sha256"],
                reference=versions[0], target=versions[1], ingress_focus=sorted(focus), rounds=rounds,
                paired_p99=paired, versions=totals, notes=NOTES)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--versions", nargs=2, choices=DEFAULT, default=("B0", "B"))
    parser.add_argument("--ingress", nargs="+", type=int, default=(), help="Optional zero-based plan indices")
    parser.add_argument("--intervals", type=Path, help="Optional JSONL with every interval and trace line range")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.intervals:
        if args.intervals.resolve() == args.output.resolve():
            parser.error("Use separate paths for the summary and intervals")
        args.intervals.parent.mkdir(parents=True, exist_ok=True)
    with args.intervals.open("x", encoding="utf-8") if args.intervals else nullcontext() as stream:
        report = build(args.roots, args.source, args.versions, args.ingress, stream)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
