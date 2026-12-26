"""Summarize optional P/D worker timings and short CUDA timelines (stdlib only)."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"samples": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    def quantile(p):
        index = (len(values)-1)*p
        lo = int(index)
        return values[lo] + (values[min(lo+1, len(values)-1)]-values[lo])*(index-lo)
    return {"samples": len(values), "mean": sum(values)/len(values),
            "p50": quantile(.5), "p95": quantile(.95), "p99": quantile(.99)}


def summarize_rows(rows, after_s=0, before_s=None):
    def in_window(row):
        return row.get("elapsed_s", -1) >= after_s and (before_s is None or row["elapsed_s"] <= before_s)
    forwards = [r for r in rows if r.get("kind") == "forward" and in_window(r)]
    # Do not report Kineto-disturbed steps or their immediately following gap as
    # ordinary service timing. Sampling counts are NOT total forward counts.
    usable = [r for r in forwards if not r["profiled"] and not r["previous_profiled"]]
    groups = defaultdict(list)
    for row in usable:
        groups[row["batch_size"]].append(row)
    fields = ("context_tokens_mean", "runner_wall_ms", "runner_thread_cpu_ms", "cuda_span_ms", "busy_gap_ms")
    by_batch = {}
    for batch, group in sorted(groups.items()):
        item = {field: stats([r[field] for r in group]) for field in fields}
        item["samples"] = len(group)
        item["context_tokens_max_range"] = [min(r["context_tokens_max"] for r in group),
                                             max(r["context_tokens_max"] for r in group)]
        queue_names = sorted({key for r in group for key in r["queues"]})
        item["queues"] = {key: stats([r["queues"].get(key) for r in group]) for key in queue_names}
        by_batch[str(batch)] = item
    first = [r["commit_to_decode_start_ms"] for r in rows
             if r.get("kind") == "first_decode_selected" and in_window(r)
             and not r["profiled"] and not r.get("previous_profiled", False)]
    return {"recorded_samples_in_window": len(forwards), "usable_samples": len(usable),
            "excluded_profiler_samples": len(forwards)-len(usable), "by_batch": by_batch,
            "cpu_clock_exceeds_wall_samples": sum(r["runner_thread_cpu_ms"] > r["runner_wall_ms"]*1.05 + .01
                                                   for r in usable),
            "commit_to_first_decode_start_ms": stats(first)}


def union_us(intervals):
    total = 0.0
    right = None
    for start, end in sorted(intervals):
        if right is None or start > right:
            total += end-start
        elif end > right:
            total += end-right
        right = end if right is None else max(right, end)
    return total


def summarize_timeline(trace):
    events = trace.get("traceEvents", [])
    # Recent Kineto also synthesizes gpu_user_annotation spans with this name;
    # only the CPU annotation defines the complete observation window.
    windows = [e for e in events if e.get("name") == "tinyserve.profile_window"
               and e.get("ph") == "X" and e.get("cat") == "user_annotation"]
    if len(windows) != 1:
        raise ValueError("Expected one tinyserve.profile_window marker in the timeline")
    window = windows[0]
    left, right = window["ts"], window["ts"] + window["dur"]
    kernels, activities, totals, counts = defaultdict(list), defaultdict(list), Counter(), Counter()
    for event in events:
        cat = event.get("cat")
        if event.get("ph") != "X" or cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        start, end = max(left, event["ts"]), min(right, event["ts"] + event.get("dur", 0))
        if end <= start:
            continue
        device = str(event.get("args", {}).get("device", event.get("pid", "unknown")))
        activities[device].append((start, end))
        if cat == "kernel":
            kernels[device].append((start, end))
            totals[event["name"]] += (end-start)/1000
            counts[event["name"]] += 1
    devices = {}
    for device, spans in activities.items():
        kernel_us = union_us(kernels[device])
        devices[device] = {"kernel_union_ms": kernel_us/1000,
                           "kernel_busy_pct_of_window": 100*kernel_us/window["dur"],
                           "gpu_activity_union_ms": union_us(spans)/1000}
    return {"window_ms": window["dur"]/1000, "cuda_kernels_present": bool(totals),
            "devices": devices,
            "top_kernels": [{"name": name, "sum_ms": value, "calls": counts[name]}
                            for name, value in totals.most_common(10)]}


def analyze(directory, after_s=0, before_s=None):
    report = {"directory": str(directory), "after_s": after_s, "before_s": before_s, "workers": {}}
    for role in ("P", "D"):
        path = directory / f"{role}.steps.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        configs = [r for r in rows if r.get("kind") == "profile_config"]
        if len(configs) != 1 or configs[0].get("version") != 1 or configs[0].get("role") != role:
            raise ValueError(f"Invalid/mixed profile file: {path}")
        report["workers"][role] = {"config": configs[0]["config"], **summarize_rows(rows, after_s, before_s)}
    if not report["workers"]:
        raise ValueError(f"No P.steps.jsonl or D.steps.jsonl in {directory}")
    report["timelines"] = {}
    for role in ("P", "D"):
        timeline = directory / f"{role}.timeline.json"
        if timeline.exists():
            report["timelines"][role] = summarize_timeline(json.loads(timeline.read_text(encoding="utf-8")))
    report["timeline"] = report["timelines"].get("D")  # previous report compatibility
    return report


def print_report(report):
    print("Sampled steps; profiler-active steps and their following gap are excluded.")
    print("Idle waits are excluded from busy_gap. CUDA span includes launch gaps; it is not kernel busy time.")
    print("role batch samples mean_context wall_p50_ms thread_cpu_p50_ms cuda_span_p50_ms busy_gap_p50_ms")
    def fmt(value):
        return "-" if value is None else f"{value:.3f}"
    for role, worker in report["workers"].items():
        if worker["cpu_clock_exceeds_wall_samples"]:
            print(f"{role}: CPU clock accounting exceeds wall time in {worker['cpu_clock_exceeds_wall_samples']} samples; "
                  "do not infer CPU utilization from these counters (check VM/clock accounting).")
        for batch, group in worker["by_batch"].items():
            print(role, batch, group["samples"], fmt(group["context_tokens_mean"]["mean"]),
                  *(fmt(group[field]["p50"]) for field in ("runner_wall_ms", "runner_thread_cpu_ms", "cuda_span_ms", "busy_gap_ms")))
        if role == "D":
            print("D commit_to_first_decode_start_ms:", json.dumps(worker["commit_to_first_decode_start_ms"]))
    for role, timeline in report["timelines"].items():
        print(f"{role} short PROFILER window (instrumented, not a benchmark result):")
        print(json.dumps({key: value for key, value in timeline.items() if key != "top_kernels"}, indent=2))
    if not report["timelines"]:
        print("No CUDA timeline: trace disabled, delay not reached, or window not yet saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--after-s", type=float, default=5, help="Seconds since each worker's first forward")
    parser.add_argument("--before-s", type=float)
    parser.add_argument("--output", type=Path, help="Save full JSON including P95/P99, contexts and queue observations")
    args = parser.parse_args()
    if args.after_s < 0 or (args.before_s is not None and args.before_s <= args.after_s):
        parser.error("Require 0 <= after-s < before-s")
    try:
        report = analyze(args.directory, args.after_s, args.before_s)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Profile analysis failed: {exc}\n")
    print_report(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Full report: {args.output}")


if __name__ == "__main__":
    main()
