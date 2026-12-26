"""Sample physical GPU telemetry and join it to V2 benchmark windows.

Start on the service host before running a matrix, interrupt after its last
trial, then summarize. JSONL recording is append-only to allow resumed runs.

    python scripts/v2_resources.py --output gpu.jsonl --interval .5 --devices 0,1
    python scripts/v2_resources.py --input gpu.jsonl --summarize artifacts/matrix
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path


def devices(text):
    ids = [int(s) for s in text.split(",")]
    if len(ids) != len(set(ids)) or min(ids) < 0:
        raise ValueError("Expected distinct nonnegative physical GPU indices")
    return ids


def poll(indices, interval):
    """Timestamp at the midpoint of the query, retaining query cost for audit."""
    before, wall = time.perf_counter(), time.time_ns()
    command = ["nvidia-smi", "--id=" + ",".join(map(str, indices)),
               "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
               "--format=csv,noheader,nounits"]
    result = subprocess.run(command, check=True, capture_output=True, text=True,
                            start_new_session=True, timeout=max(5., 4*interval))
    elapsed = time.perf_counter() - before
    rows = []
    for index, uuid, util, used, total in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        rows.append(dict(index=int(index), uuid=uuid.strip(), gpu_util_pct=float(util),
                         memory_used_mib=float(used), memory_total_mib=float(total),
                         unix_ns=wall + round(elapsed * 5e8), perf_counter_s=before + elapsed / 2,
                         poll_latency_ms=1000*elapsed, interval_s=interval))
    if sorted(r["index"] for r in rows) != sorted(indices):
        raise RuntimeError(f"Expected GPU indices {indices}, got {result.stdout!r}")
    return rows


def sample(output, interval, indices):
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size:
        with output.open("rb") as previous:
            previous.seek(-1, 2)
            if previous.read(1) != b"\n":
                raise ValueError("Refusing to append to a truncated GPU sample")
    with output.open("a", encoding="utf-8") as stream:
        due = time.perf_counter()
        ticks = 0
        while not stop.is_set():
            try:
                values = poll(indices, interval)
            except subprocess.TimeoutExpired as exc:
                # Preserve the gap. Never substitute zero or duplicate stale readings.
                print(f"Warning: nvidia-smi timed out after {exc.timeout}s at {time.time_ns()} ns",
                      flush=True)
            else:
                for row in values:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                ticks += 1
                if ticks == 1:
                    print(f"Recording physical GPUs {indices} to {output}", flush=True)
            due += interval
            now = time.perf_counter()
            if due < now:  # skip missed slots; never issue catch-up bursts
                due += math.ceil((now - due) / interval) * interval
            stop.wait(max(0., due - now))
    print(f"Recorded {ticks} GPU samples per device", flush=True)


def rows(path):
    with path.open("rb") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def aggregate(samples, duration, fields, *, worker=False):
    """Piecewise-constant gauges, clipped at both replay boundaries.

    CPU time is a counter. Linearly clip its differences between adjacent
    samples instead of counting pre/post-replay process time. Discard stale
    gaps and report the observed duration; missing data is never counted as 0.
    """
    samples = sorted(samples, key=lambda r: r["t"])
    totals, observed, peaks = defaultdict(float), defaultdict(float), {}
    coverage = cpu_s = cpu_coverage = 0.
    count = 0
    for i, row in enumerate(samples):
        following = samples[i+1] if i+1 < len(samples) else None
        begin = max(row["t"], 0.)
        left = row["t"]
        right = following["t"] if following else duration
        stale = 3 * row.get("interval_s", .25)
        end = min(right, duration, left + stale)
        if end <= begin:
            continue
        count += 1
        span = end - begin
        coverage += span
        for field in fields:
            value = row.get(field)
            if value is None:
                continue
            totals[field] += value * span
            observed[field] += span
            peaks[field] = max(peaks.get(field, value), value)
        if (worker and following and row.get("pid") == following.get("pid")
                and 0 < right - left <= stale and "process_cpu_s" in row and "process_cpu_s" in following):
            delta = following["process_cpu_s"] - row["process_cpu_s"]
            if delta >= 0:
                cpu_s += delta * span / (right - left)
                cpu_coverage += span
    result = dict(samples=count, coverage_s=coverage, coverage_fraction=coverage / duration)
    for field in fields:
        result[field] = dict(mean=totals[field] / observed[field] if observed[field] else None,
                             peak=peaks.get(field))
    if worker:
        result.update(cpu_cores=cpu_s / cpu_coverage if cpu_coverage else None,
                      cpu_time_s=cpu_s if cpu_coverage else None, cpu_coverage_s=cpu_coverage)
    return result


WORKER_FIELDS = (
    "rss_bytes", "kv_total_pages", "kv_used_pages", "kv_busy_pages", "kv_gpu_idle",
    "kv_host_total", "kv_host_used", "kv_host_history", "kv_host_claimed", "kv_cpu_idle",
    "kv_host_staged", "kv_host_snapshots", "kv_pending", "kv_evicting",
)
GPU_FIELDS = ("gpu_util_pct", "memory_used_mib", "memory_total_mib", "poll_latency_ms")


def worker_samples(path, start):
    records = {"P": [], "D": []}
    staged = 0
    for event in rows(path):
        role = event.get("role")
        if role == "D" and event["kind"] == "stage_pages":
            staged += event["delta"]
            if staged < 0:
                raise ValueError(f"Negative L2 staging in {path}")
        if event["kind"] != "metrics" or role not in records:
            continue
        cache = event.get("cache", {})
        total = event["total_kv_blocks"]
        used = total - event["free_kv_blocks"]
        sample = dict(event, t=event["time"] - start, kv_total_pages=total, kv_used_pages=used)
        sample.update(cache)
        if "kv_gpu_idle" in cache:
            sample["kv_busy_pages"] = used - cache["kv_gpu_idle"]
        if "kv_host_history" in cache and "kv_host_claimed" in cache:
            active = staged if role == "D" else 0
            host = cache["kv_host_claimed"] + cache["kv_host_history"]
            if active > cache["kv_host_claimed"]:
                raise ValueError(f"Staging exceeds the host budget in {path}")
            sample.update(kv_host_total=host + cache["kv_host_free"], kv_host_used=host,
                          kv_host_staged=active, kv_host_snapshots=cache["kv_host_claimed"]-active)
        records[role].append(sample)
    return records


def summarize_run(folder, gpus, indices):
    info = json.loads((folder / "results.summary.json").read_bytes())
    start, wall, duration = info["epoch_perf_counter_s"], info["epoch_unix_ns"], info["duration_s"]
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid replay duration in {folder}")
    output = dict(epoch_perf_counter_s=start, epoch_unix_ns=wall, duration_s=duration,
                  gpus={}, workers={}, warnings=[])
    for index in indices:
        samples = []
        for row in gpus.get(index, []):
            t = (row["unix_ns"] - wall) / 1e9
            if -3*row["interval_s"] <= t < duration:
                samples.append(dict(row, t=t))
        summary = aggregate(samples, duration, GPU_FIELDS)
        uuids = sorted({r["uuid"] for r in samples})
        summary["uuid"] = uuids[0] if len(uuids) == 1 else None
        if len(uuids) > 1:
            raise ValueError(f"Physical GPU {index} changed during replay in {folder}")
        if summary["coverage_fraction"] < .99:
            output["warnings"].append(f"GPU {index}: incomplete sampling")
        output["gpus"][str(index)] = summary
    for role, records in worker_samples(folder / "events.jsonl", start).items():
        summary = aggregate(records, duration, WORKER_FIELDS, worker=True)
        summary["page_bytes"] = next((r["kv_page_bytes"] for r in records if "kv_page_bytes" in r), None)
        summary["physical_capacity_pages"] = next(
            (r["physical_capacity"] for r in records if "physical_capacity" in r), None)
        if summary["coverage_fraction"] < .99 or summary["cpu_coverage_s"] < .99*duration:
            output["warnings"].append(f"{role}: incomplete worker or process CPU samples")
        if summary["rss_bytes"]["mean"] is None:
            output["warnings"].append(f"{role}: missing RSS")
        output["workers"][role] = summary
    return output


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def flatten(data, prefix=""):
    for name, value in data.items():
        key = prefix + name
        if isinstance(value, dict):
            yield from flatten(value, key + ".")
        else:
            yield key, " | ".join(value) if isinstance(value, list) else value


def summarize(root, gpu_path, indices):
    gpus = defaultdict(list)
    for row in rows(gpu_path):
        gpus[row["index"]].append(row)
    runs, skipped = [], {}
    for path in sorted(root.rglob("results.summary.json")):
        folder = path.parent
        relative = folder.relative_to(root).as_posix()
        marker = folder / "run.json"
        state = json.loads(marker.read_bytes()) if marker.exists() else {}
        if state and state.get("status") != "ok":
            skipped[relative] = state.get("status")
            continue
        run = dict(directory=relative, suite=state.get("suite"), seed=state.get("seed"),
                   variant=state.get("variant"), **summarize_run(folder, gpus, indices))
        write_json(folder / "resources.json", run)
        runs.append(run)
        for message in run["warnings"]:
            print(f"Warning: {relative}: {message}", flush=True)
    if not runs:
        raise ValueError(f"No completed runs under {root}")
    write_json(root / "resources.summary.json", dict(
        runs=runs, skipped=skipped, input=str(gpu_path),
        method="GPU Unix time and worker monotonic time relative to client epochs. "
               "Duration-weighted sample-and-hold, capped at three sample intervals. "
               "Process CPU counter deltas clipped linearly. Memory and KV peaks sampled. "
               "KV busy includes active requests, private reservations and in-flight pages. "
               "L2 staging and snapshots are charged to the external page budget."))
    flat = [dict(flatten(run)) for run in runs]
    with (root / "resources.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(f"Summarized {len(runs)} runs, skipped {len(skipped)}: {root / 'resources.csv'}")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Append GPU samples to JSONL")
    mode.add_argument("--summarize", type=Path, help="Matrix root")
    parser.add_argument("--input", type=Path, help="GPU JSONL, required when summarizing")
    parser.add_argument("--interval", type=float, default=.5)
    parser.add_argument("--devices", type=devices, default="0,1")
    args = parser.parse_args()
    if args.summarize:
        if not args.input:
            parser.error("--summarize requires --input")
        summarize(args.summarize, args.input, args.devices)
    else:
        if args.input or not math.isfinite(args.interval) or args.interval <= 0:
            parser.error("Sampling requires a positive finite interval and no --input")
        sample(args.output, args.interval, args.devices)


if __name__ == "__main__":
    main()
