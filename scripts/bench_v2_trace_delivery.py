"""Replay dense cache event windows offline, without GPUs or service changes.

Input comes from analyze_v2_delivery_tail.py --intervals. Rebuild adjacent
metadata packets in recorded order. Real queue frame boundaries and when
the reader was scheduled are not present in JSONL. Do not sum overlapping
windows or interpret time here as delay on the serving critical path.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import sys
import tempfile
import time
from statistics import median

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.event_batch import CacheEventBatch, _KINDS, unpack_events


def is_metadata(event):
    return (event.get("role") in ("P", "D")
            and (event["kind"].startswith("cache_") or event["kind"] == "location"))


def select_windows(rows, minimum):
    by_path = defaultdict(list)
    for row in rows:
        if (row["client_over"] and row["token_index"] >= 2 and
                max(row["p_records"], row["d_records"]) >= minimum):
            by_path[Path(row["trace"])].append(row)
    return by_path


class Frames:
    def __init__(self):
        self.packets = []

    def put(self, obj):
        self.packets.append(pickle.dumps(obj))


def pack(events, limit):
    frames, role = Frames(), None
    pending = CacheEventBatch(frames, limit)
    for e in events:
        if e.get("role") != role or e["kind"] not in _KINDS:
            pending.flush()
        role = e.get("role")
        if is_metadata(e):
            pending.put(e)
    pending.flush()
    return frames.packets


def window(events, row):
    lo, hi = row["prev_token_line"]-1, row["token_line"]-1
    if not 0 <= lo < hi < len(events):
        raise ValueError("Invalid interval bounds")
    a, b = events[lo], events[hi]
    if (a["kind"] != "token" or b["kind"] != "token" or a["role"] != "D" or b["role"] != "D"
            or a["rid"] != b["rid"] or a["index"]+1 != b["index"] or b["index"] != row["token_index"]
            or a["time"] != row["d_start_s"] or b["time"] != row["d_end_s"]):
        raise ValueError("Source trace changed")
    middle = events[lo+1:hi]
    for role in ("P", "D"):
        count = sum(is_metadata(e) and e["role"] == role for e in middle)
        if count != row[role.lower()+"_records"]:
            raise ValueError("Metadata count changed")
    return middle


def encode(events, native):
    if native:
        return b"".join(native(e)+b"\n" for e in events).decode("utf-8")
    return "".join(json.dumps(e)+"\n" for e in events)


def one(packets, limit, stream, native):
    start = time.perf_counter_ns()
    cpu = time.thread_time_ns()
    for packet in packets:
        events = unpack_events(pickle.loads(packet), limit)
        if stream is not None:
            stream.write(encode(events, native))
            stream.flush()
    return (time.perf_counter_ns()-start)/1e6, (time.thread_time_ns()-cpu)/1e6


def benchmark(events, limit, stream, native, repeats):
    packets = pack(events, limit)
    expected = [e for e in events if is_metadata(e)]
    # Compare the actual newline-delimited output of both writers before timing.
    for writer in (None, native):
        stream.seek(0)
        stream.truncate()
        one(packets, limit, stream, writer)
        stream.seek(0)
        if list(map(json.loads, stream)) != expected:
            raise ValueError("Changed metadata content, type or order")
    modes = ["no_trace", "standard", "native"]
    result = dict(events=len(expected), packets=len(packets))
    timings = {mode: [] for mode in modes}
    for i in range(repeats):
        offset = i % 3
        ordered = modes[offset:] + modes[:offset]
        if i % 2:
            ordered.reverse()
        for mode in ordered:
            stream.seek(0)
            timings[mode].append(one(packets, limit, stream if mode != "no_trace" else None,
                                     native if mode == "native" else None))
    for mode in modes:
        result[mode] = dict(wall_ms=median(t[0] for t in timings[mode]),
                            cpu_ms=median(t[1] for t in timings[mode]))
    return result


def summarize(rows):
    if not rows:
        return dict(windows=0)
    out = dict(windows=len(rows), requests=len({(r["round"], r["index"]) for r in rows}))
    for key in ("client_ms", "d_ms", "client_delta_ms", "events", "packets"):
        out[key] = median(r[key] for r in rows)
    for mode in ("no_trace", "standard", "native"):
        out[mode] = {k: median(r[mode][k] for r in rows) for k in ("wall_ms", "cpu_ms")}
    out["saved_wall_ms"] = median(r["standard"]["wall_ms"]-r["native"]["wall_ms"] for r in rows)
    return out


def main():
    import pydantic_core
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--intervals", type=Path, required=True)
    cli.add_argument("--minimum", type=int, default=100)
    cli.add_argument("--repeats", type=int, default=18)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.repeats < 6 or args.repeats % 6 or args.minimum < 1:
        cli.error("Expected positive --minimum and --repeats a positive multiple of 6")
    with args.intervals.open("rb") as f:
        by_path = select_windows(map(json.loads, f), args.minimum)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    # Use the platform scratch area. An unlinked TemporaryFile under WSL's
    # Windows-mounted output directory cannot reliably be truncated.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stream:
        for path, rows in by_path.items():
            with path.open("rb") as f:
                events = list(map(json.loads, f))
            limit = events[0]["config"]["cache_event_batch"]
            for row in rows:
                side = "P" if row["p_records"] >= row["d_records"] else "D"
                data = benchmark(window(events, row), limit, stream, pydantic_core.to_json, args.repeats)
                results.append(dict(row, dominant=side, **data))
    summaries = {v+side: summarize([r for r in results if r["version"] == v and r["dominant"] == side])
                 for v in ("B0", "B") for side in ("P", "D")}
    report = dict(repeats=args.repeats, minimum=args.minimum, python=sys.version,
                  pydantic_core=pydantic_core.__version__, summaries=summaries, windows=results)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
