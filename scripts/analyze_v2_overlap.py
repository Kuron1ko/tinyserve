"""Measure GPU-side overlap in a TinyServe V2.0 D process from an Nsight Systems export.

Requires one post-warmup replay, a packed graph decode (one metadata H2D and
one sample D2H per batch), fused page copies and D NVTX ts-clock markers.
Device overlap uses only CUPTI time. CPU phase splits use interpolated markers.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2_polling import checkpoints, timeline


def union(intervals):
    merged = []
    for a, b in intervals:
        if b <= a:
            continue
        if merged and a < merged[-1][0]:
            raise ValueError("Expected sorted start times")
        if not merged or merged[-1][1] < a:
            merged.append((a, b))
        elif b > merged[-1][1]:
            merged[-1] = (merged[-1][0], b)
    return merged


def intersect(x, y):
    i = j = 0
    while i < len(x) and j < len(y):
        a, b = x[i]
        c, d = y[j]
        if a < d and c < b:
            yield max(a, c), min(b, d)
        if b <= d:
            i += 1
        else:
            j += 1


def holes(window, active):
    t, stop = window
    for a, b in intersect([window], active):
        if a > t:
            yield t, a
        t = b
    if t < stop:
        yield t, stop


def ms(spans):
    return sum(b - a for a, b in spans) / 1e6


def stats(samples):
    xs = sorted(samples)
    if not xs:
        return {"n": 0}

    def quantile(p):
        f = p * (len(xs) - 1)
        i = int(f)
        return xs[i] + (xs[min(i + 1, len(xs)-1)] - xs[i]) * (f - i)

    return dict(n=len(xs), total_ms=sum(xs), mean_ms=fmean(xs), p50_ms=quantile(.5),
                p99_ms=quantile(.99), max_ms=xs[-1], ge_1ms=sum(v >= 1 for v in xs),
                ge_5ms=sum(v >= 5 for v in xs), ge_10ms=sum(v >= 10 for v in xs))


def markers(db):
    marks = db.execute("SELECT globalTid, start, text FROM NVTX_EVENTS "
                       "WHERE text LIKE 'ts-clock:%' ORDER BY start").fetchall()
    if len(marks) < 6 or len(marks) % 3 or len({m[0] >> 24 for m in marks}) != 1:
        raise ValueError("Expected triplets of D clock markers from one process")
    # The first call may lazily initialize NVTX. Use the least-delayed mark.
    pairs = [(int(text.split(':')[1]), t) for _, t, text in marks]
    anchors = [min(pairs[i:i+3], key=lambda p: p[1]-p[0]) for i in range(0, len(pairs), 3)]
    if any(h >= j or n >= k for (h, n), (j, k) in zip(anchors, anchors[1:])):
        raise ValueError("Non-monotone clock anchors")
    host = [h for h, _ in anchors]

    def convert(t):
        h = round(t * 1e9)
        i = bisect_right(host, h) - 1
        if not 0 <= i < len(anchors) - 1:
            raise ValueError("Cannot extrapolate past clock anchors")
        a, b = anchors[i]
        c, d = anchors[i+1]
        return b + round((h-a) * (d-b) / (c-a))

    return marks[0][0] >> 24 << 24, convert


def read_events(folder):
    with (folder / "events.jsonl").open("rb") as f:
        events = [e for e in map(json.loads, f) if e.get("role") == "D"]
    batches = [e for e in events if e["kind"] == "decode_batch"]
    if any("batch_id" in e for e in batches):
        raise ValueError("Nsight phase attribution requires serial Decode. Disable overlap scheduling.")
    steps = [e for e in events if e["kind"] == "decode_step" and "runner_end" in e]
    moves = [e for e in events if e["kind"] == "cache_move" and e["bytes"]]
    if not batches or len(batches) != len(steps) or not moves:
        raise ValueError("Expected complete decode timings and physical page copies")
    if any(e["kind"] in ("preempt_done", "stage_copy", "reset") for e in events):
        raise ValueError("Expected one V2.0 replay without staging or preemption")
    run = json.loads((folder / "run.json").read_bytes())
    if run["failed"] or run["variant"] != "B0" or run["reset"]["async_history"]:
        raise ValueError("Expected a successful B0 replay with inline submissions")
    return run, batches, steps, moves, events


def decode_window(metadata, samples, batches):
    if len(metadata) != len(batches) or len(samples) != len(batches):
        raise ValueError("Expected a metadata and sample pair per decode batch")
    previous = 0
    for (a, b, _), (c, d, size), batch in zip(metadata, samples, batches):
        if not previous <= a < b <= c < d or size != 8 * batch["batch"]:
            raise ValueError("Unmatched D input or output copy")
        previous = d
    return metadata[0][0], samples[-1][1]


def device(db, gpu, pid, batches, moves):
    prefix = "CUPTI_ACTIVITY_KIND_"
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    where = " WHERE deviceId=? AND globalPid=? AND start>=0 ORDER BY start"
    args = gpu, pid
    copies = db.execute("SELECT start,end,streamId,copyKind,bytes FROM " +
                        prefix + "MEMCPY" + where, args).fetchall()
    page_sizes = {m["bytes"] for m in moves}
    if len(page_sizes) != 1:
        raise ValueError("Expected one page size")
    page_bytes = page_sizes.pop()
    page_streams = {s for _, _, s, _, n in copies if n == page_bytes}
    other_streams = {s for _, _, s, _, n in copies if n != page_bytes}
    if len(page_streams) != 1 or len(other_streams) != 1 or page_streams & other_streams:
        raise ValueError("Expected distinct history and packed decode copy streams")
    decode = other_streams.pop()
    history = page_streams.pop()
    meta, samples = [[(a, b, n) for a, b, s, k, n in copies if s == decode and k == kind]
                     for kind in (1, 2)]
    window = decode_window(meta, samples, batches)
    traces = defaultdict(list)
    traces["h2d"], traces["d2h"] = [], []
    directions = {1: "h2d", 2: "d2h"}
    actual = []
    for a, b, stream, kind, n in copies:
        if stream == history:
            actual.append(kind)
            traces[directions[kind]].append((a, b))
        else:
            traces["metadata"].append((a, b))
    if actual != [1 if e["direction"] == "L2->L1" else 2 for e in moves]:
        raise ValueError("Page copy counts or directions differ from D log")
    if prefix + "GRAPH_TRACE" in tables:
        for a, b, s in db.execute("SELECT start,end,streamId FROM " + prefix + "GRAPH_TRACE" + where, args):
            if s != decode:
                raise ValueError("Unexpected graph stream")
            traces["graph"].append((a, b))
    if traces["graph"] and len(traces["graph"]) != len(batches):
        raise ValueError("Expected one CUDA graph per D batch")
    if prefix + "MEMSET" in tables:
        traces["memset"].extend(db.execute("SELECT start,end FROM " + prefix + "MEMSET" + where, args))
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    sql = "SELECT start,end,streamId,shortName FROM " + prefix + "KERNEL" + where
    for a, b, s, name in db.execute(sql, args):
        if s == decode:
            key = "decode"
        elif s == history:
            key = "page_kernel"
        elif "nccl" in names[name].lower():
            key = "nccl"
        elif "_copy_pages" in names[name]:
            key = "import"
        else:
            key = "other"
        traces[key].append((a, b))
    if not traces["decode"] or len(traces["page_kernel"]) != len(moves):
        raise ValueError("Missing decode kernels or page gather/scatter kernels")
    return window, meta, samples, traces


def overlap(measure, model):
    total = ms(measure)
    shared = ms(intersect(measure, model))
    return dict(total_ms=total, with_decode_ms=shared, without_decode_ms=total-shared,
                with_decode_pct=100*shared/total if total else None)


def poll_windows(events, samples, batches, convert, idle):
    """Count repeated page boundaries that could return an existing result.

    A completed sample copy and runner return are necessary, but the done
    fence and queue visibility are not timestamped. This is a sensitivity
    check, not a measurement of savings.
    """
    groups, steps = timeline(events)
    shifts = checkpoints(groups, steps, 4, 0)
    windows = []
    for b, shift in sorted(shifts.items()):
        if b >= len(batches) or not set(batches[b-1]["rids"]).intersection(batches[b]["rids"]):
            continue
        step = steps[b][1]
        cut = convert(step - shift/1000)
        if samples[b-1][1] <= cut:
            windows.append((cut, convert(step)))
    windows = union(windows)
    return dict(candidate_batches=len(windows), candidate_ms=ms(windows),
                observed_idle_ms=ms(intersect(windows, idle)))


def no_decode_work(events, convert, window, idle):
    """A first token starts decode readiness. Request completion ends it."""
    ready = {}
    spans = []
    for e in events:
        if e["kind"] != "token":
            continue
        if e["index"] == 0:
            ready[e["rid"]] = convert(e["time"])
        if e["finished"]:
            spans.append((ready.pop(e["rid"]), convert(e["time"])))
    if ready or not spans:
        raise ValueError("Incomplete token history")
    empty = list(holes(window, union(sorted(spans))))
    return stats((b-a)/1e6 for a, b in intersect(idle, empty))


def summarize(window, meta, samples, traces, batches, steps, convert, events, *, keep=False):
    spans = {name: list(intersect([window], union(xs))) for name, xs in traces.items()}
    model = union(sorted(spans["decode"] + spans.get("graph", [])))
    dma = union(sorted(spans["h2d"] + spans["d2h"]))
    busy = union(sorted(t for xs in spans.values() for t in xs))
    blank = list(holes(window, busy))
    if not model:
        raise ValueError("Missing model activity")
    # Exclude transitions where no previous request continues into the next batch.
    same, inactive = [], []
    phases = defaultdict(list)
    for i in range(1, len(batches)):
        t, u = samples[i-1][1], meta[i][0]
        if not set(batches[i-1]["rids"]).intersection(batches[i]["rids"]):
            inactive.append((t, u))
            continue
        same.append((t, u))
        step, cur, nxt = steps[i-1], batches[i], steps[i]
        cuts = [t, convert(step["runner_end"]), convert(step["time"]),
                convert(cur["time"]), convert(nxt["runner_start"]), u]
        for label, a, b in zip(("result_to_runner_end", "runner_end_to_step",
                                 "step_to_submit", "submit_to_runner", "runner_to_gpu"), cuts, cuts[1:]):
            phases[label].append((b-a) / 1e6)
    # Keep the same transitions for all phases rather than summing independent quantiles.
    slow = sorted(range(len(same)), key=lambda j: same[j][0]-same[j][1])[:(len(same)+99)//100]
    quiet = list(intersect(same, blank))
    rows = {key: overlap(xs, model) for key, xs in spans.items()}
    rows["history_dma"] = overlap(dma, model)
    data = dict(mode="graph" if spans.get("graph") else "node", window_ms=ms([window]),
                batches=len(batches), events={k: len(v) for k, v in traces.items()},
                model_ms=ms(model), active_ms=ms(busy), activity=rows,
                idle=stats((b-a)/1e6 for a, b in blank),
                continuing=stats((b-a)/1e6 for a, b in same),
                idle_continuing=stats((b-a)/1e6 for a, b in quiet),
                other_transitions=stats((b-a)/1e6 for a, b in inactive),
                dma_in_continuing_ms=ms(intersect(same, dma)),
                phases={k: stats(values) for k, values in phases.items()},
                slowest_percent=dict(
                    gaps=stats((same[j][1]-same[j][0])/1e6 for j in slow),
                    phases={k: stats(values[j] for j in slow) for k, values in phases.items()}))
    data["poll4"] = poll_windows(events, samples, batches, convert, quiet)
    data["idle_no_active_decode"] = no_decode_work(events, convert, window, blank)
    if keep:
        # Retain the low-volume timelines and per-transition idle time only.
        data["series_us"] = {key: [[round((a-window[0])/1e3), round((b-window[0])/1e3)] for a, b in xs]
                             for key, xs in (("h2d", spans["h2d"]), ("d2h", spans["d2h"]),
                                             ("nccl", spans.get("nccl", [])), ("continuing", same),
                                             ("idle", quiet), ("decode_span", [(a, d) for (a, _, _), (_, d, _)
                                                                               in zip(meta, samples)]))}
    return data


def result_calls(db, gpu, pid, samples):
    """Match sampled tokens to host APIs using process and correlation ID.

    GPU execution may finish after the host returns from a pinned copy.
    Reject ambiguous joins instead of assuming alternating API calls.
    """
    markers = db.execute(
        "SELECT globalTid,count(*) FROM NVTX_EVENTS WHERE text LIKE 'ts-clock:%' "
        "GROUP BY globalTid ORDER BY count(*) DESC").fetchall()
    if not markers or (len(markers) > 1 and markers[0][1] == markers[1][1]):
        raise ValueError("Cannot identify controller thread from periodic markers")
    control = markers[0][0]
    copies = db.execute("""
        SELECT m.start,m.end,m.bytes,r.start,r.end,r.globalTid,k.label
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
          ON r.correlationId=m.correlationId AND (r.globalTid >> 24 << 24)=m.globalPid
        JOIN ENUM_CUDA_MEM_KIND k ON m.dstKind=k.id
        WHERE m.deviceId=? AND m.globalPid=? AND m.start>=0
              AND m.copyKind=2 AND m.bytes<=?
        ORDER BY m.start
    """, (gpu, pid, max(size for _, _, size in samples))).fetchall()
    if ([c[:3] for c in copies] != samples or len({c[5] for c in copies}) != 1 or
            copies[0][5] == control or len({c[6] for c in copies}) != 1):
        raise ValueError("Cannot uniquely identify D token return calls")
    destroys = db.execute("""
        SELECT r.start,r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON r.nameId=s.id
        WHERE globalTid=? AND start>=0 AND s.value GLOB 'cudaEventDestroy*'
        ORDER BY start
    """, (control,)).fetchall()
    return copies[0][6], [c[3:5] for c in copies], destroys


def chunk_returns(imports, events, convert, destroys):
    """Match the single FIFO import stream to D confirmations, independent of CPU API order."""
    chunks, commits, latest = [], {}, {}
    for e in events:
        if e["kind"] != "state":
            continue
        rid = e["rid"]
        if e["state"] == "received_chunk":
            expected = chunks[latest[rid]]["chunk_seq"] + 1 if rid in latest else 0
            if e["chunk_seq"] != expected:
                raise ValueError("Non-contiguous chunk sequence")
            latest[rid] = len(chunks)
            chunks.append(e)
        elif e["state"] == "commit":
            commits[rid] = convert(e["time"])
    if len(chunks) != len(imports) or set(latest) - set(commits):
        raise ValueError("Expected one D import kernel per received chunk and a final commit")

    slow = [(a, b) for a, b in destroys if b-a >= 500_000]
    windows = defaultdict(list)
    commits_ms = []
    for i, (e, (_, end)) in enumerate(zip(chunks, imports)):
        t = convert(e["time"])
        if t < end or commits[e["rid"]] < t:
            raise ValueError("Inconsistent import, confirmation or commit timestamps")
        hit = ms(intersect([(end, t)], slow)) >= .5
        windows["first" if not e["chunk_seq"] else "later"].append((end, t, hit))
        if latest[e["rid"]] == i:
            windows["last"].append((end, t, hit))
            if hit:
                commits_ms.append((commits[e["rid"]]-t)/1e6)
    result = {"last_hit_to_commit": stats(commits_ms)}
    for key, rows in windows.items():
        hits = union(sorted((a, b) for a, b, hit in rows if hit))
        result[key] = dict(count=len(rows), affected=sum(hit for _, _, hit in rows),
                           destroy_union_ms=ms(intersect(hits, slow)),
                           kernel_to_confirmation=stats((b-a)/1e6 for a, b, _ in rows))
    return result


def result_wait(meta, samples, batches, destination, calls, destroys):
    """Report co-timing separately from time that falls between batches."""
    if (len(calls) != len(samples) or any(a >= b for a, b in calls) or
            any(x[1] > y[0] for x, y in zip(calls, calls[1:]))):
        raise ValueError("Expected ordered token return calls on a single thread")
    # A host call lasting at least 0.5 ms is long relative to a typical handoff.
    long_calls = [(a, b) for a, b in destroys if b-a >= 500_000]
    affected, co_end = set(), 0
    j = 0
    for a, b in long_calls:
        while j < len(calls) and calls[j][1] <= a:
            j += 1
        k = j
        while k < len(calls) and calls[k][0] < b:
            affected.add(k)
            if 0 <= b - calls[k][1] <= 50_000:
                co_end += 1
            k += 1
    gaps = {i: (samples[i][1], meta[i+1][0]) for i in range(len(batches)-1)
            if not set(batches[i]["rids"]).isdisjoint(batches[i+1]["rids"])}
    tail = sorted(gaps, key=lambda i: gaps[i][0] - gaps[i][1])[:(len(gaps)+99)//100]

    def by_exposure(exposed):
        return stats((b-a)/1e6 for i, (a, b) in gaps.items() if (i in affected) == exposed)

    return dict(destination=destination, samples=len(calls),
                min_bytes=min(c[2] for c in samples), max_bytes=max(c[2] for c in samples),
                gpu_dma_ms=ms((a, b) for a, b, _ in samples),
                host_call_ms=ms(calls), long_destroy_calls=len(long_calls),
                long_destroy_ms=ms(long_calls), with_token_call_ms=ms(intersect(long_calls, calls)),
                ended_within_50us=co_end, in_continuing_ms=ms(intersect(long_calls, list(gaps.values()))),
                gap_with_overlap=by_exposure(True), gap_without_overlap=by_exposure(False),
                tail_count=len(tail), tail_with_overlap=sum(i in affected for i in tail))


def build(path, folder, gpu, *, keep=False, runtime=False):
    run, batches, steps, moves, events = read_events(folder)
    if not path.is_file():
        raise FileNotFoundError(path)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        pid, convert = markers(db)
        window, meta, samples, traces = device(db, gpu, pid, batches, moves)
        if runtime:
            destination, calls, destroys = result_calls(db, gpu, pid, samples)
            delivery = result_wait(meta, samples, batches, destination, calls, destroys)
            delivery["imports"] = chunk_returns(traces["import"], events, convert, destroys)
    finally:
        db.close()
    data = summarize(window, meta, samples, traces, batches, steps, convert, events, keep=keep)
    if runtime:
        data["token_return"] = delivery
    data.update(device=gpu, seed=run["seed"], plan_sha256=run["plan_sha256"],
                reuse=run["reset"]["reuse_evicted_pages"], requests=run["requests"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--timeline", action="store_true")
    parser.add_argument("--runtime", action="store_true", help="Join sample copies to CPU CUDA calls")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = build(args.sqlite, args.attempt, args.device, keep=args.timeline, runtime=args.runtime)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    print(data["mode"], data["batches"], data["activity"]["history_dma"], data["idle_continuing"])


if __name__ == "__main__":
    main()
