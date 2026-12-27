"""Measure D result visibility for a single graph-traced V2 overlap replay.

python scripts/analyze_v2_decode_completion.py profile.sqlite attempt_001 --device 1 --index 15

Use CUPTI deviceId in the D process. Physical 1 and 3 may both be logical 1
in separate two-card runs. Requires D ts-clock triplets and Nsight graph mode.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2_overlap import decode_window, holes, intersect, markers, ms, stats, union


def read_attempt(folder):
    run = json.loads((folder / "run.json").read_bytes())
    with (folder / "results.jsonl").open("rb") as f:
        records = list(map(json.loads, f))
    clients = {c["request_id"]: c for c in records}
    if (run["status"] != "ok" or run["failed"] or len(clients) != len(records)
            or len(clients) != run["requests"]
            or len({c["index"] for c in clients.values()}) != len(clients)
            or not all(c["ok"] and len(c["output_token_ids"]) == c["requested_output_tokens"]
                       for c in clients.values())):
        raise ValueError("Expected one complete successful attempt")
    batches, steps, pending, previous = [], [], deque(), -math.inf
    tokens = defaultdict(list)
    with (folder / "events.jsonl").open("rb") as f:
        header = json.loads(next(f))
        cfg = header["config"]
        if (header["kind"] != "config" or cfg["variant"] != run["variant"]
                or cfg["decode_execution"] != "graph" or not cfg["overlap_schedule"]):
            raise ValueError("Expected an overlapping graph Decode trace")
        for e in map(json.loads, f):
            kind, rid = e["kind"], e.get("rid")
            if kind == "reset":
                raise ValueError("Multiple replays in one trace")
            if e.get("role") != "D":
                continue
            if not math.isfinite(e["time"]) or e["time"] < previous:
                raise ValueError("Unordered D events")
            previous = e["time"]
            if kind == "decode_batch":
                ids = e["rids"]
                if (e["batch_id"] != len(batches)+1 or not ids or len(ids) != e["batch"]
                        or len(set(ids)) != len(ids) or not set(ids) <= clients.keys()):
                    raise ValueError("Invalid batch ID or rows")
                batches.append(e)
                pending.extend((e["batch_id"], i, r) for i, r in enumerate(ids))
            elif kind == "decode_step":
                if not pending or e["tokens"] != 1:
                    raise ValueError("Unexpected decode step")
                number, row, request = pending.popleft()
                if (e["batch_id"], rid) != (number, request):
                    raise ValueError("Step differs from submitted batch ID or row order")
                if row == 0:
                    if not (batches[number-1]["time"] <= e["runner_start"] <= e["runner_end"] <= e["time"]):
                        raise ValueError("Invalid first-row timing")
                    steps.append(e)
                if not tokens[rid] or tokens[rid][-1][1] is None:
                    raise ValueError("Decode step without previous token")
                tokens[rid].append((number, None))
            elif kind == "token":
                seq, n = tokens[rid], e["index"]
                if not seq and n == 0:
                    seq.append((None, None))
                if (rid not in clients or not 0 <= n < clients[rid]["requested_output_tokens"]
                        or n != len(seq)-1 or seq[-1][1] is not None
                        or e["token_id"] != clients[rid]["output_token_ids"][n]):
                    raise ValueError("Unmatched D token")
                seq[-1] = (seq[-1][0], e["time"])
    if not batches or pending or any(
            not tokens[r] or tokens[r][-1][1] is None or len(tokens[r]) != len(c["token_times_s"])
            or len(tokens[r]) != c["requested_output_tokens"] for r, c in clients.items()):
        raise ValueError("Incomplete batch or token history")
    return run, clients, batches, steps, tokens


def device(db, gpu, pid, batches):
    """Find Decode by its graphs. History and staging may use other streams."""
    where = " WHERE deviceId=? AND globalPid=? AND start>=0 ORDER BY start"
    args = gpu, pid
    graphs = db.execute("SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
                        + where, args).fetchall()
    if len(graphs) != len(batches) or len({s for _, _, s in graphs}) != 1:
        raise ValueError("Expected one Decode graph per batch on one stream")
    stream = graphs[0][2]
    copies = db.execute("SELECT start,end,streamId,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
                        + where, args).fetchall()
    meta, samples = [[(a, b, n) for a, b, s, k, n in copies if s == stream and k == kind]
                     for kind in (1, 2)]
    window = decode_window(meta, samples, batches)
    if not all(h[1] <= a < b <= d[0] for h, (a, b, _), d in zip(meta, graphs, samples)):
        raise ValueError("Graph outside the metadata and sample pair")
    active = [x[:2] for x in graphs + copies]
    tables = {t for t, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in tables:
            active.extend(db.execute("SELECT start,end FROM " + table + where, args))
    idle = list(holes(window, union(sorted(active))))
    return stream, meta, samples, idle


def summary(xs):
    st = stats(xs)
    return {k: round(st[k], 5) for k in ("n", "mean_ms", "p50_ms", "p99_ms", "max_ms") if k in st}


def intervals(rows):
    if not rows:
        return {"n": 0}
    tail = sorted(rows, key=lambda r: -r["client"])[:math.ceil(len(rows)/100)]
    fields = ("client", "d", "gpu_span", "to_step", "to_token", "previous_to_token", "delivery_delta")
    return dict(n=len(rows), client_ms=summary(r["client"] for r in rows),
                d_ms=summary(r["d"] for r in rows), d2h_to_step=summary(r["to_step"] for r in rows),
                d2h_to_token_ms=summary(r["to_token"] for r in rows),
                slowest_percent=dict(n=len(tail), first=sum(r["token"] == 1 for r in tail),
                                     means_ms={k: round(fmean(r[k] for r in tail), 5) for k in fields}))


def build(path, folder, gpu=1, index=15):
    run, clients, batches, steps, tokens = read_attempt(folder)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        pid, convert = markers(db)
        anchors = db.execute("SELECT count(*) FROM NVTX_EVENTS WHERE text LIKE 'ts-clock:%'").fetchone()[0] // 3
        stream, meta, samples, idle = device(db, gpu, pid, batches)
    ends = [s[1] for s in samples]
    consumes = [convert(e["time"]) for e in steps]
    waits = [(t-d)/1e6 for t, d in zip(consumes, ends)]
    # Keep small signed clock discrepancies visible. A larger reversal
    # indicates incompatible traces or clocks, never a latency improvement.
    if min(waits) < -.5:
        raise ValueError("D consumed a result before its GPU copy. Check clock alignment")
    gaps, eligible = [], []
    for k in range(1, len(batches)):
        if set(batches[k-1]["rids"]).intersection(batches[k]["rids"]):
            gaps.append((ends[k-1], meta[k][0]))
        if batches[k]["lookahead"] and convert(steps[k]["runner_end"]) <= ends[k-1]:
            eligible.append(waits[k-1])

    rows, selected, tpots = [], [], []
    for rid, c in clients.items():
        times, seq = c["token_times_s"], tokens[rid]
        prev = convert(seq[0][1])
        prev_gpu = prev
        for n, (batch, t) in enumerate(seq[1:], 1):
            k, now = batch-1, convert(t)
            client = (times[n]-times[n-1])*1000
            if not math.isfinite(client) or client < 0:
                raise ValueError("Invalid client interval")
            d = (now-prev)/1e6
            row = dict(batch_id=batch, batch=batches[k]["batch"], token=n,
                       client=client, d=d, gpu_span=(ends[k]-prev_gpu)/1e6,
                       to_step=waits[k], to_token=(now-ends[k])/1e6,
                       previous_to_token=(prev-prev_gpu)/1e6, delivery_delta=client-d)
            rows.append(row)
            if c["index"] == index:
                selected.append({k: round(v, 5) for k, v in row.items()})
            prev, prev_gpu = now, ends[k]
        if len(times) > 1:
            tpots.append((c["index"], (times[-1]-times[0])*1000/(len(times)-1)))
    return dict(variant=run["variant"], seed=run["seed"], plan_sha256=run["plan_sha256"],
                device=gpu, stream=stream, clock_anchors=anchors, batches=len(batches),
                d2h_to_first_step=summary(waits), negative_clock_residuals=sum(w < 0 for w in waits),
                next_runner_already_returned=summary(eligible),
                continuing_d2h_to_h2d=summary((b-a)/1e6 for a, b in gaps),
                continuing_d_process_idle_ms=round(ms(intersect(gaps, idle)), 5),
                all=intervals(rows), first=intervals([r for r in rows if r["token"] == 1]),
                later=intervals([r for r in rows if r["token"] > 1]),
                tpot=summary(t for _, t in tpots),
                worst_tpot_ms=sorted(tpots, key=lambda x: -x[1])[:2],
                selected=dict(index=index, tpot_ms=dict(tpots).get(index), intervals_ms=selected),
                notes=["GPU span runs between sample D2H ends, starting at D token 0 on the first interval.",
                       "D ITL = gpu_span + to_token - previous_to_token. Client adds delivery_delta.",
                       "to_step ends at the first decode_step, within to_token. It includes event and polling delays.",
                       "Next runner return is a timing opportunity only. GPU gaps exclude unrelated requests.",
                       "Idle uses visible D-process activities only. Each tail ranks client ITL within its own group."])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("attempt", type=Path)
    p.add_argument("--device", type=int, default=1, help="D CUPTI deviceId, not physical GPU number")
    p.add_argument("--index", type=int, default=15, help="Request index in results.jsonl")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = json.dumps(build(args.sqlite, args.attempt, args.device, args.index), allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
