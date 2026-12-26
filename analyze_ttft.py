"""Per-request TTFT and per-chunk handoff diagnostics; same-host monotonic clocks.

The serial TTFT partition adds up for each request. KV detail spans overlap both
each other and prefill, and must NOT be added to that partition. CUDA/send spans
include waits; they are not pure kernel time or link bandwidth measurements.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from analyze_pd_profile import stats


PARTS = ("http_prepare_ms", "admission_ms", "first_schedule_ms", "prefill_forward_ms",
         "between_prefill_ms", "post_prefill_handoff_ms", "commit_to_sse_ms")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def elapsed(end, start):
    return None if end is None or start is None else (end-start)*1000


def analyze(directory, results_path=None):
    events = read_rows(directory / "events.jsonl")
    configs = [e for e in events if e.get("kind") == "config"]
    if len(configs) != 1:
        raise ValueError("Expected exactly one diagnostic run in events.jsonl")
    config = configs[0]["config"]
    by_id, forwards = defaultdict(list), defaultdict(list)
    windows = []
    for e in events:
        if e.get("rid"):
            by_id[e["rid"]].append(e)
    for role in ("P", "D"):
        for step in read_rows(directory / f"{role}.steps.jsonl"):
            if step.get("kind") == "trace_saved" and "start_s" in step:
                windows.append((step["start_s"], step["time_s"]))
            if role == "P" and step.get("kind") == "forward":
                for request in step.get("requests", []):
                    forwards[request["rid"]].append(step)
    results_path = results_path or directory / "results.jsonl"
    clients = read_rows(results_path)
    rows, missing = [], []
    for client in clients:
        rid = client.get("request_id")
        es = sorted(by_id.get(rid, []), key=lambda e: e.get("time", 0))
        fs = sorted(forwards.get(rid, []), key=lambda e: e["time_s"])
        def stamp(kind, role=None, **match):
            return next((e["time"] for e in es if e["kind"] == kind and
                         (role is None or e.get("role") == role) and
                         all(e.get(k) == v for k, v in match.items())), None)
        http = stamp("phase", "HTTP", name="http_received")
        submit = stamp("phase", "HTTP", name="submitted")
        admitted = stamp("state", "P", state="prefilling")
        commit = stamp("state", "D", state="commit")
        sse = stamp("phase", "HTTP", name="first_sse_yield")
        if not fs or any(t is None for t in (http, submit, admitted, commit, sse)):
            missing.append({"index": client["index"], "rid": rid, "ok": client["ok"],
                            "error": client.get("error"), "reason": "missing first-token phase or forward records"})
            continue
        first, last = fs[0]["time_s"], fs[-1]["end_s"]
        wall = sum(f["runner_wall_ms"] for f in fs)
        parts = dict(http_prepare_ms=elapsed(submit, http), admission_ms=elapsed(admitted, submit),
                     first_schedule_ms=elapsed(first, admitted), prefill_forward_ms=wall,
                     between_prefill_ms=elapsed(last, first)-wall,
                     post_prefill_handoff_ms=elapsed(commit, last), commit_to_sse_ms=elapsed(sse, commit))
        affected = any(left <= sse and right >= http for left, right in windows)
        affected |= any(f["profiled"] or f["previous_profiled"] for f in fs)
        client_ttft = client["token_times_s"][0]*1000
        row = dict(index=client["index"], rid=rid, ok=client["ok"], input_tokens=client["prompt_tokens"],
                   group="short" if client["prompt_tokens"] <= config["prefill_chunk_tokens"] else "long",
                   client_ttft_ms=client_ttft, server_ttft_ms=elapsed(sse, http),
                   client_outside_handler_ms=client_ttft-elapsed(sse, http),
                   profiler_affected=affected, forward_count=len(fs), parts_ms=parts,
                   partition_error_ms=sum(parts.values())-elapsed(sse, http),
                   forward_slices=[dict(batch=f["batch_size"], tokens=f["new_tokens"],
                                        wall_ms=f["runner_wall_ms"], requests=f["requests"]) for f in fs])
        chunks = defaultdict(dict)
        for e in es:
            if "chunk_seq" not in e:
                continue
            c = chunks[e["chunk_seq"]]
            if e["kind"] == "kv_ready":
                c["ready_s"] = e["time"]
            elif e["kind"] == "transfer" and e.get("timing"):
                c["p"] = e["timing"]
                c["bytes"] = e["bytes"]
            elif e.get("state") == "received_chunk":
                c["d"] = e.get("timing") or {}
                c["import_start_s"], c["import_end_s"] = e.get("import_start_s"), e["time"]
                c["received_tokens"] = e["received_tokens"]
        row["chunks"] = []
        for seq, c in sorted(chunks.items()):
            p, d = c.get("p", {}), c.get("d", {})
            row["chunks"].append(dict(seq=seq, bytes=c.get("bytes"), received_tokens=c.get("received_tokens"),
                ready_to_send_queue_ms=elapsed(p.get("queued_s"), c.get("ready_s")),
                p_send_queue_ms=elapsed(p.get("start_s"), p.get("queued_s")),
                p_pack_and_ready_wait_ms=elapsed(p.get("pack_ready_s"), p.get("start_s")),
                p_send_blocking_ms=elapsed(p.get("end_s"), p.get("send_start_s")),
                d_receive_queue_ms=elapsed(d.get("start_s"), d.get("queued_s")),
                d_receive_and_stage_ms=elapsed(d.get("end_s"), d.get("start_s")),
                d_wait_import_ms=elapsed(c.get("import_start_s"), d.get("end_s")),
                d_import_and_sync_ms=elapsed(c.get("import_end_s"), c.get("import_start_s")),
                ready_to_import_ms=elapsed(c.get("import_end_s"), c.get("ready_s"))))
        # Reservation waits overlap Prefill; expose them separately, not in the additive partition.
        row["reservation_ms"] = {
            "p_request_to_grant": elapsed(stamp("state", "P", state="reserved"), stamp("state", "P", state="wait_reserve")),
            "d_wait_reserve": elapsed(stamp("state", "D", state="reserved"), stamp("state", "D", state="wait_reserve"))}
        rows.append(row)
    if not rows:
        raise ValueError("No requests matched: use the updated server AND bench_pd.py with --profile-dir")
    groups = {}
    for group in ("all", "short", "long"):
        selected = [r for r in rows if r["ok"] and (group == "all" or r["group"] == group)]
        clean = [r for r in selected if not r["profiler_affected"]]
        groups[group] = dict(matched_successes=len(selected), profiler_affected=len(selected)-len(clean),
                             unprofiled_successes=len(clean),
                             client_ttft_ms=stats([r["client_ttft_ms"] for r in clean]),
                             parts_ms={k: stats([r["parts_ms"][k] for r in clean]) for k in PARTS})
    return dict(config=config, requests=len(clients), failed=sum(not r["ok"] for r in clients),
                matched_requests=len(rows), missing_requests=missing, groups=groups,
                invalid_partitions=sum(any(v < -.01 for v in r["parts_ms"].values()) for r in rows),
                caveats=["TTFT parts add per request, but percentiles must not be added.",
                         "Chunk spans overlap Prefill and one another; do not add them to TTFT.",
                         "A batched forward's full wall span is each selected request's latency, not its GPU cost.",
                         "Send includes peer readiness/waits; pack includes CUDA waits and optional CPU staging.",
                         "First SSE yield is before ASGI/socket write; residual includes client/network/framework work.",
                         "All runs are instrumented; excluding profiler windows does not make them formal benchmarks."],
                requests_detail=sorted(rows, key=lambda r: r["client_ttft_ms"], reverse=True))


def print_report(report):
    print(f"Requests={report['requests']} failed={report['failed']} matched={report['matched_requests']} "
          f"missing={len(report['missing_requests'])} invalid_partitions={report['invalid_partitions']}")
    for group, data in report["groups"].items():
        print(f"{group}: unprofiled_successes={data['unprofiled_successes']} profiler_affected={data['profiler_affected']}")
        for name, values in {"client_ttft_ms": data["client_ttft_ms"], **data["parts_ms"]}.items():
            print(f"  {name}: " + json.dumps(values))
    print("Slowest matched requests (all, including profiler-affected):")
    print("index input ttft_ms affected forwards admission schedule forward between handoff sse")
    for r in report["requests_detail"][:15]:
        p = r["parts_ms"]
        print(r["index"], r["input_tokens"], round(r["client_ttft_ms"], 2), r["profiler_affected"], r["forward_count"],
              *(round(p[k], 2) for k in PARTS[1:]))
    print("Chunk/queue/pack/receive/import details are in requests_detail[].chunks in the JSON report.")
    clean = [r for r in report["requests_detail"] if r["ok"] and not r["profiler_affected"]]
    if clean:
        slow = clean[0]
        print(f"Slowest successful request outside profiler window: index={slow['index']}")
        print("KV spans overlap; the following values must NOT be summed into TTFT:")
        for chunk in slow["chunks"]:
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in chunk.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = analyze(args.directory, args.results)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"TTFT analysis failed: {exc}\n")
    print_report(report)
    output = args.output or args.directory / "ttft_breakdown.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Full report: {output}")


if __name__ == "__main__":
    main()
