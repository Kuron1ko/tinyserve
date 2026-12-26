"""Locate non-preemptive P sender FIFO inversions using complete per-chunk timings."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def percentiles(values):
    values = sorted(x for x in values if x is not None)
    if not values:
        return {"n": 0}
    def quantile(p):
        rank = (len(values) - 1) * p
        i = int(rank)
        return values[i] + (rank - i) * (values[min(i + 1, len(values)-1)] - values[i])
    return dict(n=len(values), p50=quantile(.50), p95=quantile(.95), p99=quantile(.99), max=values[-1])


def analyze(folder):
    raw = {n: (folder / n).read_bytes() for n in ("results.jsonl", "events.jsonl", "P.steps.jsonl",
                                                   "results.summary.json")}
    clients = {r["request_id"]: r for r in map(json.loads, raw["results.jsonl"].splitlines())
               if r["ok"] and r.get("request_id")}
    cfg = json.loads(raw["results.summary.json"])["config"]
    hard_end, commit, pieces = {}, {}, defaultdict(dict)
    for r in map(json.loads, raw["P.steps.jsonl"].splitlines()):
        if r["kind"] == "profile_config":
            engine = r["config"]
        if r["kind"] == "forward":
            for x in r["requests"]:
                client = clients.get(x["rid"])
                if client and x["start"] + x["tokens"] == client["prompt_tokens"]:
                    hard_end[x["rid"]] = r["end_s"]
    for event in map(json.loads, raw["events.jsonl"].splitlines()):
        rid = event.get("rid")
        if event["kind"] == "state" and event.get("role") == "D" and event.get("state") == "commit":
            commit[rid] = event["time"]
        if event.get("role") != "P" or event["kind"] not in ("kv_ready", "transfer"):
            continue
        key = (rid, event["chunk_seq"])
        if event["kind"] == "kv_ready":
            pieces[key].update(rid=rid, seq=key[1], ready=event["time"], offset=event["start"],
                               count=event["valid_tokens"])
        elif event.get("timing"):
            t = event["timing"]
            pieces[key].update(q=t["queued_s"], start=t["start_s"], end=t["end_s"])
    missing = [key for key, slot in pieces.items() if "ready" not in slot or "end" not in slot]
    # Missing service intervals make the identity of queue predecessors unknowable.
    if missing:
        raise ValueError(f"{folder}: {len(missing)} chunk(s) missing sender fields")
    work = sorted(pieces.values(), key=lambda v: v["start"])
    if any(a["q"] > b["q"] or a["end"] > b["start"] for a, b in zip(work, work[1:])):
        raise ValueError(f"{folder}: transfer order/timestamps inconsistent with a serial FIFO sender")
    groups, previous = defaultdict(list), {}
    for i, x in enumerate(work):
        rid = x["rid"]
        j = previous.get(rid, -1)
        previous[rid] = i
        client = clients.get(rid)
        if not client or x["offset"] + x["count"] != client["prompt_tokens"]:
            continue
        if rid not in hard_end or rid not in commit:
            continue
        q = x["q"]
        # Earlier pending chunks the chosen last chunk could pass without passing its own predecessors.
        pending = [y for y in work[j+1:i] if y["start"] > q]
        eligible = [y for y in pending if y["rid"] in clients and clients[y["rid"]]["prompt_tokens"] > 512
                    and y["offset"] + y["count"] < clients[y["rid"]]["prompt_tokens"]]
        unfinished = [y for y in eligible if hard_end.get(y["rid"], -1) > q]
        active_ms = sum(max(0, y["end"] - q) * 1000 for y in work[:i] if y["start"] <= q < y["end"])
        def service(chunk_set):
            return sum((y["end"] - y["start"]) * 1000 for y in chunk_set)
        row = dict(index=client["index"], request_tokens=client["prompt_tokens"],
                   client_ttft_ms=client["token_times_s"][0] * 1000,
                   last_prefill_end_to_commit_ms=(commit[rid] - hard_end[rid])*1000,
                   final_ready_to_enqueue_ms=(q - x["ready"])*1000,
                   final_sender_queue_ms=(x["start"] - q)*1000,
                   final_sender_service_ms=(x["end"] - x["start"])*1000,
                   in_progress_residual_ms=active_ms, eligible_long_nonfinal=len(eligible),
                   eligible_service_ms=service(eligible), eligible_unfinished_owner=len(unfinished),
                   unfinished_owner_service_ms=service(unfinished),
                   any_pending_other_service_ms=service(pending))
        groups["short" if client["prompt_tokens"] <= 512 else "long"].append(row)
    output = {}
    for name, group in groups.items():
        output[name] = {"requests": len(group),
            "with_pending_long_nonfinal": sum(r["eligible_long_nonfinal"] > 0 for r in group),
            "with_unfinished_owner": sum(r["eligible_unfinished_owner"] > 0 for r in group),
            "with_any_pending_other": sum(r["any_pending_other_service_ms"] > 0 for r in group),
            "eligible_ms_when_positive": percentiles(r["eligible_service_ms"] for r in group if r["eligible_service_ms"] > 0),
            "metrics_ms": {k: percentiles(r[k] for r in group) for k in group[0] if k.endswith("_ms")},
            "largest_eligible_cases": sorted((r for r in group if r["eligible_service_ms"] > 0),
                                             key=lambda r: -r["eligible_service_ms"])[:3],
            "top_ttft_cases": sorted(group, key=lambda r: -r["client_ttft_ms"])[:3]}
    return dict(rate=cfg["rate"], seed=cfg["seed"], requests=cfg["requests"], matched=sum(map(len, groups.values())),
                completed_with_request_id=len(clients), wire_chunks=len(work),
                prefill_policy=engine.get("prefill_policy", "mixed"),
                completion_queue_capacity=engine.get("p_send_done_queue_size", 2),
                long_compute_limit=engine.get("long_compute_chunk_tokens"),
                sha256={k: hashlib.sha256(v).hexdigest() for k, v in raw.items()}, groups=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    report = dict(method="One row per completed request with a timed final chunk and D commit. "
        "At its sender enqueue time, count already queued, not-yet-started nonfinal chunks of other "
        "original long prompts, preserving all same-request chunk ordering. Unfinished owner additionally "
        "requires its last P runner forward had not returned. Occupancy is observed sender pack/wait/send time. "
        "Network and D progress can change if reordered. Occupancy is not a measured latency improvement. "
        "In-flight work cannot be passed, send-done completion posting gaps are excluded.",
        runs={p.as_posix(): analyze(p) for p in a.directories})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
