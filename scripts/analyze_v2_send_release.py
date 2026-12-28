r"""Audit P send receipts and release windows for a five-version fixed replay.

python scripts/analyze_v2_send_release.py dir01 dir23 --source closed/results.jsonl \
    --output release.json

The TTFT stages are additive. The separate send and release windows overlap
one another and the TTFT stages. Never add them to each other or to TTFT.
A transfer event is observed by the P controller after dequeuing a receipt.
It does not timestamp physical DMA completion or measure queue residence.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from pd.agentic_metrics import quantiles
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_first_token import mean, split, tail
from scripts.compare_v2_fixed import build as fixed
from scripts.compare_v2_latency import DEFAULT
from scripts.run_v2_matrix import next_attempt


WINDOWS = ("first_transferring_to_commit_ms", "commit_to_done_ms",
           "commit_to_last_transfer_positive_ms")
FORWARDS = "new_p_forwards"
NOTE = ("Times in ms. TTFT p99 components interpolate the same two requests. "
        "Windows overlap each other and TTFT and cannot be added. P transfer is receipt observation, "
        "not DMA completion. Full D hits have no transfer samples. D sends commit_ack before logging "
        "commit, so commit_to_done is signed. Count distinct P batch start_s strictly between D commit "
        "and P done per request. The same batch can fall in several request windows. "
        "Version means and quantiles average nonempty rounds equally. Counts sum across rounds.")


def window(row, events, starts):
    rid = row["request_id"]
    single = ("request", "lookup", "grant", "commit", "first", "done")
    if any(len(events[k]) != 1 for k in single) or not events["prefill"]:
        raise ValueError(f"Missing or duplicate request markers for {rid}")
    grant = events["grant"][0]
    commit, done = (events[k][0]["time"] for k in ("commit", "done"))
    prompt = row["prompt_tokens"]
    matched = grant["matched"]
    if (not 0 <= matched <= prompt or grant["time"] > commit or
            commit > events["first"][0]["time"] or done < events["prefill"][-1]["time"]):
        raise ValueError(f"Invalid grant or commit timeline for {rid}")

    sent, receipts, received = (events[k] for k in ("transferring", "transfer", "received_chunk"))
    seq = list(range(len(sent)))
    if (any([e["chunk_seq"] for e in group] != seq for group in (sent, receipts, received))
            or bool(sent) != (matched < prompt)):
        raise ValueError(f"Missing, duplicate or unexpected chunk for {rid}")
    first = late = None
    if sent:
        previous = matched
        for send, receipt, receive in zip(sent, receipts, received):
            if (not grant["time"] <= send["time"] <= receipt["time"] <= done
                    or send["time"] > commit or receive["time"] > commit
                    or not previous < receive["received_tokens"] <= prompt):
                raise ValueError(f"Invalid chunk chronology or extent for {rid}")
            previous = receive["received_tokens"]
        if previous != prompt:
            raise ValueError(f"Incomplete D prompt for {rid}")
        first = 1000 * (commit - min(e["time"] for e in sent))
        late = 1000 * max(0., max(e["time"] for e in receipts) - commit)
    return dict(index=row["index"], request_id=rid, chunks=len(sent),
                first_transferring_to_commit_ms=first, commit_to_done_ms=1000*(done-commit),
                commit_to_last_transfer_positive_ms=late,
                new_p_forwards=max(0, bisect_left(starts, done) - bisect_right(starts, commit)))


def distribution(values, *, forwards=False):
    xs = [x for x in values if x is not None]
    stats = quantiles(xs)
    stats["mean"] = fmean(xs) if xs else None
    if forwards:
        stats.update(total=sum(xs), positive_requests=sum(x > 0 for x in xs))
    else:
        stats["over_100ms"] = sum(x > 100 for x in xs)
    return stats


def analyze(rows, events):
    groups = {r["request_id"]: defaultdict(list) for r in rows}
    if not groups or len(groups) != len(rows):
        raise ValueError("Empty replay or duplicate request ID")
    markers = {("global", "request"): "request", ("P", "cache_lookup"): "lookup",
               ("P", "prefill_step"): "prefill", ("P", "prefill_reuse"): "reuse",
               ("D", "reserve_decision"): "grant", ("D", "token"): "first",
               ("D", "commit"): "commit", ("P", "done"): "done",
               ("P", "transferring"): "transferring", ("P", "transfer"): "transfer",
               ("D", "received_chunk"): "received_chunk"}
    stages, batches = [], set()
    for e in events:
        kind = e["kind"]
        label = markers.get((e.get("role"), e["state"] if kind == "state" else kind))
        if not label or (label == "first" and e["index"] != 0):
            continue
        rid = e["rid"]
        if rid not in groups or not math.isfinite(e["time"]):
            raise ValueError(f"Unknown request or invalid event time for {rid}")
        groups[rid][label].append(e)
        if label == "prefill":
            if not math.isfinite(e["start_s"]) or e["start_s"] > e["time"]:
                raise ValueError(f"Invalid P forward clock for {rid}")
            batches.add(e["start_s"])
        if label in ("request", "lookup", "prefill", "reuse", "grant", "first"):
            stages.append(e)

    starts = sorted(batches)
    details = [window(row, groups[row["request_id"]], starts) for row in rows]
    ttft = split(rows, stages)
    indices, p99 = tail(ttft)
    windows = {k: distribution((r[k] for r in details), forwards=k == FORWARDS)
               for k in (*WINDOWS, FORWARDS)}
    return dict(requests=len(rows), no_transfer=sum(not r["chunks"] for r in details),
                done_before_commit=sum(r["commit_to_done_ms"] < 0 for r in details),
                ttft_mean=mean(list(ttft.values())), ttft_p99=p99, tail_indices=indices,
                windows=windows, details=details)


def summarize(runs):
    result = {key: sum(r[key] for r in runs) for key in ("requests", "no_transfer", "done_before_commit")}
    result.update({key: mean([r[key] for r in runs]) for key in ("ttft_mean", "ttft_p99")})
    result["windows"] = {}
    for key in (*WINDOWS, FORWARDS):
        rows = [r["windows"][key] for r in runs]
        active = [r for r in rows if r["samples"]]
        agg = dict(nonempty_rounds=len(active))
        for field in rows[0]:
            if field in ("mean", "p50", "p95", "p99"):
                agg[field] = fmean(r[field] for r in active) if active else None
            else:
                agg[field] = sum(r[field] for r in rows)
        result["windows"][key] = agg
    return result


def build(roots, source):
    report = fixed(roots, source)
    rounds, settings = {}, set()
    for name, spec in sorted(report["rounds"].items()):
        rounds[name] = dict(devices=spec["devices"])
        for v in DEFAULT:
            folder, ok = next_attempt(Path(spec["root"]) / name / "s0" / v, True)
            expected = report["runs"][name][v]
            if not ok or expected["d_preemptions"]:
                raise ValueError("Expected completed fixed replays without retraction")
            events = read_rows(folder / "events.jsonl")
            cfg = next(events)["config"]
            settings.add((cfg.get("p_send_done_queue_size", 2), cfg.get("p_send_done_batch", 2)))
            result = analyze(list(read_rows(folder / "results.jsonl")), events)
            if (result["requests"] != expected["requests"] or any(
                    not math.isclose(result[k]["ttft"], expected[k+"_ms"], abs_tol=1e-5)
                    for k in ("ttft_mean", "ttft_p99"))):
                raise ValueError(f"Request count or TTFT differs from client in {folder}")
            rounds[name][v] = result
    if len(settings) != 1:
        raise ValueError("Receipt queue or drain limit changed between trials")
    size, batch = settings.pop()
    versions = {v: summarize([r[v] for r in rounds.values()]) for v in DEFAULT}
    return dict(plan_sha256=report["plan_sha256"], source_plan_sha256=report["source_plan_sha256"],
                p_send_done_queue_size=size, p_send_done_batch=batch, rounds=rounds,
                versions=versions, note=NOTE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=2, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = build(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"P receipt queue {report['p_send_done_queue_size']}, drain {report['p_send_done_batch']}")
    for v, row in report["versions"].items():
        release = row["windows"]["commit_to_done_ms"]
        print(f"{v} TTFT mean/p99 {row['ttft_mean']['ttft']:.2f}/{row['ttft_p99']['ttft']:.2f} ms, "
              f"commit to done mean {release['mean']:.2f} ms, >100 ms {release['over_100ms']}/{release['samples']}")


if __name__ == "__main__":
    main()
