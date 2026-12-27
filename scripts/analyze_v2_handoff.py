"""Measure D queue depth at first token and split client ITL by token position.

python scripts/analyze_v2_handoff.py artifacts/opt/out/dual01 artifacts/opt/out/dual23 --versions B0

Reads complete, reset-bounded V2 runs. No server or GPU required.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import distribution
from scripts.analyze_v2_intervals import analyze as intervals
from scripts.compare_v2_latency import load
from scripts.run_v2_matrix import jobs, read


LIMITS = {"half_chunk": .5, "one_chunk": 1, "two_chunks": 2}
NOTES = {
    "depth": "Submitted batches without a first surviving D decode_step at emission of token 0. "
             "This is controller depth, not GPU busy time. Serial logs use submission order.",
    "prior_ms": "Time from token 0 to the last already pending batch's first step, clipped to the gap. "
                "Remaining D time is not isolated kernel time. Submit delay may overlap prior_ms.",
    "tail": "Client ITL strictly greater than its run's all-gap client P99. Pooled counts retain "
            "these labels. Pooled percentiles use every gap; run medians give each replay equal weight.",
    "snapshot": "Count actual lookahead submissions with any reserved GPU request with positive "
                "remaining prompt tokens <= threshold, using only matched or last received_tokens then known. "
                "Depth-two matches refer to that request at the last submission before token 0. "
                "These are historical counts, not predicted savings or GPU readiness.",
    "exceptions": "CPU staging, missing reservation details and retraction before token 1 are separated "
                  "from GPU matches. Only multi-token requests contribute a first interval.",
}


def analyze(events, clients, chunk_tokens, seed=0):
    """Reconstruct queue state in D event order, preserving ties in timestamps."""
    if type(chunk_tokens) is not int or chunk_tokens <= 0:
        raise ValueError("Expected positive prefill_chunk_tokens")
    events = list(events)
    gaps = intervals(events, clients, seed)
    threshold = distribution(r["client_ms"] for r in gaps)["p99"]
    pending, finished = deque(), {}
    placement, reserved, first = {}, {}, {}
    last, snapshot, submitted = None, {}, {}
    counts = Counter(requests=len(clients))
    for event in events:
        if event.get("role") != "D":
            continue
        kind, rid = event["kind"], event.get("rid")
        if kind == "reserve_decision":
            placement[rid] = ("cpu" if event.get("cpu_pages") else event.get("layer", "unknown"),
                              event.get("matched"))
        elif kind == "state":
            state = event["state"]
            if state == "reserved":
                layer, hit = placement.get(rid, ("unknown", None))
                if layer == "gpu":
                    reserved[rid] = event.get("matched", hit)
                    n = reserved[rid]
                    if n is not None and not 0 <= n <= clients[rid]["prompt_tokens"]:
                        raise ValueError("Reserved prefix outside prompt")
            elif state == "received_chunk" and rid in reserved:
                progress = event["received_tokens"]
                if progress < (reserved[rid] or 0) or progress > clients[rid]["prompt_tokens"]:
                    raise ValueError("Inconsistent received_tokens")
                reserved[rid] = progress
            elif state in ("commit", "done", "cancelled", "failed", "wait_promote"):
                reserved.pop(rid, None)
        elif kind == "decode_batch":
            counts["batches"] += 1
            last = event.get("batch_id", counts["batches"])
            if event.get("lookahead", False) != bool(pending):
                raise ValueError("Inconsistent lookahead depth or missing completion")
            if len(pending) >= 2:
                raise ValueError("More than two D batches in flight")
            pending.append(last)
            submitted[last] = event["time"]
            counts[f"submitted_depth_{len(pending)}"] += 1
            snapshot = {i: clients[i]["prompt_tokens"] - n for i, n in reserved.items() if n is not None}
            if event.get("lookahead"):
                counts["lookahead"] += 1
                for key, limit in LIMITS.items():
                    counts[key] += any(0 < n <= limit * chunk_tokens for n in snapshot.values())
        elif kind == "decode_step":
            number = event.get("batch_id", last)
            if number not in finished:
                if not pending or pending.popleft() != number:
                    raise ValueError("Out-of-order D batch completion")
                finished[number] = event["time"]
        elif kind == "token" and event["index"] == 0:
            layer = placement.get(rid, ("unknown", None))[0]
            first[clients[rid]["client_id"]] = dict(
                depth=len(pending), prior_batch=pending[-1] if pending else None,
                last_batch=last, path=layer, remaining_at_last_submit=snapshot.get(rid),
                chunk_tokens=chunk_tokens)
    if pending:
        raise ValueError("D batch without a completion")

    rows = []
    for g in gaps:
        row = {k: g[k] for k in ("client_id", "client_ms", "d_ms", "client_delta_ms",
                                  "first_to_second", "token_index", "batch_id", "preemptions")}
        row["tail"] = row["client_ms"] > threshold
        if row["first_to_second"]:
            row.update(first[row["client_id"]])
            if row["preemptions"]:
                row["path"] = "retraction"
            a, b = g["d_start_s"], g["d_end_s"]
            prior = row["prior_batch"]
            end = finished[prior] if prior is not None else a
            row["prior_ms"] = (min(b, end)-a)*1000
            row["remaining_d_ms"] = row["d_ms"] - row["prior_ms"]
            submit = submitted.get(row["batch_id"])
            row["submit_ms"] = (submit-a)*1000 if submit is not None else None
        rows.append(row)
    return counts, rows


def summarize(counts, rows):
    first = [r for r in rows if r["first_to_second"]]
    later = [r for r in rows if not r["first_to_second"]]
    tail = [r for r in rows if r["tail"]]

    def describe(group, detail=False):
        names = ["client_ms", "d_ms", "client_delta_ms"]
        if detail:
            names.extend(("prior_ms", "remaining_d_ms", "submit_ms"))
        return dict(gaps=len(group), tail=sum(r["tail"] for r in group),
                    preempted=sum(bool(r["preemptions"]) for r in group),
                    **{k: distribution(r[k] for r in group) for k in names})

    depths = {}
    for depth in sorted({r["depth"] for r in first}):
        selected = [r for r in first if r["depth"] == depth]
        depths[depth] = dict(all=describe(selected, True),
                             tail=describe([r for r in selected if r["tail"]], True),
                             paths=dict(Counter(r["path"] for r in selected)))
    snapshots = {}
    for name, limit in LIMITS.items():
        matched = [r for r in first if r["depth"] == 2 and r["path"] == "gpu"
                   and r["remaining_at_last_submit"] is not None
                   and 0 < r["remaining_at_last_submit"] <= limit*r["chunk_tokens"]]
        snapshots[name] = dict(lookahead_batches=counts[name], depth_two_first=len(matched),
                               depth_two_first_tail=sum(r["tail"] for r in matched))
    return dict(requests=counts["requests"], single_token=counts["requests"]-len(first),
                batches=counts["batches"], lookahead_batches=counts["lookahead"],
                submission_depth={k.removeprefix("submitted_depth_"): v for k, v in counts.items()
                                  if k.startswith("submitted_depth_")},
                all=describe(rows), first=describe(first, True), later=describe(later),
                tail=describe(tail), first_depth=depths, snapshots=snapshots,
                first_paths=dict(Counter(r["path"] for r in first)))


def build(roots, versions=None, suites=None, seeds=None):
    groups = defaultdict(list)
    seen = set()
    for root in roots:
        config = read(root / "matrix.json")
        align = {}
        for job in jobs(config):
            name, seed, version = job["suite"], job["seed"], job["variant"]
            if ((suites and name not in suites) or (versions and version not in versions)
                    or (seeds and seed not in seeds)):
                continue
            run, _ = load(root, job, align)
            directory = root / run["directory"]
            if directory.resolve() in seen or run["success_rate"] != 1:
                raise ValueError(f"Require unique, successful runs: {directory}")
            seen.add(directory.resolve())
            cfg = read(directory / "reset.json")["config"]
            with (directory / "results.jsonl").open("rb") as f:
                clients = {r["request_id"]: r for r in map(json.loads, f)}
            if len(clients) != run["requests"] or not all(clients):
                raise ValueError(f"Bad request IDs in {directory}")
            with (directory / "events.jsonl").open("rb") as f:
                events = [e for e in map(json.loads, f) if e.get("role") == "D"]
            counts, rows = analyze(events, clients, cfg["prefill_chunk_tokens"], seed)
            if len(rows) != run["itl_samples"]:
                raise ValueError(f"Gap count mismatch in {directory}")
            # Suite names can encode a seed. Pool only identical runtime and workload settings.
            options = {k: v for k, v in job["options"].items()
                       if k not in ("name", "variants", "seeds", "settings")}
            settings = {k: v for k, v in cfg.items() if k != "devices"}
            design = dict(config=settings, workload=read(directory/"results.summary.json")["workload"],
                          options=options)
            info = dict(directory=str(directory), suite=name, seed=seed, version=version,
                        plan_sha256=run["plan_sha256"])
            groups[json.dumps(design, sort_keys=True)].append((info, counts, rows))
    if not groups:
        raise ValueError("No matching runs")
    result = []
    for design, parts in groups.items():
        total, pooled, runs = Counter(), [], []
        for info, counts, rows in parts:
            total.update(counts)
            pooled.extend(rows)
            runs.append(dict(**info, summary=summarize(counts, rows),
                             first_intervals=[r for r in rows if r["first_to_second"]],
                             later_tail=[r for r in rows if r["tail"] and not r["first_to_second"]]))
        medians = {}
        for segment in ("all", "first", "later"):
            values = [r["summary"][segment]["client_ms"]["p99"] for r in runs]
            valid = [p for p in values if p is not None]
            medians[segment] = median(valid) if valid else None
        result.append(dict(design=json.loads(design), runs=runs, pooled=summarize(total, pooled),
                           median_run_client_p99_ms=medians))
    return dict(notes=NOTES, groups=result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--versions", nargs="+")
    parser.add_argument("--suites", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path, help="New JSON file. Default is stdout.")
    args = parser.parse_args(argv)
    report = build(args.roots, args.versions, args.suites, args.seeds)
    body = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(body+"\n")
    else:
        print(body)


if __name__ == "__main__":
    main()
