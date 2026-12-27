"""Create and inspect consecutive fixed-seed V2.1 A/A rounds on a single warm service."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean, median, stdev
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import _cache, distribution, read_rows
from scripts.analyze_v2_backpressure import request_waits, summarize, transitions
from scripts.audit_v2_runs import audit_round
from scripts.compare_v2_latency import load
from scripts.run_v2_matrix import jobs, read


def repeat_config(matrix, count=10, seed=0, suite="gpu"):
    chosen = [s for s in matrix["suites"] if s["name"] == suite]
    if len(chosen) != 1 or count < 2 or "B" not in chosen[0]["variants"] or seed not in chosen[0]["seeds"]:
        raise ValueError("Select a V2.1 matrix suite and seed and at least two rounds")
    repetitions = [dict(chosen[0], name=f"aa{i:02d}", seeds=[seed], variants=["B"])
                   for i in range(1, count + 1)]
    return dict(matrix, suites=repetitions)


def stats(values):
    avg = fmean(values)
    sd = stdev(values)
    return dict(min=min(values), max=max(values), mean=avg, median=median(values),
                sample_sd=sd, cv_pct=100 * sd / avg if avg else None)


def differences(values):
    # No independence assumption. Each run participates in several pairs.
    if min(values) <= 0:
        raise ValueError("Positive times required")
    delta = [100 * (b / a - 1) for a, b in combinations(values, 2)]
    return dict(chronological_count=len(delta), low_pct=min(delta), high_pct=max(delta),
                median_abs_pct=median(map(abs, delta)),
                consecutive_pct=[100 * (b / a - 1) for a, b in zip(values, values[1:])],
                max_over_min_pct=100 * (max(values) / min(values) - 1))


def check_empty(before, cfg):
    if before["variant"] != "B" or before["inflight_requests"] or before["directory"]["entries"]:
        raise ValueError("Expected V2.1 with no inflight requests or directory entries")
    for role in ("P", "D"):
        worker = before["workers"][role]
        cache = worker["cache"]
        if (worker["requests"] or worker.get("pending_kv_bytes") or worker.get("paused")
                or cache["kv_gpu_available"] != cfg["gpu_pages_" + role.lower()]
                or cache["kv_host_free"] != cfg["cpu_pages"]
                or any(cache[k] for k in ("kv_refs", "kv_gpu_idle", "kv_host_history", "kv_pending",
                                         "kv_io", "kv_host_claimed", "kv_l1_hits", "kv_l2_hits"))):
            raise ValueError(f"Dirty {role} state at the start of a round")


def measure(folder, cfg, rows, samples=None):
    events = read_rows(folder / "events.jsonl")
    header = next(events)
    if header["kind"] != "config" or header["config"] != cfg:
        raise ValueError("Trace configuration differs from reset")
    events = list(events)
    edges = transitions(events, cfg["pending_kv_bytes"], cfg["resume_kv_bytes"])
    gates = summarize([edges])
    if any(gates[k]["unfinished"] for k in ("admission", "forward")):
        raise ValueError("Unclosed backpressure interval")
    steps = {}
    times = request_waits(events, rows, edges, steps=steps)
    base, _ = _cache(events, {r["request_id"]: r for r in rows}, rows)
    n = sum(r["prompt_tokens"] for r in rows)
    saved = base["l1_tokens"] + base["l2_tokens"]
    computed = sum(sum(v) for v in steps.values())
    grants = [e for e in events if e["kind"] == "reserve_decision" and e["role"] == "D"]
    if (len(grants) != len(rows) or base["without_lookup"] or base["prompt_tokens"] != n
            or saved + computed != n):
        raise ValueError("Expected one effective P lookup and D grant per request with no recompute")
    after = read(folder / "after_metrics.json")
    for role, hits in (("P", saved), ("D", sum(g["matched"] for g in grants))):
        cache = after["workers"][role]["cache"]
        if (cache["kv_l1_hits"] + cache["kv_l2_hits"]) * cfg["block_size"] != hits:
            raise ValueError(f"{role} hit counters do not match the trace")
    if samples is not None:
        actual = {r["request_id"]: 0 for r in rows}
        for e in events:
            if e["kind"] == "prefill_step" and e["role"] == "P":
                actual[e["rid"]] += e["tokens"]
        matched = {g["rid"]: g["matched"] for g in grants}
        for r in rows:
            key = r["client_id"]
            samples.setdefault(key, []).append(dict(turn=r["turn"], send_s=r["actual_send_s"],
                prefill_tokens=actual[r["request_id"]], matched_d_tokens=matched[r["request_id"]],
                output=r["output_sha256"], **times[key]))
    stages = {k: fmean(t[k] for t in times.values()) for k in
              ("admission_ms", "admitted_to_prefill_end_ms", "prefill_end_to_first_ms",
               "admission_paused_ms", "forward_paused_ms", "staging_ms")}
    ttft = distribution(t["client_ttft_ms"] for t in times.values())
    blocked = sum(bool(t["admission_paused_ms"] or t["forward_paused_ms"]) for t in times.values())
    return dict(overlap_requests=blocked, ttft_p50_ms=ttft["p50"], ttft_p95_ms=ttft["p95"], input_tokens=n,
                prefill_tokens=computed, p_hit_pct=100 * saved / n,
                d_hit_pct=100 * sum(g["matched"] for g in grants) / n,
                cpu_grants=sum(g["layer"] == "cpu" for g in grants),
                **{gate + "_pause_" + field: gates[gate][field] for gate in ("admission", "forward")
                   for field in ("count", "total_ms")}, **stages)


def spread(samples, first_turn):
    chosen = [series for series in samples.values() if (series[0]["turn"] == 0) == first_turn]
    if not chosen:
        return {"requests": 0}
    def spans(key):
        return [max(values) - min(values) for values in ([s[key] for s in seq] for seq in chosen)]
    sends = spans("send_s")
    return dict(requests=len(chosen), median_send_span_ms=1000 * median(sends),
                max_send_span_ms=1000 * max(sends), median_ttft_span_ms=median(spans("client_ttft_ms")),
                varying_prefill=sum(bool(d) for d in spans("prefill_tokens")),
                varying_d_hits=sum(bool(d) for d in spans("matched_d_tokens")),
                varying_outputs=sum(len({s["output"] for s in seq}) > 1 for seq in chosen))


def report(root):
    matrix = read(root / "matrix.json")
    suites = matrix["suites"]
    if len(suites) < 2 or len(suites[0]["seeds"]) != 1 or suites[0]["variants"] != ["B"]:
        raise ValueError("Need multiple V2.1 suites with one identical seed")
    if any(dict(s, name="") != dict(suites[0], name="") for s in suites):
        raise ValueError("Suite settings must differ only by name")
    commands = list((root / "servers").glob("*/command.json"))
    if len(commands) != 1:
        raise ValueError("Use one service for all rounds")
    result = []
    samples = {}
    signature = None
    previous_end = 0
    for job in jobs(matrix):
        run, _ = load(root, job, {})
        folder = root / run["directory"]
        state = read(folder / "run.json")
        reset = read(folder / "reset.json")
        cfg = reset["config"]
        if (reset["generation"] != len(result) + 1 or state["start_unix_ns"] <= previous_end
                or folder.name != "attempt_001" or run["success_rate"] != 1):
            raise ValueError(f"Expected a clean consecutive round in {folder}")
        previous_end = state["end_unix_ns"]
        before = read(folder / "before_metrics.json")
        check_empty(before, cfg)
        pids = tuple(before["workers"][role]["pid"] for role in ("P", "D"))
        counts, errors = audit_round(folder)
        if errors:
            raise ValueError(f"Audit failed in {folder}: {errors[:2]}")
        clients = list(read_rows(folder / "results.jsonl"))
        data = sorted((r["client_id"], r["input_sha256"], r["requested_output_tokens"]) for r in clients)
        current = (run["plan_sha256"], cfg, data, pids)
        if signature is not None and signature != current:
            raise ValueError(f"Plan, effective settings, workers or inputs changed in {folder}")
        signature = current
        if bool(matrix.get("fixed_arrivals") or job["options"].get("fixed_arrivals")) != bool(counts["fixed_arrivals"]):
            raise ValueError(f"Arrival mode differs from matrix in {folder}")
        result.append(dict(round=job["suite"], **run, output_tokens=counts["verified_tokens"],
                           overlapping_dependencies=counts["overlapping_dependencies"],
                           out_of_order_sends=counts["out_of_order_sends"],
                           dispatch_lag_ms=distribution(1000*r["dispatch_lag_s"] for r in clients),
                           **measure(folder, cfg, clients, samples)))

    keys = ("ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "p_hit_pct", "d_hit_pct",
            "prefill_tokens", "admission_pause_total_ms", "forward_pause_total_ms", "cpu_grants",
            "admission_ms", "admitted_to_prefill_end_ms", "prefill_end_to_first_ms",
            "admission_paused_ms", "forward_paused_ms", "staging_ms", "output_tokens_per_s")
    return dict(seed=suites[0]["seeds"][0], devices=read(commands[0])["devices"], rounds=result,
                first_turn=spread(samples, True), later_turns=spread(samples, False),
                summary={k: stats([r[k] for r in result]) for k in keys},
                ttft_mean_differences=differences([r["ttft_mean_ms"] for r in result]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    plan = modes.add_parser("plan")
    plan.add_argument("matrix", type=Path)
    plan.add_argument("--count", type=int, default=10)
    plan.add_argument("--seed", type=int, default=0)
    plan.add_argument("--suite", default="gpu")
    plan.add_argument("--fixed-arrivals", help="Freeze due times from this closed-loop results.jsonl")
    plan.add_argument("--output", type=Path, required=True)
    inspect = modes.add_parser("report")
    inspect.add_argument("root", type=Path)
    inspect.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.mode == "plan":
        obj = repeat_config(read(args.matrix), args.count, args.seed, args.suite)
        if args.fixed_arrivals:
            obj["fixed_arrivals"] = args.fixed_arrivals
    else:
        obj = report(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
