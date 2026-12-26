"""Client-side timing, frozen calibration SLOs and pair-wise replay checks."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from analyze_lengths import summarize_lengths


def quantiles(values):
    # bench_pd.percentile's linear interpolation, with a single sort for all quantiles.
    ordered = sorted(values)
    result = {"samples": len(ordered)}
    for p in (50, 95, 99):
        value = None
        if ordered:
            position = (len(ordered) - 1) * p / 100
            low = int(position)
            value = ordered[low] + (ordered[math.ceil(position)] - ordered[low]) * (position - low)
        result[f"p{p}"] = value
    return result


def intervals_ms(row):
    times = row["token_times_s"]
    return [(t1 - t0) * 1000 for t0, t1 in zip(times, times[1:])]


def set_outcome(row, slo):
    gaps = intervals_ms(row)
    row.update(ttft_ms=row["token_times_s"][0] * 1000 if row["token_times_s"] else None,
               max_gap_ms=max(gaps, default=None), ttft_limit_ms=None,
               max_gap_limit_ms=None, slo_met=None)
    if slo is not None:
        row.update(ttft_limit_ms=slo["ttft_ms"][row["length_group"]],
                   max_gap_limit_ms=slo["max_gap_ms"])
        row["slo_met"] = (row["ok"] and row["ttft_ms"] <= row["ttft_limit_ms"]
                          and (not gaps or row["max_gap_ms"] <= row["max_gap_limit_ms"]))


def calibrate(rows, short_max_tokens, meta, plan_sha256):
    if meta["split"] != "calibration":
        raise ValueError("Fit SLOs on calibration roots only")
    ttft = {group: quantiles(r["ttft_ms"] for r in rows if r["ok"] and r["length_group"] == group)
            for group in ("short", "long")}
    gap = quantiles(r["max_gap_ms"] for r in rows if r["ok"] and r["max_gap_ms"] is not None)
    if not all(group["samples"] for group in [*ttft.values(), gap]):
        raise ValueError("SLO calibration requires both input groups and a successful multi-token output")
    return {"short_max_tokens": short_max_tokens, "ttft_ms": {k: v["p95"] for k, v in ttft.items()},
            "max_gap_ms": gap["p95"], "observations": {"ttft_ms": ttft, "max_gap_ms": gap},
            "calibration_plan_sha256": plan_sha256, "calibration_data_sha256": meta["data_sha256"],
            "tokenizer_vocab_sha256": meta["tokenizer_vocab_sha256"]}


def load_slo(path, meta):
    slo = json.loads(Path(path).read_bytes())
    values = [slo["ttft_ms"]["short"], slo["ttft_ms"]["long"], slo["max_gap_ms"]]
    if (any(not math.isfinite(v) or v < 0 for v in values)
            or slo["tokenizer_vocab_sha256"] != meta["tokenizer_vocab_sha256"]
            or type(slo["short_max_tokens"]) is not int or slo["short_max_tokens"] < 1):
        raise ValueError("Invalid SLO or tokenizer changed")
    return slo


def timing(rows):
    successful = [r for r in rows if r["ok"]]
    gaps = [intervals_ms(r) for r in successful]
    pooled = quantiles(gap for series in gaps for gap in series)
    maxima = quantiles(max(series) for series in gaps if series)
    first_gap = quantiles(series[0] for series in gaps if series)
    return {
        "requests": len(rows), "succeeded": len(successful), "failed": len(rows) - len(successful),
        "success_rate": len(successful) / len(rows) if rows else None,
        "failure_rate": (len(rows) - len(successful)) / len(rows) if rows else None,
        "ttft_ms": quantiles(r["token_times_s"][0] * 1000 for r in successful),
        "itl_ms": pooled, "measured_intervals": pooled["samples"],
        "max_gap_ms": maxima, "max_gap_ms_p99": maxima["p99"],
        "first_to_second_token_ms": first_gap, "first_to_second_token_ms_p99": first_gap["p99"],
    }


def summarize_group(rows, duration_s, slo):
    result = timing(rows)
    met = sum(r["slo_met"] is True for r in rows) if slo else None
    sends = [r["actual_send_s"] for r in rows]
    span = max(sends) - min(sends) if sends else 0
    lengths = summarize_lengths(rows)
    lengths.pop("input_length_counts")
    result.update(
        lengths=lengths, partial_output_tokens=lengths["failed"]["total_received_output_tokens"],
        failures_by_reason=dict(Counter(r["failure_kind"] for r in rows if not r["ok"])),
        client_dispatch_lag_ms_p99=quantiles(r["dispatch_lag_s"] * 1000 for r in rows)["p99"],
        actual_arrival_rps=(len(sends) - 1) / span if span else None,
        simultaneous_arrival=len(sends) > 1 and not span,
        completion_rps=result["succeeded"] / duration_s if rows else None,
        output_tokens_per_s=lengths["succeeded"]["total_received_output_tokens"] / duration_s if rows else None,
        slo_met=met, slo_rate=met / len(rows) if slo and rows else None,
        goodput_rps=met / duration_s if slo and rows else None,
    )
    return result


def summarize(rows, duration_s, slo):
    roots = defaultdict(list)
    for row in rows:
        roots[row["root_id"]].append(row["ok"])
    complete = sum(all(values) for values in roots.values())
    result = summarize_group(rows, duration_s, slo)
    groups = {name: [r for r in rows if r["length_group"] == name] for name in ("short", "long")}
    groups.update(first=[r for r in rows if r["turn"] == 0],
                  continuation=[r for r in rows if r["turn"] > 0])
    result.update(duration_s=duration_s, sessions=len(roots), complete_sessions=complete,
                  session_success_rate=complete / len(roots) if roots else None,
                  groups={name: summarize_group(group, duration_s, slo) for name, group in groups.items()})
    return result


def paired(baseline, candidate):
    """Align runs by stable client ID. Inputs are paths to client results.jsonl."""
    pairs = []
    for path in map(Path, (baseline, candidate)):
        report = json.loads(path.with_suffix(".summary.json").read_bytes())
        with path.open(encoding="utf-8") as stream:
            data = [json.loads(line) for line in stream]
        by_id = {r["client_id"]: r for r in data}
        if len(by_id) != len(data) or len(by_id) != report["requests"] or not report["plan_complete"]:
            raise ValueError(f"Missing or duplicated requests: {path}")
        pairs.append((by_id, report))
    (left, a), (right, b) = pairs
    if (a["plan_sha256"] != b["plan_sha256"] or a["slo"] != b["slo"]
            or left.keys() != right.keys()):
        raise ValueError("Cannot compare different replay plans or SLOs")
    fields = ("session_id", "turn", "input_sha256", "requested_output_tokens")
    if any(left[key][k] != right[key][k] for key in left for k in fields):
        raise ValueError("Mismatched request content")
    common = [key for key in left if left[key]["ok"] and right[key]["ok"]]
    return {"common_successes": len(common),
            "output_mismatches": [k for k in common if left[k]["output_sha256"] != right[k]["output_sha256"]],
            "baseline": timing([left[k] for k in common]), "candidate": timing([right[k] for k in common])}
