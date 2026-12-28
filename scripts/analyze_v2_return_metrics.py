"""Audit V2.2 (C) vs V2.3 (D) on two fixed-arrival matrices.

python scripts/analyze_v2_return_metrics.py dir01 dir23 --source closed/results.jsonl --output returns.json

Summary c/d are equal-round means. paired_pct is the median of D/C changes
with nonzero denominators. Pooled rates use summed counts. Rates are fractions.
Continuation TTFT is in ms. Goodput uses full replay wall time even for returns.
L1/L2 eviction rates pool workers, with P1/P2/D1/D2 reported separately.
P density counts all confirmed P demand hits, including shared prefixes, per
idle GiB-second on the corresponding P tier. Completed prefetch hits count as
L1. A tier's observed density does not establish its independent causal gain.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import set_outcome
from scripts import analyze_v2 as metrics
from scripts.compare_v2_fixed import build as fixed
from scripts.run_v2_matrix import next_attempt, read


WINDOW_S = 5.
LAYERS = ("L1", "L2", "P1", "P2", "D1", "D2")


def check_idle(events, start, end, before, after):
    """Reconstruct occupancy from page-count transitions and verify endpoints."""
    totals, counts, last, evictions = Counter(), Counter(), {}, Counter()
    for e in events:
        if e["kind"] not in ("cache_idle", "cache_evict"):
            continue
        role, level = e["role"], e["level"]
        key = role + str(level)
        if e["kind"] == "cache_evict":
            evictions[key] += 1
            continue
        now, pages, size = e["time"], e["pages"], e["page_bytes"]
        if (pages < 0 or abs(pages - counts[key]) != 1 or size != before[role]["cache"]["kv_page_bytes"]
                or not last.get(key, start) <= now <= end):
            raise ValueError(f"Inconsistent idle page stream for {key}")
        totals[key] += counts[key] * size * (now - last.get(key, start))
        counts[key], last[key] = pages, now
    for role in ("P", "D"):
        initial, final = before[role]["cache"], after[role]["cache"]
        size = initial["kv_page_bytes"]
        for level, layer in (("1", "gpu"), ("2", "cpu")):
            key, field = role + level, f"kv_{layer}_idle"
            drops = f"kv_l{level}_evictions"
            if (initial[field] or counts[key] != final[field] or not size == final["kv_page_bytes"] > 0
                    or evictions[key] != final[drops] - initial[drops]):
                raise ValueError(f"Idle page or eviction counters disagree for {key}")
            totals[key] += counts[key] * size * (end - last.get(key, start))
    return {k: v / metrics.GIB for k, v in totals.items()}


def outcomes(rows, summary):
    """Recheck the per-request objectives, including the maximum token gap."""
    counts = Counter(met=0, ttft_only=0, gap_only=0, both=0, cont_met=0)
    if not summary["slo"] or summary["duration_s"] <= 0:
        raise ValueError("Expected calibrated SLOs and a positive duration")
    for r in rows:
        checked = dict(r)
        set_outcome(checked, summary["slo"])
        if not r["ok"] or any(checked[k] != r[k] for k in ("slo_met", "ttft_ms", "max_gap_ms",
                                                          "ttft_limit_ms", "max_gap_limit_ms")):
            raise ValueError("Incomplete replay or mismatched SLO outcome")
        slow = r["ttft_ms"] > r["ttft_limit_ms"]
        gap = (r["max_gap_ms"] or 0.) > r["max_gap_limit_ms"]
        outcome = "met" if r["slo_met"] else "both" if slow and gap else "ttft_only" if slow else "gap_only"
        counts[outcome] += 1
        counts["cont_met"] += int(r["turn"] > 0 and r["slo_met"])
    if (counts["met"] != summary["slo_met"] or summary["succeeded"] != len(rows)
            or summary["success_rate"] != 1
            or not math.isclose(counts["met"]/summary["duration_s"], summary["goodput_rps"])):
        raise ValueError("Client completion counts or goodput disagree")
    return counts


def audit(folder, expected):
    rows = list(metrics.read_rows(folder / "results.jsonl"))
    events, clients, start, end = metrics._bind(metrics.read_rows(folder / "events.jsonl"), rows)
    summary = read(folder / "results.summary.json")
    if not len(rows) == len(clients) == expected["requests"] or summary["duration_s"] != expected["duration_s"]:
        raise ValueError(f"Incomplete fixed trial in {folder}")
    counts = outcomes(rows, summary)
    base, rev = metrics._cache(events, clients, rows)
    cont = rev["continuation"]
    if (not cont["requests"] or base["lookups"] != len(rows)
            or rev["saved_tokens"] + rev["recomputed_tokens"] != rev["reusable_tokens"]):
        raise ValueError(f"Missing returns or inconsistent prefix accounting in {folder}")
    occupied = check_idle(events, start, end,
                          read(folder / "before_metrics.json")["workers"],
                          read(folder / "after_metrics.json")["workers"])
    data = metrics._evictions(events, end, WINDOW_S, base)
    result = dict(requests=len(rows), success_rate=summary["success_rate"], success=summary["succeeded"],
                  continuations=cont["requests"], cont_success_rate=cont["success_rate"],
                  cont_success=cont["succeeded"], goodput_rps=summary["goodput_rps"],
                  cont_goodput_rps=counts["cont_met"]/summary["duration_s"], **counts,
                  eligible=rev["reusable_tokens"], saved=rev["saved_tokens"], saved_l1=rev["saved_l1_tokens"],
                  recomputed=rev["recomputed_tokens"], reusable_hit_rate=rev["hit_rate"], l1_rate=rev["l1_hit_rate"],
                  duration_s=summary["duration_s"], measured_s=end-start,
                  cont_ttft_mean=cont["ttft_ms"]["mean"], cont_ttft_p99=cont["ttft_ms"]["p99"])
    for layer, stats in data["layers"].items():
        groups = {role+layer[-1]: record for role, record in stats["by_worker"].items()}
        groups[layer] = stats
        for group, rec in groups.items():
            for key in ("observed", "wrong", "censored", "wrong_eviction_rate"):
                result[f"{group}_{key}"] = rec[key]
        for role in ("P", "D"):
            size = occupied[role+layer[-1]]
            if not math.isclose(size, stats[role.lower()+"_idle_gib_s"]):
                raise ValueError(f"Inconsistent idle occupancy in {folder}")
            result[f"{role}{layer[-1]}_idle_gib_s"] = size
        result[layer+"_tokens"] = base[layer.lower()+"_tokens"]
        result[layer+"_density"] = stats["p_saved_tokens_per_gib_s"]
    return result


def pool(runs):
    """Sum counts and occupancy before forming ratios. Never pool TTFT percentiles."""
    totals = {k: sum(x[k] for x in runs) for k in runs[0]
              if not k.endswith(("_rate", "_rps", "_density", "_mean", "_p99"))}
    ratios = dict(success_rate=("success", "requests"), cont_success_rate=("cont_success", "continuations"),
                  reusable_hit_rate=("saved", "eligible"), l1_rate=("saved_l1", "eligible"),
                  goodput_rps=("met", "duration_s"), cont_goodput_rps=("cont_met", "duration_s"),
                  L1_density=("L1_tokens", "P1_idle_gib_s"), L2_density=("L2_tokens", "P2_idle_gib_s"))
    for group in LAYERS:
        ratios[group+"_wrong_eviction_rate"] = (group+"_wrong", group+"_observed")
    for name, (numerator, denominator) in ratios.items():
        totals[name] = metrics.ratio(totals[numerator], totals[denominator])
    return totals


def paired(rounds, key):
    pairs = [(r["C"][key], r["D"][key]) for r in rounds.values()]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    rates = [100*(y/x-1) for x, y in pairs if x]
    return dict(n=len(pairs), c=fmean(x for x, y in pairs) if pairs else None,
                d=fmean(y for x, y in pairs) if pairs else None,
                paired_pct=median(rates) if rates else None, valid_pct=len(rates),
                up=sum(x < y for x, y in pairs), down=sum(x > y for x, y in pairs))


def build(roots, source):
    if not source or read(source.with_suffix(".summary.json"))["config"].get("fixed_arrivals"):
        raise ValueError("Expected a closed-loop source")
    if any(read(root / "matrix.json").get("audit_send_done") for root in roots):
        raise ValueError("Send completion diagnostics cannot be used for return metrics")
    report = fixed(roots, source)
    if not report["source_checked"]:
        raise ValueError("Missing schedule verification")
    rounds = {}
    for name, spec in sorted(report["rounds"].items()):
        rounds[name] = {}
        for v in ("C", "D"):
            path, ok = next_attempt(Path(spec["root"])/name/"s0"/v, True)
            expected = report["runs"][name][v]
            if not ok or expected["d_preemptions"]:
                raise ValueError("Expected completed trials without retraction")
            rounds[name][v] = audit(path, expected)
    return dict(plan_sha256=report["plan_sha256"], source_plan_sha256=report["source_plan_sha256"],
                window_s=WINDOW_S, summary={key: paired(rounds, key) for key in rounds["fixed01"]["C"]},
                pooled={v: pool([trial[v] for trial in rounds.values()]) for v in ("C", "D")},
                rounds=rounds, note=__doc__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for key in ("reusable_hit_rate", "recomputed", "L1_wrong_eviction_rate", "L2_wrong_eviction_rate",
                "cont_ttft_mean", "cont_ttft_p99", "goodput_rps", "success_rate", "L1_density", "L2_density"):
        stat = result["summary"][key]
        print(key, "C/D means", stat["c"], stat["d"], "paired %", stat["paired_pct"])


if __name__ == "__main__":
    main()
