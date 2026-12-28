"""Rebuild the 32/2 main, revisit and expansion comparisons from raw runs.

Report every adjacent pair on its own workload, with both the paired median
change and the change in the ten round means. No cross-workload best-of.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2_return_metrics import outcomes
from scripts.analyze_v2 import read_rows
from scripts.compare_v2_fixed import build as fixed, DEFAULT, CORE
from scripts.compare_v2_latency import aggregate
from scripts.run_v2_matrix import jobs, location, next_attempt, read
from scripts.v2_fixed_growth import report as growth_report


PLANS = {
    "main": "b99ac58c86fcd1615200b5cbece9dde38de6acf0424d442fbcfacc25801822b6",
    "visit": "611f0a566f34e648e39e82d3fb4f2620f26bebf83227beb36b77620f0a5ec1d7",
}


def signature(settings, growth=False):
    cfg = dict(settings)
    cfg.pop("variant")
    # Before the batch option, P unconditionally polled at most two receipts.
    cfg.setdefault("p_send_done_batch", 2)
    if (cfg["p_send_done_queue_size"], cfg["p_send_done_batch"]) != (32, 2):
        raise ValueError("Expected 32 notification slots, two receipts per tick")
    reserve = (cfg.pop("headroom_tokens"), cfg.pop("efloor_blocks"))
    pages = cfg.pop("gpu_pages_d")
    if growth:
        if reserve != (0, 0) or pages <= 0:
            raise ValueError("Wrong expansion settings")
    elif (pages, reserve) != (96, (256, 2)):
        raise ValueError("Changed D budget in ordinary replay")
    return cfg


def beyond_five(pct):
    return pct > 5 and not math.isclose(pct, 5., rel_tol=1e-12)


def compare(runs, left, right):
    if len(runs) != 10:
        raise ValueError("Expected ten matched rounds")
    table = {}
    for key in CORE:
        pairs = {n: (r[left][key], r[right][key]) for n, r in runs.items()}
        if not all(x and x > 0 and math.isfinite(x) for pair in pairs.values() for x in pair):
            raise ValueError("Expected positive complete latency and throughput samples")
        row = aggregate(key, pairs)
        a, b = [fmean(v[i] for v in pairs.values()) for i in (0, 1)]
        sign = 1 if key == "output_tokens_per_s" else -1
        change = row["paired_pct"]
        avg = 100*(b/a-1)
        table[key] = dict(before=a, after=b, paired_pct=change, mean_pct=avg,
                          improved=row["improved"], by_round=row["seed_pct"],
                          stable=beyond_five(sign*change) and row["improved"] >= 8,
                          regression=beyond_five(-sign*change), mean_regression=beyond_five(-sign*avg))
    return table


def expansion_cases(samples):
    """Find whose deadline changed even when the pooled ITL P99 barely moves."""
    result = []
    for (cohort, index), versions in sorted(samples.items()):
        if set(versions) != {"B", "C"} or any(len(rows) != 10 for rows in versions.values()):
            raise ValueError("Missing expansion cases")
        identity = {(r["input_sha256"], r["input_tokens"], r["requested_output_tokens"])
                    for rows in versions.values() for r in rows}
        if len(identity) != 1:
            raise ValueError("Unpaired expansion prompts")
        _, prompt, target = identity.pop()
        row = dict(cohort=cohort, index=index, prompt=prompt, target=target)
        for version, rows in versions.items():
            row[version] = dict(met=sum(r["slo_met"] for r in rows),
                                mean_ttft_ms=fmean(r["ttft_ms"] for r in rows),
                                mean_max_gap_ms=fmean(r["max_gap_ms"] for r in rows))
        result.append(row)
    return result


def summarize(matrices, sources, frozen):
    settings, result = {}, {}
    for name, roots in matrices.items():
        growth = name == "growth"
        if growth:
            report = growth_report(roots, frozen, decode_tiles=True, decode_qkv=True,
                                   p_send_done_queue_size=32)
            runs = report["groups"]["all"]["runs"]
            versions = ["B", "C"]
        else:
            report = fixed(roots, sources[name])
            if report["plan_sha256"] != PLANS[name] or not report["source_checked"]:
                raise ValueError("Unexpected fixed arrival trace")
            runs, versions = report["runs"], DEFAULT
        met, seconds = {}, {}
        samples = defaultdict(lambda: defaultdict(list))
        for root in roots:
            matrix = read(root/"matrix.json")
            server, = (root/"servers").glob("*/command.json")
            if "pd_server.py" not in read(server)["command"]:
                raise ValueError("Cannot include instrumented trials")
            for job in jobs(matrix):
                folder, ok = next_attempt(location(root, job), True)
                if not ok:
                    raise ValueError("Missing run")
                cfg = read(folder/"reset.json")["config"]
                base = signature(cfg, growth)
                if settings.setdefault("service", base) != base:
                    raise ValueError("Non-policy service features differ between profiles")
                summary = read(folder/"results.summary.json")
                if settings.setdefault("slo", summary["slo"]) != summary["slo"]:
                    raise ValueError("Different SLOs")
                rows = list(read_rows(folder/"results.jsonl"))
                hits = outcomes(rows, summary)["met"]
                v = cfg["variant"]
                if growth:
                    cohort = job["suite"].split("_", 1)[1]
                    for r in rows:
                        samples[cohort, r["index"]][v].append(r)
                met[v] = met.get(v, 0) + hits
                seconds[v] = seconds.get(v, 0.) + summary["duration_s"]
        result[name] = dict(plan=report["plan_sha256"],
                            goodput={v: dict(met=met[v], rps=met[v]/seconds[v]) for v in versions},
                            pairs={a+"->"+b: compare(runs, a, b) for a, b in zip(versions, versions[1:])})
        if growth:
            result[name]["cases"] = expansion_cases(samples)
    return dict(**settings, profiles=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for group in (*PLANS, "growth"):
        cli.add_argument("--"+group, type=Path, nargs=2, required=True)
        if group in PLANS:
            cli.add_argument("--"+group+"-source", type=Path, required=True)
    cli.add_argument("--frozen", type=Path, default=Path("artifacts/frozen"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    data = summarize({k: getattr(args, k) for k in (*PLANS, "growth")},
                     {k: getattr(args, k+"_source") for k in PLANS}, args.frozen)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for name, profile in data["profiles"].items():
        for pair, table in profile["pairs"].items():
            print(name, pair, {flag: [k for k, r in table.items() if r[flag]]
                               for flag in ("stable", "regression", "mean_regression")})
