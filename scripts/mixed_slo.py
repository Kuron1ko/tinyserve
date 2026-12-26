"""Measure request-level TTFT and worst adjacent-token-gap SLO attainment on frozen XSum replays."""
import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import statistics

from bench_prefill_policies import SHORT_LIMIT, WORKLOAD, XSUM_SHA256, checked_workload, save
from summarize_mixed_study import digest, jsonl, load, read_cell, require, suite


def score(rows, thresholds, rate, elapsed):
    short_limit, long_limit, gap_limit = thresholds
    fixed = len(rows)/rate
    result = {}
    for group in ("all", "short", "long"):
        bucket = [r for r in rows if group == "all" or (r["prompt_tokens"] <= SHORT_LIMIT) == (group == "short")]
        success = met = 0
        for row in bucket:
            if not row["ok"]:
                continue
            success += 1
            times = row["token_times_s"]
            ttft = times[0] * 1000
            # A one-token successful response has no adjacent gap to violate.
            max_gap = max(((b-a)*1000 for a,b in zip(times, times[1:])), default=0.0)
            limit = short_limit if row["prompt_tokens"] <= SHORT_LIMIT else long_limit
            met += ttft <= limit and max_gap <= gap_limit
        n = len(bucket)
        result[group] = dict(requests=n, succeeded=success, met=met, success_rate=success/n if n else None,
                             attainment=met/n if n else None, goodput_fixed_window_rps=met/fixed,
                             goodput_wall_rps=met/elapsed)
    return result


def summarize_seeds(cells):
    result = {}
    for group in ("all", "short", "long"):
        values = [r["groups"][group] for r in cells]
        out = {key:sum(v[key] for v in values) for key in ("requests","succeeded","met")}
        for key in ("success_rate", "attainment", "goodput_fixed_window_rps", "goodput_wall_rps"):
            samples = [v[key] for v in values]
            out[key+"_median"] = statistics.median(samples) if all(v is not None for v in samples) else None
        result[group] = out
    return result


def discover(inputs):
    manifests = set()
    wanted = set()
    for path in inputs:
        path = path.resolve()
        if path.is_dir():
            manifests.update(path.rglob("manifest.json"))
        else:
            audit = load(path)
            require(not audit["invalid"], f"Upstream audit has invalid cells: {path}")
            wanted.update(Path(r["path"]).resolve() for r in audit["by_run"] if r["kind"] == "formal")
    selected = {}
    for f in sorted(manifests):
        m=load(f)
        if m.get("kind") != "formal" or "seeds" not in m:
            continue
        modes = m.get("policies", [m.get("policy")])
        for seed, name in itertools.product(m["seeds"], modes):
            selected[f.parent / f"seed{seed}" / name] = m
    for folder in wanted:
        selected[folder]=load(folder.parents[1] / "manifest.json")
    return sorted(selected.items())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+", help="Formal study roots, cell collections, or local mixed-study audit JSONs")
    p.add_argument("--workload", type=Path, help="Local JSONL; an input audit supplies its original path and pinned hash")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--grid", action="store_true", help="All 8 fixed choices: short 200/300, long 350/500, gap 50/100 (ms)")
    p.add_argument("--short-ttft-ms", type=float)
    p.add_argument("--long-ttft-ms", type=float)
    p.add_argument("--max-gap-ms", type=float)
    p.add_argument("--per-seed", action="store_true", help="Include individual seed results in addition to medians")
    args=p.parse_args()
    supplied=(args.short_ttft_ms,args.long_ttft_ms,args.max_gap_ms)
    if args.grid and any(v is not None for v in supplied):
        p.error("Choose the preset grid or one explicit operating point")
    if any(v is not None and (not math.isfinite(v) or v <= 0) for v in supplied):
        p.error("SLO limits must be finite and positive")
    points = list(itertools.product((200,300),(350,500),(50,100))) if args.grid else [
        tuple(d if v is None else v for v,d in zip(supplied,(300,500,100)))]
    audits = [load(path) for path in args.inputs if path.is_file()]
    hashes = {a.get("workload_sha256", XSUM_SHA256) for a in audits}
    require(len(hashes) <= 1, "Pass separate audits for different workloads")
    workload_sha = next(iter(hashes), XSUM_SHA256)
    source = args.workload or Path(next((a["workload"] for a in audits if "workload" in a), WORKLOAD))
    data = checked_workload(source, workload_sha)
    expected=[(r["source_id"],r["input_tokens"],r["output_tokens"])
              for r in (json.loads(line) for line in data.splitlines() if line.strip())]
    grouped=defaultdict(dict)
    paired_arrivals = {}
    for folder, manifest in discover(args.inputs):
        code=digest({k:v for k,v in manifest["code_sha256"].items() if not k.startswith("scripts/")})
        run,_ = read_cell(folder,manifest,expected,code,workload_sha)
        require(run["audit"]["resources_restored"],f"Resources not restored after {folder}")
        series=suite(folder.parents[1])
        match=(series,code,run["rate"],run["count"],run["seed"])
        require(paired_arrivals.setdefault(match,run["arrivals_sha256"])==run["arrivals_sha256"], "Mismatched arrival schedule")
        config=json.dumps(run["settings"],sort_keys=True)
        rows=jsonl(folder / "results.jsonl")
        elapsed=load(folder / "results.summary.json")["duration_s"]
        require(math.isfinite(elapsed) and elapsed>0,"Invalid measured duration")
        for point in points:
            key=(series,code,run["rate"],run["count"],config,point)
            require(run["seed"] not in grouped[key],f"Duplicate configuration and seed in {folder}")
            grouped[key][run["seed"]]=dict(seed=run["seed"],fixed_window_s=len(rows)/run["rate"],wall_s=elapsed,
                planned_last_arrival_s=rows[-1]["planned_arrival_s"],groups=score(rows,point,run["rate"],elapsed))
    require(grouped,"No formal completed cells found")
    sections=[]
    for (series,code,rate,n,config,point), seeds in sorted(grouped.items()):
        ordered=[seeds[s] for s in sorted(seeds)]
        section=dict(suite=series,runtime_code=code,rate=rate,requests_per_seed=n,fixed_window_s=n/rate,
                     settings=json.loads(config),seeds=sorted(seeds),thresholds_ms=dict(zip(
                         ("short_ttft","long_ttft","max_adjacent_gap"),point)),groups=summarize_seeds(ordered))
        if args.per_seed:
            section["by_seed"]=ordered
        sections.append(section)
    report=dict(workload_sha256=workload_sha,short_max_input_tokens=SHORT_LIMIT,
        semantics=dict(attainment="Met / all offered requests, including every failure as a miss. Both request TTFT "
                       "and maximum adjacent output-token gap must be within the inclusive limits.",
                       fixed_window="For a run of N requests offered at target rate R, use N/R seconds for all groups "
                       "and policies. Met/(N/R) is the contribution of these arrivals to SLO goodput, counted even "
                       "if completion occurs during drain. This is not a measured saturation rate.",
                       wall="Met / benchmark duration, from start of replay until all streams finish, including drain.",
                       aggregation="Counts sum across seeds, fractions and rates are medians of per-seed values.",
                       thresholds="Illustrative fixed targets in milliseconds, not an application SLA."),
        configurations=sections)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    save(args.output,report)
    print(f"Wrote {len(sections)} configuration/threshold summaries to {args.output}")


if __name__ == "__main__":
    main()
