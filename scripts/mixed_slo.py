"""Score a bench_pd.py result using explicit input length and latency thresholds."""
import argparse
import json
import math
from pathlib import Path
import statistics


def score(rows, thresholds, rate, elapsed, *, short_max_tokens):
    short_limit, long_limit, gap_limit = thresholds
    fixed = len(rows)/rate
    result = {}
    for group in ("all", "short", "long"):
        bucket = [r for r in rows if group == "all" or (r["prompt_tokens"] <= short_max_tokens) == (group == "short")]
        success = met = 0
        for row in bucket:
            if not row["ok"]:
                continue
            success += 1
            times = row["token_times_s"]
            ttft = times[0] * 1000
            # A one-token successful response has no adjacent gap to violate.
            max_gap = max(((b-a)*1000 for a,b in zip(times, times[1:])), default=0.0)
            limit = short_limit if row["prompt_tokens"] <= short_max_tokens else long_limit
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Request JSONL with its matching .summary.json")
    parser.add_argument("--short-max-tokens", required=True, type=int)
    parser.add_argument("--short-ttft-ms", required=True, type=float)
    parser.add_argument("--long-ttft-ms", required=True, type=float)
    parser.add_argument("--max-gap-ms", required=True, type=float)
    args = parser.parse_args()
    limits = (args.short_ttft_ms, args.long_ttft_ms, args.max_gap_ms)
    if args.short_max_tokens <= 0 or any(not math.isfinite(x) or x <= 0 for x in limits):
        parser.error("Input cutoff and latency limits must be finite and positive")
    summary = json.loads(args.results.with_suffix(".summary.json").read_bytes())
    with args.results.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or len(rows) != summary["requests"] or sum(row["ok"] for row in rows) != summary["succeeded"]:
        parser.error("Request counts do not match the run summary")
    rate, elapsed = summary["config"]["rate"], summary["duration_s"]
    if not all(math.isfinite(x) and x > 0 for x in (rate, elapsed)):
        parser.error("Expected a positive request rate and run duration")
    groups = score(rows, limits, rate, elapsed, short_max_tokens=args.short_max_tokens)
    print(json.dumps({
        "short_max_input_tokens": args.short_max_tokens,
        "thresholds_ms": dict(zip(("short_ttft", "long_ttft", "max_adjacent_gap"), limits)),
        "duration_s": elapsed,
        "groups": groups,
    }, indent=2))


if __name__ == "__main__":
    main()
