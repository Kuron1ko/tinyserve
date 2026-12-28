r"""Compare adjacent versions within each completed v2_series.py matrix.

python scripts/compare_v2_latency.py artifacts/lab/limited --suites gpu cpu \
    --versions A B0 B C D --output artifacts/latency.json

Times are in ms. Latencies use successful requests shared by each pair.
Throughput counts all successful output tokens over the entire replay.
Percentages are signed (after / before - 1) * 100, computed seed by seed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import quantiles
from scripts.run_v2_matrix import check_launch_settings, check_run, jobs, location, next_attempt, read, shared_settings


DEFAULT = ("A", "B0", "B", "C", "D")
HIGHER = ("output_tokens_per_s", "success_rate")
METRICS = (*HIGHER, *(f"{name}_{stat}_ms" for name in ("ttft", "itl", "tpot")
                      for stat in ("mean", "p99")))


def latency(times):
    # Pool ITL over gaps. TPOT gives each multi-token request one observation.
    series = list(times)
    samples = {
        "ttft": [t[0] * 1000 for t in series],
        "itl": [(b - a) * 1000 for t in series for a, b in zip(t, t[1:])],
        "tpot": [(t[-1] - t[0]) * 1000 / (len(t) - 1) for t in series if len(t) > 1],
    }
    metrics = {}
    for key, values in samples.items():
        metrics[key + "_samples"] = len(values)
        metrics[key + "_mean_ms"] = fmean(values) if values else None
        metrics[key + "_p99_ms"] = quantiles(values)["p99"]
    return metrics


def load(root, job, align):
    folder, done = next_attempt(location(root, job), True)
    if not done:
        raise ValueError(f"No completed attempt in {folder.parent}")
    state = read(folder / "run.json")
    reset = read(folder / "reset.json")
    cfg = reset["config"]
    check_launch_settings(read(root / "matrix.json"), cfg, job["reset"])
    settings = shared_settings(cfg, align, job["suite"])
    if (any(state[k] != v for k, v in job.items()) or reset["status"] != "ok"
            or any(cfg[k] != v for k, v in job["reset"].items())
            or align.setdefault(("settings", job["suite"]), settings) != settings):
        raise ValueError(f"Matrix or effective server settings differ in {folder}")
    report = check_run(folder, job, align)
    duration = report["duration_s"]
    with (folder / "results.jsonl").open("rb") as stream:
        rows = [json.loads(line) for line in stream]
    times = {r["client_id"]: r["token_times_s"] for r in rows if r["ok"]}
    if (not rows or not math.isfinite(duration) or duration <= 0
            or len({r["client_id"] for r in rows}) != len(rows)
            or report["succeeded"] != len(times) or report["failed"] != len(rows) - len(times)
            or report.get("unsent_or_unconfirmed") or report["config"]["seed"] != job["seed"]
            or any(state[k] != report[k] for k in ("plan_sha256", "duration_s", "requests", "failed"))):
        raise ValueError(f"Inconsistent replay in {folder}")
    for row in rows:
        t = row["token_times_s"]
        if row["ok"] and (not t or len(t) != row["requested_output_tokens"]
                          or any(x < 0 or not math.isfinite(x) for x in t)
                          or any(b < a for a, b in zip(t, t[1:]))):
            raise ValueError(f"Invalid token times for {row['client_id']} in {folder}")
    tokens = sum(map(len, times.values()))
    return dict(directory=folder.relative_to(root).as_posix(), plan_sha256=report["plan_sha256"],
                duration_s=duration, requests=len(rows), succeeded=len(times),
                success_rate=len(times) / len(rows), output_tokens_per_s=tokens / duration,
                **latency(times.values())), times


def aggregate(key, pairs):
    valid = {s: (a, b) for s, (a, b) in pairs.items() if a is not None and b is not None}
    rates = {s: 100 * (b / a - 1) for s, (a, b) in valid.items() if a}
    sign = 1 if key in HIGHER else -1
    return dict(n=len(valid), n_pct=len(rates),
                before=median(a for a, b in valid.values()) if valid else None,
                after=median(b for a, b in valid.values()) if valid else None,
                paired_pct=median(rates.values()) if rates else None,
                improved=sum(sign * (b - a) > 0 for a, b in valid.values()),
                seed_pct=rates)


def compare(runs, times, a, b):
    pairs, common = {}, {}
    for seed, group in runs.items():
        left, right = times[seed][a], times[seed][b]
        shared = left.keys() & right.keys()
        common[seed] = len(shared)
        x, y = group[a], group[b]
        if left.keys() != right.keys():
            x = {**x, **latency(left[i] for i in shared)}
            y = {**y, **latency(right[i] for i in shared)}
        pairs[seed] = (x, y)
    return dict(common_successes=common, metrics={
        k: aggregate(k, {s: (x[k], y[k]) for s, (x, y) in pairs.items()}) for k in METRICS
    })


def build(roots, versions=None, suites=None, seeds=None, *, merge_seeds=False):
    result, grouped, align = {}, {}, {}
    if merge_seeds and seeds:
        raise ValueError("Use all seeds when merging disjoint matrices")
    for root in roots:
        config = read(root / "matrix.json")
        schedule = {(j["suite"], j["seed"], j["variant"]): j for j in jobs(config)}
        for suite in config["suites"]:
            name = suite["name"]
            if suites and name not in suites:
                continue
            if name in grouped and not merge_seeds:
                raise ValueError(f"Duplicate suite {name}, report these matrices separately")
            order = versions or [v for v in DEFAULT if v in suite["variants"]] or suite["variants"]
            selected = seeds or suite.get("seeds", [0])
            if (len(set(order)) != len(order) or len(set(selected)) != len(selected)
                    or set(order) - set(suite["variants"]) or set(selected) - set(suite.get("seeds", [0]))):
                raise ValueError(f"Unknown or repeated version or seed in {name}")
            runs, times, sources, first_order = grouped.setdefault(name, ({}, {}, {}, order))
            if first_order != order or runs.keys() & set(selected):
                raise ValueError(f"Version order changed or duplicate seed in {name}")
            if merge_seeds:
                conditions = {k: v for k, v in {**config, **suite}.items()
                              if k not in ("url", "suites", "variants", "seeds")}
                if align.setdefault(("design", name), conditions) != conditions:
                    raise ValueError(f"Workload design changed between roots for {name}")
            for seed in selected:
                sources[seed] = str(root)
                runs[seed], times[seed] = {}, {}
                for v in order:
                    runs[seed][v], times[seed][v] = load(root, schedule[name, seed, v], align)
    for name, (runs, times, sources, order) in grouped.items():
        pairs = {f"{a}->{b}": compare(runs, times, a, b) for a, b in zip(order, order[1:])}
        source = dict(roots_by_seed=sources) if merge_seeds else dict(root=next(iter(sources.values())))
        result[name] = dict(**source, versions=order, runs=runs, pairs=pairs)
    if not result or set(suites or []) - result.keys():
        raise ValueError("Missing requested suite")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+", help="Directories containing matrix.json")
    parser.add_argument("--versions", nargs="+", help="Ordered versions, default A B0 B C D when present")
    parser.add_argument("--suites", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--merge-seeds", action="store_true",
                        help="Pool disjoint seeds across roots. A pair must stay within one root.")
    parser.add_argument("--output", type=Path, help="JSON with per-seed measurements and paired changes")
    args = parser.parse_args(argv)
    result = build(args.roots, args.versions, args.suites, args.seeds, merge_seeds=args.merge_seeds)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, suite in result.items():
        if not suite["pairs"]:
            print(f"{name} has no pairs ({', '.join(suite['versions'])})")
        for pair, comparison in suite["pairs"].items():
            print(f"{name} {pair}    before   after   paired %   improved")
            for k, row in comparison["metrics"].items():
                values = [f"{row[x]:8.3f}" if row[x] is not None else "       -" for x in
                          ("before", "after", "paired_pct")]
                print(f"{k:20}", *values, f"  {row['improved']}/{row['n']}")


if __name__ == "__main__":
    main()
