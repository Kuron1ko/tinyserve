"""Compare V2.3 (D) with V2.2 (C) on paired fixed-arrival session returns.

python scripts/analyze_v2_return_timing.py dir01 dir23 --source closed/results.jsonl --output timing.json

Classify a turn once, using scheduled times and only earlier intervals of its
own session. These are offline, paired strata, not additional scheduling input.
The worker observes actual global submissions, which can have dispatch jitter.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import _cache, read_rows
from scripts.analyze_v2_return_metrics import outcomes
from scripts.compare_v2_fixed import build as fixed
from scripts.run_v2_matrix import next_attempt, read


def classify(rows, epsilon):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Expected a positive revisit epsilon in seconds")
    sessions = defaultdict(list)
    for r in rows:
        sessions[r["session_id"]].append(r)
    if not rows or any(len({r[k] for r in rows}) != len(rows) for k in ("index", "client_id", "request_id")):
        raise ValueError("Missing or duplicate request identity")
    result = {}
    for sid, group in sessions.items():
        times = []
        group.sort(key=lambda r: r["turn"])
        for i, r in enumerate(group):
            t = r["fixed_arrival_s"]
            if (not sid or r["turn"] != i or not 0 <= t < math.inf or t != r["planned_arrival_s"]
                    or i and (t <= times[-1] or r["depends_on"][:1] != [group[i-1]["client_id"]])):
                raise ValueError("Invalid session order, dependency or scheduled arrival")
            gap = t - times[-1] if i else None
            # Telescoping sum of the first i-1 intervals. Exclude this return.
            mu = (times[-1] - times[0]) / (i-1) if i >= 2 else None
            bucket = "initial" if i == 0 else "first_return"
            if mu is not None:
                bucket = "early" if gap < mu-epsilon else "late" if gap > mu+epsilon else "within"
            result[r["index"]] = dict(session_id=sid, turn=i, client_id=r["client_id"],
                                      fixed_arrival_s=t, interval_s=gap, prior_mean_s=mu, bucket=bucket)
            times.append(t)
    return result


def credits(rows, events, block):
    """Mirror analyze_v2._cache per request and reconcile with its totals."""
    clients = {r["request_id"]: r for r in rows}
    seen, progress, lookups, keys, submitted = defaultdict(set), {}, {}, {}, set()
    for e in events:
        kind, rid = e["kind"], e.get("rid")
        if kind == "request":
            r = clients[rid]
            if (rid in submitted or e["session"] != r["session_id"] or e["turn"] != r["turn"]
                    or e["client_id"] != r["client_id"] or e["block_size"] != block):
                raise ValueError("Global session metadata disagrees with client")
            submitted.add(rid)
        if e["role"] != "P" or rid not in clients:
            continue
        r = clients[rid]
        i, sid, length = r["index"], r["session_id"], r["prompt_tokens"]
        if kind == "cache_lookup" and e.get("reason", "demand") == "demand":
            if (i in keys or e["session"] != sid or len(e["keys"]) != length//block
                    or e["limit"] != (length-1)//block):
                raise ValueError("Invalid P lookup or session")
            keys[i] = tuple(e["keys"])
            limit, hits = e["limit"], len(e["levels"])
            possible = next((j for j in range(limit) if keys[i][j] not in seen[sid]), limit)
            if hits > limit or (not r["turn"] and possible):
                raise ValueError("Prefix exceeds valid history")
            progress[i] = hits*block
            lookups[i] = dict(reusable_pages=possible, hit_pages=hits, forward_tokens=0)
            seen[sid].update(keys[i][:hits])
        elif kind in ("prefill_step", "prefill_reuse"):
            start, stop = e["start"], e["start"] + e["tokens"]
            if e.get("recovery") or progress.get(i) != start or not start < stop <= length:
                raise ValueError("Invalid P progress")
            if kind == "prefill_reuse":
                if start % block or stop % block or stop >= length or lookups[i]["forward_tokens"]:
                    raise ValueError("Invalid late prefix")
                lookups[i]["hit_pages"] += e["tokens"]//block
            else:
                lookups[i]["forward_tokens"] += e["tokens"]
            progress[i] = stop
            seen[sid].update(keys[i][start//block:stop//block])
    if submitted != clients.keys():
        raise ValueError("Missing submission")
    planned = defaultdict(set)
    for r in sorted(rows, key=lambda r: r["turn"]):
        i, sid, length = r["index"], r["session_id"], r["prompt_tokens"]
        if progress.get(i) != length or not r["ok"]:
            raise ValueError("Incomplete request")
        prior = planned[sid]
        full = next((j for j, key in enumerate(keys[i]) if key not in prior), len(keys[i]))
        prior.update(keys[i])
        x = lookups[i]
        x["plan_pages"] = min(full, (length-1)//block)
        if (full != r["reusable_pages"] or x["reusable_pages"] > x["plan_pages"]
                or x["hit_pages"]*block + x["forward_tokens"] != length
                or not math.isclose(r["ttft_ms"], 1000*r["token_times_s"][0], abs_tol=1e-5)):
            raise ValueError("Plan, observed history or TTFT mismatch")
        x["saved_pages"] = min(x["hit_pages"], x["reusable_pages"])
        x["ttft_ms"] = r["ttft_ms"]
    base, revisit = _cache(events, clients, rows)
    totals = {k: sum(r[k] for r in lookups.values())*block for k in ("reusable_pages", "saved_pages", "hit_pages")}
    if (totals["reusable_pages"] != revisit["reusable_tokens"] or totals["saved_pages"] != revisit["saved_tokens"]
            or totals["reusable_pages"]-totals["saved_pages"] != revisit["recomputed_tokens"]
            or totals["hit_pages"] != base["l1_tokens"]+base["l2_tokens"]):
        raise ValueError("Session cache totals disagree with analyze_v2")
    return lookups, keys


def summarize(rounds, indices):
    """Sum pages over requests. Average latency per request, then pair rounds."""
    totals, diffs, by_index = {}, [], {}
    for v in ("C", "D"):
        rows = [trial["requests"][i][v] for trial in rounds.values() for i in indices]
        totals[v] = {k: sum(r[k] for r in rows) for k in
                     ("plan_pages", "reusable_pages", "saved_pages", "hit_pages", "forward_tokens", "slo_met")}
        totals[v]["ttft_mean_ms"] = fmean(r["ttft_ms"] for r in rows)
    for name, trial in rounds.items():
        rows = [trial["requests"][i] for i in indices]
        a, b = (fmean(r[v]["ttft_ms"] for r in rows) for v in ("C", "D"))
        diffs.append(dict(round=name, saved_pages=sum(r["D"]["saved_pages"]-r["C"]["saved_pages"] for r in rows),
                          met=sum(r["D"]["slo_met"]-r["C"]["slo_met"] for r in rows),
                          ttft_mean_ms=b-a, ttft_pct=100*(b/a-1) if a else None))
    for i in indices:
        rows = [r["requests"][i] for r in rounds.values()]
        by_index[i] = dict(index=i, saved_pages=sum(r["D"]["saved_pages"]-r["C"]["saved_pages"] for r in rows),
                           met=sum(r["D"]["slo_met"]-r["C"]["slo_met"] for r in rows),
                           ttft_mean_ms=fmean(r["D"]["ttft_ms"]-r["C"]["ttft_ms"] for r in rows))
    ranked = sorted(by_index.values(), key=lambda r: (r["saved_pages"], r["index"]))
    rates = [r["ttft_pct"] for r in diffs if r["ttft_pct"] is not None]
    losses = sorted((r for r in ranked if r["met"] < 0), key=lambda r: (r["met"], r["index"]))
    return dict(requests_per_round=len(indices), paired_requests=len(indices)*len(rounds), paired_rounds=len(diffs),
                met_delta=totals["D"]["slo_met"]-totals["C"]["slo_met"], most_slo_losses=losses[:5],
                totals=totals, saved_pages_delta=sum(x["saved_pages"] for x in diffs),
                ttft_mean_delta_ms=fmean(x["ttft_mean_ms"] for x in diffs),
                ttft_paired_pct=median(rates) if rates else None, ttft_faster_rounds=sum(x["ttft_mean_ms"]<0 for x in diffs),
                more_saved_rounds=sum(x["saved_pages"]>0 for x in diffs), round_deltas=diffs,
                most_lost=[r for r in ranked if r["saved_pages"] < 0][:5],
                most_gained=[r for r in reversed(ranked) if r["saved_pages"] > 0][:5])


def build(roots, source):
    if not source or read(source.with_suffix(".summary.json"))["config"].get("fixed_arrivals"):
        raise ValueError("Expected a closed-loop source")
    report = fixed(roots, source)
    if not report["source_checked"]:
        raise ValueError("Missing schedule verification")
    common, rounds = {}, {}
    for name, spec in sorted(report["rounds"].items()):
        requests = {}
        for v in ("C", "D"):
            path, ok = next_attempt(Path(spec["root"])/name/"s0"/v, True)
            expected = report["runs"][name][v]
            if not ok or expected["d_preemptions"]:
                raise ValueError("Expected completed trials without retraction")
            rows = list(read_rows(path/"results.jsonl"))
            summary = read(path/"results.summary.json")
            if common.setdefault("slo", summary["slo"]) != summary["slo"]:
                raise ValueError("Different service targets")
            outcomes(rows, summary)
            events = read_rows(path/"events.jsonl")
            cfg = next(events)["config"]
            block, eps = cfg["block_size"], cfg["revisit_epsilon"]
            timing = classify(rows, eps)
            obs, keys = credits(rows, list(events), block)
            for row in rows:
                obs[row["index"]]["slo_met"] = int(row["slo_met"])
            if (common.setdefault("timing", timing) != timing or common.setdefault("keys", keys) != keys
                    or common.setdefault("params", (block, eps)) != (block, eps)):
                raise ValueError("Changed input keys, session, arrival or settings across paired trials")
            if (sum(x["forward_tokens"] for x in obs.values()) != expected["p_forward_tokens"]
                    or not math.isclose(fmean(x["ttft_ms"] for x in obs.values()), expected["ttft_mean_ms"], abs_tol=1e-5)):
                raise ValueError("Forward tokens or TTFT disagree with fixed report")
            for i, x in obs.items():
                requests.setdefault(i, dict(bucket=timing[i]["bucket"]))[v] = x
        rounds[name] = dict(devices=spec["devices"], requests=requests)
    groups = defaultdict(list)
    for i, rec in sorted(common["timing"].items()):
        groups[rec["bucket"]].append(i)
    return dict(plan_sha256=report["plan_sha256"], source_plan_sha256=report["source_plan_sha256"],
                block_size=block, epsilon_s=eps, schedule=common["timing"], rounds=rounds,
                groups={k: summarize(rounds, ids) for k, ids in groups.items()},
                note="D minus C. Page counts are totals, TTFT means are per request. plan_pages is the "
                     "fixed session ceiling. reusable_pages counts known same-session pages at P lookup. "
                     "saved_pages credits their actual reuse. hit_pages includes cross-session hits. "
                     "First returns have no previous interval. Early/late use fixed gaps outside prior mean ± epsilon.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for key, row in report["groups"].items():
        print(f"{key} n={row['paired_requests']} saved pages {row['saved_pages_delta']:+d}, "
              f"TTFT per request {row['ttft_mean_delta_ms']:+.2f} ms")


if __name__ == "__main__":
    main()
