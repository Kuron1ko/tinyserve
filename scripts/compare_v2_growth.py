"""Pool B/C expansion trials by seed over two shared and three disjoint suites.

python scripts/compare_v2_growth.py hold23 confirm01 confirm23 --output growth.json
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import token_digest
from scripts.analyze_v2 import _stalls, distribution, read_rows
from scripts.compare_v2_latency import METRICS, aggregate, build, latency
from scripts.run_v2_matrix import read, shared_settings


COUNTS = ("preemptions", "writeback_pages", "pauses", "preempted_requests",
          "protected_requests", "repeated_requests", "repeat_pauses", "no_progress_resumes")


def replay(root, run, name, signatures):
    folder = root / run["directory"]
    rows = list(read_rows(folder / "results.jsonl"))
    summary = read(folder / "results.summary.json")
    plan = read(folder / "results.plan.json")
    config = read(folder / "reset.json")["config"]
    records = read_rows(folder / "events.jsonl")
    ids = {r["client_id"]: r["prompt_tokens"] for r in rows}
    if (run["requests"] != run["succeeded"] or next(records, {}).get("config") != config
            or ids != {r["client_id"]: r["prompt_tokens"] for r in plan["entries"]}):
        raise ValueError(f"Incomplete or inconsistent trial in {folder}")
    signature = (summary["workload"], summary["slo"], shared_settings(config, signatures, name),
                 sorted((r["client_id"], r["input_sha256"], r["prompt_tokens"], r["requested_output_tokens"])
                        for r in rows))
    if signatures.setdefault(name, signature) != signature:
        raise ValueError(f"Changed workload, SLO or server settings in {folder}")

    tokens, stalls, done = defaultdict(list), [], []
    for event in records:
        if event.get("role") != "D":
            continue
        if event["kind"] == "token":
            stream = tokens[event["rid"]]
            if len(stream) != event["index"]:
                raise ValueError(f"Missing or duplicate token in {folder}")
            stream.append(event["token_id"])
        elif event["kind"] == "stall":
            stalls.append(event)
        elif event["kind"] == "preempt_done":
            done.append(event)
    if tokens.keys() != {r["request_id"] for r in rows} or len(tokens) != len(rows) or any(
            len(tokens[r["request_id"]]) != r["requested_output_tokens"]
            or token_digest(tokens[r["request_id"]]) != r["output_sha256"]
            or tokens[r["request_id"]] != r.get("output_token_ids", tokens[r["request_id"]]) for r in rows):
        raise ValueError(f"Client/server output mismatch in {folder}")
    stats = _stalls(stalls, len(rows), max((e["time"] for e in stalls), default=0))
    pauses = Counter(e["rid"] for e in stalls if e["stall_event"] == "pause")
    if (stats["unfinished_stalls"] or stats["unfinished_resumes"] or pauses.keys() - tokens.keys()
            or pauses != Counter(rid for e in done for rid in e["victims"])):
        raise ValueError(f"Unconfirmed preemption or unfinished pause in {folder}")
    counts = dict(stats, preemptions=len(done), writeback_pages=sum(e["writeback_pages"] for e in done),
                  repeat_pauses=sum(pauses.values()) - len(pauses))
    return dict(duration_s=run["duration_s"], times=[r["token_times_s"] for r in rows],
                outputs={r["client_id"]: r["output_sha256"] for r in rows},
                stalls=[e["stall_ms"] for e in stalls if e["stall_event"] == "progress"],
                counts={k: counts[k] for k in COUNTS})


def pool(parts):
    times = [t for p in parts for t in p["times"]]
    duration = sum(p["duration_s"] for p in parts)
    tokens = sum(map(len, times))
    stalls = [ms for p in parts for ms in p["stalls"]]
    return dict(requests=len(times), tokens=tokens, duration_s=duration, output_tokens_per_s=tokens / duration,
                **latency(times), **{k: sum(p["counts"][k] for p in parts) for k in COUNTS},
                pause_to_progress_ms=distribution(stalls), total_stall_ms=sum(stalls))


def group(data, suites):
    runs = {}
    for seed, series in sorted(data.items()):
        runs[seed] = {v: pool([series[name][v] for name in suites]) for v in ("B", "C")}
        runs[seed]["output_mismatches"] = [key for name in suites
            for key, digest in series[name]["B"]["outputs"].items() if series[name]["C"]["outputs"][key] != digest]
    keys = (*METRICS, "writeback_pages", "pauses", "repeat_pauses", "total_stall_ms")
    metrics = {k: aggregate(k, {s: (r["B"][k], r["C"][k]) for s, r in runs.items()})
               for k in keys if k != "success_rate"}
    totals = {v: {k: sum(r[v][k] for r in runs.values())
                  for k in ("requests", "tokens", *COUNTS, "total_stall_ms")} for v in ("B", "C")}
    return dict(suites=suites, runs=runs, metrics=metrics, totals=totals,
                greedy_matches=totals["B"]["requests"] - sum(len(r["output_mismatches"]) for r in runs.values()))


def report(roots):
    data, sources, signatures = defaultdict(dict), defaultdict(dict), {}
    for root in roots:
        for name, suite in build([root], ["B", "C"]).items():
            for seed, runs in suite["runs"].items():
                if name in data[seed]:
                    raise ValueError(f"Duplicate {name} seed {seed}")
                data[seed][name] = {v: replay(root, run, name, signatures) for v, run in runs.items()}
                sources[seed][name] = dict(root=str(root), plan_sha256=runs["B"]["plan_sha256"])
    names = list(dict.fromkeys(name for series in data.values() for name in series))
    shared = [n for n in names if n.startswith("shared")]
    disjoint = [n for n in names if n.startswith("disjoint")]
    if (len(names), len(shared), len(disjoint)) != (5, 2, 3):
        raise ValueError("Expected two shared and three disjoint suites")
    for seed, series in data.items():
        if series.keys() != set(names) or any(
                len(series[n]["B"]["times"]) != (2 if n in shared else 3) for n in names):
            raise ValueError(f"Expected all five suites and 13 requests for seed {seed}")
    return dict(sources=sources, groups=dict(all=group(data, names), shared=group(data, shared),
                                            disjoint=group(data, disjoint)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(report(args.roots), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)
