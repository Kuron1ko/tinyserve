"""Follow evicted local replicas to the next eligible demand in complete, non-preempted runs.

Each eviction has a distance to the next confirmed lookup (including misses).
Only the last eviction of the same worker/key before demand gets an outcome.
Forwarded P spans and received D spans prove work, not that changing eviction
would have avoided it. Unobserved returns are right-censored at trace end.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import HISTORY_EVICTION_REASONS, distribution, read_rows
from scripts.analyze_v2_prefix_gap import replay as validate_prefix
from scripts.compare_v2_latency import build as load_matrix
from scripts.run_v2_matrix import read


def replay(events, results, block):
    """Return one record per eviction. Worker order is authoritative within a role."""
    arrivals = {e["rid"]: e["time"] for e in events if e["kind"] == "request"}
    reusable = {r["request_id"]: r["reusable_pages"] for r in results}
    live, removing, progress = {}, {}, {}
    pending = defaultdict(list)
    records = []
    for e in events:
        kind, role, rid = e["kind"], e.get("role"), e.get("rid")
        page = role, e.get("key")
        request = role, rid
        if kind in ("preempt_done", "recover", "fatal", "reset"):
            raise ValueError("Expected one successful run without preemptions")
        if kind == "location":
            replica = page, e["level"]
            if e["present"]:
                live[replica] = e["replica_version"]
            else:
                row = removing.pop(replica, None)
                if row is None or live.pop(replica, None) != e["replica_version"]:
                    raise ValueError("Unpaired eviction or mismatched replica version")
                row["removed"] = e["time"]
        elif kind == "cache_evict":
            level = e["level"]
            replica = page, level
            if (e["reason"] not in HISTORY_EVICTION_REASONS or replica in removing
                    or live.get(replica) != e["version"]):
                raise ValueError("Unexpected eviction or stale replica")
            other = 3 - level
            retained = (page, other) in live
            group = f"{role}.L{level}_" + (f"kept_L{other}" if retained else "last_local")
            row = dict(group=group, time=e["time"], retained=retained)
            removing[replica] = row
            if pending[page]:
                pending[page][-1]["next_evicted_level"] = level
            pending[page].append(row)
            records.append(row)
        elif kind == "cache_move" and e["direction"] == "L2->L1" and pending.get(page):
            row = pending[page][-1]
            row["reload_s"] = e["time"] - row["time"]
            row["reload_bytes"] = e["bytes"]
            row["reload_reason"] = e["reason"]
        elif kind == "cache_lookup" and e.get("reason", "demand") == "demand":
            if request in progress:
                raise ValueError("Repeated demand lookup")
            progress[request] = e["matched_tokens"]
            for index, key in enumerate(e["keys"][:e["limit"]]):
                history = pending.pop((role, key), ())
                if not history:
                    continue
                for row in history:
                    row["lookup_s"] = e["time"] - row["time"]
                    if row["lookup_s"] < 0:
                        raise ValueError("Worker clock moved backwards")
                row = history[-1]
                row["request"] = request
                row["arrival_s"] = arrivals[rid] - row["removed"]
                row["session_prefix"] = index < reusable[rid]
                if index < len(e["levels"]):
                    row["outcome"] = f"hit_L{e['levels'][index]}"
                else:
                    row["outcome"] = "miss"
                    row["end"] = (index + 1) * block
                    row["first_miss"] = index == len(e["levels"])
                    row["absent"] = not any(((role, key), tier) in live for tier in (1, 2))
        elif kind == "prefill_step" and role == "P":
            if progress.get(request) != e["start"] or e["tokens"] <= 0:
                raise ValueError("Discontinuous prefill span")
            progress[request] += e["tokens"]
        elif kind == "state" and role == "D" and e["state"] == "received_chunk":
            if e["received_tokens"] <= progress[request]:
                raise ValueError("Non-increasing receive span")
            progress[request] = e["received_tokens"]
    if removing:
        raise ValueError("Missing location removal")
    for row in records:
        if row.get("outcome") == "miss":
            row["covered"] = progress[row["request"]] >= row["end"]
    return records


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["group"]].append(row)
    report = {}
    for group, rows in sorted(groups.items()):
        distances = [r["lookup_s"] for r in rows if "lookup_s" in r]
        latest = [r for r in rows if "outcome" in r]
        work = [r for r in latest if r.get("covered")]
        # Stronger association only. Another ancestor can still block a hit.
        strict = [r for r in work if not r["retained"] and r["absent"]
                  and r["arrival_s"] > 0 and r["session_prefix"]]
        reloads = [r for r in rows if "reload_s" in r]
        report[group] = dict(
            evictions=len(rows), no_later_lookup=len(rows) - len(distances),
            next_lookup_s=distribution(distances),
            next_lookup_bins=Counter("<1s" if t < 1 else "1-5s" if t < 5 else ">=5s" for t in distances),
            superseded_before_lookup=len(distances) - len(latest),
            reload_s=distribution(r["reload_s"] for r in reloads),
            reload_bytes=sum(r["reload_bytes"] for r in reloads),
            reload_reason=Counter(r["reload_reason"] for r in reloads),
            reload_then_L1_drop_before_lookup=sum(r.get("next_evicted_level") == 1 for r in reloads),
            latest_outcome=Counter(r["outcome"] for r in latest),
            latest_hit_s=distribution(r["lookup_s"] for r in latest if r["outcome"] != "miss"),
            latest_miss_s=distribution(r["lookup_s"] for r in latest if r["outcome"] == "miss"),
            already_submitted=sum(r["arrival_s"] <= 0 for r in latest),
            miss_work="prefill" if group.startswith("P.") else "received",
            miss_pages_covered=len(work), strict_last_loss_pages=len(strict),
            strict_requests=len({r["request"] for r in strict}),
            strict_first_miss=sum(r["first_miss"] for r in strict),
            strict_arrival_s=distribution(r["arrival_s"] for r in strict),
            strict_lookup_s=distribution(r["lookup_s"] for r in strict))
    return report


def _matrix(roots, suite, versions):
    if "{seed}" not in suite:
        return load_matrix(roots, versions or ("C", "D"), [suite], merge_seeds=True)[suite]
    if len(roots) != 1 or suite.count("{seed}") != 1:
        raise ValueError("Use one root and one {seed} placeholder")
    root = roots[0]
    left, right = suite.split("{seed}")
    pattern = re.compile(re.escape(left) + r"(-?\d+)" + re.escape(right))
    names, design, defaults = {}, None, None
    for row in read(root / "matrix.json")["suites"]:
        match = pattern.fullmatch(row["name"])
        if not match:
            continue
        seed = int(match[1])
        if row.get("seeds", [0]) != [seed] or str(seed) != match[1] or seed in names:
            raise ValueError(f"Expected one matching seed in {row['name']}")
        conditions = {k: v for k, v in row.items() if k not in ("name", "variants", "seeds")}
        if design is not None and conditions != design:
            raise ValueError(f"Workload design changed between seeds for {suite}")
        design = conditions
        names[seed] = row["name"]
        available = [v for v in ("C", "D") if v in row["variants"]]
        if not versions and defaults is not None and defaults != available:
            raise ValueError(f"Version set changed between seeds for {suite}")
        defaults = available
    versions = versions or defaults
    if not names or not versions:
        raise ValueError(f"No matching suites or versions for {suite}")
    groups = load_matrix(roots, versions, list(names.values()))
    return dict(versions=versions, roots_by_seed=dict.fromkeys(names, root),
                runs={s: groups[name]["runs"][s] for s, name in names.items()})


def build(roots, suite="gpu", versions=None):
    matrix = _matrix(roots, suite, versions)
    report = {}
    for version in matrix["versions"]:
        records, seeds = [], {}
        signature = None
        for seed, variants in matrix["runs"].items():
            folder = Path(matrix["roots_by_seed"][seed]) / variants[version]["directory"]
            events = read_rows(folder / "events.jsonl")
            header = next(events)
            cfg = read(folder / "reset.json")["config"]
            if header["kind"] != "config" or header["config"] != cfg or cfg["variant"] != version:
                raise ValueError(f"Wrong trace in {folder}")
            events, results = list(events), list(read_rows(folder / "results.jsonl"))
            if "{seed}" in suite:
                # load_matrix compares these within each concrete suite only.
                summary = read(folder / "results.summary.json")
                current = (cfg, summary["workload"]["data_sha256"], summary["slo"],
                           sorted((r["client_id"], r["input_sha256"], r["requested_output_tokens"])
                                  for r in results))
                if signature is not None and signature != current:
                    raise ValueError(f"Settings or workload changed between seeds in {folder}")
                signature = current
            validate_prefix(events, read(folder / "results.plan.json")["entries"], results, cfg["block_size"])
            rows = replay(events, results, cfg["block_size"])
            seeds[seed] = summarize(rows)
            records.extend(dict(r, request=(seed, r.get("request"))) for r in rows)
        report[version] = dict(totals=summarize(records), seeds=seeds)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--suite", default="gpu", help="Literal name or single-root pattern, e.g. recency{seed}on")
    parser.add_argument("--versions", nargs="+", help="Default C D, restricted to available versions for patterns")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(build(args.roots, args.suite, args.versions), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
    else:
        print(data)
