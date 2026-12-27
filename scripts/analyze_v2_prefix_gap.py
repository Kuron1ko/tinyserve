"""Audit same-session whole-page reuse at confirmed P and D lookups.

python scripts/analyze_v2_prefix_gap.py artifacts/opt/out/return23 --output gaps.json

Replay each worker's FIFO metadata. Only location events publish replicas.
The visible suffix stops at the first missing ancestor. Visibility does not
imply promotion was legal or would save time. In particular cache_lookup can
follow a wait for DMA or a grant. Zero-hit attempts have no first-pin clock.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.compare_v2_latency import build as load_matrix
from scripts.run_v2_matrix import read


def split_prefix(e, target, current, first):
    """Use only the eligible history, excluding cross-session and new input hits."""
    levels, keys = e["levels"], e["keys"]
    n, limit = len(levels), e["limit"]
    if (not 0 <= n <= limit <= len(keys) or not 0 <= target <= len(keys)
            or any(i not in (1, 2) for i in levels)
            or any(levels.count(i) != e[f"l{i}_pages"] for i in (1, 2))
            or any(k not in current[1] for k in keys[:n])):
        raise ValueError("Invalid or unpublished confirmed prefix")
    total = min(target, limit)  # P must recompute the final token of an aligned prompt.
    confirmed = min(n, total)
    visible = stable = 0
    for key in keys[confirmed:total]:
        copies = [i for i in (1, 2) if key in current[i]]
        if not copies:
            break
        if first and stable == visible and any(first[i].get(key) == current[i][key] for i in copies):
            stable += 1
        visible += 1
    # Re-publication at either level gets a new version. Only a continuous
    # chain of unchanged replicas is credited to the stable subset.
    return dict(total=total, excluded_by_limit=target-total, confirmed=confirmed,
                visible_unused=visible, remaining_gap=total-confirmed-visible,
                visible_stable=stable, visible_no_pin=visible if not n else 0,
                visible_changed=visible-stable if n else 0)


def replay(events, entries, results, block):
    clients = {r["client_id"]: r for r in results}
    plans = {}
    for entry in entries:
        r = clients.get(entry["client_id"])
        if (not r or not r["ok"] or not r["request_id"] or r["request_id"] in plans
                or any(r[k] != value for k, value in entry.items())):
            raise ValueError("Invalid client mapping or replay plan")
        plans[r["request_id"]] = entry
    if not plans or len(plans) != len(clients):
        raise ValueError("Incomplete replay")
    live = {role: {1: {}, 2: {}} for role in "PD"}
    versions, tokens = Counter(), Counter()
    starts, lookups, requests = {}, {}, set()
    pins = defaultdict(set)
    history = defaultdict(set)
    for e in events:
        kind, role, rid = e["kind"], e.get("role"), e.get("rid")
        pair = role, rid
        if kind in ("fatal", "config", "reset"):
            raise ValueError("Mixed or failed trace")
        if kind == "location":
            copies = live[role][e["level"]]
            key, version = e["key"], e["version"]
            versions[role] += 1
            if version != versions[role]:
                raise ValueError("Missing or reordered location event")
            if e["present"]:
                if key in copies or version != e["replica_version"]:
                    raise ValueError("Duplicate or stale publication")
                copies[key] = version
            elif copies.pop(key, None) != e["replica_version"]:
                raise ValueError("Stale location removal")
        elif kind == "request":
            if (rid not in plans or rid in requests or e["client_id"] != plans[rid]["client_id"]
                    or e["session"] != plans[rid]["session_id"] or e["turn"] != plans[rid]["turn"]
                    or e["prompt_tokens"] != plans[rid]["prompt_tokens"] or e["block_size"] != block):
                raise ValueError("Request differs from plan")
            requests.add(rid)
        elif kind == "token" and role == "D":
            if rid not in plans or e["index"] != tokens[rid]:
                raise ValueError("Missing or out-of-order token")
            tokens[rid] += 1
        elif kind == "cache_ref" and rid in plans and pair not in lookups:
            page = e["page"], e["version"]
            if e["action"] == "hit":
                if not pins[pair]:
                    starts[pair] = {i: copies.copy() for i, copies in live[role].items()}
                pins[pair].add(page)
            elif e["action"] == "release":
                pins[pair].discard(page)
                if not pins[pair]:  # A provisional lookup was abandoned.
                    starts.pop(pair, None)
        elif kind == "cache_lookup" and e.get("reason", "demand") == "demand":
            if rid not in plans or pair in lookups:
                raise ValueError("Unexpected or repeated lookup")
            row = plans[rid]
            seen = history[role, row["session_id"]]
            prior = next((i for i, k in enumerate(e["keys"]) if k not in seen), len(e["keys"]))
            if (e["session"] != row["session_id"] or len(e["keys"]) != row["prompt_tokens"] // block
                    or e["limit"] != (row["prompt_tokens"] - (role == "P")) // block
                    or prior != row["reusable_pages"] or len(pins[pair]) != len(e["levels"])
                    or e["matched_tokens"] != len(e["levels"]) * block):
                raise ValueError(f"History, lease or plan mismatch for {pair}")
            lookups[pair] = split_prefix(e, prior, live[role], starts.pop(pair, None))
            seen.update(e["keys"])
    # Do not infer completed promotions from pending copies or empty the
    # cache at EOF. A missing grant or client token invalidates the run.
    if requests != plans.keys() or len(lookups) != 2*len(plans) or any(
            tokens[rid] != row["requested_output_tokens"] for rid, row in plans.items()):
        raise ValueError("Incomplete request trace")
    rows = [dict(client_id=row["client_id"], turn=row["turn"], reusable_pages=row["reusable_pages"],
                 P=lookups["P", rid], D=lookups["D", rid]) for rid, row in plans.items()]
    counts = {role: Counter() for role in "PD"}
    for row in rows:
        for role in "PD":
            counts[role].update(row[role])
    return dict(counts=counts, requests=rows)


def build(roots, suite="gpu", versions=("C", "D")):
    group = load_matrix(roots, versions, [suite], merge_seeds=True)[suite]
    report = {}
    for version in versions:
        totals = {role: Counter() for role in "PD"}
        runs = {}
        for seed, variants in group["runs"].items():
            run = variants[version]
            folder = Path(group["roots_by_seed"][seed]) / run["directory"]
            events = read_rows(folder/"events.jsonl")
            header = next(events)
            cfg = read(folder/"reset.json")["config"]
            if header["kind"] != "config" or header["config"] != cfg or cfg["variant"] != version:
                raise ValueError(f"Wrong trace in {folder}")
            entries = read(folder/"results.plan.json")["entries"]
            result = replay(events, entries, read_rows(folder/"results.jsonl"), cfg["block_size"])
            runs[seed] = dict(result, directory=str(folder), plan_sha256=run["plan_sha256"])
            for role in "PD":
                totals[role].update(result["counts"][role])
        report[version] = dict(totals=totals, seeds=runs)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--suite", default="gpu")
    parser.add_argument("--versions", nargs="+", default=["C", "D"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = dict(suite=args.suite, unit="same-session whole pages per worker",
                   timing="cache_lookup confirmation. Only published location versions count.",
                   limits="Visibility does not guarantee admission. Stable requires an unchanged copy from "
                          "the final attempt's first hit. Zero-hit wait start is unknown.",
                   versions=build(args.roots, args.suite, args.versions))
    text = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text+"\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
