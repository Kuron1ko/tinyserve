"""Audit fixed vs output-capped headroom and compare adjacent versions per arm.

python scripts/analyze_v2_headroom.py out/cap01 out/cap23 --output cap-report.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_v2_runs import records
from scripts.compare_v2_latency import DEFAULT, METRICS, aggregate
from scripts.compare_v2_trials import compare


def accounting(rows, events, cfg):
    requests = {r["request_id"]: r for r in rows}
    seen, pending = set(), {}
    stats = Counter(requests=len(requests), target_pages=0, excess_pages=0, cpu_requests=0,
                    cpu_pages=0, wait_promote_s=0.0, expansions=0, expand_waits=0)
    block = cfg["block_size"]
    for e in events:
        if e.get("role") != "D":
            continue
        rid = e.get("rid")
        if e["kind"] == "reserve_decision":
            if rid in seen or rid not in requests:
                raise ValueError(f"Duplicate or unexpected reservation {rid}")
            seen.add(rid)
            r = requests[rid]
            prompt = r["input_tokens"]
            possible = r["requested_output_tokens"] - 1
            h = min(cfg["headroom_tokens"], cfg["max_model_len"] - prompt)
            if cfg["cap_headroom"]:
                h = min(h, possible)
            pages = (prompt + h + block - 1) // block
            if h != e["headroom_tokens"] or pages != e["x"] + e["locked_pages"]:
                raise ValueError(f"Inconsistent headroom or target for {rid}")
            stats["target_pages"] += pages
            stats["excess_pages"] += max(0, pages - (prompt + possible + block - 1) // block)
            stats["cpu_requests"] += e["layer"] == "cpu"
            stats["cpu_pages"] += e["cpu_pages"]
        elif e["kind"] == "state":
            state = e["state"]
            stats["expansions"] += state == "expanded"
            stats["expand_waits"] += state == "wait_expand"
            if state == "wait_promote":
                if rid in pending or rid not in seen:
                    raise ValueError(f"Invalid promotion wait {rid}")
                pending[rid] = e["time"]
        elif e["kind"] == "occupancy" and e["reason"] == "promotion":
            if rid not in pending or e["time"] < pending[rid]:
                raise ValueError(f"Invalid promotion for {rid}")
            stats["wait_promote_s"] += e["time"] - pending.pop(rid)
    if seen != requests.keys() or pending or not seen:
        raise ValueError("Missing reservation or unfinished promotion")
    return stats


def analyze(roots):
    report = compare(roots[0], roots[0], "cap{seed}off", "cap{seed}on", DEFAULT, ["cap_headroom"],
                     also_pairs=[(p, p) for p in roots[1:]])
    paths = {s: Path(pair["roots"][0]) for pair in report["pairs"] for s in pair["seeds"]}
    if set(paths) != set(range(5)):
        raise ValueError("Expected seeds 0 through 4")
    versions = report["versions"]
    for v, trial in versions.items():
        if trial["changes"] != {"cap_headroom": [0, 1]}:
            raise ValueError(f"Expected cap switch for {v}")
        trial["totals"] = {}
        for i, side in enumerate(("before", "after")):
            total = Counter()
            for seed, pair in trial["seeds"].items():
                run = pair[side]
                folder = paths[seed] / run["directory"]
                counts = accounting(records(folder / "results.jsonl"), records(folder / "events.jsonl"),
                                    trial["settings"][i])
                run["reservations"] = dict(counts)
                total.update(counts)
            trial["totals"][side] = dict(total)
    for side in ("before", "after"):
        chain = report[side] = {}
        for a, b in zip(DEFAULT, DEFAULT[1:]):
            pairs = {s: (versions[a]["seeds"][s][side], versions[b]["seeds"][s][side]) for s in paths}
            if any(x["plan_sha256"] != y["plan_sha256"] for x, y in pairs.values()):
                raise ValueError(f"Plan mismatch for {a} and {b}")
            chain[f"{a}->{b}"] = {
                k: aggregate(k, {s: (x[k], y[k]) for s, (x, y) in pairs.items()}) for k in METRICS}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=2, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = analyze(args.roots)
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for v, trial in data["versions"].items():
        print(v, trial["totals"])
        print("greedy", trial["greedy_matches"], "/", trial["greedy_total"])
        for k, m in trial["metrics"].items():
            if m["paired_pct"] is not None:
                print(f"  {k:24} {m['paired_pct']:+.2f}% improved {m['improved']}/{m['n']}")
