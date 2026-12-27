"""Check restore retry counts and victim order on the paired shared-prefix replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_v2_runs import records
from scripts.compare_v2_trials import compare


def recoveries(events):
    """Count failed relocks only after preempt_done and before a successful restore."""
    clients, paused, skipped = {}, {}, Counter()
    victims, resumes = [], []
    stats = Counter()
    for e in events:
        kind, rid = e["kind"], e.get("rid")
        if kind == "request":
            clients[rid] = e["client_id"]
        if e.get("role") != "D":
            continue
        if kind == "preempt_done":
            # recompute flags missing private snapshots. A shared prefix may
            # still be resident on recovery. Check the actual source below.
            victims.append(sorted(clients[r] for r in e["victims"]))
            for r in e["victims"]:
                if r in paused:
                    raise ValueError("Duplicate pause")
                paused[r] = set()
            stats["writeback_pages"] += e["writeback_pages"]
        elif kind == "cache_ref" and rid in paused:
            live = paused[rid]
            key = (e["page"], e["version"])
            if e["action"] == "hit":
                if key in live:
                    raise ValueError("Duplicate prefix page")
                live.add(key)
                stats["hits"] += 1
            elif e["action"] == "release":
                if key not in live:
                    raise ValueError("Release without a matching prefix pin")
                live.remove(key)
                stats["released"] += 1
                stats["failed_relocks"] += int(not live)
        elif kind == "recover":
            if rid not in paused or e["source"] != "host":
                raise ValueError("Recovery without a matching host snapshot")
            stats["restored_hits"] += len(paused.pop(rid))
            resumes.append(clients[rid])
            skipped[rid] = max(skipped[rid], e.get("restore_retries_skipped", 0))
    if paused or not victims or stats["hits"] != stats["restored_hits"] + stats["released"]:
        raise ValueError("Need complete recoveries in the shared-prefix pressure group")
    stats["skipped"] = sum(skipped.values())
    return victims, resumes, stats


def report(before, after):
    result = compare(before, after, "shared27_gap1216", versions=["B", "C"])
    for name, item in result["versions"].items():
        totals = [Counter(), Counter()]
        for seed, pair in item["seeds"].items():
            checks = []
            for i, (root, side) in enumerate(((before, "before"), (after, "after"))):
                path = root / pair[side]["directory"] / "events.jsonl"
                victims, resumes, stats = recoveries(records(path))
                totals[i].update(stats)
                pair[side]["relock"] = dict(stats)
                checks.append((victims, resumes, stats["restored_hits"], stats["writeback_pages"]))
            if checks[0] != checks[1] or pair["mismatches"]:
                raise ValueError(f"Recovery decisions or outputs differ for {name} seed {seed}")
        item["relock_totals"] = list(map(dict, totals))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.before, args.after)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for v, item in result["versions"].items():
        print(v, item["relock_totals"])
