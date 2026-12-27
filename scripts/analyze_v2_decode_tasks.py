"""Audit lookahead references and count physical history submissions in completed replays."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import intervals_ms, quantiles
from scripts.audit_v2_runs import read, records


def summarize(events, overlap, max_pages):
    batches = lookahead = futures = pages = tasks = copied_bytes = 0
    sizes, moves = Counter(), Counter()
    groups = {}
    prev = set()
    for e in events:
        if e.get("role") != "D":
            continue
        if e["kind"] == "decode_batch":
            batches += 1
            if overlap:
                if e.get("batch_id") != batches:
                    raise ValueError("Missing or reordered decode batch")
                common = len(prev.intersection(e["rids"])) if e["lookahead"] else 0
                if common != e["future_rows"] or (batches == 1 and e["lookahead"]):
                    raise ValueError("Invalid previous-batch token references")
                lookahead += int(e["lookahead"])
                futures += common
                prev = set(e["rids"])
            elif "batch_id" in e:
                raise ValueError("Unexpected overlap batch")
        elif e["kind"] == "cache_move" and e["bytes"]:
            pages += 1
            copied_bytes += e["bytes"]
            moves[e["direction"] + "/" + e.get("reason", "unknown")] += 1
            size = e.get("history_batch_size", 1)
            if not 1 <= size <= max_pages:
                raise ValueError("History task larger than configured")
            if size > 1:
                key = e["history_batch_id"]
                index = e["history_batch_index"]
                expected, direction, indices = groups.setdefault(key, (size, e["direction"], set()))
                if (expected != size or direction != e["direction"] or index in indices
                        or not 0 <= index < size):
                    raise ValueError("Mismatched pages in history task")
                indices.add(index)
                if index:
                    continue
            tasks += 1
            sizes[size] += 1
    if any(len(indices) != size for size, _, indices in groups.values()):
        raise ValueError("Incomplete history task")
    return dict(batches=batches, lookahead=lookahead, future_rows=futures, pages=pages,
                tasks=tasks, task_sizes=dict(sizes), copied_bytes=copied_bytes, moves=dict(moves))


def report(root):
    for path in sorted(root.glob("*/s*/*/attempt_*/run.json")):
        job = read(path)
        if job["status"] != "ok":
            continue
        folder = path.parent
        cfg = read(folder / "reset.json")["config"]
        stats = summarize(records(folder / "events.jsonl"), cfg.get("overlap_schedule", 0),
                          cfg.get("history_batch_pages", 1))
        first, later = [], []
        for req in records(folder / "results.jsonl"):
            if req["ok"]:
                gaps = intervals_ms(req)
                first.extend(gaps[:1])
                later.extend(gaps[1:])
        yield dict(run=str(folder), suite=job["suite"], seed=job["seed"],
                   itl_p50_ms=quantiles(first + later)["p50"],
                   first_gap_p99_ms=quantiles(first)["p99"],
                   later_gaps_p99_ms=quantiles(later)["p99"], **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    rows = [row for root in args.roots for row in report(root)]
    if not rows:
        parser.error("No completed runs found")
    print(json.dumps(rows, indent=2))
