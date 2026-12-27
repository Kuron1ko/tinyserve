"""Count pre-existing D L2 copies of whole prompt pages in P -> D CPU staging.

Run on the two fixed-arrival control roots with staged-prefix reuse disabled.
For an on/off experiment use compare_v2_fixed_io.py --switch reuse_staged_prefix.
Optionally pass --source <closed results.jsonl>.
Counts are page occurrences, not distinct keys. The denominator includes partial
last pages because they occupied staging slots. Only full pages qualify.

grant_pages is the upper bound for reuse decided at grant. stable_pages is a
conservative lower bound for grant copies still present at reception. It requires
the same L2 replica_version through completion of that chunk's D2H copy.
A replacement after eviction never qualifies. whole_chunk_pages counts only
chunks entirely covered by stable copies. through_h2d_pages separately requires
continuous residency through completion of the request's H2D promotion.
These are logical prefix opportunities. No bitwise equality or latency saving
is inferred. An L2 match alone does not remove the need for H2D.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.compare_v2_fixed import DEFAULT, build as fixed
from scripts.run_v2_matrix import next_attempt


FIELDS = ("staged_requests", "affected_requests", "staged_pages", "full_pages", "grant_pages",
          "stable_pages", "stable_prefix_pages", "staged_chunks", "whole_chunks", "whole_chunk_pages",
          "through_promotion_pages", "also_l1_at_promotion", "through_h2d_pages",
          "staged_bytes", "stable_bytes")


def replay(events):
    """Read D's ordered stream. Only completed location publications can supply a page."""
    counts, prompts, lookups, reservations = Counter(), {}, {}, set()
    live, version = {1: {}, 2: {}}, 0
    claims, active = {}, {}
    for e in events:
        kind, rid = e["kind"], e.get("rid")
        if kind in ("preempt_done", "recover", "fatal", "reset"):
            raise ValueError("Expected one successful non-preempted trace")
        if kind == "request":
            prompts[rid] = e["prompt_tokens"], e["block_size"]
        if e.get("role") != "D":
            continue
        if kind == "location":
            version += 1
            copies, key, stamp = live[e["level"]], e["key"], e["replica_version"]
            if e["version"] != version:
                raise ValueError("Missing or reordered D location")
            if e["present"]:
                if key in copies or stamp != version:
                    raise ValueError("Invalid D replica publication")
                copies[key] = stamp
            elif copies.pop(key, None) != stamp:
                raise ValueError("Stale D replica removal")
        elif kind == "cache_lookup":
            if rid in lookups:
                raise ValueError("Repeated D lookup")
            lookups[rid] = e
        elif kind == "stage_pages":
            delta = e["delta"]
            if delta > 0 and rid not in claims:
                claims[rid] = delta
            elif delta >= 0 or rid in active or claims.pop(rid, None) != -delta:
                raise ValueError("Unbalanced staging claim")
        elif kind == "reserve_decision":
            if e.get("staged_l2_pages", 0):
                raise ValueError("Expected a control trace without staged prefix reuse")
            if rid in reservations or rid not in lookups:
                raise ValueError("Duplicate or missing D lookup at grant")
            reservations.add(rid)
            total, block = prompts[rid]
            hit, pages, lookup = e["matched"], e["cpu_pages"], lookups[rid]
            if (hit != lookup["matched_tokens"] or hit % block or not 0 <= hit <= total
                    or len(lookup["keys"]) != total // block or pages != claims.get(rid, 0)):
                raise ValueError("Inconsistent grant")
            if not pages:
                continue
            if e["layer"] != "cpu" or pages != (total-hit+block-1)//block:
                raise ValueError("Staged suffix does not cover the prompt")
            keys = lookup["keys"][hit//block:]
            stamps = {key: live[2][key] for key in keys if key in live[2]}
            active[rid] = dict(start=hit, pos=hit, seq=0, keys=keys, stamps=stamps,
                               size=e["page_bytes"], stable=[], prefix=0, copy=None)
            counts.update(staged_requests=1, staged_pages=pages, full_pages=len(keys),
                          grant_pages=len(stamps), staged_bytes=pages*e["page_bytes"])
        elif kind == "stage_copy" and e["direction"] == "L1->L2":
            if rid not in active or active[rid]["copy"] is not None:
                raise ValueError("Unexpected D2H copy")
            active[rid]["copy"] = e["bytes"]
        elif kind == "state" and e["state"] == "received_chunk" and rid in active:
            r = active[rid]
            total, block = prompts[rid]
            start, end = r["pos"], e["received_tokens"]
            pages = (end-start+block-1)//block
            if (not start < end <= total or (end != total and end % block)
                    or r["copy"] != pages*r["size"] or e["chunk_seq"] != r["seq"]):
                raise ValueError("Invalid staged chunk")
            left, right = (start-r["start"])//block, (end-r["start"])//block
            stable = 0
            for i in range(left, right):
                key = r["keys"][i]
                if key in r["stamps"] and live[2].get(key) == r["stamps"][key]:
                    r["stable"].append(key)
                    stable += 1
                    if i == r["prefix"]:
                        r["prefix"] += 1
            counts.update(staged_chunks=1, stable_pages=stable, stable_bytes=stable*r["size"])
            if stable == pages:
                counts.update(whole_chunks=1, whole_chunk_pages=pages)
            r.update(copy=None, pos=end, seq=r["seq"]+1)
        elif kind == "occupancy" and e["reason"] == "promotion":
            r = active[rid]
            if r["pos"] != prompts[rid][0] or r["copy"] is not None or "promoting" in r:
                raise ValueError("Early or repeated promotion")
            r["promoting"] = [k for k in r["stable"] if live[2].get(k) == r["stamps"][k]]
            counts.update(affected_requests=int(bool(r["stable"])), stable_prefix_pages=r["prefix"],
                          through_promotion_pages=len(r["promoting"]),
                          also_l1_at_promotion=sum(k in live[1] for k in r["promoting"]))
        elif kind == "stage_copy":
            r = active.pop(rid, None)
            if (e["direction"] != "L2->L1" or not r or "promoting" not in r
                    or e["bytes"] != claims[rid]*r["size"]):
                raise ValueError("Invalid H2D completion")
            counts["through_h2d_pages"] += sum(live[2].get(k) == r["stamps"][k] for k in r["promoting"])
    if not prompts or reservations != prompts.keys() or claims or active:
        raise ValueError("Incomplete D staging trace")
    return counts


def summary(counts):
    out = {k: counts[k] for k in FIELDS}
    for k in ("grant", "stable", "whole_chunk", "through_h2d"):
        out[k+"_pct"] = 100*counts[k+"_pages"]/counts["staged_pages"] if counts["staged_pages"] else None
    return out


def build(roots, source=None):
    audit = fixed(roots, source)
    totals, runs = {v: Counter() for v in DEFAULT}, {}
    for name, row in audit["rounds"].items():
        runs[name] = {}
        for v in row["order"]:
            folder, done = next_attempt(Path(row["root"]) / name / "s0" / v, True)
            if not done:
                raise ValueError("Missing completed trial")
            counts = replay(read_rows(folder / "events.jsonl"))
            totals[v].update(counts)
            runs[name][v] = summary(counts)
    return dict(plan_sha256=audit["plan_sha256"], source_checked=audit["source_checked"],
                versions={v: summary(counts) for v, counts in totals.items()}, runs=runs, note=__doc__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = build(args.roots, args.source)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report["versions"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
