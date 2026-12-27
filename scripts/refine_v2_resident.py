"""Refine one reconstructed D page using a directly observed first-turn publisher.

Applies to clean held-out replays, with one reservation per request and an
uninterrupted GPU hit. Refuse indirect and ambiguous cases. No service writes.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import check_v2_trace_rows as rows
from scripts.analyze_v2 import read_rows


def publisher(events, target, page, *, p_sources=False):
    owners, hits, lookup, grants = {}, defaultdict(list), {}, {}
    for e in events:
        k, role, rid = e["kind"], e.get("role"), e.get("rid")
        if k in ("recover", "preempt_plan"):
            raise ValueError("Repeated reservations not supported")
        if k == "cache_ref":
            physical = role, e["page"], e["version"]
            if e["action"] == "allocate":
                owners[physical] = rid
            elif e["action"] == "hit":
                hits[rid, role].append(owners.get(physical))
        elif k == "cache_lookup":
            if (rid, role) in lookup:
                raise ValueError("Repeated lookup")
            lookup[rid, role] = e
        elif k == "reserve_decision":
            if rid in grants:
                raise ValueError("Repeated D grant")
            grants[rid] = e

    def source(role):
        hit = lookup[target, role]
        refs = hits[target, role]
        if not 0 <= page < hit["l1_pages"] or len(refs) != hit["l1_pages"] + hit["l2_pages"]:
            raise ValueError("Need unambiguous direct L1 references")
        owner = refs[page]
        if not owner or owner == target:
            raise ValueError("Unknown physical owner")
        return owner
    p, d = source("P"), source("D")
    if p == d:
        raise ValueError("P and D already have the same source")
    key = lookup[target, "D"]["keys"][page]
    if (grants[d]["layer"] != "gpu" or grants[d]["locked_pages"] > page or
            any(lookup[r, role]["keys"][page] != key for r, role in
                ((d, "D"), (d, "P"), (p, "P"), (target, "P")))):
        raise ValueError("D source is not a directly transferred matching page")
    if p_sources:
        count = lookup[target, "P"]["l1_pages"]
        return p, d, hits[target, "P"][:count]
    return p, d


def refine(folder, case, page):
    records = {r["request_id"]: r for r in read_rows(folder / "results.jsonl")}
    target, = [rid for rid, r in records.items() if r["input_sha256"] == case["turns"][-1]["digest"]]
    p, d, direct = publisher(read_rows(folder / "events.jsonl"), target, page, p_sources=True)
    origin = records[d]
    if (origin["turn"] != 0 or case["turns"][0]["cached"] or case.get("decode_sources")
            or origin["input_tokens"] < (page+1)*rows.PAGE):
        raise ValueError("Expected a directly computed complete first-turn D page")
    prefix = origin["client_id"].rsplit("-", 1)[0]
    extra = rows.trace(folder, prefix, 0, 0, shared_source=True)["turns"]
    if extra[-1]["cached"] > page*rows.PAGE:
        raise ValueError("Publisher used a cached copy of this page")
    # Replay the D producer independently. The original P chain restarts
    # from zero, and its page-source indices must shift as one unit.
    shifted = []
    for turn in case["turns"]:
        t = dict(turn)
        if "source_turns" in t:
            t["source_turns"] = [s+len(extra) for s in t["source_turns"]]
        shifted.append(t)
    # A sibling can also win an additional page between turns. Check every
    # direct P reference. For L2 retain the original previous-turn assumption.
    last = shifted[-1]
    if last["cached"] % rows.PAGE or len(direct) > last["cached"] // rows.PAGE:
        raise ValueError("Unexpected P prefix width")
    sources = []
    for index in range(last["cached"] // rows.PAGE):
        if index < len(direct):
            if direct[index] not in records:
                raise ValueError("Unproven P hit origin")
            digest = records[direct[index]]["input_sha256"]
            src, = [i for i, t in enumerate(shifted[:-1]) if digest == t["digest"]]
        else:
            src = len(shifted)-2
            while src >= 0 and shifted[src]["cached"] > index * rows.PAGE:
                prior = shifted[src].get("source_turns")
                older = prior[index] - len(extra) if prior else src - 1
                if older >= src:
                    raise ValueError("Cyclic page source")
                src = older
        if src < 0 or shifted[src]["cached"] > index * rows.PAGE:
            raise ValueError("P lookup does not lead to a computed page")
        sources.append(src+len(extra))
    last["source_turns"] = sources
    print("Observed P and D publishers:", records[p]["client_id"][:6], origin["client_id"][:6])
    return dict(case, turns=extra+shifted, decode_sources=[[page, len(extra)-1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--page", type=int, required=True, help="Zero-based page index")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.plan.resolve():
        parser.error("Keep the original plan for comparison")
    cases = json.loads(args.plan.read_bytes())
    cases[args.case] = refine(args.folder, cases[args.case], args.page)
    rows.export_plan(args.output, cases)


if __name__ == "__main__":
    main()
