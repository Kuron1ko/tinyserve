"""Replay unresolved off-side cases using actual P writers across sessions.

Only accept complete, uninterrupted P traces without chunk rechecks. For
direct D hits track the references retained at reservation, including any
released provisional hits. The original paired plan remains unchanged.
"""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import token_digest
from scripts.analyze_v2 import read_rows
from scripts.check_v2_fixed_outputs import check_plan
from scripts.check_v2_recheck_origins import extract
from scripts.check_v2_trace_rows import PAGE


def direct_owners(events, target, count):
    """Map a directly allocated D page back to its sender and prompt index."""
    live, owners, grants = defaultdict(dict), {}, {}
    for e in events:
        if e.get("role") != "D":
            continue
        kind, rid = e["kind"], e.get("rid")
        if kind in ("recover", "preempt_plan"):
            raise ValueError("Unsupported repeated D reservation")
        if kind == "cache_ref":
            slot = e["page"], e["version"]
            current = live[rid]
            if e["action"] == "release":
                del current[slot]
                continue
            if slot in current or e["action"] not in ("hit", "allocate"):
                raise ValueError("Ambiguous D reference")
            if e["action"] == "allocate":
                if slot in owners:
                    raise ValueError("Reused D generation")
                owners[slot] = rid, len(current)
            current[slot] = e["action"]
        elif kind == "reserve_decision":
            if rid in grants:
                raise ValueError("Repeated D grant")
            grants[rid] = e
            if rid != target:
                continue
            keys = [slot for slot, action in live[rid].items() if action == "hit"]
            if (len(keys) != count or e["layer"] != "gpu" or e["locked_pages"] != count
                    or e["matched"] != count * PAGE):
                raise ValueError("Expected only direct D hits")
            sources = []
            for i, slot in enumerate(keys):
                sender, page = owners[slot]
                grant = grants[sender]
                if page != i or grant["layer"] != "gpu" or grant["matched"] > i * PAGE:
                    raise ValueError("Not a directly transmitted D page")
                sources.append(sender)
            return sources
    raise ValueError("No target grant")


def producers(steps, records, target, senders):
    batches = defaultdict(list)
    origin, dependencies = {}, {}
    for _, group in groupby(steps, key=lambda row: row[0]):
        rows = list(group)
        for _, rid, start, n, before, written in rows:
            sources = []
            if len(before) * PAGE != start or len(written) != (n + PAGE-1)//PAGE:
                raise ValueError("Unexpected P page count")
            for i, slot in enumerate(before):
                writer, pos = origin[slot]
                if pos != i:
                    raise ValueError("Changed producer page index")
                sources.append(writer)
            if rid not in dependencies:
                dependencies[rid] = sources
            elif sources[:len(dependencies[rid])] != dependencies[rid]:
                raise ValueError("Prefix changed during prefill")
            for i, slot in enumerate(written, start//PAGE):
                if slot in origin:
                    raise ValueError("Duplicate P writer")
                origin[slot] = rid, i
            batches[rid].append([[other == rid, s, m, records[other]["input_tokens"]]
                                 for _, other, s, m, _, _ in rows])

    turns, index, visiting = [], {}, set()

    def visit(rid):
        if rid in index:
            return index[rid]
        if rid in visiting:
            raise ValueError("Cyclic P lineage")
        visiting.add(rid)
        parents = [visit(writer) for writer in dependencies[rid]]
        visiting.remove(rid)
        index[rid] = len(turns)
        turns.append(dict(digest=records[rid]["input_sha256"], source_turns=parents,
                          cached=PAGE*len(parents), batches=batches[rid]))
        return index[rid]

    decode = []
    for i, sender in enumerate(senders):
        # A sender may itself have reused the page from another P request.
        if records[sender]["input_tokens"] < (i+1)*PAGE:
            raise ValueError("Incomplete sender page")
        parents = dependencies[sender]
        decode.append([i, visit(parents[i] if i < len(parents) else sender)])
    if visit(target) != len(turns)-1:
        raise ValueError("Target must be the final replay row")
    return turns, decode


def refine(folder, case):
    records = {r["request_id"]: r for r in read_rows(folder / "results.jsonl")}
    target, = [rid for rid, r in records.items() if r["input_sha256"] == case["turns"][-1]["digest"]]
    tokens = records[target]["output_token_ids"][:len(case["decode"])+1]
    if token_digest(tokens) != case["expected_sha256"]:
        raise ValueError("Wrong replay source")
    path = folder / "events.jsonl"
    steps, restored = extract(path)
    if restored:
        raise ValueError("Cannot refine chunk rechecks")
    count = case.get("substituted_d_pages", 0)
    senders = direct_owners(read_rows(path), target, count) if count else []
    turns, decode = producers(steps, records, target, senders)
    previous = case["turns"][-1]
    if (previous["cached"] != turns[-1]["cached"] or previous["batches"] != turns[-1]["batches"]):
        raise ValueError("Target batch differs from original plan")
    return dict(case, turns=turns, decode_sources=decode)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--off", type=Path, required=True, nargs=2)
    for name in ("plan", "verification", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    plan = json.loads(args.plan.read_bytes())
    report = json.loads(args.verification.read_bytes())
    check_plan(plan)
    if (plan["switch"] != "prefill_history_mask" or plan["switch"] != report["switch"]
            or plan["plan_sha256"] != report["plan_sha256"] or not report["unreproduced"]):
        cli.error("Expected a matching mask verification with unresolved cases")
    selected = {}
    for name in report["unreproduced"]:
        trial, version, _, side = name.split("/")
        if side != "off" or trial not in {f"fixed{i:02}" for i in range(1, 11)} or version not in (
                "A", "B0", "B", "C", "D"):
            cli.error("Expected fixed off-side trials")
        folder, = [p for root in args.off if (p := root/trial/"s0"/version/"attempt_001").is_dir()]
        peer = name.rsplit("/", 1)[0] + "/on"
        selected[peer] = plan["cases"][peer]
        selected[name] = refine(folder, plan["cases"][name])
    refined = dict(plan, cases=selected)
    check_plan(refined)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(refined, f, allow_nan=False)


if __name__ == "__main__":
    main()
