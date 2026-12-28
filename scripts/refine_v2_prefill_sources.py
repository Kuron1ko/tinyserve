"""Replay unresolved fixed-arrival cases using actual P writers across sessions.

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
from scripts.check_v2_fixed_outputs import adjacent, check_plan
from scripts.compare_v2_fixed import DEFAULT
from scripts.check_v2_recheck_origins import extract
from scripts.check_v2_trace_rows import PAGE
from scripts.v2_fixed_plans import HISTORY_MASK, SEND_BATCH, SEND_QUEUE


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


def resolve(plan, report, roots, *, source=None):
    check_plan(plan)
    switch = plan["switch"]
    names = report["unreproduced"]
    if (switch not in (HISTORY_MASK, SEND_QUEUE, SEND_BATCH, "fixed_versions") or switch != report["switch"]
            or plan["plan_sha256"] != report["plan_sha256"] or plan["mode"] != report["mode"]
            or not names or len(names) != len(set(names)) or not set(names) <= plan["cases"].keys()
            or report["shapes"] != len(plan["cases"]) or report["reproduced"]+len(names) != report["shapes"]):
        raise ValueError("Expected a matching verification with unresolved cases")
    if switch == "fixed_versions":
        # Exported batch rows are tuples in memory and arrays on disk.
        if (not source or not roots.get("adjacent") or roots.get("off") or roots.get("on")
                or json.loads(json.dumps(adjacent(roots["adjacent"], source), allow_nan=False)) != plan):
            raise ValueError("Expected original adjacent roots, arrival source and paired plan")
    elif source or roots.get("adjacent"):
        raise ValueError("Only adjacent comparisons take an arrival source here")
    selected = {}
    for name in names:
        trial, version, _, side = name.split("/")
        arm = side
        if switch == "fixed_versions":
            arm = "adjacent"
            if version not in {a+"-"+b for a, b in zip(DEFAULT, DEFAULT[1:])}:
                raise ValueError("Invalid adjacent versions")
            version = version.split("-")[int(side == "on")]
        if not roots.get(arm) or trial not in {f"fixed{i:02}" for i in range(1, 11)} or version not in DEFAULT:
            raise ValueError(f"Expected fixed trials and --{arm} roots")
        folder, = [p for root in roots[arm] if (p := root/trial/"s0"/version/"attempt_001").is_dir()]
        cfg = json.loads((folder/"reset.json").read_bytes())["config"]
        expected = (32 if switch == SEND_BATCH or side == "on" else 2,
                    32 if switch == SEND_BATCH and side == "on" else 2)
        if (cfg["variant"] != version or cfg.get(HISTORY_MASK) or cfg.get("prefill_chunk_recheck")
                or (switch == HISTORY_MASK and side != "off")
                or (switch in (SEND_QUEUE, SEND_BATCH) and (cfg.get(SEND_QUEUE), cfg.get(SEND_BATCH, 2)) != expected)):
            raise ValueError(f"Unexpected replay arm for {name}")
        peer = name.rsplit("/", 1)[0] + ("/on" if side == "off" else "/off")
        selected.setdefault(peer, plan["cases"][peer])
        selected[name] = refine(folder, plan["cases"][name])
    refined = dict(plan, cases=selected)
    check_plan(refined)
    return refined


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arm in ("off", "on", "adjacent"):
        cli.add_argument("--"+arm, type=Path, nargs=2)
    cli.add_argument("--source", type=Path, help="Original closed-loop results for --adjacent")
    for name in ("plan", "verification", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    plan = json.loads(args.plan.read_bytes())
    report = json.loads(args.verification.read_bytes())
    refined = resolve(plan, report, dict(off=args.off, on=args.on, adjacent=args.adjacent), source=args.source)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(refined, f, allow_nan=False)


if __name__ == "__main__":
    main()
