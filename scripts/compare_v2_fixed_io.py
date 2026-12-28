"""Compare a single implementation switch on two audited fixed-arrival matrices.

python scripts/compare_v2_fixed_io.py --switch reuse_evicted_pages --off old01 old23 --on new01 new23 \
    --source closed/results.jsonl --output reuse.json

History totals count D L2->L1 completions by initiating reason. Unconfirmed
evictions concern prefetch only. Resident unresolved pages are right-censored.
For reuse_staged_prefix, wire_bytes sums all P transfers including direct
GPU grants, page padding and separately listed rebuilds. wire_valid_bytes
counts just the uncached prompt tokens. d2h_bytes and h2d_bytes are staging
copies, excluding history traffic. cpu_pages counts newly reserved host pages.
history_batch_pages compares 1 vs 4 with legacy scatter. history_scatter4
compares legacy vs fused scatter at a fixed four pages per history task.
For prefill_chunk_recheck, A is an A/A control with the flag off in both arms.
For p_send_done_queue_size, compare 2 vs 32 P send receipts (no payload).
For p_send_done_batch, poll at most 2 vs 32 receipts with 32 slots.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_prefetch import Prefetch
from scripts.compare_v2_fixed import CORE, DEFAULT, build as fixed
from scripts.compare_v2_latency import aggregate
from scripts.run_v2_matrix import CHUNK_RECHECK, next_attempt, read
from scripts.v2_fixed_plans import FIXED_SWITCHES, HISTORY_PAGES, HISTORY_SCATTER, SEND_BATCH, SEND_QUEUE


STAGING = "reuse_staged_prefix"
STAGE_EVENTS = {("global", "request"), ("P", "transfer"), ("D", "reserve_decision"),
                ("D", "stage_copy"), ("D", "cache_lookup")}


def staging(events, variant, enabled, requests):
    """Cross-check grants, logical hits, physical wire payloads and both host directions."""
    prompts, grants, lookups, chunks = {}, {}, {}, defaultdict(dict)
    copies = Counter()
    counts = Counter()
    for e in events:
        kind, rid = e["kind"], e["rid"]
        if kind == "transfer":
            seq = e["chunk_seq"]
            if seq in chunks[rid] or e["bytes"] <= 0:
                raise ValueError("Invalid or duplicate P transfer")
            chunks[rid][seq] = e["bytes"]
        elif kind == "stage_copy":
            if e["direction"] not in ("L1->L2", "L2->L1") or e["bytes"] <= 0:
                raise ValueError("Invalid staging copy")
            copies[rid, e["direction"]] += e["bytes"]
        else:
            target = {"request": prompts, "reserve_decision": grants, "cache_lookup": lookups}[kind]
            if rid in target:
                raise ValueError(f"Duplicate {kind}")
            target[rid] = e
    if (len(prompts) != requests or grants.keys() != prompts.keys() or lookups.keys() != prompts.keys()
            or any(rid not in grants for rid, _ in copies)
            or any(not rid.startswith("rebuild:") for rid in chunks.keys() - grants.keys())):
        raise ValueError("Incomplete staging trace")
    for rid, grant in grants.items():
        hit = lookups[rid]
        block, prompt = prompts[rid]["block_size"], prompts[rid]["prompt_tokens"]
        layer, size, new = grant["layer"], grant["page_bytes"], grant["cpu_pages"]
        reused = grant.get("staged_l2_pages", 0)
        if (layer not in ("gpu", "cpu") or block <= 0 or size <= 0 or size % block
                or type(reused) is not int or reused < 0 or new < 0
                or (reused and (not enabled or variant not in ("B", "C", "D") or layer != "cpu"))):
            raise ValueError("Invalid staged prefix grant")
        matched = grant["matched"]
        if (hit.get("staged_l2_pages", 0) != reused or hit["matched_tokens"] != matched
                or hit["l1_pages"] != grant["locked_pages"]
                or hit["l2_pages"] != grant["restored_pages"] + reused
                or (hit["l1_pages"] + hit["l2_pages"]) * block != matched or matched > prompt
                or (reused and hit["levels"][-reused:] != [2] * reused)):
            raise ValueError("Grant disagrees with confirmed D lookup")
        missing = (prompt - matched + block - 1) // block
        if (new != (missing if layer == "cpu" else 0)
                or copies[rid, "L1->L2"] != new * size or copies[rid, "L2->L1"] != (new + reused) * size):
            raise ValueError("Staging copy bytes differ from the new and reused pages")
        wire = chunks.get(rid, {})
        if (set(wire) != set(range(len(wire))) or any(n % size for n in wire.values())
                or sum(wire.values()) != missing * size):
            raise ValueError("P transfer differs from the unmatched prompt suffix")
        counts.update(requests=1, cpu_grants=int(layer == "cpu"), reused_requests=int(reused > 0),
                      staged_l2_pages=reused, staged_l2_bytes=reused * size, cpu_pages=new,
                      d_l1_pages=hit["l1_pages"], d_l2_pages=hit["l2_pages"], matched_tokens=matched,
                      d2h_bytes=copies[rid, "L1->L2"], h2d_bytes=copies[rid, "L2->L1"],
                      prompt_tokens=prompt, wire_tokens=prompt-matched, wire_valid_bytes=(prompt-matched)*(size//block),
                      gpu_wire_bytes=missing*size if layer == "gpu" else 0)
    counts["rebuild_wire_bytes"] = sum(sum(chunks[r].values()) for r in chunks.keys() - grants.keys())
    counts["wire_bytes"] = sum(sum(x.values()) for x in chunks.values())
    return counts


def history(events, allow_elision, *, staged=None):
    """Separate recovery from actual demand, even if there were no preemptions."""
    tracker, counts = Prefetch(), Counter()
    # P completion events between model entry and the first per-row step
    # record are observed in the forward itself. This is not GPU busy time.
    writes = []
    for e in events:
        tracker.observe(e)
        if (staged is not None and (e.get("role"), e["kind"]) in STAGE_EVENTS
                and (e["kind"] != "cache_lookup" or e.get("reason", "demand") == "demand")):
            staged.append(e)
        if e.get("role") == "P":
            if e["kind"] == "cache_move" and e["direction"] == "L1->L2":
                writes.append(e["time"])
                counts["P", "writebacks"] += 1
                counts["P", "elapsed_ms"] += e["elapsed_ms"]
            elif e["kind"] == "prefill_step" and writes:
                counts["P", "in_forward"] += sum(e["start_s"] <= t <= e["time"] for t in writes)
                writes.clear()
        if e.get("role") == "D" and e["kind"] == "cache_move" and e["direction"] == "L2->L1":
            reason = e["reason"]
            elided = e.get("copy_elided", False)
            if reason not in ("demand", "prefetch", "restore") or (elided and not allow_elision):
                raise ValueError("Unexpected promotion reason or elision with reuse disabled")
            counts[reason, "pages"] += 1
            counts[reason, "elided_pages"] += int(elided)
            counts[reason, "physical_bytes"] += e["bytes"]
            counts[reason, "logical_bytes"] += e.get("logical_bytes", e["bytes"])
    c = tracker.finish([])
    for k in ("confirmed", "evicted_unconfirmed", "unresolved"):
        counts["prefetch", k] = c[k]
    return counts


def totals(counts):
    out, total = {}, Counter()
    for reason in ("demand", "prefetch", "restore"):
        out[reason] = {k: counts[reason, k] for k in ("pages", "elided_pages", "physical_bytes", "logical_bytes")}
        out[reason]["physical_pages"] = out[reason]["pages"] - out[reason]["elided_pages"]
        total.update(out[reason])
    out["prefetch"].update({k: counts["prefetch", k] for k in ("confirmed", "evicted_unconfirmed", "unresolved")})
    return dict(out, total=dict(total), p_history={k: counts["P", k] for k in
                                                 ("writebacks", "elapsed_ms", "in_forward")})


def inspect(folder, enabled, previous_end, switch="reuse_evicted_pages"):
    run = read(folder / "run.json")
    if not previous_end <= run["start_unix_ns"] < run["end_unix_ns"]:
        raise ValueError("Actual execution order does not match fixed matrix")
    cfg = read(folder / "reset.json")["config"]
    if switch not in FIXED_SWITCHES:
        raise ValueError("Unexpected implementation switch")
    # Controls recorded before these options existed used their disabled paths.
    for name in ("prefill_history_progress", "decode_tiles", "decode_qkv", "reuse_staged_prefix",
                 "prefill_history_mask", HISTORY_SCATTER, CHUNK_RECHECK):
        cfg.setdefault(name, 0)
    if (switch == "prefill_history_mask" or cfg["prefill_history_mask"]) and cfg.get("prefill_tiles") != 1:
        raise ValueError("prefill_history_mask requires wide tiles on both sides")
    pages = cfg.setdefault(HISTORY_PAGES, 1)
    if type(pages) is not int or pages < 1:
        raise ValueError("Invalid history_batch_pages in reset configuration")
    if switch != SEND_QUEUE:
        cfg.setdefault(SEND_QUEUE, 2)
    if type(cfg.get(SEND_QUEUE)) is not int or cfg[SEND_QUEUE] < 1:
        raise ValueError("Expected an explicit P send queue size in the reset configuration")
    batch = cfg.setdefault(SEND_BATCH, 2)
    if (type(batch) is not int or batch not in (2, 32) or batch == 32 and cfg[SEND_QUEUE] < 32
            or switch == SEND_BATCH and cfg[SEND_QUEUE] != 32):
        raise ValueError("Unexpected P send receipt capacity or poll limit")
    for name in FIXED_SWITCHES:
        if name in (HISTORY_PAGES, SEND_QUEUE, SEND_BATCH):
            continue
        flag = cfg.get(name, 0)
        if type(flag) is not int or flag not in (0, 1):
            raise ValueError(f"Invalid {name} in reset configuration")
    if (switch == HISTORY_SCATTER or cfg[HISTORY_SCATTER]) and pages != 4:
        raise ValueError("history_scatter4 requires history_batch_pages=4 on both sides")
    if switch == HISTORY_PAGES and cfg[HISTORY_SCATTER]:
        raise ValueError("history_batch_pages requires history_scatter4=0 on both sides")
    elision = cfg.get("reuse_evicted_pages", 0)
    flag = cfg.pop(switch, None)
    arms = (1, 4) if switch == HISTORY_PAGES else (0, 1)
    if switch in (SEND_QUEUE, SEND_BATCH):
        arms = (2, 32)
    if switch == CHUNK_RECHECK and cfg["variant"] == "A":
        arms = (0, 0)
    if type(flag) is not int or flag != arms[enabled]:
        raise ValueError(f"Expected {switch}={arms[0]} off and {arms[1]} on")
    summary = read(folder / "results.summary.json")
    client = {k: v for k, v in summary["config"].items() if k not in ("url", "output", "fixed_arrivals")}
    signature = (cfg, client, summary["workload"], summary["slo"])
    outputs = {r["client_id"]: r["output_sha256"] for r in read_rows(folder / "results.jsonl")}
    staged = [] if switch == STAGING else None
    moves = history(read_rows(folder / "events.jsonl"), elision and cfg["variant"] != "A", staged=staged)
    if staged is not None:
        counts = staging(staged, cfg["variant"], enabled, run["requests"])
        moves.update({("staging", k): n for k, n in counts.items()})
    return run["end_unix_ns"], signature, outputs, moves


def build(off, on, source, switch="reuse_evicted_pages"):
    for root in (*off, *on):
        if read(root / "matrix.json").get("audit_send_done"):
            raise ValueError("Diagnostic send queue timings cannot be used for latency comparisons")
    if read(source.with_suffix(".summary.json"))["config"].get("fixed_arrivals"):
        raise ValueError("Expected a closed-loop source")
    left, right = fixed(off, source), fixed(on, source)
    if left["plan_sha256"] != right["plan_sha256"] or left["rounds"].keys() != right["rounds"].keys():
        raise ValueError("Different fixed plans")
    counts = {v: [Counter(), Counter()] for v in DEFAULT}
    stages = {v: {} for v in DEFAULT}
    greedy = {v: Counter(compared=0, mismatches=0) for v in DEFAULT}
    last_end = Counter()
    for name in sorted(left["rounds"]):
        pair = [report["rounds"][name] for report in (left, right)]
        if any(pair[0][k] != pair[1][k] for k in ("devices", "order")):
            raise ValueError("Different physical pairs or execution order")
        for v in pair[0]["order"]:
            sides = []
            for enabled, item in enumerate(pair):
                folder, done = next_attempt(Path(item["root"]) / name / "s0" / v, True)
                if not done:
                    raise ValueError("Missing completed trial")
                key = enabled, item["devices"]
                last_end[key], signature, outputs, moves = inspect(folder, enabled, last_end[key], switch)
                sides.append((signature, outputs))
                counts[v][enabled].update(moves)
                if switch == STAGING:
                    stages[v].setdefault(name, []).append({k: n for (kind, k), n in moves.items()
                                                           if kind == "staging"})
            (sig0, a), (sig1, b) = sides
            if sig0 != sig1 or a.keys() != b.keys():
                raise ValueError("Changed settings, workload, SLO or request set")
            greedy[v].update(compared=len(a), mismatches=sum(a[k] != b[k] for k in a))
    versions = {}
    for v in DEFAULT:
        metrics = {}
        for k in CORE:
            stat = aggregate(k, {n: (left["runs"][n][v][k], right["runs"][n][v][k]) for n in left["rounds"]})
            stat["round_pct"] = stat.pop("seed_pct")
            metrics[k] = stat
        versions[v] = dict(metrics=metrics, greedy=dict(greedy[v]),
                           history=dict(off=totals(counts[v][0]), on=totals(counts[v][1])))
        if switch == CHUNK_RECHECK:
            versions[v]["effective_switch"] = dict(off=0, on=int(v != "A"))
            versions[v]["comparison"] = "A/A" if v == "A" else "off/on"
        if switch == STAGING:
            staged = {side: {k: n for (kind, k), n in subtotal.items() if kind == "staging"}
                      for side, subtotal in zip(("off", "on"), counts[v])}
            staged["rounds"] = {name: dict(off=a, on=b) for name, (a, b) in stages[v].items()}
            staged["metrics"] = {}
            for k in ("wire_bytes", "wire_valid_bytes", "cpu_pages", "d2h_bytes", "h2d_bytes"):
                stat = aggregate(k, {n: (a[k], b[k]) for n, (a, b) in stages[v].items()})
                stat["round_pct"] = stat.pop("seed_pct")
                staged["metrics"][k] = stat
            versions[v]["staging"] = staged
    return dict(switch=switch, plan_sha256=left["plan_sha256"], source_plan_sha256=left["source_plan_sha256"],
                versions=versions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switch", choices=FIXED_SWITCHES, required=True)
    for side in ("off", "on"):
        parser.add_argument("--" + side, type=Path, nargs=2, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(args.off, args.on, args.source, args.switch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
