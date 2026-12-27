"""Compare a single implementation switch on two audited fixed-arrival matrices.

python scripts/compare_v2_fixed_io.py --switch reuse_evicted_pages --off old01 old23 --on new01 new23 \
    --source closed/results.jsonl --output reuse.json

History totals count D L2->L1 completions by initiating reason. Unconfirmed
evictions concern prefetch only. Resident unresolved pages are right-censored.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_prefetch import Prefetch
from scripts.compare_v2_fixed import CORE, DEFAULT, build as fixed
from scripts.compare_v2_latency import aggregate
from scripts.run_v2_matrix import next_attempt, read
from scripts.v2_fixed_plans import FIXED_SWITCHES


def history(events, allow_elision):
    """Separate recovery from actual demand, even if there were no preemptions."""
    tracker, counts = Prefetch(), Counter()
    # P completion events between model entry and the first per-row step
    # record are observed in the forward itself. This is not GPU busy time.
    writes = []
    for e in events:
        tracker.observe(e)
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
    # Pre-progress archives have no such field and always ran the outer poll.
    cfg.setdefault("prefill_history_progress", 0)
    cfg.setdefault("decode_tiles", 0)
    elision = cfg.get("reuse_evicted_pages", 0)
    flag = cfg.pop(switch, None)
    if type(flag) is not int or flag != enabled:
        raise ValueError(f"Expected {switch}=0 off and 1 on")
    summary = read(folder / "results.summary.json")
    client = {k: v for k, v in summary["config"].items() if k not in ("url", "output", "fixed_arrivals")}
    signature = (cfg, client, summary["workload"], summary["slo"])
    outputs = {r["client_id"]: r["output_sha256"] for r in read_rows(folder / "results.jsonl")}
    moves = history(read_rows(folder / "events.jsonl"), elision and cfg["variant"] != "A")
    return run["end_unix_ns"], signature, outputs, moves


def build(off, on, source, switch="reuse_evicted_pages"):
    if read(source.with_suffix(".summary.json"))["config"].get("fixed_arrivals"):
        raise ValueError("Expected a closed-loop source")
    left, right = fixed(off, source), fixed(on, source)
    if left["plan_sha256"] != right["plan_sha256"] or left["rounds"].keys() != right["rounds"].keys():
        raise ValueError("Different fixed plans")
    counts = {v: [Counter(), Counter()] for v in DEFAULT}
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
