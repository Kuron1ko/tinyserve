"""Check the #3 / #78 D-page allocation order on the fixed visit replay.

python scripts/analyze_v2_reserve_race.py dir01 dir23 [dir01 dir23 ...] \
    --source closed/results.jsonl --output race.json

Supply one or more matched matrix pairs for the same configuration. Replay
indices identify requests, not arrival ranks. Compare C (V2.2) to D (V2.3).
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_backpressure import request_waits, transitions
from scripts.analyze_v2_first_token import split
from scripts.compare_v2_fixed import build as fixed
from scripts.run_v2_matrix import next_attempt


# These indices have meaning only on the independent return workload.
VISIT_PLAN = "08e3fdc8bc1a26c205ef6bc8803cd4d3cf1356fa9d9a2a9b8f5ff55e5327345c"
WATCH = (3, 18, 83, 84)
PAIR = (3, 78)


def allocation(events, row, block):
    """Mark the full reservation, not a prefix pin or the CPU grant."""
    grants = [e for e in events if e["kind"] == "reserve_decision"]
    changes = [e for e in events if e["kind"] == "occupancy" and e["delta"] > 0]
    times = {}
    for e in events:
        if e["kind"] == "state" and e["state"] in ("wait_reserve", "wait_promote", "promoted", "commit", "done"):
            if e["state"] in times:
                raise ValueError("Repeated D state")
            times[e["state"]] = e["time"]
    if len(grants) != 1 or not {"wait_reserve", "commit", "done"} <= times.keys():
        raise ValueError("Incomplete D allocation")
    grant, = grants
    layer = grant["layer"]
    staged = layer == "cpu"
    if layer not in ("cpu", "gpu") or any((k in times) != staged for k in ("wait_promote", "promoted")):
        raise ValueError("Wrong D staging path")
    target = math.ceil((row["prompt_tokens"] + grant["headroom_tokens"])/block)
    need = grant["x"] - grant["restored_pages"]
    if (target != grant["x"] + grant["locked_pages"] or not 0 <= need <= target
            or (staged and not need) or len(changes) != int(need > 0)):
        raise ValueError("Inconsistent D page counts")
    # A GPU lease entirely covered by a hit has no positive occupancy event.
    at = grant["time"]
    if changes:
        change, = changes
        if change["reason"] != ("promotion" if staged else "reserve") or change["delta"] != need:
            raise ValueError("Invalid D occupancy change")
        at = change["time"]
    path = ([grant["time"], times["wait_promote"], at, times["promoted"]]
            if staged else [at, grant["time"]])
    clock = [times["wait_reserve"], *path, times["commit"], times["done"]]
    if not all(map(math.isfinite, clock)) or clock != sorted(clock):
        raise ValueError("Invalid D allocation chronology")
    return dict(layer=layer, target_pages=target, new_pages=need, free_at_grant=grant["free_pages"],
                grant_s=grant["time"], allocated_s=at, wait_promote_s=times.get("wait_promote"),
                promote_wait_ms=1000*(at-times.get("wait_promote", at)), done_s=times["done"])


def race(a, b):
    x, y = a["allocated_s"], b["allocated_s"]
    wait = a["wait_promote_s"]
    ready = b["wait_promote_s"] if b["layer"] == "cpu" else y
    return dict(first="3" if x < y else "78" if y < x else "tie",
                path=f"{a['layer']}/{b['layer']}", alloc3_minus_done78_ms=1000*(x-b["done_s"]),
                wait3_minus_ready78_ms=None if wait is None else 1000*(wait-ready),
                wait3_during78_ms=1000*max(0, min(x, b["done_s"])-max(wait if wait is not None else x, y)))


def analyze(rows, events, cfg):
    rows = list(rows)
    events = list(events)
    stages = split(rows, events)
    gates = transitions(events, cfg["pending_kv_bytes"], cfg["resume_kv_bytes"])
    waits = request_waits(events, rows, gates)
    requests = {r["index"]: r for r in rows}
    d = defaultdict(list)
    for e in events:
        if e.get("role") == "D" and e["kind"] in ("state", "occupancy", "reserve_decision"):
            d[e["rid"]].append(e)
    alloc = {i: allocation(d[requests[i]["request_id"]], requests[i], cfg["block_size"]) for i in PAIR}
    start, stop = alloc[3]["wait_promote_s"], alloc[3]["allocated_s"]
    session_ms, observations = defaultdict(float), {}
    for i, r in requests.items():
        session_ms[r["session_id"]] += stages[i]["ttft"]
        if i not in WATCH and i != 78:
            continue
        w, p = waits[r["client_id"]], stages[i]
        own = d[r["request_id"]]
        begin, = [e["time"] for e in own if e["kind"] == "state" and e["state"] == "wait_reserve"]
        grant, = [e["time"] for e in own if e["kind"] == "reserve_decision"]
        overlap = 0 if start is None else max(0, min(grant, stop)-max(begin, start))
        observations[i] = dict(ttft_ms=p["ttft"], p_hits=p["p_hits"], p_span_ms=p["prefill_span"],
                               admission_paused_ms=w["admission_paused_ms"], forward_paused_ms=w["forward_paused_ms"],
                               late_grant_ms=p["late_grant"], handoff_ms=p["handoff"],
                               reserve_during_wait3_ms=1000*overlap)
    focus = {requests[i]["session_id"] for i in WATCH}
    return dict(**race(alloc[3], alloc[78]), allocations=alloc, requests=observations, sessions_ms=dict(session_ms),
                all_ms=sum(session_ms.values()), focus_sessions_ms=sum(session_ms[s] for s in sorted(focus)),
                four_ms=sum(observations[i]["ttft_ms"] for i in WATCH))


def summarize(rounds):
    def change(get):
        values = [get(r["D"])-get(r["C"]) for r in rounds.values()]
        return dict(mean=fmean(values), median=median(values), increased=sum(x > 0 for x in values))

    example = next(iter(rounds.values()))["C"]
    stats = {}
    for v in ("C", "D"):
        trials = [r[v] for r in rounds.values()]
        stats[v] = dict(order=dict(Counter(t["first"] for t in trials)),
                        paths=dict(Counter(t["path"] for t in trials)),
                        wait3_gt_1s=sum(t["allocations"][3]["promote_wait_ms"] > 1000 for t in trials))
    diffs = {k: change(lambda t: t[k]) for k in ("all_ms", "focus_sessions_ms", "four_ms")}
    diffs["four_plus_78_ms"] = change(lambda t: t["four_ms"] + t["requests"][78]["ttft_ms"])
    diffs["sessions_ms"] = {s: change(lambda t: t["sessions_ms"][s]) for s in example["sessions_ms"]}
    diffs["requests"] = {i: {k: change(lambda t: t["requests"][i][k]) for k in fields}
                         for i, fields in example["requests"].items()}
    return dict(n=len(rounds), names=list(rounds), variants=stats, delta=diffs)


def grouped(rounds):
    groups = defaultdict(dict)
    for name, trial in rounds.items():
        groups[trial["C"]["first"]+"->"+trial["D"]["first"]][name] = trial
    return dict(all=summarize(rounds), by_order={k: summarize(v) for k, v in groups.items()})


def pairs(roots):
    if not roots or len(roots) % 2:
        raise ValueError("Supply (dir01 dir23) pairs")
    result = {}
    for left, right in zip(roots[::2], roots[1::2]):
        name = left.name[:-2]
        if (not name or not left.name.endswith("01") or right.name != name+"23"
                or left.parent.resolve() != right.parent.resolve() or name in result):
            raise ValueError("Mixed, reversed or duplicate matrix pair")
        result[name] = (left, right)
    return result


def build(roots, source):
    all_rounds, groups, common = {}, {}, {}
    for group, dirs in pairs(roots).items():
        report = fixed(dirs, source)
        if (report["source_plan_sha256"] != VISIT_PLAN or not report["source_checked"]
                or common.setdefault("plan", report["plan_sha256"]) != report["plan_sha256"]):
            raise ValueError("Expected one fixed visit plan across all groups")
        rounds = {}
        for name, spec in sorted(report["rounds"].items()):
            root = Path(spec["root"])
            if root != dirs[int(spec["devices"] == "2,3")]:
                raise ValueError("Mislabeled GPU pair")
            trial = rounds[name] = dict(devices=spec["devices"])
            for v in ("C", "D"):
                folder, ok = next_attempt(root/name/"s0"/v, True)
                if not ok or report["runs"][name][v]["d_preemptions"]:
                    raise ValueError("Expected complete trials without preemption")
                rows = sorted(read_rows(folder/"results.jsonl"), key=lambda r: r["index"])
                identity = {r["index"]: {k: r[k] for k in ("client_id", "session_id", "fixed_arrival_s",
                                                           "prompt_tokens", "requested_output_tokens")} for r in rows}
                if len(identity) != len(rows) or common.setdefault("requests", identity) != identity:
                    raise ValueError("Request identities differ")
                events = read_rows(folder/"events.jsonl")
                cfg = next(events)["config"]
                settings = {k: x for k, x in cfg.items() if k != "variant"}
                for option in ("prefill_chunk_recheck", "prefill_history_mask"):
                    settings.setdefault(option, 0)
                if cfg["variant"] != v or common.setdefault("settings", settings) != settings:
                    raise ValueError("Different effective settings, analyze arms separately")
                trial[v] = analyze(rows, events, cfg)
            all_rounds[f"{group}/{name}"] = trial
        groups[group] = grouped(rounds)
    return dict(plan_sha256=common["plan"], source_plan_sha256=VISIT_PLAN, settings=common["settings"],
                requests=common["requests"], groups=groups, pooled=grouped(all_rounds), rounds=all_rounds,
                note="delta = D minus C. Each sample sums selected client TTFT within a round. "
                     "four = #3/18/83/84, focus_sessions includes every turn of their sessions. "
                     "Order is by full GPU allocation on D, CPU grants do not count. "
                     "Wall intervals may overlap. Conditional means describe observations, not causal gains.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build(args.roots, args.source)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for order, stats in result["pooled"]["by_order"].items():
        delta = stats["delta"]
        print(f"{order} n={stats['n']} four {delta['four_ms']['mean']:+.1f} ms, "
              f"their sessions {delta['focus_sessions_ms']['mean']:+.1f} ms")


if __name__ == "__main__":
    main()
