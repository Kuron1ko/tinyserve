r"""Measure P forward overlap with the wait for a prefix walk.

python scripts/analyze_v2_prefill_interference.py dir01 dir23 \
    --source closed/results.jsonl --output interference.json

Use one configuration at a time. The fixed visit plan identifies indices
#25/#26 as adjacent turns, and #20 as a request from another session.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_first_token import mean, split, tail
from scripts.analyze_v2_prefix_lifetime import OUTCOMES, replay as lifetime
from scripts.analyze_v2_reserve_race import VISIT_PLAN
from scripts.compare_v2_fixed import build as fixed
from scripts.run_v2_matrix import next_attempt, read


FOCUS = (20, 25, 26)
NOTE = ("Indices are plan indices. Wait runs from global request to P's first retained pin, "
        "or to the lookup event on a miss. A batch ends at the first prefill_step marker "
        "for its start_s. Host intervals include launch gaps. Intersections are descriptive, "
        "not GPU time or causal delay. A shared batch counts once within each wait. "
        "The #26 intersection is a subset of all overlapping forwards. A sum of TTFTs "
        "is not elapsed wall time. Prefix outcomes count eligible same-session P pages. "
        "D minus C deltas use matched trials. Times are in ms.")


def batches(events, indices):
    """Co-batched rows emit staggered events after the same runner call."""
    ends, members = {}, defaultdict(set)
    for e in events:
        if e.get("role") != "P" or e["kind"] != "prefill_step":
            continue
        i = indices[e["rid"]]
        start, stop = e["start_s"], e["time"]
        if not math.isfinite(start) or not math.isfinite(stop) or start > stop or i in members[start]:
            raise ValueError("Invalid or duplicate P forward row")
        ends[start] = min(ends.get(start, stop), stop)
        members[start].add(i)
    result = []
    for start in sorted(ends):
        if result and start < result[-1][1]:
            raise ValueError("Overlapping P forward clocks")
        result.append((start, ends[start], members[start]))
    return result


def analyze(rows, events, inventory):
    """inventory is the validated lifetime replay, including first-pin times."""
    indices = {r["request_id"]: r["index"] for r in rows}
    if len(indices) != len(rows) or len(set(indices.values())) != len(rows):
        raise ValueError("Duplicate request")
    arrivals, lookup, d_hits = {}, {}, {}
    for e in events:
        kind, role = e["kind"], e.get("role")
        if kind == "request" and role == "global":
            arrivals[indices[e["rid"]]] = e["time"]
        elif kind == "cache_lookup" and role == "P":
            lookup[indices[e["rid"]]] = e["time"]
        elif kind == "cache_lookup" and role == "D":
            d_hits[indices[e["rid"]]] = len(e["levels"])
    intervals = batches(events, indices)
    own = defaultdict(list)
    for interval in intervals:
        for i in interval[2]:
            own[i].append(interval)
    expected = set(indices.values())
    if not set(FOCUS) <= expected or any(x.keys() != expected for x in (arrivals, lookup, d_hits, own)):
        raise ValueError("Incomplete visit trace")
    stages = split(rows, events)
    details = {}
    for row in rows:
        i = row["index"]
        cache = inventory[row["client_id"]]
        wait, confirm = cache["wait_ms"], cache["confirm_ms"]
        arrival = arrivals[i]
        walk = arrival + wait / 1000
        if (not all(map(math.isfinite, (arrival, wait, confirm))) or min(wait, confirm) < 0
                or not math.isclose(wait + confirm, stages[i]["to_lookup"], abs_tol=1e-5)
                or lookup[i] > own[i][0][0]):
            raise ValueError("Invalid P walk or forward chronology")
        total = with26 = 0.
        for start, end, participants in intervals:
            if start >= walk:
                break
            ms = 1000 * max(0., min(end, walk) - max(start, arrival))
            total += ms
            if 26 in participants:
                with26 += ms
        c = cache["counts"]
        details[i] = dict(stages[i], **{k: c[k] for k in OUTCOMES}, d_hits=d_hits[i],
                          eligible=c["total"], hit_l1=c["hit_l1"], hit_l2=c["hit_l2"],
                          wait_ms=wait, confirm_ms=confirm, wait_forward_ms=total,
                          wait_with_26_ms=with26,
                          forward_ms=1000*sum(end-start for start, end, _ in own[i]))
    focus = dict(arrival_20_minus_26_ms=1000*(arrivals[20]-arrivals[26]),
                 last_26_after_20=own[26][-1][1] > arrivals[20],
                 shared_20_26=any(26 in members for _, _, members in own[20]),
                 full_hit_20=details[20]["confirmed"] == details[20]["eligible"] > 0,
                 wait_20_with_26_ms=details[20]["wait_with_26_ms"],
                 ttft_25_26_ms=details[25]["ttft"] + details[26]["ttft"],
                 ttft_20_25_26_ms=sum(details[i]["ttft"] for i in FOCUS))
    return dict(requests=details, focus=focus, ttft_mean_ms=fmean(x["ttft"] for x in stages.values()),
                ttft_p99_ms=tail(stages)[1]["ttft"])


def summarize(rounds):
    """Average per-request fields across rounds. Count binary focus events."""
    example = next(iter(rounds.values()))["C"]
    versions = {}
    for v in ("C", "D"):
        runs = [r[v] for r in rounds.values()]
        focus = {}
        for k, value in example["focus"].items():
            op = sum if isinstance(value, bool) else fmean
            focus[k] = op(r["focus"][k] for r in runs)
        versions[v] = dict(focus=focus, requests={
            i: mean([r["requests"][i] for r in runs]) for i in example["requests"]})

    def change(get):
        values = [get(r["D"]) - get(r["C"]) for r in rounds.values()]
        return dict(mean=fmean(values), median=median(values), increased=sum(x > 0 for x in values))

    changes = {i: {k: change(lambda r: r["requests"][i][k]) for k in fields}
               for i, fields in example["requests"].items()}
    focus = {k: change(lambda r: r["focus"][k]) for k in example["focus"] if k.endswith("_ms")}
    return dict(n=len(rounds), versions=versions, delta=dict(requests=changes, focus=focus))


def build(roots, source):
    audit = fixed(roots, source)
    if not audit["source_checked"] or audit["source_plan_sha256"] != VISIT_PLAN:
        raise ValueError("Expected the independent fixed visit replay")
    common, rounds = {}, {}
    for name, spec in sorted(audit["rounds"].items()):
        trial = rounds[name] = dict(devices=spec["devices"])
        for v in ("C", "D"):
            folder, ok = next_attempt(Path(spec["root"])/name/"s0"/v, True)
            expected = audit["runs"][name][v]
            if not ok or expected["d_preemptions"]:
                raise ValueError("Expected a completed replay without preemption")
            events = read_rows(folder/"events.jsonl")
            cfg = next(events)["config"]
            settings = {k: x for k, x in cfg.items() if k != "variant"}
            settings.setdefault("p_send_done_batch", 2)
            if (cfg["variant"] != v or cfg.get("prefill_chunk_recheck")
                    or common.setdefault("settings", settings) != settings):
                raise ValueError("Different settings or chunk recheck enabled")
            rows = sorted(read_rows(folder/"results.jsonl"), key=lambda r: r["index"])
            identity = {r["index"]: {k: r[k] for k in ("client_id", "session_id", "turn", "fixed_arrival_s")}
                        for r in rows}
            if common.setdefault("requests", identity) != identity:
                raise ValueError("Unpaired visit requests")
            events = list(events)
            entries = read(folder/"results.plan.json")["entries"]
            history = lifetime(events, entries, rows, cfg["block_size"])["requests"]
            result = analyze(rows, events, history)
            if (len(rows) != expected["requests"] or any(
                    not math.isclose(result[k], expected[k], abs_tol=1e-5)
                    for k in ("ttft_mean_ms", "ttft_p99_ms"))):
                raise ValueError("TTFT or request count mismatch")
            trial[v] = result
    return dict(plan_sha256=audit["plan_sha256"], source_plan_sha256=VISIT_PLAN,
                rounds=rounds, summary=summarize(rounds), note=NOTE, **common)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    stats = report["summary"]
    for v, data in stats["versions"].items():
        f = data["focus"]
        print(f"{v} #20 wait {data['requests'][20]['wait_ms']:.2f} ms, "
              f"overlap with #26 {f['wait_20_with_26_ms']:.2f} ms, shared {f['shared_20_26']}/{stats['n']}")
    for i in FOCUS:
        delta = stats["delta"]["requests"][i]["ttft"]
        print(f"#{i} D-C TTFT {delta['mean']:+.2f} ms, slower {delta['increased']}/{stats['n']}")


if __name__ == "__main__":
    main()
