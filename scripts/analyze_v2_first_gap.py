"""Inspect one request's first Decode gap in an audited fixed-arrival replay.

python scripts/analyze_v2_first_gap.py fixed01 fixed23 --index 15 --report fixed.report.json \
    --output first_gap.json
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import quantiles
from scripts.analyze_v2_decode_completion import read_attempt
from scripts.compare_v2_fixed import CORE, DEFAULT, build as fixed
from scripts.compare_v2_latency import aggregate
from scripts.run_v2_matrix import next_attempt, read


NOTES = {
    "clock": "Milliseconds relative to the first D token. A batch completes at its first observed "
             "decode_step, including other rows. Neither runner_end nor decode_step is a GPU timestamp.",
    "depth": "Already submitted batches awaiting a first step at token 0. At depth two, submission "
             "requires a slot. The submission interval can overlap prior_wait and is not added twice.",
    "split": "client_first = prior_wait + own_step + tail_emit + delivery_delta. The last term is "
             "a signed change in delivery delay. own_step can include scheduling and other work.",
    "sensitivity": "For each adjacent pair, replace only the selected request's named component with "
                   "its same-round previous-version value, then re-rank every request's TPOT. "
                   "Components are separate arithmetic checks, not independent speedup estimates.",
}


def timeline(clients, batches, steps, tokens, index):
    """read_attempt already validated batch row order, shared timestamps and token IDs."""
    ids = {rid: c["index"] for rid, c in clients.items()}
    target = next((r for r, n in ids.items() if n == index), None)
    if target is None or len(tokens[target]) < 2:
        raise ValueError("Expected a fixed index with at least two output tokens")
    (_, start), (number, end) = tokens[target][:2]
    if not number or number > len(batches):
        raise ValueError("Missing first Decode batch")

    def ms(t):
        return (t - start) * 1000

    def batch(b):
        e, step = batches[b-1], steps[b-1]
        return dict(id=b, members=[ids[r] for r in e["rids"]], submit=ms(e["time"]),
                    runner_start=ms(step["runner_start"]), runner_end=ms(step["runner_end"]),
                    step=ms(step["time"]))

    # Equal timestamps cannot establish token-vs-batch order from separate event lists.
    if any(e["time"] == start for events in (batches, steps) for e in events[:number]):
        raise ValueError("Ambiguous first-token order")
    older = [batch(b) for b in range(1, number)
             if batches[b-1]["time"] < start < steps[b-1]["time"]]
    first = batch(number)
    prior = older[-1]["step"] if older else 0.
    slot = older[0]["step"] if len(older) == 2 else 0.
    if (len(older) > 2 or not 0 <= slot <= first["submit"] <= first["step"] <= ms(end)
            or prior > first["step"]):
        raise ValueError("Invalid first Decode timeline or overlap depth")
    times = clients[target]["token_times_s"]
    count = len(times) - 1
    client = (times[1] - times[0]) * 1000
    values = {c["index"]: (t[-1]-t[0])*1000/(len(t)-1) for c in clients.values()
              if len(t := c["token_times_s"]) > 1}
    ranked = sorted(values, key=values.get, reverse=True)
    return dict(intervals=count, rank=ranked.index(index)+1, top_two=ranked[:2],
                tpot=values[index], p99=quantiles(values.values())["p99"],
                client_first=client, later_total=(times[-1]-times[1])*1000,
                later_mean=(times[-1]-times[1])*1000/(count-1) if count>1 else None,
                d_first=ms(end), delivery_delta=client-ms(end),
                depth=len(older), pending=older, first=first, to_submit=first["submit"],
                wait_slot=slot, after_slot=first["submit"]-slot, to_step=first["step"],
                prior_wait=prior, own_step=first["step"]-prior, tail_emit=ms(end)-first["step"]), values


def sensitivity(before, after, values, index):
    if before["intervals"] != after["intervals"]:
        raise ValueError("Output length changed between versions")
    result = {"observed": after["p99"]}
    for key in ("client_first", "later_total", "prior_wait", "own_step", "delivery_delta", "whole"):
        replaced = dict(values)
        if key == "whole":
            replaced[index] = before["tpot"]
        else:
            replaced[index] += (before[key]-after[key]) / after["intervals"]
        result[key] = quantiles(replaced.values())["p99"]
    return result


def summary(rows):
    fields = ("client_first", "later_mean", "tpot", "p99", "to_submit", "wait_slot", "after_slot",
              "prior_wait", "own_step", "to_step", "tail_emit", "d_first", "delivery_delta")
    return dict(n=len(rows), rank=Counter(r["rank"] for r in rows),
                batches=Counter(len(r["first"]["members"]) for r in rows),
                median_ms={k: median(xs) if (xs := [r[k] for r in rows if r[k] is not None]) else None
                           for k in fields})


def build(roots, report, index=15):
    if type(index) is not int or index < 0:
        raise ValueError("Expected a nonnegative fixed request index")
    archive, audit = read(report), fixed(roots)
    names = sorted(audit["rounds"])
    if (any(archive[k] != audit[k] for k in ("plan_sha256", "source_plan_sha256"))
            or sorted(archive["rounds"]) != names or sorted(archive["runs"]) != names):
        raise ValueError("Report and fixed plan or rounds disagree")
    runs, versions, pairs = {}, {}, {}
    for name in names:
        meta, old = audit["rounds"][name], archive["rounds"][name]
        if meta["devices"] != old["devices"] or list(meta["order"]) != old["order"]:
            raise ValueError(f"Report GPU pair or order differs in {name}")
        runs[name] = {}
        for v in DEFAULT:
            measured = audit["runs"][name][v]
            if any(measured[k] != archive["runs"][name][v][k] for k in (*CORE, "requests")):
                raise ValueError(f"Report metrics differ in {name}/{v}")
            folder, done = next_attempt(Path(meta["root"]) / name / "s0" / v, True)
            if not done:
                raise ValueError("Incomplete fixed attempt")
            _, clients, batches, steps, tokens = read_attempt(folder)
            row, values = timeline(clients, batches, steps, tokens, index)
            if not math.isclose(row["p99"], measured["tpot_p99_ms"]):
                raise ValueError("Recomputed TPOT P99 differs from fixed report")
            runs[name][v] = row
            if v != DEFAULT[0]:
                key = prev+"->"+v
                pairs.setdefault(key, {})[name] = sensitivity(runs[name][prev], row, values, index)
            prev = v
    for v in DEFAULT:
        rows = [runs[n][v] for n in names]
        versions[v] = dict(summary(rows), by_depth={
            d: summary([r for r in rows if r["depth"] == d]) for d in sorted({r["depth"] for r in rows})})
    for key, rounds in pairs.items():
        before = key.split("->")[0]
        metrics = {}
        for k in rounds[names[0]]:
            stat = aggregate("tpot_p99_ms", {n: (runs[n][before]["p99"], rounds[n][k]) for n in names})
            stat["round_pct"] = stat.pop("seed_pct")
            metrics[k] = stat
        pairs[key] = dict(metrics=metrics, round_p99_ms=rounds)
    return dict(index=index, plan_sha256=audit["plan_sha256"], source_plan_sha256=audit["source_plan_sha256"],
                devices={n: audit["rounds"][n]["devices"] for n in names}, notes=NOTES,
                versions=versions, pairs=pairs, runs=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--index", type=int, default=15)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(args.roots, args.report, args.index)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
