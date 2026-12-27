"""Locate fixed-arrival ITL tails relative to each round's A client P99.

python scripts/analyze_v2_fixed_itl.py fixed01 fixed23 --source closed/results.jsonl \
    --versions B0 B C D --by-device --output fixed_itl.json
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import quantiles
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_intervals import BURST, PHASES, analyze
from scripts.compare_v2_fixed import DEFAULT, build as fixed
from scripts.compare_v2_latency import aggregate
from scripts.run_v2_matrix import next_attempt, read


NOTES = {
    "threshold": "Strictly above A's all-gap client P99 in the same round, including for D and each segment.",
    "unit": "One adjacent token pair per request. First is token 0 to 1, later includes every remaining gap.",
    "paired": "P99 changes are medians of within-round percentages. Counts sum gaps across rounds.",
    "activity": "Overlapping D activity during the D gap. Categories can overlap. One count per gap per "
                "category. History includes nonzero writeback, demand and prefetch. Observed movement spans "
                "include queueing and polling. They do not establish GPU busy time or causation.",
    "delta": "Client minus D ITL is a signed change in delivery delay, not one-way latency.",
    "index": "Zero-based plan index and later token index. Batch IDs are scoped to round and version.",
    "hit_indices": "Requests pinning GPU hits during a slow D interval. Pins can be provisional. "
                   "Concurrent hit ownership does not identify the source of a particular DMA.",
}


def intervals(events, clients, indices, name):
    """Use shared interval reconstruction and retain the actual D batch membership."""
    refs, batches, hits = defaultdict(list), {}, []

    def trace():
        for e in events:
            if e.get("role") == "D":
                if e["kind"] == "cache_ref":
                    refs[e["action"]].append(e["time"])
                    if e["action"] == "hit":
                        hits.append(indices[clients[e["rid"]]["client_id"]])
                elif e["kind"] == "decode_batch":
                    number = e.get("batch_id", len(batches) + 1)
                    batches[number] = tuple(indices[clients[r]["client_id"]] for r in e["rids"])
            yield e

    rows = analyze(trace(), clients, seed=name)
    for x in rows:
        x["index"] = indices[x.pop("client_id")]
        x["members"] = batches.get(x["batch_id"])
        x["hit_indices"] = ()
        flags = set(x["overlap"])
        if flags & {"demand", "writeback", "prefetch"}:
            flags.add("history")
        if x["overlap"].get("cache_ref", 0) > BURST:
            flags.add("ref_burst")
        for action, times in refs.items():
            lo, hi = bisect_right(times, x["d_start_s"]), bisect_right(times, x["d_end_s"])
            if hi > lo:
                flags.add(action)
                if action == "hit":
                    x["hit_indices"] = tuple(sorted(set(hits[lo:hi])))
        x["activities"] = flags
    return rows


def measure(folder, name, expected):
    plan = read(folder / "results.plan.json")["entries"]
    ids = {e["client_id"]: i for i, e in enumerate(plan)}
    clients = {z["request_id"]: z for z in read_rows(folder / "results.jsonl")}
    if (len(clients) != len(plan) or len(ids) != len(plan)
            or {z["client_id"] for z in clients.values()} != ids.keys()
            or any(z.get("index", ids[z["client_id"]]) != ids[z["client_id"]] for z in clients.values())):
        raise ValueError("Results do not match the fixed request indices")
    rows = intervals(read_rows(folder / "events.jsonl"), clients, ids, name)
    if not rows or quantiles(x["client_ms"] for x in rows)["p99"] != expected:
        raise ValueError("Missing gaps or ITL P99 differs from the audited run")
    return rows


def counts(rows, threshold):
    client = d = both = 0
    for x in rows:
        a, b = x["client_ms"] > threshold, x["d_ms"] > threshold
        client += a
        d += b
        both += a and b
    return dict(gaps=len(rows), client_over=client, d_over=d, both_over=both)


def segment(rows, threshold, ref):
    """Store per-run counts and only the actual client tail for pooled diagnostics."""
    selected = [x for x in rows if x["client_ms"] > threshold]
    active = defaultdict(list)
    for x in rows:
        for flag in x["activities"]:
            active[flag].append(x)
    summary = counts(rows, threshold)
    for key in ("client", "d"):
        summary[key+"_p99_ms"] = quantiles(x[key+"_ms"] for x in rows)["p99"]
    summary["activities"] = {k: counts(active[k], threshold) for k in sorted(active)}
    keys = {(x["index"], x["token_index"]) for x in selected}
    summary.update(added=len(keys-ref), removed=len(ref-keys))
    return summary, selected


def combine(parts, top):
    totals, flags, batches = Counter(), defaultdict(Counter), Counter()
    tails, hit_indices = [], defaultdict(set)
    for summary, selected in parts:
        totals.update({k: summary[k] for k in ("gaps", "client_over", "d_over", "both_over", "added", "removed")})
        for k, c in summary["activities"].items():
            flags[k].update(c)
        tails.extend(selected)
    for x in tails:
        if x["batch_id"] is not None:
            key = x["seed"], x["batch_id"], x["members"]
            batches[key] += 1
            hit_indices[key].update(x["hit_indices"])
    fields = ("client_ms", "d_ms", "client_delta_ms", *(k+"_ms" for k in PHASES))
    medians = {}
    for k in fields:
        values = [x[k] for x in tails if x[k] is not None]
        medians[k] = median(values) if values else None
    details = [dict(round=x["seed"], index=x["index"], token_index=x["token_index"],
                    batch_id=x["batch_id"], members=x["members"], overlap=x["overlap"], hit_indices=x["hit_indices"],
                    **{k: x[k] for k in fields})
               for x in sorted(tails, key=lambda z: -z["client_ms"])[:top]]
    return dict(totals, activities=dict(flags), client_tail_median=medians, worst=details,
                client_over_by_index=dict(sorted(Counter(x["index"] for x in tails).items())),
                client_over_batches=len(batches),
                clustered_batches=[dict(round=n, batch_id=b, members=m, client_over=c,
                                        hit_indices=sorted(hit_indices[n, b, m]))
                                   for (n, b, m), c in batches.most_common(top) if c > 1])


def summarize(rounds, tails, names, versions, top):
    result = {}
    for v in versions:
        out = result[v] = {}
        for key in ("client_p99_ms", "d_p99_ms"):
            pairs = {n: tuple(rounds[n]["versions"][side]["all"][key] for side in ("A", v)) for n in names}
            stat = aggregate(key, pairs)
            stat["round_pct"] = stat.pop("seed_pct")
            out[key] = stat
        for part in ("all", "first", "later"):
            out[part] = combine(((rounds[n]["versions"][v][part], tails[n, v, part]) for n in names), top)
    return result


def build(roots, source, versions=("B0",), *, by_device=False, top=5):
    if top < 0 or not versions or set(versions) - set(DEFAULT):
        raise ValueError("Expected fixed versions and nonnegative top count")
    versions = tuple(dict.fromkeys(("A", *versions)))
    audit = fixed(roots, source)
    rounds, tails, devices = {}, {}, defaultdict(list)
    for name, meta in sorted(audit["rounds"].items()):
        devices[meta["devices"]].append(name)
        threshold = audit["runs"][name]["A"]["itl_p99_ms"]
        if threshold is None:
            raise ValueError("A has no reference ITL")
        runs, ref = {}, {}
        for v in versions:
            folder, done = next_attempt(Path(meta["root"]) / name / "s0" / v, True)
            if not done:
                raise ValueError("Missing completed fixed run")
            rows = measure(folder, name, audit["runs"][name][v]["itl_p99_ms"])
            runs[v] = {}
            for part, group in (("all", rows), ("first", [x for x in rows if x["first_to_second"]]),
                                ("later", [x for x in rows if not x["first_to_second"]])):
                if v == "A":
                    ref[part] = {(x["index"], x["token_index"]) for x in group if x["client_ms"] > threshold}
                runs[v][part], tails[name, v, part] = segment(group, threshold, ref[part])
        rounds[name] = dict(devices=meta["devices"], threshold_ms=threshold, versions=runs)
    report = dict(plan_sha256=audit["plan_sha256"], source_plan_sha256=audit["source_plan_sha256"],
                  reference="A", notes=NOTES, rounds=rounds,
                  versions=summarize(rounds, tails, rounds, versions, top))
    if by_device:
        report["by_device"] = {k: summarize(rounds, tails, names, versions, top) for k, names in devices.items()}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--versions", nargs="+", choices=DEFAULT, default=["B0"])
    parser.add_argument("--by-device", action="store_true")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)
    result = build(args.roots, args.source, args.versions, by_device=args.by_device, top=args.top)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
