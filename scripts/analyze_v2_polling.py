"""Offline D result polling sensitivity on audited original-page reuse runs.

Only shift delivery within an already submitted batch. Keep future execution
fixed and charge each earlier delivery to the next gap of the same request.
This does not model service time, GPU readiness, TTFT or throughput.
"""
from collections import Counter, defaultdict
from math import ceil, isclose, sqrt
from statistics import fmean

from pd.agentic_metrics import quantiles
from scripts.analyze_v2_intervals import analyze
from scripts.audit_v2_runs import records
from scripts.compare_v2_latency import aggregate


def timeline(events):
    """Match physical demand copies to pins by allocator generation, in pin order.

    Every _take() is either an allocation or an L2 promotion. Moves log at
    completion but a page cannot be reassigned before that callback finishes.
    The controller pins demand pages immediately after submit_history returns.
    """
    generations, first_pin = Counter(), {}
    groups, steps = defaultdict(list), {}
    group = batch = idle = 0
    owner = None
    last = {}
    drop = False
    for i, e in enumerate(events):
        kind = e["kind"]
        if kind == "decode_batch":
            if "batch_id" in e:
                raise ValueError("Polling sensitivity requires serial Decode. Disable overlap scheduling.")
            batch += 1
        if kind == "decode_step" and e.get("runner_end") is not None:
            if not batch or batch in steps:
                raise ValueError("Unexpected shared runner timing")
            steps[batch] = (e["runner_end"], e["time"])
        if kind == "cache_ref" and e["action"] == "hit":
            if owner != e["rid"]:
                group += 1
                owner = e["rid"]
            first_pin.setdefault((e["page"], e["version"]),
                                 (group, batch, i, e["time"], drop, e["refs"]))
        elif kind != "cache_idle":
            owner = None
        if kind == "cache_ref" and e["action"] == "allocate":
            generations[e["page"]] += 1
            if generations[e["page"]] != e["version"]:
                raise ValueError("Incomplete physical page generation history")
        if kind == "cache_move" and e["direction"] == "L2->L1":
            p = e["page"]
            generations[p] += 1
            if e["reason"] == "demand":
                pin = first_pin.get((p, generations[p]))
                if (pin is None or not pin[4] or pin[5] != 1 or last.get("kind") != "location"
                        or last["level"] != 1 or not last["present"] or last["key"] != e["key"]):
                    raise ValueError("Cannot match demand promotion to pin and L1 publication")
                if e["bytes"] > 0:
                    g, b, index, t = pin[:4]
                    groups[g].append((index, b, t))
        drop = kind == "cache_idle" and e["level"] == 2 and e["pages"] < idle
        if kind == "cache_idle" and e["level"] == 2:
            idle = e["pages"]
        last = e
    if len(steps) != batch:
        raise ValueError("Incomplete batch timing")
    return [sorted(pins) for pins in groups.values()], steps


def checkpoints(groups, steps, pages, delay_ms):
    """Check after every Nth physical submission except the last in each acquire."""
    shifts = {}
    for group in groups:
        for _, b, t in group[pages-1:-1:pages]:
            if b:
                end, step = steps[b]
                if end + delay_ms / 1000 <= t < step:
                    shifts[b] = max(shifts.get(b, 0), 1000 * (step - t))
    return shifts


def shifted(rows, shifts, key):
    """Commit tokens in order and never advance the first (prefill) token."""
    last = defaultdict(float)
    out = []
    for row in rows:
        rid = row["client_id"]
        available = row[key] + last[rid]
        advance = min(available, shifts.get(row["batch_id"], 0))
        out.append(available - advance)
        last[rid] = advance
    return out


def measure(rows, shifts, key):
    gaps = [r[key] for r in rows]
    after = shifted(rows, shifts, key)
    threshold = quantiles(gaps)["p99"]
    return dict(mean_ms=fmean(gaps), shifted_mean_ms=fmean(after),
                p99_ms=threshold, shifted_p99_ms=quantiles(after)["p99"],
                left_tail=sum(y <= threshold < x for x, y in zip(gaps, after)),
                entered_tail=sum(x <= threshold < y for x, y in zip(gaps, after)))


def probe(folder, pages, observed):
    events = [e for e in records(folder / "events.jsonl") if e.get("role") == "D"]
    clients = {r["request_id"]: r for r in records(folder / "results.jsonl")}
    rows = analyze(events, clients)
    if not rows or any(r["unattributed"] or r["preemptions"] for r in rows):
        raise ValueError(f"Expected complete adjacent token timing without retractions in {folder}")
    groups, steps = timeline(events)
    tail = sorted(rows, key=lambda r: -r["client_ms"])[:ceil(len(rows) / 100)]
    result = {}
    for delay in (0, .5, 1):
        shifts = checkpoints(groups, steps, pages, delay)
        counts = dict(gaps=len(rows), tail=len(tail), batches=len(steps),
                      physical_pages=sum(map(len, groups)),
                      eligible_batches=len(shifts),
                      eligible_gaps=sum(r["batch_id"] in shifts for r in rows),
                      eligible_tail=sum(r["batch_id"] in shifts for r in tail))
        client = measure(rows, shifts, "client_ms")
        if not isclose(client["p99_ms"], observed):
            raise ValueError(f"Mismatched measured ITL P99 in {folder}")
        result[str(delay)] = dict(counts=counts, client=client, d=measure(rows, shifts, "d_ms"))
    return result


def summary(seeds, *, repeated):
    """Combine repeats within seeds before comparing actual vs shifted ITL."""
    def combine(xs):
        return sqrt(xs[0] * xs[1]) if repeated else xs[0]

    result = {}
    arms = {"off": (1, 2), "on": (0, 3)} if repeated else {"off": (0,), "on": (1,)}
    for mode, indices in arms.items():
        result[mode] = {}
        for delay in ("0", "0.5", "1"):
            trials = {s: [rows[i]["polling"][delay] for i in indices] for s, rows in seeds.items()}
            counts = Counter()
            for rows in trials.values():
                for row in rows:
                    counts.update(row["counts"])
                    counts.update({k: row["client"][k] for k in ("left_tail", "entered_tail")})
            entry = {"counts": dict(counts)}
            for clock in ("client", "d"):
                for stat in ("mean_ms", "p99_ms"):
                    pairs = {s: tuple(combine([r[clock][k] for r in rows])
                                      for k in (stat, "shifted_" + stat)) for s, rows in trials.items()}
                    entry[clock + "_" + stat] = aggregate("itl_" + stat, pairs)
            result[mode][delay] = entry
    return result
