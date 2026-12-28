"""Attribute paired B/C ITL tails in the two fixed expansion matrices.

python scripts/analyze_v2_growth_tail.py fixedGrowth01 fixedGrowth23 --output tail.json

A held pair is a batch of two whose D token interval lies entirely between
preempt_done and recover. Removing such intervals is a sensitivity check,
not a prediction of another policy. The tail is the largest ceil(1%) of
client gaps in each version and round. Context counts exclude the new row.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import distribution, read_rows
from scripts.analyze_v2_intervals import analyze
from scripts.compare_v2_latency import aggregate
from scripts.run_v2_matrix import jobs, location, next_attempt, read
from scripts.v2_fixed_growth import report


def intervals(folder, name, victims):
    clients = {r["request_id"]: r for r in read_rows(folder / "results.jsonl")}
    prompts = {r["client_id"]: r["prompt_tokens"] for r in clients.values()}
    events = [e for e in read_rows(folder / "events.jsonl") if e.get("role") == "D"]
    batches, paused, spans, transitions = {}, {}, [], []
    for e in events:
        if e["kind"] == "decode_batch":
            batches[e["batch_id"]] = e["lookahead"]
        elif e["kind"] == "preempt_plan":
            transitions.append(e["time"])
        elif e["kind"] == "preempt_done":
            for rid in e["victims"]:
                victims[clients[rid]["prompt_tokens"]] += 1
                paused[rid] = e["time"]
        elif e["kind"] == "recover":
            spans.append((paused.pop(e["rid"]), e["time"]))
    if paused or len(transitions) != len(spans):
        raise ValueError("Expected completed single-victim preemptions")
    rows = analyze(events, clients)
    contexts = defaultdict(list)
    for r in rows:
        if r["unattributed"]:
            raise ValueError("Unmatched D step")
        contexts[r["batch_id"]].append(prompts[r["client_id"]] + r["token_index"] - 1)
    for r in rows:
        context = contexts[r["batch_id"]]
        if len(context) != r["batch_size"]:
            raise ValueError("Incomplete batch context")
        a, b = r["d_start_s"], r["d_end_s"]
        held = len(context) == 2 and any(start <= a and b < end for start, end in spans)
        crossing = any(a < end and b >= start for start, (end, _) in zip(transitions, spans))
        crossing |= any(a <= end <= b for _, end in spans)
        yield dict(group=name, held=held, crossing=crossing, lookahead=batches[r["batch_id"]],
                   first=r["first_to_second"], context=sum(context), client=r["client_ms"], d=r["d_ms"],
                   runner=r["runner_ms"], post=r["post_ms"], queue=r["queue_ms"], schedule=r["schedule_ms"])


def paired(rounds, keep, clocks=("client", "d")):
    result = {}
    for clock in clocks:
        p99 = {i: tuple(distribution(x[clock] for x in run[v] if keep(x))["p99"] for v in "BC")
               for i, run in rounds.items()}
        stat = aggregate(clock, p99)
        stat["round_pct"] = stat.pop("seed_pct")
        result[clock] = stat
    return result


def build(roots, frozen, decode_tiles=False, decode_qkv=False, *, p_send_done_queue_size=None):
    audit = report(roots, frozen, decode_tiles=decode_tiles, decode_qkv=decode_qkv,
                   p_send_done_queue_size=p_send_done_queue_size)
    rounds = defaultdict(lambda: defaultdict(list))
    victims = defaultdict(lambda: defaultdict(Counter))
    for root in roots:
        for job in jobs(read(root / "matrix.json")):
            number, name = job["suite"].split("_", 1)
            v = job["variant"]
            folder, _ = next_attempt(location(root, job), True)
            rounds[number][v].extend(intervals(folder, name, victims[name][v]))
    filters = dict(all=lambda r: True, no_first_gap=lambda r: not r["first"],
                   no_transitions=lambda r: not r["crossing"], lookahead=lambda r: r["lookahead"],
                   held_pair=lambda r: r["held"], without_held_pair=lambda r: not r["held"])
    metrics = {k: paired(rounds, f) for k, f in filters.items()}
    cards = {card: paired({n: run for n, run in rounds.items() if audit["rounds"][n]["devices"] == card},
                          filters["all"]) for card in ("0,1", "2,3")}
    table = {}
    for v in "BC":
        runs = [run[v] for run in rounds.values()]
        tail = [x for run in runs for x in sorted(run, key=lambda x: -x["client"])[:math.ceil(len(run)/100)]]
        held = [x for run in runs for x in run if x["held"]]
        by_group = {}
        for name in audit["plan_sha256"]:
            xs = [x for x in held if x["group"] == name]
            by_group[name] = dict(victim_prompt_lengths=dict(victims[name][v]), gaps=len(xs),
                                  lookahead=sum(x["lookahead"] for x in xs),
                                  tail_gaps=sum(x["held"] and x["group"] == name for x in tail),
                                  context_tokens=distribution(x["context"] for x in xs),
                                  ms={k: distribution(x[k] for x in xs) for k in
                                      ("client", "d", "schedule", "queue", "runner", "post")})
        table[v] = dict(gaps=sum(map(len, runs)), tail_gaps=len(tail), held_gaps=len(held),
                        held_tail_gaps=sum(x["held"] for x in tail), held_by_group=by_group)
    result = dict(decode_tiles=int(decode_tiles), decode_qkv=int(decode_qkv), note=__doc__,
                  metrics=metrics, cards=cards, versions=table)
    if p_send_done_queue_size is not None:
        result.update(p_send_done_queue_size=p_send_done_queue_size, p_send_done_batch=2)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=2, type=Path)
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/frozen"))
    parser.add_argument("--decode-tiles", action="store_true")
    parser.add_argument("--decode-qkv", action="store_true")
    parser.add_argument("--p-send-done-queue-size", type=int, choices=(2, 32))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build(args.roots, args.frozen, args.decode_tiles, args.decode_qkv,
                   p_send_done_queue_size=args.p_send_done_queue_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
