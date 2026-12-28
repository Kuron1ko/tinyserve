"""Compare ten fixed-arrival rounds on two GPU pairs, each with seed zero.

python scripts/compare_v2_fixed.py fixed01 fixed23 --source aa01/results.jsonl --output fixed.json

Each version has ten equally weighted run statistics (sample standard deviation).
Changes are medians of within-round percentages, excluding zero denominators.
P/D hit rates divide all confirmed demand-hit tokens by all prompt tokens.
Overlap counts measure sends before dependency completion or the original delay.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import fmean, median, stdev
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_agentic import fixed_plan
from pd.agentic import digest, encode
from pd.agentic_metrics import quantiles
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_backpressure import summarize, transitions
from scripts.compare_v2_growth import replay as audit_outputs
from scripts.compare_v2_latency import DEFAULT, METRICS, aggregate, build as load_matrix
from scripts.run_v2_matrix import read


CORE = tuple(k for k in METRICS if k != "success_rate")
PAIRED = (*CORE, "p_hit_rate", "d_hit_rate", "p_forward_tokens", "p_admission_ms", "p_forward_pause_ms",
          "d_preemptions", "d_pauses", "d_writeback_pages")


def check_plan(plan, source):
    header = plan["header"].copy()
    base = header.pop("source_plan_sha256", None)
    entries = [{k: v for k, v in r.items() if k != "fixed_arrival_s"} for r in plan["entries"]]
    if header.pop("arrival_mode", None) != "fixed" or base != digest(encode([header, entries])):
        raise ValueError("Expected a fixed plan and its original plan digest")
    if source and fixed_plan(source, header, entries) != (plan["header"], plan["entries"]):
        raise ValueError("Schedule differs from the closed-loop source")
    return base


def dispatch(plan, rows, duration):
    clients = {r["client_id"]: r for r in rows}
    lag, overlap, early = [], [], 0
    for entry in plan["entries"]:
        r = clients[entry["client_id"]]
        due, sent, end = entry["fixed_arrival_s"], r["actual_send_s"], r["completion_s"]
        if (any(r[k] != v for k, v in entry.items()) or due != r["planned_arrival_s"]
                or not 0 <= due <= sent + 1e-5 or not sent <= end <= duration
                or not math.isclose(r["dispatch_lag_s"], sent - due, abs_tol=1e-8)
                or not math.isclose(r["duration_s"], end - sent, abs_tol=1e-8)
                or r["token_times_s"][-1] > end - sent + 1e-8):
            raise ValueError("Fixed request or timing mismatch")
        lag.append(1000 * (sent - due))
        deps = [clients[k]["completion_s"] for k in entry["depends_on"]]
        if deps:
            overlap.append(max(0, max(deps) - sent))
            early += sent < max([deps[0] + entry["dependency_wait_s"], *deps[1:]])
        elif due != entry["root_arrival_s"]:
            raise ValueError("Changed root arrival")
    if max(r["completion_s"] for r in rows) != duration:
        raise ValueError("Inconsistent replay duration")
    return dict(dispatch_lag_p99_ms=quantiles(lag)["p99"], dependent_requests=len(overlap),
                overlapping_requests=sum(x > 0 for x in overlap), overlap_ms=1000*sum(overlap),
                early_requests=early)


def verify_rechecks(events, block):
    """Cross-check late P hits against L2 generations and H2D completions."""
    host, prefix, destinations, ready = {}, {}, {}, Counter()
    for e in events:
        if e.get("role") != "P":
            continue
        kind, rid = e["kind"], e.get("rid")
        if kind == "location" and e["level"] == 2:
            if e["present"]:
                host[e["key"]] = e["replica_version"]
            elif host.pop(e["key"], None) != e["replica_version"]:
                raise ValueError("Unexpected removal of a P host replica")
        elif kind == "cache_lookup" and e.get("reason", "demand") == "demand":
            prefix[rid] = [(key, host.get(key)) for key in e["keys"]][len(e["levels"]):][::-1]
        elif kind == "cache_ref" and e.get("recheck"):
            page = e["page"]
            if not prefix.get(rid) or page in destinations:
                raise ValueError("Unexpected P recheck page")
            key, version = prefix[rid].pop()
            if version is None or host.get(key) != version:
                raise ValueError("Recheck used a different L2 generation")
            destinations[page] = rid, key, version
        elif kind == "cache_move" and e["reason"] == "chunk_recheck":
            item = destinations.pop(e["page"], None)
            if (not item or item[1:] != (e["key"], host.get(e["key"]))
                    or e["direction"] != "L2->L1" or e["bytes"] <= 0):
                raise ValueError("Invalid P recheck transfer")
            ready[item[0]] += block
        elif kind == "prefill_reuse" and ready.pop(rid, None) != e["tokens"]:
            raise ValueError("P recheck exposed before all transfers completed")
    if destinations or ready:
        raise ValueError("Uncommitted P recheck")


def worker_stats(events, rows, cfg):
    events = list(events)
    if cfg.get("prefill_chunk_recheck"):
        verify_rechecks(events, cfg["block_size"])
    gates = summarize([transitions(events, cfg["pending_kv_bytes"], cfg["resume_kv_bytes"])])
    if gates["admission"]["unfinished"] or gates["forward"]["unfinished"]:
        raise ValueError("Unclosed backpressure interval")
    prompts = {r["request_id"]: r["prompt_tokens"] for r in rows}
    matched, progress, sent = {"P": {}, "D": {}}, {}, {}
    block, computed, decode = cfg["block_size"], 0, Counter()
    rechecked, recheck_pins = Counter(), Counter()
    for e in events:
        kind, role, rid = e["kind"], e.get("role"), e.get("rid")
        if kind == "request":
            if rid in sent or prompts.get(rid) != e["prompt_tokens"] or block != e["block_size"]:
                raise ValueError("Invalid global submission")
            sent[rid] = e["client_id"]
        elif kind == "cache_lookup" and e.get("reason", "demand") == "demand":
            levels = e["levels"]
            if (rid not in prompts or rid in matched[role] or len(levels) > e["limit"]
                    or e["limit"] != (prompts[rid] - (role == "P")) // block
                    or e["matched_tokens"] != len(levels)*block or any(x not in (1, 2) for x in levels)
                    or any(e[f"l{x}_pages"] != levels.count(x) for x in (1, 2))):
                raise ValueError("Invalid demand lookup")
            matched[role][rid] = e["matched_tokens"]
            if role == "P":
                progress[rid] = e["matched_tokens"]
        elif role == "P" and kind == "cache_ref" and e.get("recheck"):
            if e["action"] != "hit" or rid not in prompts:
                raise ValueError("Unexpected P recheck reference")
            recheck_pins[rid] += block
        elif role == "P" and kind == "prefill_reuse":
            n = e["tokens"]
            if (not cfg.get("prefill_chunk_recheck") or cfg["variant"] == "A"
                    or rid not in prompts or n <= 0 or n % block
                    or progress.get(rid) != e["start"] or progress[rid] != matched["P"][rid]
                    or progress[rid] + n >= prompts[rid] or recheck_pins[rid] != rechecked[rid] + n):
                raise ValueError("Invalid late P prefix reuse")
            progress[rid] += n
            matched["P"][rid] += n
            rechecked[rid] += n
        elif role == "P" and kind == "prefill_step":
            computed += e["tokens"]
            if rid in prompts:
                if e["tokens"] <= 0 or progress.get(rid) != e["start"]:
                    raise ValueError("Discontinuous prefill")
                progress[rid] += e["tokens"]
            elif not rid.startswith("rebuild:"):
                raise ValueError("Unknown prefill row")
        elif role == "D" and kind == "decode_step":
            decode[rid] += e["tokens"]
    if (sent != {r["request_id"]: r["client_id"] for r in rows} or progress != prompts
            or recheck_pins != rechecked
            or matched["D"].keys() != prompts.keys()
            or decode != Counter({r["request_id"]: r["requested_output_tokens"]-1 for r in rows})):
        raise ValueError("Incomplete submission, lookup or forward trace")
    total = sum(prompts.values())
    return dict(prompt_tokens=total, p_hit_rate=sum(matched["P"].values())/total,
                p_rechecked_tokens=sum(rechecked.values()), p_rechecked_requests=len(rechecked),
                d_hit_rate=sum(matched["D"].values())/total, p_forward_tokens=computed,
                d_decode_tokens=sum(decode.values()), p_admission_ms=gates["admission"]["total_ms"],
                p_forward_pause_ms=gates["forward"]["total_ms"], p_admission_count=gates["admission"]["count"],
                p_forward_pause_count=gates["forward"]["count"])


def measure(root, run, fixed, source, common):
    folder = root / run["directory"]
    plan = read(folder / "results.plan.json")
    cfg = read(folder / "reset.json")["config"]
    client = read(folder / "results.summary.json")["config"]
    if not fixed or fixed != client.get("fixed_arrivals"):
        raise ValueError("Missing or changed fixed-arrival configuration")
    signature = {k: v for k, v in client.items() if k not in ("url", "output")}
    if (common.setdefault("client", signature) != signature
            or common.setdefault("sha", run["plan_sha256"]) != run["plan_sha256"]):
        raise ValueError("Different client settings or fixed plans between rounds")
    if "base" not in common:
        common["base"] = check_plan(plan, source)
    state, trace = read(folder / "run.json"), folder / "events.jsonl"
    with trace.open("rb") as f:
        if trace.stat().st_size - len(f.readline()) != state["trace_stop"] - state["trace_start"]:
            raise ValueError(f"Truncated or changed trace in {folder}")
    # Validate output IDs against D tokens, stall closure, victims, SLO and
    # effective settings, using the same signature across all 50 attempts.
    audit = audit_outputs(root, run, "fixed", common)
    rows, events = list(read_rows(folder / "results.jsonl")), read_rows(trace)
    if next(events)["kind"] != "config":
        raise ValueError("Missing trace header")
    data = {k: run[k] for k in (*CORE, "duration_s", "requests")}
    data.update(dispatch(plan, rows, run["duration_s"]), **worker_stats(events, rows, cfg))
    data.update({"d_"+k: audit["counts"][k] for k in ("preemptions", "pauses", "repeat_pauses", "writeback_pages")})
    return data, audit["outputs"]


def build(roots, source=None):
    if len(roots) != 2:
        raise ValueError("Expected two five-round matrices")
    common, runs, rounds, outputs, cards = {}, {}, {}, {}, set()
    for root in roots:
        matrix = read(root / "matrix.json")
        if matrix.get("audit_prefill_choices"):
            raise ValueError("Instrumented P eviction choices are not a latency comparison")
        devices = {read(p)["devices"] for p in (root / "servers").glob("*/command.json")}
        if len(devices) != 1 or not devices <= {"0,1", "2,3"}:
            raise ValueError(f"Ambiguous GPU pair in {root}")
        card = devices.pop()
        if card in cards or len(matrix["suites"]) != 5:
            raise ValueError("Repeated card pair or incomplete matrix")
        cards.add(card)
        data = load_matrix([root], DEFAULT)
        for i, suite in enumerate(matrix["suites"]):
            order = DEFAULT[i:] + DEFAULT[:i]
            name = f"fixed{i + (1 if card == '0,1' else 6):02d}"
            if card == "2,3":
                order = order[::-1]
            if suite["name"] != name or suite.get("seeds") != [0] or tuple(suite["variants"]) != order:
                raise ValueError(f"Unexpected round, seed or order for {name}")
            fixed = suite.get("fixed_arrivals", matrix.get("fixed_arrivals"))
            rounds[name] = dict(devices=card, order=order, root=str(root))
            runs[name], outputs[name] = {}, {}
            for v, run in data[name]["runs"][0].items():
                runs[name][v], outputs[name][v] = measure(root, run, fixed, source, common)
    versions = {}
    for v in DEFAULT:
        versions[v] = {}
        for k in runs["fixed01"][v]:
            values = [r[v][k] for r in runs.values() if r[v][k] is not None]
            versions[v][k] = dict(mean=fmean(values) if values else None,
                                  std=stdev(values) if len(values) > 1 else None)
    pairs = {}
    for a, b in zip(DEFAULT, DEFAULT[1:]):
        metrics = {}
        for k in PAIRED:
            xy = {s: (r[a][k], r[b][k]) for s, r in runs.items()}
            # The shared aggregator treats throughput as higher is better.
            stat = aggregate("output_tokens_per_s" if k.endswith("_hit_rate") else k, xy)
            stat["round_pct"] = stat.pop("seed_pct")
            delta = [y-x for x, y in xy.values() if x is not None and y is not None]
            metrics[k] = dict(stat, paired_delta=median(delta) if delta else None)
        changed = {s: [key for key in o[a] if o[a][key] != o[b][key]] for s, o in outputs.items()}
        pairs[f"{a}->{b}"] = dict(metrics=metrics, mismatches=changed)
    return dict(plan_sha256=common["sha"], source_plan_sha256=common["base"], source_checked=bool(source),
                rounds=rounds, runs=runs, versions=versions, pairs=pairs, note=__doc__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=2)
    parser.add_argument("--source", type=Path, help="Check the schedule against this closed-loop results.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = build(args.roots, args.source)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for name, pair in report["pairs"].items():
        for key in CORE:
            metric = pair["metrics"][key]
            pct = metric["paired_pct"]
            print(name, key, f"{pct:+.2f}%" if pct is not None else "-", f"{metric['improved']}/{metric['n']}")


if __name__ == "__main__":
    main()
