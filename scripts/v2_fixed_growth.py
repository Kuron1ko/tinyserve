"""Ten paired B/C expansion repetitions, one fixed seed-0 schedule per cohort.

python scripts/v2_fixed_growth.py plan --out ../plans
python scripts/v2_fixed_growth.py report ../out/fixedGrowth01 ../out/fixedGrowth23 --output growth.json
Pass --decode-tiles to both commands for the page-aligned decode matrices.
Pass --p-send-done-queue-size 32 to both to vary P receipt capacity only.

All requests are first turns. Their root_arrival_s is exogenous, so there is
no dependency clock to replace with a prior run's completion times.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_agentic import build_plan, parse_args
from pd.agentic import digest, encode
from scripts.analyze_v2 import distribution, read_rows
from scripts.compare_v2_fixed import dispatch
from scripts.compare_v2_growth import COUNTS, group, replay
from scripts.compare_v2_latency import aggregate, build
from scripts.run_v2_matrix import client_args, jobs, read
from scripts.v2_growth import plans as growth_plans


def design(base, cohorts, suffix, *, decode_tiles=False, decode_qkv=False, p_send_done_queue_size=None):
    rounds = []
    for i in range(5):
        number = i + (1 if suffix == "01" else 6)
        order = ["B", "C"] if number % 2 else ["C", "B"]
        for s in cohorts[i:] + cohorts[:i]:
            rounds.append(dict(s, name=f"growth{number:02d}_{s['name']}", variants=order, seeds=[0]))
    matrix = dict(base, url=f"http://127.0.0.1:215{suffix}", suites=rounds,
                  settings=dict(base["settings"], prefill_history_progress=1))
    if (base.get("decode_tiles", 0) or base.get("decode_qkv", 0)
            or "p_send_done_queue_size" in base or "p_send_done_batch" in base):
        raise ValueError("Start with the original expansion template")
    if decode_tiles:
        matrix["decode_tiles"] = 1
    if decode_qkv:
        matrix["decode_qkv"] = 1
    if p_send_done_queue_size is not None:
        if type(p_send_done_queue_size) is not int or p_send_done_queue_size not in (2, 32):
            raise ValueError("Expected p_send_done_queue_size=2 or 32")
        # The unchanged poll limit (2) is checked against each reset by build().
        matrix["p_send_done_queue_size"] = p_send_done_queue_size
    list(jobs(matrix))
    return matrix


def plans(frozen, *, decode_tiles=False, decode_qkv=False, p_send_done_queue_size=None):
    files = growth_plans(frozen)
    a, b = [files[f"artifacts/plans/tilesGrowth{k}.json"] for k in ("01", "23")]
    cohorts = sorted(a["suites"] + b["suites"], key=lambda s: s["name"])
    if len(cohorts) != 5 or not all(s["first_turn_only"] for s in cohorts):
        raise ValueError("Expected five first-turn expansion groups")
    return ({Path(s["roots_file"]): files[s["roots_file"]] for s in cohorts},
            {f"fixedGrowth{k}.json": design(a, cohorts, k, decode_tiles=decode_tiles, decode_qkv=decode_qkv,
                                            p_send_done_queue_size=p_send_done_queue_size)
             for k in ("01", "23")})


def generate(frozen, out, *, decode_tiles=False, decode_qkv=False, p_send_done_queue_size=None):
    roots, matrices = plans(frozen, decode_tiles=decode_tiles, decode_qkv=decode_qkv,
                            p_send_done_queue_size=p_send_done_queue_size)
    for path, value in {**roots, **{out / k: v for k, v in matrices.items()}}.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if (path.read_text() if isinstance(value, str) else read(path)) != value:
                raise ValueError(f"Refusing to overwrite {path}")
        else:
            with path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(value if isinstance(value, str) else json.dumps(value, indent=2) + "\n")
        print(path)


def expected_plans(frozen, roots, matrix):
    """Recompute the original request hashes and exogenous times in workload file order."""
    selected = {k for ids in roots.values() for k in ids.splitlines()}
    turns = {r["root_id"]: r["turns"][:1] for r in read_rows(frozen / "evaluation.jsonl")
             if r["root_id"] in selected}
    meta = read(frozen / "evaluation.meta.json")
    hashes = {}
    for job in jobs(matrix):
        name = job["suite"].split("_", 1)[1]
        if name in hashes:
            continue
        args = parse_args(client_args(matrix, job, Path("unused.jsonl")))
        ids = set(roots[Path(args.roots_file)].splitlines())
        entries, _ = build_plan([v for k, v in turns.items() if k in ids], args, meta["short_max_tokens"])
        if (len(entries) != (2 if name.startswith("shared") else 3)
                or any(e["turn"] or e["depends_on"] for e in entries)):
            raise ValueError("Expected complete independent first turns")
        header = dict(data_sha256=meta["data_sha256"], short_max_tokens=meta["short_max_tokens"],
                      timeout=args.timeout, warmup=False)
        hashes[name] = digest(encode([header, entries]))
    return hashes


def check_run(folder, run, expected, previous_end):
    state = read(folder / "run.json")
    if (run["plan_sha256"] != expected or run["success_rate"] != 1
            or not previous_end <= state["start_unix_ns"] < state["end_unix_ns"]):
        raise ValueError("Wrong fixed plan, failed request or wrong execution order")
    trace = folder / "events.jsonl"
    with trace.open("rb") as f:
        if trace.stat().st_size - len(f.readline()) != state["trace_stop"] - state["trace_start"]:
            raise ValueError("Incomplete event log")
    entries = read(folder / "results.plan.json")["entries"]
    rows = list(read_rows(folder / "results.jsonl"))
    # Use the same timing checks as multi-turn fixed replay. First turns
    # already have an exact due time, even with no --fixed-arrivals file.
    for item in entries + rows:
        item["fixed_arrival_s"] = item["root_arrival_s"]
    dispatch(dict(entries=entries), rows, run["duration_s"])
    return state["end_unix_ns"], [r["dispatch_lag_s"] * 1000 for r in rows]


def summarize(rounds, names):
    result = group(rounds, names)
    for row in result["runs"].values():
        row["output_mismatches"] = len(row["output_mismatches"])
    for v, t in result["totals"].items():
        t.update(succeeded=t["requests"], failed=0, success_rate=1,
                 pause_to_progress_ms=distribution(ms for data in rounds.values()
                                                   for name in names for ms in data[name][v]["stalls"]))
    for k in COUNTS:
        if k not in result["metrics"]:
            result["metrics"][k] = aggregate(k, {i: (r["B"][k], r["C"][k]) for i, r in result["runs"].items()})
    for stat in result["metrics"].values():
        stat["round_pct"] = stat.pop("seed_pct")
    return result


def report(roots, frozen, *, decode_tiles=False, decode_qkv=False, p_send_done_queue_size=None):
    cohorts, designs = plans(frozen, decode_tiles=decode_tiles, decode_qkv=decode_qkv,
                             p_send_done_queue_size=p_send_done_queue_size)
    hashes = expected_plans(frozen, cohorts, designs["fixedGrowth01.json"])
    rounds, signatures, order = defaultdict(dict), {}, {}
    lags = {"B": [], "C": []}
    paired = build(roots, ["B", "C"])
    for root in roots:
        devices = {read(p)["devices"] for p in (root / "servers").glob("*/command.json")}
        if devices not in ({"0,1"}, {"2,3"}):
            raise ValueError("Expected an unambiguous physical GPU pair")
        card = devices.pop()
        matrix = read(root / "matrix.json")
        if matrix != designs["fixedGrowth" + card.replace(",", "") + ".json"]:
            raise ValueError("Wrong cohorts, order, seed, devices or settings")
        end = 0
        for job in jobs(matrix):
            label, v = job["suite"], job["variant"]
            number, name = label.split("_", 1)
            order.setdefault(number, dict(devices=card, variants=job["options"]["variants"], cohorts=[]))
            if v == job["options"]["variants"][0]:
                order[number]["cohorts"].append(name)
            run = paired[label]["runs"][0][v]
            folder = root / run["directory"]
            end, lag = check_run(folder, run, hashes[name], end)
            lags[v].extend(lag)
            cfg = read(folder / "reset.json")["config"]
            summary = read(folder / "results.summary.json")
            expected = vars(parse_args(client_args(matrix, job, Path("unused.jsonl"))))
            if (any(summary["config"].get(k) != val for k, val in expected.items() if k != "output")
                    or any(cfg.get(k) != matrix[k] for k in ("decode_execution", "attention_backend",
                                                             "cache_event_batch"))):
                raise ValueError("Changed replay or service configuration")
            common = {k: val for k, val in cfg.items() if k not in ("variant", "gpu_pages_d")}
            slo = summary["slo"]
            if signatures.setdefault("common", (common, slo)) != (common, slo):
                raise ValueError("Changed service settings or SLO between groups")
            rounds[number].setdefault(name, {})[v] = replay(root, run, name, signatures)
    if len(rounds) != 10 or any(groups.keys() != hashes.keys() for groups in rounds.values()):
        raise ValueError("Expected ten complete five-group rounds")
    partitions = dict(all=list(hashes), shared=[n for n in hashes if n.startswith("shared")],
                      disjoint=[n for n in hashes if n.startswith("disjoint")])
    partitions.update({n: [n] for n in hashes})
    result = dict(seed=0, plan_sha256=hashes, rounds=order,
                  dispatch_lag_ms={v: distribution(t) for v, t in lags.items()},
                  groups={label: summarize(rounds, names) for label, names in partitions.items()})
    if decode_tiles:
        result["decode_tiles"] = 1
    if decode_qkv:
        result["decode_qkv"] = 1
    if p_send_done_queue_size is not None:
        result.update(p_send_done_queue_size=p_send_done_queue_size, p_send_done_batch=2)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    plan = cmd.add_parser("plan")
    plan.add_argument("--out", required=True, type=Path)
    analyze = cmd.add_parser("report")
    analyze.add_argument("roots", nargs=2, type=Path)
    analyze.add_argument("--output", type=Path, required=True)
    for parser in (plan, analyze):
        parser.add_argument("--frozen", type=Path, default=Path("artifacts/frozen"))
        parser.add_argument("--decode-tiles", action="store_true")
        parser.add_argument("--decode-qkv", action="store_true")
        parser.add_argument("--p-send-done-queue-size", type=int, choices=(2, 32),
                            help="P notification slots, with at most two receipts per poll")
    args = p.parse_args(argv)
    options = dict(decode_tiles=args.decode_tiles, decode_qkv=args.decode_qkv,
                   p_send_done_queue_size=args.p_send_done_queue_size)
    if args.command == "plan":
        generate(args.frozen, args.out, **options)
    else:
        result = report(args.roots, args.frozen, **options)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
