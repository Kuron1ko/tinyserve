"""Compare B with P/D prefetch_k=2 against B with P/D prefetch_k=0."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import paired
from scripts.analyze_v2 import _bind, analyze, distribution, read_rows
from scripts.report_v2 import COMMON, STAGES, Metric, _aggregate, _value
from scripts.run_v2_matrix import check_run, jobs, location, next_attempt, read


METRICS = [
    Metric("p_prefetch_pages", "P 预取页次"),
    Metric("d_prefetch_pages", "D 预取页次"),
    Metric("d_promoted", "D 完成提升请求数"),
    Metric("d_queue_mean_ms", "D 提升前平均排队（ms）", "lower"),
    Metric("d_queue_p99_ms", "D 提升前排队 P99（ms）", "lower"),
    Metric("d_copy_mean_ms", "D 提升平均复制（ms）", "lower"),
    Metric("v2_1.waits.wait_promote_to_promoted_ms.mean", "D 等待至提升完成均值（ms）", "lower"),
    Metric("v2_1.grants", "D 获批请求数"),
    *(m for m in (*COMMON, *STAGES["2.0"], *STAGES["2.1"]) if m.key in {
        "requests", "failed", "ttft_ms.p50", "ttft_ms.p99", "itl_ms.p99",
        "output_tokens_per_s", "slo_rate", "goodput_rps", "v2_0.hit_rate", "v2_1.stage_fraction",
    }),
]


def prefetch_metrics(events):
    pages, starts, copies = Counter(), {}, {}
    queues, elapsed = [], []
    for event in events:
        kind, rid = event["kind"], event.get("rid")
        if kind == "cache_move" and event["direction"] == "L2->L1" and event["reason"] == "prefetch":
            pages[event["role"]] += 1
        if event["role"] != "D":
            continue
        if kind == "state" and event["state"] == "wait_promote":
            starts[rid] = event["time"]
        elif kind == "stage_copy" and event["direction"] == "L2->L1":
            copies[rid] = event
        elif kind == "state" and event["state"] == "promoted":
            copy = copies.pop(rid)
            # stage_copy is logged at completion. Its elapsed time includes polling.
            queues.append(1000 * (copy["time"] - starts.pop(rid)) - copy["elapsed_ms"])
            elapsed.append(copy["elapsed_ms"])
    queue = distribution(queues)
    return dict(p_prefetch_pages=pages["P"], d_prefetch_pages=pages["D"], d_promoted=queue["n"],
                d_queue_mean_ms=queue["mean"], d_queue_p99_ms=queue["p99"],
                d_copy_mean_ms=distribution(elapsed)["mean"])


def load(root, job, align):
    folder, done = next_attempt(location(root, job), resume=True)
    if not done:
        raise ValueError(f"Missing complete run for {job['suite']}")
    # Collapse suite names only for validation: within a seed the plan must match.
    summary = check_run(folder, dict(job, suite="prefetch"), align)
    reset = read(folder / "reset.json")
    config = reset["config"]
    k, seed = config["prefetch_k"], job["seed"]
    client = summary["config"]
    events = list(read_rows(folder / "events.jsonl"))
    if (k not in (0, 2) or job["variant"] != "B" or job["suite"] != f"k{k}_seed{seed}"
            or reset["status"] != "ok" or any(config.get(key) != val for key, val in job["reset"].items())
            or not events or events[0].get("config") != config or client["seed"] != seed):
        raise ValueError(f"Suite, seed, reset or event config mismatch in {folder}")
    common = {"server": {key: val for key, val in config.items() if key != "prefetch_k"},
              "client": {key: val for key, val in client.items() if key not in ("output", "seed")}}
    if align.setdefault("config", common) != common:
        raise ValueError(f"Settings other than prefetch_k changed in {folder}")
    rows = list(read_rows(folder / "results.jsonl"))
    mechanism = analyze(events, rows, window_s=5)
    if (mechanism["matched_requests"] != len(rows) or summary.get("unsent_or_unconfirmed")
            or summary["failed"] != sum(not row["ok"] for row in rows)):
        raise ValueError(f"Client and server requests disagree in {folder}")
    extra = prefetch_metrics(_bind(events, rows)[0])
    run = {"summary": {**summary, **extra}, "mechanism": mechanism}
    return k, dict(directory=folder.relative_to(root).as_posix(),
                   start_unix_ns=read(folder / "run.json")["start_unix_ns"],
                   plan_sha256=summary["plan_sha256"],
                   values={m.key: _value(run, m.key) for m in METRICS})


def build(root):
    root = Path(root)
    groups, align = {}, {}
    for job in jobs(read(root / "matrix.json")):
        k, item = load(root, job, align)
        groups.setdefault(job["seed"], {})[k] = item
    seeds = []
    for seed, runs in sorted(groups.items()):
        if set(runs) != {0, 2}:
            raise ValueError(f"Incomplete prefetch pair for seed {seed}")
        left, right = runs[2], runs[0]
        match = paired(root / left["directory"] / "results.jsonl", root / right["directory"] / "results.jsonl")
        stats = [_aggregate(m, [(left["values"][m.key], right["values"][m.key])]) for m in METRICS]
        seeds.append(dict(seed=seed, order=sorted(runs, key=lambda k: runs[k]["start_unix_ns"]),
                          k2=left, k0=right, common_successes=match["common_successes"],
                          output_mismatches=match["output_mismatches"],
                          delta={s["key"]: s["delta"]["median"] for s in stats},
                          improvement_pct={s["key"]: s["improvement_pct"]["median"] for s in stats}))
    totals = {m.key: _aggregate(m, [(r["k2"]["values"][m.key], r["k0"]["values"][m.key]) for r in seeds])
              for m in METRICS}
    return dict(baseline="k2", candidate="k0", config=align["config"],
                notes=["P 和 D 同时关闭预计提升，不能单独归因于某一端。",
                       "预取按已完成的历史页搬运计次。D 排队和复制只统计完成提升的暂存请求。",
                       "差值为 k0 减 k2，比例差以百分点计。相对改善逐种子计算，分母为零时留空。"],
                seeds=seeds, metrics=totals)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    print(f"Wrote {len(report['seeds'])} paired seeds to {args.output}")


if __name__ == "__main__":
    main()
