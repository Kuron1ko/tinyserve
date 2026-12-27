"""Compare C, D and D with a single L2 eviction change in one matrix.

python scripts/compare_v2_recency.py artifacts/opt/out/recency01 --output main.json
python scripts/compare_v2_recency.py artifacts/opt/out/recency23 --output revisit.json
python scripts/compare_v2_recency.py artifacts/opt/out/lru01 --l2-lru --cache --output lru.json

Each seed is one matched observation. The signed percentage is the median
of the per-seed changes, so it need not equal the change between medians.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import analyze, read_rows
from scripts.audit_v2_runs import audit_round
from scripts.compare_v2_latency import HIGHER, METRICS, aggregate, build
from scripts.compare_v2_trials import _inspect
from scripts.run_v2_matrix import read
from scripts.v2_plans import SEEDS


ARMS = {"C": ("control", "C", 0), "off": ("off", "D", 0), "on": ("on", "D", 1)}
KEYS = tuple(k for k in METRICS if k != "success_rate")


def _pair(seeds, outputs, before, after):
    metrics = {}
    for name in KEYS:
        samples = {s: (r[before][name], r[after][name]) for s, r in seeds.items()}
        row = aggregate(name, samples)
        if row["n_pct"] != len(samples):
            raise ValueError(f"Missing or zero baseline for {name}")
        row["better"] = "higher" if name in HIGHER else "lower"
        row["worsened"] = sum(a != b for a, b in samples.values()) - row["improved"]
        metrics[name] = row
    mismatches = {s: sorted(k for k, value in arms[before].items() if arms[after][k] != value)
                  for s, arms in outputs.items()}
    total = sum(len(arms[before]) for arms in outputs.values())
    return dict(metrics=metrics, greedy_total=total, mismatches=mismatches,
                greedy_matches=total - sum(map(len, mismatches.values())))


def compare(root, *, l2_lru=False):
    prefix, switch = ("lru", "l2_lru") if l2_lru else ("recency", "l2_recency")
    devices = {read(p)["devices"] for p in (root / "servers").glob("*/command.json")}
    if len(devices) != 1 or not all(devices):
        raise ValueError("Expected one physical GPU pair")
    expected = {f"{prefix}{s}{label}": (s, arm, version, flag)
                for s in SEEDS for arm, (label, version, flag) in ARMS.items()}
    suites = build([root])
    if suites.keys() != expected.keys():
        raise ValueError(f"Expected exactly one control/off/on triplet per {prefix} seed")
    if l2_lru and read(root / "matrix.json").get("fused_rope") != 1:
        raise ValueError("Expected fused_rope=1 for the L2 LRU matrix")
    seeds, outputs, common = {}, {}, {}
    for name, (seed, arm, version, flag) in expected.items():
        runs = suites[name]["runs"]
        if runs.keys() != {seed} or runs[seed].keys() != {version}:
            raise ValueError(f"Unexpected seed or variant in {name}")
        data, tokens, cfg, replay = _inspect(root, runs[seed][version])
        if cfg.pop("variant") != version or cfg.pop(switch, None) != flag:
            raise ValueError(f"Unexpected variant or {switch} in {name}")
        if l2_lru:
            if cfg.get("l2_recency") != 0 or cfg.get("fused_rope") != 1:
                raise ValueError(f"Expected l2_recency=0 and fused_rope=1 in {name}")
        elif cfg.get("l2_lru", 0) != 0:  # Earlier recency logs predate this flag.
            raise ValueError(f"Unexpected l2_lru in {name}")
        if common.setdefault("settings", cfg) != cfg:
            raise ValueError(f"Unexpected service settings in {name}")
        if common.setdefault("replay", replay) != replay:
            raise ValueError(f"Different workload, client, SLO or replay in {name}")
        rows = seeds.setdefault(seed, {})
        hashes = outputs.setdefault(seed, {})
        if rows and (data["plan_sha256"] != rows["C"]["plan_sha256"] or
                     tokens.keys() != hashes["C"].keys()):
            raise ValueError(f"Different plan or request IDs in {name}")
        _, errors = audit_round(root / data["directory"])
        if errors:
            raise ValueError(f"Trace audit failed in {name}: {errors[0]}")
        rows[arm], hashes[arm] = data, tokens

    pairs = {f"{a}->{b}": _pair(seeds, outputs, a, b)
             for a, b in (("C", "off"), ("C", "on"), ("off", "on"))}
    return dict(root=str(root), devices=devices.pop(), settings=common["settings"], switch=switch,
                arms={arm: {"variant": v, switch: flag} for arm, (_, v, flag) in ARMS.items()},
                requests_per_arm=pairs["C->off"]["greedy_total"], seeds=seeds, pairs=pairs)


def slowest_two(events, requests):
    """Keep late reservations distinct from waiting to promote after receipt."""
    rows = sorted(requests, key=lambda row: row["token_times_s"][0], reverse=True)[:2]
    stamps = {r["request_id"]: {} for r in rows}
    for event in events:
        rid = event.get("rid")
        if event.get("role") != "D" or rid not in stamps:
            continue
        t = stamps[rid]
        kind = event["kind"]
        if kind == "state" and event["state"] in ("wait_reserve", "reserved", "wait_promote"):
            t[event["state"]] = event["time"]
        elif kind == "reserve_decision":
            t["layer"] = event["layer"]
        elif kind == "occupancy" and event["reason"] == "promotion":
            t["allocated"] = event["time"]
        elif kind == "stage_copy" and event["direction"] == "L2->L1":
            t["copy_ms"] = event["elapsed_ms"]
    out = []
    for r in rows:
        t = stamps[r["request_id"]]
        cpu = t["layer"] == "cpu"
        reserve = (t["reserved"] - t["wait_reserve"]) * 1000
        wait = (t["allocated"] - t["wait_promote"]) * 1000 if cpu else 0.
        copy = t["copy_ms"] if cpu else 0.
        if min(reserve, wait, copy) < 0:
            raise ValueError("Negative D stage duration")
        out.append(dict(client_id=r["client_id"], ttft_ms=r["token_times_s"][0] * 1000,
                        layer=t["layer"], reserve_ms=reserve, wait_promote_ms=wait, copy_ms=copy))
    return out


def cache_metrics(report):
    """Sum counts before dividing. Censor incomplete five-second windows independently."""
    root = Path(report["root"])
    result = {}
    for arm in ARMS:
        rows = {}
        for seed, group in report["seeds"].items():
            folder = root / group[arm]["directory"]
            events = list(read_rows(folder / "events.jsonl"))
            requests = list(read_rows(folder / "results.jsonl"))
            info = analyze(events, requests, 5.)["v2_3"]
            rows[seed] = dict(slowest_two=slowest_two(events, requests),
                              reusable=info["reusable_tokens"], saved=info["saved_tokens"],
                              recomputed=info["recomputed_tokens"],
                              L1=info["layers"]["L1"], L2=info["layers"]["L2"])
        totals = {key: sum(r[key] for r in rows.values()) for key in ("reusable", "saved", "recomputed")}
        totals["hit_rate"] = totals["saved"] / totals["reusable"] if totals["reusable"] else None
        for level in ("L1", "L2"):
            counts = {k: sum(r[level][k] for r in rows.values()) for k in ("wrong", "observed", "censored")}
            n = counts["observed"]
            totals[level] = dict(counts, wrong_eviction_rate=counts["wrong"] / n if n else None)
        result[arm] = dict(totals=totals, seeds=rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--l2-lru", action="store_true", help="Use lru suites with L1 scoring and pure L2 leaf LRU")
    parser.add_argument("--cache", action="store_true", help="Also audit prefix reuse and 5s eviction windows")
    args = parser.parse_args(argv)
    report = compare(args.root, l2_lru=args.l2_lru)
    if args.l2_lru:
        print("on = D with L1 scoring and pure L2 leaf LRU, l2_recency=0, fused_rope=1")
    if args.cache:
        report["cache"] = cache_metrics(report)
        for arm, item in report["cache"].items():
            print(arm, item["totals"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for pair, item in report["pairs"].items():
        print(f"{pair}  greedy {item['greedy_matches']}/{item['greedy_total']}")
        print("metric                  before     after   paired %  better  improved  worsened")
        for name, m in item["metrics"].items():
            print(f"{name:21} {m['before']:9.3f} {m['after']:9.3f} {m['paired_pct']:+9.3f}  "
                  f"{m['better']:6}  {m['improved']}/{m['n']}       {m['worsened']}/{m['n']}")


if __name__ == "__main__":
    main()
