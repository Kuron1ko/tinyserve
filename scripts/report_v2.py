"""Report paired TinyServe V2 matrix results in Chinese Markdown and JSON."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import paired
from scripts.analyze_v2 import HISTORY_EVICTION_REASONS, analyze, read_rows
from scripts.run_v2_matrix import check_run, jobs, location, read


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    # Ratios use percentage points. Relative gains on time/cost use a minus
    # sign, while throughput gains use a plus sign. Counts report raw changes.
    kind: str = "count"


COMMON = (
    Metric("requests", "请求数"), Metric("failed", "失败数"),
    Metric("actual_arrival_rps", "实际到达（请求/秒）"),
    Metric("success_rate", "请求成功率", "rate"),
    Metric("session_success_rate", "会话成功率", "rate"),
    Metric("slo_rate", "达标率", "rate"),
    Metric("goodput_rps", "达标吞吐（请求/秒）", "higher"),
    Metric("completion_rps", "完成吞吐（请求/秒）", "higher"),
    Metric("output_tokens_per_s", "成功请求输出（token/秒）", "higher"),
    Metric("ttft_ms.samples", "TTFT 样本数"),
    Metric("ttft_ms.p50", "TTFT P50（ms）", "lower"),
    Metric("ttft_ms.p95", "TTFT P95（ms）", "lower"),
    Metric("ttft_ms.p99", "TTFT P99（ms）", "lower"),
    Metric("itl_ms.samples", "ITL 样本数"),
    Metric("itl_ms.p50", "ITL P50（ms）", "lower"),
    Metric("itl_ms.p95", "ITL P95（ms）", "lower"),
    Metric("itl_ms.p99", "ITL P99（ms）", "lower"),
    Metric("max_gap_ms.samples", "多 token 成功请求数"),
    Metric("max_gap_ms.p99", "每请求最大间隔 P99（ms）", "lower"),
    Metric("first_to_second_token_ms.p99", "首至第二 token 间隔 P99（ms）", "lower"),
)
STAGES = {
    "2.0": (
        Metric("v2_0.hit_rate", "前缀 token 命中率", "rate"),
        Metric("v2_0.cpu_conditional_hit_rate", "GPU 未命中后的 CPU 命中率", "rate"),
        Metric("v2_0.history_recomputed_tokens", "历史前缀重算 token", "lower"),
        Metric("v2_0.transfers.P->D.mib_per_request", "跨卡传输（MiB/请求）", "lower"),
        Metric("v2_0.transfers.L1->L2.mib_per_request", "GPU 至 CPU 总传输（MiB/请求）", "lower"),
        Metric("v2_0.transfers.L2->L1.mib_per_request", "CPU 至 GPU 总传输（MiB/请求）", "lower"),
    ),
    "2.1": (
        Metric("v2_1.stage_fraction", "CPU 暂存比例", "rate"),
        Metric("v2_1.occupancy_gib_s_per_request", "GPU 预占（GiB·s/请求）", "lower"),
        Metric("v2_1.effective_batch.mean", "有效 Decode 批大小"),
        Metric("v2_1.stage_peak_pages", "CPU 暂存峰值（页）"),
        Metric("v2_1.stage_bytes", "暂存双向复制（字节/轮）", "lower"),
        Metric("v2_1.waits.wait_expand_to_expanded_ms.n", "扩页成功次数"),
        Metric("v2_1.pauses_per_1000_decode_steps", "抢占（次/千步）", "lower"),
    ),
    "2.2a": (
        Metric("v2_2a.pauses", "实际暂停次数"),
        Metric("v2_2a.resolved_resumes", "结果明确的恢复次数"),
        Metric("v2_2a.no_progress_rate", "无进展抢占率", "rate"),
        Metric("v2_2a.closed_stall_ms.n", "已闭合停顿数"),
        Metric("v2_2a.closed_stall_ms.p99", "停顿 P99（ms）", "lower"),
        Metric("v2_2a.protected_requests", "获保护请求数"),
        Metric("v2_2a.repeat_rate", "重复抢占率", "rate"),
    ),
    "2.2b": (
        Metric("v2_2b.single.completed", "单页缺口处理次数"),
        Metric("v2_2b.multi.completed", "多页缺口处理次数"),
        Metric("v2_2b.all.joint_decisions", "联合抢占决策数"),
        Metric("v2_2b.all.release_pages", "实际释放页数"),
        Metric("v2_2b.all.pauses_per_released_page", "每释放一页暂停次数", "lower"),
        Metric("v2_2b.all.writes_per_released_page", "每释放一页写回页数", "lower"),
    ),
    "2.3": (
        Metric("v2_3.reusable_tokens", "续轮可复用 token"),
        Metric("v2_3.hit_rate", "回访命中率", "rate"),
        Metric("v2_3.l1_hit_rate", "回访 L1 命中率", "rate"),
        Metric("v2_3.recomputed_tokens", "续轮历史重算 token", "lower"),
        Metric("v2_3.layers.L1.observed", "L1 完整窗口驱逐数"),
        Metric("v2_3.layers.L1.wrong_eviction_rate", "L1 错误驱逐率", "rate"),
        Metric("v2_3.layers.L2.observed", "L2 完整窗口驱逐数"),
        Metric("v2_3.layers.L2.wrong_eviction_rate", "L2 错误驱逐率", "rate"),
        Metric("groups.continuation.ttft_ms.samples", "续轮 TTFT 样本数"),
        Metric("groups.continuation.ttft_ms.p99", "续轮 TTFT P99（ms）", "lower"),
    ),
}
PAIRS = {
    ("V1", "A"): (),
    ("A", "B0"): ("2.0",),
    ("B0", "B"): ("2.1",),
    ("B", "C1"): ("2.2a",),
    ("C1", "C"): ("2.2b",),
    ("B", "C"): ("2.2a", "2.2b"),
    ("C", "D"): ("2.3",),
    ("B0", "D"): ("2.0", "2.1", "2.2a", "2.2b", "2.3"),
}


def _load(root, job, align, window_s, skipped):
    folder = location(root, job)
    attempts = sorted(folder.glob("attempt_*"), key=lambda p: int(p.name.split("_")[-1]), reverse=True)
    for attempt in attempts:
        relative = attempt.relative_to(root).as_posix()
        try:
            state = read(attempt / "run.json")
            if state["status"] != "ok":
                skipped[relative] = state["status"]
                continue
            checked = align.copy()
            summary = check_run(attempt, job, checked)
            result_file = attempt / "results.jsonl"
            rows = list(read_rows(result_file))
            if (len(rows) != summary["requests"] or len({r["client_id"] for r in rows}) != len(rows)
                    or sum(not r["ok"] for r in rows) != summary["failed"]
                    or summary.get("unsent_or_unconfirmed")):
                raise ValueError("Request count, IDs, dispatch or failures disagree with the summary")
        except (OSError, ValueError, KeyError) as exc:
            skipped[relative] = str(exc)
            continue
        # A broken mechanism log is a reporting error. Do not silently pick
        # an older successful replay in its place.
        mechanism = {}
        if job["variant"] != "V1":
            path = attempt / "mechanism.json"
            if path.exists():
                mechanism = read(path)
                if mechanism["v2_3"]["window_s"] != window_s:
                    raise ValueError(f"Eviction window differs from {path}")
            if mechanism.get("v2_3", {}).get("history_eviction_reasons") != list(HISTORY_EVICTION_REASONS):
                mechanism = analyze(read_rows(attempt / "events.jsonl"), rows, window_s)
                _write_json(path, mechanism)
            if mechanism["requests"] != len(rows):
                raise ValueError(f"Mechanism and client row counts differ in {attempt}")
        align.update(checked)
        return dict(directory=relative, summary=summary, mechanism=mechanism)


def _value(run, key):
    value = run["mechanism"] if key.startswith("v2_") else run["summary"]
    for token in key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(token)
    return value


def _stats(values):
    xs = [x for x in values if x is not None]
    return dict(n=len(xs), median=median(xs) if xs else None,
                min=min(xs, default=None), max=max(xs, default=None))


def _aggregate(metric, pairs):
    """Compute seed-wise changes first. Never subtract two group medians."""
    changes = []
    gains = []
    for before, after in pairs:
        if before is None or after is None:
            continue
        diff = after - before
        changes.append(diff * 100 if metric.kind == "rate" else diff)
        if before and metric.kind in ("lower", "higher"):
            gains.append((1 if metric.kind == "higher" else -1) * diff / before * 100)
    return dict(key=metric.key, label=metric.label, kind=metric.kind,
                baseline=_stats(a for a, _ in pairs), candidate=_stats(b for _, b in pairs),
                delta=_stats(changes), improvement_pct=_stats(gains))


def _comparison(root, runs, seeds, baseline, candidate, stages, v1_root=None):
    selected = [(runs[seed].get(baseline), runs[seed][candidate]) for seed in seeds]
    metrics = [*COMMON, *(m for stage in stages for m in STAGES[stage])]
    stats = [_aggregate(m, [(_value(a, m.key) if a else None, _value(b, m.key))
                            for a, b in selected]) for m in metrics]
    overlaps = {}
    if baseline:
        for seed, (a, b) in zip(seeds, selected):
            source = v1_root if baseline == "V1" and v1_root else root
            match = paired(source / a["directory"] / "results.jsonl", root / b["directory"] / "results.jsonl")
            overlaps[seed] = match
        if any(m["common_successes"] < max(a["summary"]["succeeded"], b["summary"]["succeeded"])
               for m, (a, b) in zip(overlaps.values(), selected)):
            for key, label in (("ttft_ms", "TTFT"), ("itl_ms", "ITL")):
                for field, suffix in (("samples", "样本数"), ("p99", "P99（ms）")):
                    metric = Metric(f"common.{key}.{field}", f"共同成功 {label} {suffix}",
                                    "lower" if field == "p99" else "count")
                    stats.append(_aggregate(metric, [(m["baseline"][key][field], m["candidate"][key][field])
                                                     for m in overlaps.values()]))
    return dict(baseline=baseline, candidate=candidate, seeds=seeds, metrics=stats, paired=overlaps)


def build(root, window_s=30.0, v1_root=None):
    root = Path(root)
    config = read(root / "matrix.json")
    suites, skipped, align = {}, {}, {}
    v1 = {}
    if v1_root:
        v1_root = Path(v1_root)
        for job in jobs(read(v1_root / "matrix.json")):
            if job["variant"] != "V1":
                continue
            item = _load(v1_root, job, {}, window_s, skipped)
            if item:
                key = str(job["seed"]), item["summary"]["plan_sha256"]
                if key in v1:
                    raise ValueError("Multiple V1 runs for the same seed and plan")
                v1[key] = item
    for job in jobs(config):
        suite = suites.setdefault(job["suite"], dict(runs={}, comparisons=[], missing=[]))
        item = _load(root, job, align, window_s, skipped)
        seed = str(job["seed"])
        if item:
            suite["runs"].setdefault(seed, {})[job["variant"]] = item
            if job["variant"] == "A":
                match = v1.get((seed, item["summary"]["plan_sha256"]))
                if match and item["summary"].get("config", {}).get("first_turn_only"):
                    suite["runs"][seed]["V1"] = match
        else:
            suite["missing"].append(f"s{seed}/{job['variant']}")
    for suite in suites.values():
        runs = suite["runs"]
        covered = set()
        for (a, b), stages in PAIRS.items():
            seeds = [s for s in runs if a in runs[s] and b in runs[s]]
            if seeds:
                suite["comparisons"].append(_comparison(root, runs, seeds, a, b, stages, v1_root))
                covered.update((s, v) for s in seeds for v in (a, b))
        # Keep isolated attempts visible, but never pair different seeds.
        for variant in ("V1", "A", "B0", "B", "C1", "C", "D"):
            seeds = [s for s in runs if variant in runs[s] and (s, variant) not in covered]
            if seeds:
                stages = () if variant == "V1" else tuple(STAGES)
                suite["comparisons"].append(_comparison(root, runs, seeds, None, variant, stages))
    return dict(suites=suites, skipped=skipped, window_s=window_s)


def _number(x):
    if x is None:
        return "N/A"
    if abs(x) < 0.001 and x:
        return f"{x:.3g}"
    return f"{x:.3f}".rstrip("0").rstrip(".")


def _cell(values, scale=1, unit="", spread=False):
    if not values["n"]:
        return "N/A"
    center = _number(values["median"] * scale)
    if spread and values["n"] > 1:
        low, high = _number(values["min"] * scale), _number(values["max"] * scale)
        center += f" [{low}, {high}]"
    return center + unit


def _notes(group):
    out = []
    for variant in (group["baseline"], group["candidate"]):
        if not variant or variant == "V1":
            continue
        absent = []
        keys = {"v2_1.stage_fraction": "CPU 暂存", "v2_2a.pauses": "抢占",
                "v2_2a.protected_requests": "停顿保护",
                "v2_2b.all.joint_decisions": "子树联合抢占", "v2_3.reusable_tokens": "可复用回访"}
        for m in group["metrics"]:
            col = "baseline" if variant == group["baseline"] else "candidate"
            if m["key"] in keys and m[col]["max"] == 0:
                absent.append(keys[m["key"]])
        if absent:
            out.append(f"{variant} 未触发{'、'.join(absent)}")
    mismatches = sum(len(match["output_mismatches"]) for match in group["paired"].values())
    if mismatches:
        total = sum(match["common_successes"] for match in group["paired"].values())
        out.append(f"{group['baseline']} → {group['candidate']} 的共同成功请求中有 "
                   f"{mismatches} 次输出哈希不同（共 {total} 次配对），需复核结果一致性")
    return out


def markdown(report):
    text = [
        "# TinyServe V2 配对实验", "",
        "每个版本取每个种子最后一次完整回放。正常发出后失败的请求计入失败数。"
        "跨种子报告中位数，方括号给出最小值和最大值。每个种子先计算新版减对照的差值，比例差按百分点表示。"
        "耗时与成本的相对改善按降幅计算，吞吐按增幅计算。对照为零时只报告绝对差值。"
        "最后两列分别标明绝对差和相对改善的有效种子数。单组只列新版有效种子数。",
        "",
        f"历史页驱逐的观察窗口为 {report['window_s']:g} 秒。N/A 表示缺少观测、分母为零或没有固定达标阈值。"
        "同一输入计划的重复回放不能视为独立会话样本。", "",
    ]
    for name, suite in report["suites"].items():
        text.extend([f"## {name}", ""])
        if suite["missing"]:
            text.extend(["缺少完整轮的配置为 " + "、".join(suite["missing"]) + "。", ""])
        if not suite["comparisons"]:
            continue
        notes = []
        text.extend([
            "| 版本 | 指标 | 对照中位数 | 新版中位数 | 配对差值及范围 | 相对改善及范围 | 差值种子 | 相对种子 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for group in suite["comparisons"]:
            a, b = group["baseline"], group["candidate"]
            label = f"{a} → {b}" if a else f"{b} 单组"
            for m in group["metrics"]:
                rate = m["kind"] == "rate"
                params = (100, "%") if rate else (1, "")
                before = _cell(m["baseline"], *params) if a else "—"
                after = _cell(m["candidate"], *params)
                delta = _cell(m["delta"], unit=" 个百分点" if rate else "", spread=True) if a else "—"
                gain = (_cell(m["improvement_pct"], unit="%", spread=True)
                        if a and m["kind"] in ("higher", "lower") else "—")
                samples = m["delta" if a else "candidate"]["n"]
                relative = (f"{m['improvement_pct']['n']}/{len(group['seeds'])}"
                            if a and m["kind"] in ("higher", "lower") else "—")
                text.append(f"| {label} | {m['label']} | {before} | {after} | {delta} | {gain} | "
                            f"{samples}/{len(group['seeds'])} | {relative} |")
            for note in _notes(group):
                if note not in notes:
                    notes.append(note)
        text.append("")
        if notes:
            text.extend([f"- {note}。" for note in notes])
            text.append("")
    if report["skipped"]:
        text.extend(["## 未纳入的尝试", ""])
        for path, reason in report["skipped"].items():
            text.append(f"- `{path}` 的记录为 `{reason}`")
    return "\n".join(text) + "\n"


def write_groups(path, report):
    """Keep the full paired distributions filterable without expanding the Markdown tables."""
    columns = ("baseline", "candidate", "delta", "improvement_pct")
    fields = ("n", "median", "min", "max")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["suite", "before", "after", "seeds", "group", "metric", "delta_unit",
                         *(f"{col}_{field}" for col in columns for field in fields)])
        for name, suite in report["suites"].items():
            for pair in suite["comparisons"]:
                a, b = pair["baseline"], pair["candidate"]
                seeds = pair["seeds"]
                runs = [suite["runs"][s] for s in seeds]
                for group in ("all", "short", "long", "first", "continuation"):
                    for metric in COMMON:
                        if group != "all" and metric.key == "session_success_rate":
                            continue
                        key = metric.key if group == "all" else f"groups.{group}.{metric.key}"
                        values = [(_value(r[a], key) if a else None, _value(r[b], key)) for r in runs]
                        stats = _aggregate(metric, values)
                        writer.writerow([name, a, b, len(seeds), group, metric.key,
                                         "percentage_points" if metric.kind == "rate" else "native",
                                         *(stats[col][field] for col in columns for field in fields)])


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Matrix root containing matrix.json")
    parser.add_argument("--v1-root", type=Path, help="Optional separate V1 first-turn matrix")
    parser.add_argument("--window-s", type=float, default=30, help="Frozen observation window for evictions")
    parser.add_argument("--output", type=Path, required=True, help="Markdown report path")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".md" or not 0 < args.window_s < float("inf"):
        parser.error("Expected a .md output and a positive finite window")
    report = build(args.root, args.window_s, args.v1_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output.with_suffix(".json"), report)
    args.output.write_text(markdown(report), encoding="utf-8")
    groups = args.output.with_suffix(".groups.csv")
    write_groups(groups, report)
    print(f"Wrote {args.output}, {args.output.with_suffix('.json')} and {groups}")


if __name__ == "__main__":
    main()
