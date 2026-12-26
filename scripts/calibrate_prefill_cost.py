"""Freeze and evaluate a CPU prefill cost model from independent XSum diagnostic runs."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pd.prefill_cost import PrefillCostModel, shape


TRAIN = [
    "ttft_long1024_r20_cljza93k/seed0/pd_1024",
    "pd_load_r30_76u8w3ut/seed0/pd_1024",
    "pd_senddone_r30_bo2cqic3/diagnostic_seed1/pd_16",
    *["pd_mixed_policy_CIAk2i10/diagnostic/seed1/" + p for p in ("fifo", "current", "adaptive")],
]
HOLDOUT = [
    "ttft_long1024_r20_cljza93k/seed2/pd_1024",
    "pd_load_r30_76u8w3ut/seed2/pd_1024",
    "pd_mixed_policy_CIAk2i10/slack_diag/seed4/fifo",
    "pd_mixed_policy_CIAk2i10/slack_diag/seed4/fifo_slack",
]
SCOPE = dict(model_name="Qwen2.5-1.5B", gpu_name="NVIDIA GeForce RTX 4090", attention_backend="triton",
             max_batched_tokens=1024, block_size=256, prefill_chunk_tokens=512)


def save(path, document):
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def extract(root, name):
    path = root / name
    source = {f: (path / f).read_bytes() for f in ("P.steps.jsonl", "results.jsonl")}
    results = [json.loads(line) for line in source["results.jsonl"].splitlines() if line.strip()]
    by_id = {r["request_id"]: r for r in results if r["ok"] and r.get("request_id")}
    lengths = {rid: row["prompt_tokens"] for rid, row in by_id.items()}
    rows, exclusions = [], Counter()
    config_seen, previous_bypasses = False, 0
    for line in source["P.steps.jsonl"].splitlines():
        row = json.loads(line)
        if row["kind"] == "profile_config":
            cfg = row["config"]
            for field in ("attention_backend", "max_batched_tokens", "block_size", "prefill_chunk_tokens"):
                if cfg[field] != SCOPE[field]:
                    raise ValueError(f"{name} differs in {field}")
            if Path(cfg["model"]).name != SCOPE["model_name"]:
                raise ValueError(f"{name} uses a different model")
            config_seen = True
        if row["kind"] != "forward":
            continue
        pieces = row["requests"]
        bypasses = row.get("queues", {}).get("fifo_slack_bypasses", 0)
        bypass = bypasses == previous_bypasses + 1
        previous_bypasses = bypasses
        if row["profiled"] or row["previous_profiled"]:
            exclusions["kineto_or_successor"] += 1
            continue
        if any(p["rid"] not in lengths for p in pieces):
            exclusions["unmatched_or_failed_request_in_batch"] += 1
            continue
        slices = [(p["start"], p["tokens"], p["start"] + p["tokens"] == lengths[p["rid"]]) for p in pieces]
        rows.append(dict(run=name, step=row["step"], ids=[p["rid"] for p in pieces], slices=slices,
                         indices=[by_id[p["rid"]]["index"] for p in pieces], bypass=bypass,
                         idle_before=row["idle_since_previous"], wall_ms=row["runner_wall_ms"],
                         cuda_span_ms=row["cuda_span_ms"]))
    if not config_seen:
        raise ValueError(f"Missing P profile config in {name}")
    return rows, dict(rows=len(rows), exclusions=exclusions,
                      sha256={k: hashlib.sha256(v).hexdigest() for k, v in source.items()})


def fit(rows):
    # Fit heavily loaded forwards, since the branch under study must already have queued requests.
    busy = [r for r in rows if not r["idle_before"]]
    grouped = defaultdict(list)
    for row in busy:
        group, tokens, end, features = shape(row["slices"])
        grouped[group].append((features, tokens, end, row["wall_ms"]))
    groups = sorted(k for k, v in grouped.items() if len(v) >= 16)
    X, y, support = [], [], {}
    for i, group in enumerate(groups):
        values = grouped[group]
        flag = np.eye(len(groups))[i].tolist()
        for features, _, _, ms in values:
            X.append([*flag, *features])
            y.append(ms)
        bounds = np.array([(n, end, f[2]) for f, n, end, _ in values])
        limits = np.stack((bounds.min(axis=0), bounds.max(axis=0)), axis=1).tolist()
        support[group] = dict(rows=len(values), tokens=limits[0], end=limits[1],
                              attention_million_pairs=limits[2])
    X, y = np.asarray(X), np.asarray(y)
    weights = np.ones_like(y)
    for _ in range(20):
        root_weights = np.sqrt(weights)
        # Intercepts are free; all three work coefficients must be nonnegative.
        coefficients = lsq_linear(X * root_weights[:, None], y * root_weights,
                                  bounds=([-np.inf] * len(groups) + [0] * 3, np.inf)).x
        residual = np.abs(y - X @ coefficients)
        weights = np.minimum(1.0, 3.0 / np.maximum(1e-9, residual))
    for group, intercept in zip(groups, coefficients):
        support[group]["intercept_ms"] = float(intercept)
    return dict(version=1, scope=SCOPE, target="P.runner_wall_ms, busy forwards",
                weights=coefficients[-3:].tolist(), groups=support,
                feature_names=["query_tokens_first_512 / 512", "query_tokens_above_512 / 512",
                               "sum(query * (start + (query+1)/2)) / 1e6"],
                fit=dict(train_busy_rows=len(busy), train_supported_rows=len(y), min_class_rows=16,
                         huber_ms=3, baseline_ms=float(np.median(y))))


def metrics(pairs, total):
    out = dict(rows=total, supported=len(pairs), coverage=len(pairs) / total if total else None)
    if pairs:
        actual, pred = np.array(pairs).T
        errors = pred - actual
        out.update(mae_ms=float(np.abs(errors).mean()), p90_abs_error_ms=float(np.percentile(abs(errors), 90)),
                   median_error_ms=float(np.median(errors)))
    return out


def head_trajectories(rows, predictions):
    by_id = defaultdict(list)
    for r in rows:
        for index, (start, count, done) in zip(r["indices"], r["slices"]):
            by_id[index].append((r, start, count, done))
    trajectories = {}
    for index, seq in by_id.items():
        if (len(seq) < 2 or seq[0][1] != 0 or not seq[-1][3] or
                seq[-1][1] + seq[-1][2] <= 1024 or
                seq[-1][0]["step"] - seq[0][0]["step"] != len(seq) - 1):
            continue
        estimates = [predictions[r["step"]] for r, *_ in seq]
        trajectories[index] = dict(wall=sum(r["wall_ms"] for r, *_ in seq),
            predicted=sum(estimates) if all(p is not None for p in estimates) else None,
            bypass=any(r["bypass"] and r["indices"][0] == index for r, *_ in seq))
    return trajectories


def evaluate(model, rows, baseline):
    predictions = {r["step"]: model.estimate_ms(r["slices"]) for r in rows}
    workload = {}
    for name, group in (("all", rows), ("busy", [r for r in rows if not r["idle_before"]])):
        supported = [r for r in group if predictions[r["step"]] is not None]
        workload[name] = metrics([(r["wall_ms"], predictions[r["step"]]) for r in supported], len(group))
        workload[name]["constant_median_mae_same_rows_ms"] = (float(np.mean([abs(r["wall_ms"] - baseline)
                                                                   for r in supported])) if supported else None)
    heads = head_trajectories(rows, predictions)
    workload["contiguous_long_head_to_completion_forward_sum"] = metrics(
        [(head["wall"], head["predicted"]) for head in heads.values() if head["predicted"] is not None], len(heads))
    return workload, heads


def paired_head_differences(fifo, slack):
    paired = []
    for idx, b in slack.items():
        a = fifo.get(idx)
        if a and a["predicted"] is not None and b["predicted"] is not None and b["bypass"]:
            paired.append(dict(index=idx, actual_ms=b["wall"] - a["wall"],
                               predicted_ms=b["predicted"] - a["predicted"]))
    signed = [p for p in paired if abs(p["predicted_ms"]) > 1e-8 and abs(p["actual_ms"]) > 1e-8]
    return dict(heads_with_observed_bypass=sum(h["bypass"] for h in slack.values()), paired_supported=len(paired),
                sign_correct=sum(np.sign(p["predicted_ms"]) == np.sign(p["actual_ms"]) for p in signed).item()
                    if signed else 0, sign_comparisons=len(signed),
                pairs=sorted(paired, key=lambda p: p["index"]),
                interpretation="Same seed and workload index, observed FIFO/slack plans in separate runs. "
                               "Different queues, co-batches and CPU/GPU conditions can affect these differences.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "artifacts/experiments/triton_xsum")
    parser.add_argument("--output-dir", type=Path, required=True)
    a = parser.parse_args()
    data, runs = {}, {}
    for name in TRAIN + HOLDOUT:
        data[name], runs[name] = extract(a.archive, name)
    frozen = fit([row for name in TRAIN for row in data[name]])
    model = PrefillCostModel(frozen)
    scores, heads = {}, {}
    for name in HOLDOUT:
        scores[name], heads[name] = evaluate(model, data[name], frozen["fit"]["baseline_ms"])
    paired = paired_head_differences(heads[HOLDOUT[-2]], heads[HOLDOUT[-1]])
    a.output_dir.mkdir(parents=True, exist_ok=False)
    save(a.output_dir / "cost_model.json", frozen)
    save(a.output_dir / "evaluation.json", dict(train=TRAIN, holdout=HOLDOUT, inputs=runs, heldout=scores,
        paired_seed4_bypassed_head=paired,
        notes=["All splits are whole runs; holdout seeds 2/4, calibration seeds 0/1.",
               "Runner wall time includes CPU enqueue and possible synchronization; excludes KV handoff and queue waits.",
               "Head score sums actual contiguous head-serving forwards and compares the sum of estimated times; "
               "it does not observe both scheduling counterfactuals at identical queue state."]))
    with (a.output_dir / "calibration_steps.jsonl.gz").open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as out:
            for name, batch in data.items():
                for row in batch:
                    out.write((json.dumps(dict(split="train" if name in TRAIN else "holdout", **row),
                                          separators=(",", ":")) + "\n").encode())
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
