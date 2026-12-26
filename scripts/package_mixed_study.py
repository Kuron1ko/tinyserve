"""Build an offline source-and-evidence ZIP for the mixed-input 1P1D study."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "artifacts/experiments/triton_xsum"
JOURNAL = ROOT / "docs/PD_MIXED_EXPERIMENTS.md"
CALIBRATION = ROOT / "calibrations/qwen25_15b_4090_xsum.json"
UPSTREAM = "https://github.com/priyammaz/tinyserve/tree/c6f2afade724024daeb141ab1da121b33ab5682b"
XSUM_SHA = "05777bbbb63bd6640ac4294f922e5b2fdd7eb95ca00f0a009b0f1ad4aaf15159"
HOLDOUT_SHA = "8c9f077f849a507be00a2e587d4906790c8aadd1dd20cc7bbd5c3ac1903ca365"
CALIBRATION_SHA = "cf2f792b09e8ba1fb52308d1141f8f0391f4c3cc7edb7a852924ef5aae97762e"

# Aggregate artifacts only. Individual article text, input token IDs, output
# traces, weights and environment credentials do not belong to the study ZIP.
SUMMARY_NAMES = {"comparison.json", "manifest.json", "results.summary.json", "by_length.json",
                 "copy_micro.json", "kv_transport_bitwise.json", "evaluation.json",
                 "local_batch_numerics.json", "remote_batch_numerics.json", "divergent_logits.json",
                 "results.batch_composition.json"}
RAW_FIELDS = {"prompt", "prompt_token_ids", "reference_summary", "document", "messages",
              "token_times_s", "output_ids", "token_ids", "request_id", "source_id", "forced_prefix",
              "shared_output_prefix_ids"}
MAX_RESULT_BYTES = 2 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def contains_raw_rows(data):
    if isinstance(data, dict):
        return bool(RAW_FIELDS.intersection(data)) or any(contains_raw_rows(v) for v in data.values())
    return isinstance(data, list) and any(contains_raw_rows(v) for v in data)


def compact_numerical_report(path, data):
    # Numerical regression checks retain individual output sequences locally.
    # Publish counts and margin statistics with the original evidence hash.
    if path.name == "comparison.json" and ("pairs" in data or "records" in data):
        report = {k: v for k, v in data.items()
                  if k not in ("pairs", "records", "mismatched_indices", "invalid_indices")}
        for field in ("mismatched_indices", "invalid_indices"):
            if field in data:
                values = data[field]
                counts = {key: len(ids) for key, ids in values.items()} if isinstance(values, dict) else len(values)
                report[field.replace("_indices", "_counts")] = counts
    elif path.name == "graph_logits.json":
        report = {k: data[k] for k in ("passed", "checked_decisions", "bucket_matched_greedy", "unpadded_matched_greedy")}
        for key in ("bucket_eager_vs_graph", "real_eager_vs_graph"):
            values = [r[key] for r in data["records"]]
            report[key] = {"bitwise_equal_rows": sum(v["bitwise_equal"] for v in values),
                           "max_abs": max(v["max_abs"] for v in values)}
    elif path.name == "divergent_logits.json" and "cases" in data:
        report = {"manifest": data["manifest"], "cases_tested": len(data["cases"]),
                  "fifo_minus_fifo_slack_logits": {dtype: sorted(
                       case["precisions"][dtype]["fifo_minus_fifo_slack_logit"] for case in data["cases"])
                       for dtype in ("fp32", "bf16")}}
    elif path.name in ("remote_batch_numerics.json", "local_batch_numerics.json") and "teacher_forced" in data:
        cases = data["teacher_forced"]["cases"]
        report = {"manifest": data["manifest"], "teacher_forced_cases": len(cases),
                  "cases_changing_top1_with_decode_batch_at_fixed_prefill": sum(
                      any(len({shape["top1"] for shape in shapes.values()}) > 1
                          for shapes in case["prefill_neighbor_tokens"].values()) for case in cases),
                  "request_isolation_cases": len(data["request_isolation"]["cases"]),
                  **{k: data["request_isolation"][k] for k in
                     ("same_shape_swap_identical_logits", "same_shape_swap_identical_kv", "solo_packed_same_argmax")}}
    else:
        return None
    return {**report, "bundle_report": "Aggregate numerical checks", "original_sha256": digest(path.read_bytes())}


def package_readme():
    return f"""# tinyserve 双卡长短输入实验

[实验记录](docs/PD_MIXED_EXPERIMENTS.md) 说明各轮方法、比较对象和结果。
证据文件保留实验记录中的相对路径。逐 token 数值检查在包中提供聚合统计与原报告 SHA256。`PROVENANCE.json` 给出框架、模型和数据来源。

## 在双 4090 Linux 主机复现

从解压目录运行以下命令。数据脚本会下载固定 revision 的 XSum 分片并校验 SHA256。
若已准备好同一版本的模型，在命令中将 MODEL 指向对应目录即可。

```bash
sha256sum -c SHA256SUMS
export CUDA_VISIBLE_DEVICES=0,1
bash scripts/setup_env.sh auto
source .venv/bin/activate
export MODEL="$PWD/models/Qwen2.5-1.5B"
hf download Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 --local-dir "$MODEL"
python scripts/check_env.py --min-gpus 2 --transport nccl
python prepare_xsum.py --model "$MODEL"
echo '{XSUM_SHA}  artifacts/workloads/xsum_input_heavy_mixed_300.jsonl' | sha256sum -c -
```

### 完整压力对照

```bash
python scripts/run_mixed_comparison.py --output-dir artifacts/my_comparison
```

该命令使用项目默认模型目录，依次启动 1P1D 与双副本。每组回放同一份 300 条 XSum，采用 20 和 30 req/s、种子 10、11、12，比对 FIFO、两种短请求拼批策略和双副本。两张卡需在整个实验期间专用。

### 快速运行一次 1P1D

```bash
python scripts/bench_prefill_policies.py --model "$MODEL" --policies fifo \\
  --kv-page-copy triton --decode-execution graph --requests 300 --rate 20 --seeds 10 \\
  --output-dir artifacts/my_pd_graph
```

P 与 D 使用 Triton 整页复制，D 对纯 decode 批重放 CUDA 图。要单独检查批构成，可在两个实验命令前加 `TINYSERVE_BATCH_COMPOSITION=1`，并指定新的输出目录。每份 `results.batch_composition.json` 中的 `measured` 已扣除 HTTP 预热。

### 重建第二批互斥输入

```bash
python prepare_xsum.py --model "$MODEL" --requests 120 --seed 1 \\
  --exclude-workload artifacts/workloads/xsum_input_heavy_mixed_300.jsonl \\
  --output artifacts/workloads/xsum_disjoint_120.jsonl
echo '{HOLDOUT_SHA}  artifacts/workloads/xsum_disjoint_120.jsonl' | sha256sum -c -
```

第二批保持每 10 条 8 短 2 长，按文章 ID 和完整输入 token 序列排除首批 300 条。单独重放时为相应的实验运行器指定 `--workload artifacts/workloads/xsum_disjoint_120.jsonl --workload-sha256 {HOLDOUT_SHA} --requests 120`。

校准参数来自 Qwen2.5-1.5B、RTX 4090、1024-token batch 上限和 256-token KV 页。
`metadata/xsum.meta.json` 记录 300 条请求的分层规则、统计和冻结数据的校验值。
打包清单可用 `sha256sum -c SHA256SUMS` 复查。
"""


def collect(experiments):
    files = {}
    def add(path, name=None):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file: {path}")
        key = name or path.relative_to(ROOT).as_posix()
        data = path.read_bytes()
        # Preserve shell executability when copied from a Windows checkout.
        if path.suffix == ".sh":
            data = data.replace(b"\r\n", b"\n")
        if key in files and files[key] != data:
            raise ValueError(f"Two different files map to {key}")
        files[key] = data

    for path in sorted([*ROOT.glob("*.py"), *(ROOT/"pd").glob("*.py"), *(ROOT/"scripts").glob("*.py"),
                        *(ROOT/"scripts").glob("*.sh"), *(ROOT/"tests").glob("*.py")]):
        add(path)
    for name in ("requirements.txt", "requirements-common.txt", "requirements-cu126-cu130.txt"):
        add(ROOT/name)
    add(ROOT/".gitattributes")
    add(JOURNAL)
    add(CALIBRATION)
    if digest(files[CALIBRATION.relative_to(ROOT).as_posix()]) != CALIBRATION_SHA:
        raise ValueError("Portable calibration differs from the frozen model")
    source_meta = ROOT/"artifacts/workloads/xsum_input_heavy_mixed_300.meta.json"
    if not source_meta.is_file():
        source_meta = ROOT/"metadata/xsum.meta.json"  # also works in an extracted bundle
    add(source_meta, "metadata/xsum.meta.json")
    if json.loads(files["metadata/xsum.meta.json"])["data_sha256"] != XSUM_SHA:
        raise ValueError("Workload metadata refers to a different replay")
    source_notice = ROOT/"artifacts/workloads/XSum_SOURCE.txt"
    if not source_notice.is_file():
        source_notice = ROOT/"metadata/XSum_SOURCE.txt"
    add(source_notice, "metadata/XSum_SOURCE.txt")
    evaluation = ROOT/"artifacts/calibration/xsum_pd_prefill_1024/evaluation.json"
    if evaluation.is_file():
        add(evaluation)
    notices = [p for mask in ("LICENSE*", "COPYING*", "NOTICE*") for p in ROOT.glob(mask) if p.is_file()]
    for path in notices:
        add(path)

    candidates = {}
    for folder in experiments:
        folder = folder.resolve(strict=True)
        if not folder.is_dir():
            raise ValueError(f"Expected an experiment directory: {folder}")
        base = folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else EXPERIMENTS.relative_to(ROOT)/folder.name
        for path in folder.rglob("*.json"):
            if path.name in SUMMARY_NAMES:
                candidates[path] = (base/path.relative_to(folder)).as_posix()
    # Preserve links to small JSON evidence named in the current journal,
    # including baselines located outside the selected experiment roots.
    for link in re.findall(r"\]\(([^)]+)\)", JOURNAL.read_text(encoding="utf-8")):
        if not link.startswith("../artifacts/"):
            continue
        path = (JOURNAL.parent/link).resolve()
        if path.name == "main_p99.png" and path.is_relative_to(EXPERIMENTS):
            add(path)
            continue
        if path.suffix != ".json":
            continue
        diagnostics = ROOT / "artifacts/diagnostics"
        if (path.is_relative_to(EXPERIMENTS) or path.is_relative_to(diagnostics)) and path.is_file():
            candidates[path] = path.relative_to(ROOT).as_posix()
    for path, arcname in sorted(candidates.items()):
        if path.stat().st_size > MAX_RESULT_BYTES:
            continue
        data = json.loads(path.read_bytes())
        compact = compact_numerical_report(path, data)
        if compact is not None:
            if contains_raw_rows(compact):
                raise ValueError(f"Unsafe fields in aggregate numerical evidence: {path}")
            files[arcname] = (json.dumps(compact, indent=2) + "\n").encode()
        elif not contains_raw_rows(data):
            add(path, arcname)
    # These study-specific validation scripts accompany the numerical and
    # token-equivalence reports referenced in the journal.
    for report in (p for p in candidates if p.name == "divergent_logits.json"):
        for name in ("check_batch_numerics.py", "check_divergent_logits.py",
                     "check_token_variation.py", "check_policy_tokens.py"):
            script = report.with_name(name)
            if script.is_file():
                add(script, Path(candidates[report]).with_name(name).as_posix())
    files["README.md"] = package_readme().encode()
    provenance = dict(upstream=UPSTREAM, upstream_author="Priyam Mazumdar",
        original_license_files=sorted(p.name for p in notices),
        upstream_notice="The pinned upstream revision has no LICENSE or COPYING file. Attribution is retained; this private reproducibility bundle grants no additional redistribution rights.",
        weights="https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323",
        dataset="https://huggingface.co/datasets/EdinburghNLP/xsum/tree/7d4d486c2f8ef850b1a11aead99b894ff3dd7da9",
        workload_sha256=XSUM_SHA, calibration_sha256=CALIBRATION_SHA,
        result_directories=sorted(p.name for p in experiments))
    files["PROVENANCE.json"] = (json.dumps(provenance, indent=2) + "\n").encode()
    files["SHA256SUMS"] = "".join(f"{digest(data)}  {name}\n" for name, data in sorted(files.items())).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, action="append",
                        help="Collect aggregate JSON from an experiment folder; repeat for multiple runs")
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts/deliverables/tinyserve-mixed-study.zip")
    args = parser.parse_args()
    experiments = args.experiment_dir or sorted(EXPERIMENTS.glob("pd_cost_io_*/"))
    files = collect(experiments)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        archive = Path(tmp)/"study.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, data in sorted(files.items()):
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
                bundle.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(archive) as verify:
            if verify.testzip() or any(verify.read(name) != data for name, data in files.items()):
                raise ValueError("Archive contents failed verification")
        checksum = digest(archive.read_bytes())
        os.replace(archive, output)
    output.with_suffix(output.suffix+".sha256").write_bytes(f"{checksum}  {output.name}\n".encode())
    print(json.dumps(dict(output=str(output), sha256=checksum, bytes=output.stat().st_size, files=len(files))))


if __name__ == "__main__":
    main()
