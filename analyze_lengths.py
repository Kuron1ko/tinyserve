"""Offline token-length statistics for bench_pd.py JSONL; standard library only.

Input means submitted prompt tokens (before prefix-cache reuse). Output means
tokens received by the client, including partial output from failed requests.
This server emits one token per recorded SSE event. No GPU work is inferred.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize_lengths(rows, target_output_tokens=None):
    def mean(values):
        return sum(values) / len(values) if values else None

    def group_stats(group):
        inputs = [row["prompt_tokens"] for row in group]
        outputs = [len(row["token_times_s"]) for row in group]
        targets = [row.get("requested_output_tokens", target_output_tokens) for row in group]
        known_targets = [value for value in targets if value is not None]
        return {"requests": len(group), "mean_input_tokens": mean(inputs),
                "mean_requested_output_tokens": mean(known_targets),
                "requests_with_known_output_target": len(known_targets),
                "mean_received_output_tokens": mean(outputs),
                "total_input_tokens": sum(inputs), "total_received_output_tokens": sum(outputs)}

    return {"all": group_stats(rows),
            "succeeded": group_stats([row for row in rows if row["ok"]]),
            "failed": group_stats([row for row in rows if not row["ok"]]),
            "input_length_counts": dict(sorted(Counter(row["prompt_tokens"] for row in rows).items()))}


def read_report(path, target_output_tokens=None):
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                if type(row.get("ok")) is not bool:
                    raise ValueError("missing/invalid ok field; use benchmark JSONL, not worker trace")
                if type(row.get("prompt_tokens")) is not int or row["prompt_tokens"] < 0:
                    raise ValueError("missing/invalid prompt_tokens")
                if not isinstance(row.get("token_times_s"), list):
                    raise ValueError("missing/invalid token_times_s")
                target = row.get("requested_output_tokens")
                if target is not None and (type(target) is not int or target <= 0):
                    raise ValueError("invalid requested_output_tokens")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            rows.append(row)

    # Old benchmark rows omit the target. Read it from the matching summary;
    # never infer it from truncated output or assume that every run targets 256.
    summary_path = path.with_suffix(".summary.json")
    fallback_source = "--target-output-tokens" if target_output_tokens is not None else None
    if target_output_tokens is None and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        target_output_tokens = summary.get("config", {}).get("output_tokens")
        fallback_source = str(summary_path) if target_output_tokens is not None else None
    if target_output_tokens is not None and (type(target_output_tokens) is not int or target_output_tokens <= 0):
        raise ValueError("Output target must be a positive integer")
    return {"file": str(path), "fallback_output_target_source": fallback_source,
            **summarize_lengths(rows, target_output_tokens)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="One or more benchmark JSONL files")
    parser.add_argument("--target-output-tokens", type=int,
                        help="Fallback target for old rows; otherwise read the matching summary")
    parser.add_argument("--json", action="store_true", help="Print full machine-readable reports")
    args = parser.parse_args()
    if args.target_output_tokens is not None and args.target_output_tokens <= 0:
        parser.error("--target-output-tokens must be positive")
    try:
        reports = [read_report(path, args.target_output_tokens) for path in args.files]
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Length analysis failed: {exc}\n")
    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=2))
        return

    def fmt(value):
        return "N/A" if value is None else f"{value:.2f}"

    print("单位：token。输入为提交长度；实际输出为客户端收到的数量。")
    for report in reports:
        print(f"\n{report['file']}")
        for key, label in (("all", "全部"), ("succeeded", "成功"), ("failed", "失败")):
            group = report[key]
            print(f"  {label}: 请求={group['requests']}"
                  f"  平均输入={fmt(group['mean_input_tokens'])}"
                  f"  平均目标输出={fmt(group['mean_requested_output_tokens'])}"
                  f"  平均实际输出={fmt(group['mean_received_output_tokens'])}"
                  f"  已知目标数={group['requests_with_known_output_target']}")
        print(f"  输入长度分布（token数: 请求数）: {report['input_length_counts']}")


if __name__ == "__main__":
    main()
