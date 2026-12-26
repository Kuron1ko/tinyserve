"""Audit FreeInference release files and freeze complete synthetic conversation trees."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from pd.agentic import (BLOCK, DATASET, FORMAT, PAGE, REVISION, digest, encode, exclusions,
                        flatten, freeze, inspect_root, make_mapper, materialize, read_ids, read_trace,
                        split_for, trace_files, vocab_digest)

SPLITS = ("calibration", "evaluation")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def population(rows):
    n = len(rows)
    requests = sum(s["turns"] for s in rows)
    result = {"sessions": n, "requests": requests}
    for name in ("input", "output"):
        tokens = sum(s[f"total_{name}"] for s in rows)
        result[f"mean_{name}_tokens"] = tokens / requests if requests else None
    result["median_natural_seconds"] = statistics.median(s["natural_seconds"] for s in rows) if rows else None
    return result


def coverage(rows, limits):
    valid = [s for s in rows if not any(s[k] for k in ("invalid_input", "invalid_output", "invalid_timing"))]
    table = {}
    for limit in sorted(set(limits)):
        fits = [s for s in rows if s["max_context"] <= limit]
        usable = [s for s in valid if s["max_context"] <= limit]
        table[str(limit)] = {
            "fits_context_sessions": len(fits),
            "fraction_fits_context": len(fits) / len(rows) if rows else None,
            "complete_valid": population(usable),
            "fraction_complete_valid": len(usable) / len(rows) if rows else None,
            "valid_multiturn": population([s for s in usable if s["root_turns"] >= 2]),
        }
    reasons = Counter(r for s in rows for r in s["exclusions"])
    return {"all": population(rows), "contexts": table,
            "excluded_sessions_by_reason_nonexclusive": dict(reasons),
            "eligible": population([s for s in rows if not s["exclusions"]]),
            "selected": population([s for s in rows if s["selected"]])}


def collect(args):
    """Bound memory to top-k candidates per split and one decompressed session."""
    pools = {name: [] for name in SPLITS}
    provenance, records = [], {}
    selected_ids = read_ids(args.roots_file) if args.roots_file else None
    paths = trace_files(Path(args.source))
    for i, path in enumerate(paths, 1):
        for root, line in read_trace(path, provenance):
            turns = flatten(root)
            stats = inspect_root(turns)
            rid = stats["root_id"]
            if rid in records:
                raise ValueError(f"Duplicate root {rid}, check for repeated source files")
            split = split_for(rid, args.seed, args.calibration_fraction)
            excluded = exclusions(stats, args)
            if selected_ids is not None and rid not in selected_ids:
                excluded.append("roots_file")
            records[rid] = dict(stats, split=split, exclusions=excluded, selected=False)
            if excluded:
                continue
            priority = int(digest(encode(["selection", args.seed, rid])), 16)
            pool = pools[split]
            if len(pool) == args.per_split and priority >= -pool[0][0]:
                continue
            materialize(turns, line)
            if len(pool) == args.per_split:
                heapq.heappop(pool)
            heapq.heappush(pool, (-priority, rid, turns))
        print(f"[{i}/{len(paths)}] {path.name}: {len(records)} roots", flush=True)
    for pool in pools.values():
        for _, rid, _ in pool:
            records[rid]["selected"] = True
    if selected_ids is not None:
        missing = selected_ids - {r for r in records if records[r]["selected"]}
        if missing:
            raise ValueError(f"Specified roots missing, ineligible or over --per-split: {sorted(missing)[:5]}")
    return records, pools, provenance


def save_split(path, pool, mapper):
    h = hashlib.sha256()
    counters = Counter()
    counters.update(requests=0, reusable_pages=0, synthetic_tail_tokens=0,
                    trace_prefix_tokens=0, synthetic_prefix_tokens=0, overhang_tokens=0,
                    continuations=0, rewritten=0, extend_with_256_headroom=0)
    with path.open("wb") as f:
        for _, rid, turns in sorted(pool, reverse=True):
            frozen = freeze(turns, mapper)
            for t in frozen:
                counters.update(
                    requests=1, reusable_pages=t["reusable_pages"],
                    trace_prefix_tokens=t["trace_prefix_tokens"],
                    synthetic_prefix_tokens=t["synthetic_prefix_tokens"],
                    synthetic_tail_tokens=t["synthetic_tail_tokens"],
                    overhang_tokens=t["trace_prefix_tokens"] % PAGE,
                    continuations=int(t["turn"] > 0),
                    rewritten=int(t["turn"] > 0 and t["mutation"] not in (None, "append")),
                    extend_with_256_headroom=int(
                        (t["input_tokens"] + t["output_tokens"] - 2) // PAGE
                        >= math.ceil((t["input_tokens"] + 256) / PAGE)),
                )
            data = encode({"root_id": rid, "turns": frozen}) + b"\n"
            h.update(data)
            f.write(data)
            for t in frozen:
                del t["prompt_token_ids"]
    return {"sessions": len(pool), **counters, "data_sha256": h.hexdigest()}


def prepare(args, tokenizer):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records, pools, provenance = collect(args)
    rows = list(records.values())
    with (out / "sessions.jsonl").open("wb") as f:
        for row in sorted(rows, key=lambda r: (r["start_ms"], r["root_id"])):
            f.write(encode(row) + b"\n")
    limits = [args.max_model_len, *args.contexts]
    report = {"config": vars(args), "dataset": DATASET, "revision": REVISION, "sources": provenance,
              "aggregate": coverage(rows, limits),
              "splits": {k: coverage([r for r in rows if r["split"] == k], limits) for k in SPLITS}}
    write_json(out / "coverage.json", report)
    print(json.dumps(report["aggregate"]["eligible"]), flush=True)
    calibration = [t["input_tokens"] for _, _, turns in pools["calibration"] for t in turns]
    short_max = math.floor(statistics.median(calibration)) if calibration else None
    mapper = make_mapper(tokenizer)
    common = {"format": FORMAT, "dataset": DATASET, "revision": REVISION,
              "sources_sha256": digest(encode(provenance)), "max_model_len": args.max_model_len,
              "block_tokens": BLOCK, "page_tokens": PAGE, "short_max_tokens": short_max,
              "seed": args.seed, "calibration_fraction": args.calibration_fraction,
              "tokenizer_vocab_sha256": vocab_digest(tokenizer)}
    for split in SPLITS:
        path = out / f"{split}.jsonl"
        meta = {**common, "split": split, **save_split(path, pools[split], mapper)}
        write_json(path.with_suffix(".meta.json"), meta)
        print(json.dumps(meta), flush=True)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Release tree or one manifest-backed day")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--contexts", type=int, nargs="+",
                        default=[8192, 16384, 32768, 65536, 131072, 262144])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--per-split", type=int, default=100)
    parser.add_argument("--min-turns", type=int, default=2, help="Minimum root steps")
    parser.add_argument("--max-turns", type=int, help="Maximum total steps, including subagents")
    parser.add_argument("--max-output-tokens", type=int, help="Maximum per step, no truncation")
    parser.add_argument("--max-session-seconds", type=float)
    parser.add_argument("--max-wait-seconds", type=float)
    parser.add_argument("--roots-file", help="Optional explicit root IDs or filtered sessions.jsonl")
    args = parser.parse_args(argv)
    positive = [args.max_model_len, args.per_split, args.min_turns, *args.contexts,
                args.max_turns, args.max_output_tokens, args.max_session_seconds]
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in positive):
        parser.error("Session counts, times and lengths must be positive")
    if args.max_wait_seconds is not None and not 0 <= args.max_wait_seconds < math.inf:
        parser.error("Invalid --max-wait-seconds")
    if not 0 < args.calibration_fraction < 1:
        parser.error("--calibration-fraction must be between 0 and 1")
    return args


if __name__ == "__main__":
    from transformers import AutoTokenizer

    options = parse_args()
    prepare(options, AutoTokenizer.from_pretrained(options.model))
