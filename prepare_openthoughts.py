"""Prepare a reproducible 2-3x reference-output/input workload, without generation.

Uses the first OpenThoughts-114k data shard. Input includes the source system
message, first user message, and explicit role labels. Output length includes
the entire reference assistant message (reasoning and answer). Selected text
is never truncated. This creates workload records, not bench_pd result rows.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from transformers import AutoTokenizer


DATASET = "open-thoughts/OpenThoughts-114k"
REVISION = "bd093c3994fd54d2390985b66988ddf282a55eb6"
SHARD = "data/train-00000-of-00006.parquet"


def render_pair(row):
    messages = row["conversations"]
    if (len(messages) < 2 or messages[0]["from"] not in ("human", "user")
            or messages[1]["from"] not in ("gpt", "assistant")):
        return None
    prompt = ("System: " + row["system"] + "\n\n") if row.get("system") else ""
    prompt += "User: " + messages[0]["value"] + "\n\nAssistant: "
    return prompt, messages[1]["value"]


def describe(rows):
    inputs = [row["input_tokens"] for row in rows]
    outputs = [row["output_tokens"] for row in rows]
    ratios = [o/i for i,o in zip(inputs,outputs)]
    return {"requests": len(rows),
            "mean_input_tokens": sum(inputs)/len(rows) if rows else None,
            "mean_reference_output_tokens": sum(outputs)/len(rows) if rows else None,
            "total_output_over_total_input": sum(outputs)/sum(inputs) if rows else None,
            "mean_per_request_ratio": sum(ratios)/len(rows) if rows else None,
            "input_range": [min(inputs),max(inputs)] if rows else None,
            "output_range": [min(outputs),max(outputs)] if rows else None,
            "per_request_ratio_range": [min(ratios),max(ratios)] if rows else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Tokenizer path; use the same model as the service")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--short-fraction", type=float, default=.8)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--min-input", type=int, default=128)
    parser.add_argument("--max-input", type=int, default=2048)
    parser.add_argument("--max-output", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="artifacts/workloads/openthoughts_2to3_300.jsonl")
    args = parser.parse_args()
    if (min(args.requests,args.chunk_tokens,args.min_input,args.max_output,args.max_model_len) < 1
            or args.max_input < args.min_input or not 0 <= args.short_fraction <= 1):
        parser.error("Invalid counts, lengths or mixture")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    path = hf_hub_download(DATASET, SHARD, repo_type="dataset", revision=REVISION)
    candidates, seen, scanned = [], set(), 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        pairs = []
        for row in batch.to_pylist():
            pair = render_pair(row)
            if pair:
                pairs.append((scanned,*pair))
            scanned += 1
        if not pairs:
            continue
        # The extra token detects over-limit records. Every accepted record is
        # below the truncation limit, so both full texts retain their full length.
        inputs = tokenizer([p[1] for p in pairs], add_special_tokens=False,
                           truncation=True, max_length=args.max_input+1)["input_ids"]
        outputs = tokenizer([p[2] for p in pairs], add_special_tokens=False,
                            truncation=True, max_length=args.max_output+1)["input_ids"]
        for pair,ids,answer_ids in zip(pairs,inputs,outputs):
            ni,no = len(ids),len(answer_ids)
            key = tuple(ids)
            if (args.min_input <= ni <= args.max_input and no <= args.max_output
                    and 2*ni <= no <= 3*ni and ni+no <= args.max_model_len and key not in seen):
                seen.add(key)
                candidates.append({"source_id": f"{SHARD}:{pair[0]}",
                    "prompt": pair[1], "prompt_token_ids": ids,
                    "input_tokens": ni, "output_tokens": no})
        if scanned % 4096 == 0:
            print(f"Scanned {scanned}; eligible {len(candidates)}", flush=True)
    short = [row for row in candidates if row["input_tokens"] <= args.chunk_tokens]
    long = [row for row in candidates if row["input_tokens"] > args.chunk_tokens]
    short_count = round(args.requests*args.short_fraction)
    long_count = args.requests-short_count
    if short_count > len(short) or long_count > len(long):
        parser.error(f"Need {short_count} short/{long_count} long distinct inputs; "
                     f"available {len(short)}/{len(long)}. Reduce --requests or use another declared filter.")
    rng = random.Random(args.seed)
    selected = rng.sample(short,short_count) + rng.sample(long,long_count)
    rng.shuffle(selected)
    data = "".join(json.dumps(row,ensure_ascii=False)+"\n" for row in selected).encode("utf-8")
    vocab = json.dumps(tokenizer.get_vocab(),ensure_ascii=False,sort_keys=True).encode("utf-8")
    metadata = {"format_version": 1, "dataset": DATASET, "revision": REVISION,
                "source_url": f"https://huggingface.co/datasets/{DATASET}", "source_file": SHARD,
                "declared_license": "apache-2.0", "tokenizer": args.model,
                "tokenizer_vocab_sha256": hashlib.sha256(vocab).hexdigest(),
                "tokenizer_add_special_tokens": False, "system_message_included": True,
                "prompt_format": "System: {system}\\n\\nUser: {user}\\n\\nAssistant: ",
                "output_length_definition": "Full reference assistant message, including reasoning and answer; not measured model output",
                "selection": vars(args), "scanned_rows": scanned,
                "eligible_short": len(short), "eligible_long": len(long),
                "short_requests": short_count, "long_requests": long_count,
                "data_sha256": hashlib.sha256(data).hexdigest(), "lengths": describe(selected)}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_bytes(data)
    destination.with_suffix(".meta.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(metadata,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
