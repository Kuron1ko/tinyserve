"""Freeze a mixed short/long, input-heavy XSum length-replay workload.

The complete article and reference summary are preserved during selection.
Lengths use the serving tokenizer. Each block of 10 requests contains 8 short
and 2 long inputs by default, so 10/40/100/300-request prefixes stay mixed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random


DATASET = "EdinburghNLP/xsum"
REVISION = "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9"
SOURCES = (
    ("validation", "data/validation-00000-of-00001.parquet", "b7fc808c2dd3d1340349481aeef489e6eb8c22ff5739d8bce6d0f99e5ef8044d"),
    ("test", "data/test-00000-of-00001.parquet", "224e9dbc6fed987759c1954603b43cb280b8d475d78893779130aa707d967ed7"),
)
PROMPT_FORMAT = "Summarize the following news article in one sentence.\n\nArticle:\n{document}\n\nSummary:"


def render_pair(row):
    document, summary = row.get("document"), row.get("summary")
    if not isinstance(document, str) or not document.strip() or not isinstance(summary, str) or not summary.strip():
        return None
    return PROMPT_FORMAT.format(document=document), summary


def bucket(input_tokens, output_tokens, args):
    if (not args.min_output <= output_tokens <= args.max_output
            or input_tokens < args.min_input_output_ratio * output_tokens
            or input_tokens + output_tokens > args.max_model_len):
        return None
    if args.min_short_input <= input_tokens <= args.chunk_tokens:
        return "short"
    if args.min_long_input <= input_tokens <= args.max_long_input:
        return "long"
    return None


def select_balanced(short, long, requests, short_fraction, seed, mix_block_size=10):
    nshort = round(mix_block_size * short_fraction)
    if (requests < 1 or mix_block_size < 1 or requests % mix_block_size
            or not 0 < short_fraction < 1 or abs(nshort - mix_block_size * short_fraction) > 1e-8):
        raise ValueError("requests must be a positive multiple of mix_block_size, with an exact mixed quota per block")
    nlong = mix_block_size - nshort
    blocks = requests // mix_block_size
    if len(short) < nshort * blocks or len(long) < nlong * blocks:
        raise ValueError(f"Need {nshort*blocks} short/{nlong*blocks} long distinct inputs; "
                         f"available {len(short)}/{len(long)}. No repetition or truncation is used.")
    rng = random.Random(seed)
    short = rng.sample(short, nshort * blocks)
    long = rng.sample(long, nlong * blocks)
    selected = []
    for i in range(blocks):
        group = short[i*nshort:(i+1)*nshort] + long[i*nlong:(i+1)*nlong]
        rng.shuffle(group)
        selected.extend(group)
    return selected


def describe(rows):
    inputs = [r["input_tokens"] for r in rows]
    outputs = [r["output_tokens"] for r in rows]
    ratios = [i/o for i,o in zip(inputs,outputs)]
    return {"requests": len(rows), "mean_input_tokens": sum(inputs)/len(rows),
            "mean_reference_output_tokens": sum(outputs)/len(rows),
            "total_input_over_total_output": sum(inputs)/sum(outputs),
            "mean_per_request_input_output_ratio": sum(ratios)/len(rows),
            "input_range": [min(inputs),max(inputs)], "output_range": [min(outputs),max(outputs)],
            "per_request_input_output_ratio_range": [min(ratios),max(ratios)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Same tokenizer as the serving model")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--short-fraction", type=float, default=.8)
    parser.add_argument("--mix-block-size", type=int, default=10)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--min-short-input", type=int, default=256)
    parser.add_argument("--min-long-input", type=int, default=2048)
    parser.add_argument("--max-long-input", type=int, default=7168)
    parser.add_argument("--min-output", type=int, default=16)
    parser.add_argument("--max-output", type=int, default=64)
    parser.add_argument("--min-input-output-ratio", type=float, default=8)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude-workload", help="Exclude all source IDs and tokenized prompts in a previous replay")
    parser.add_argument("--output", default="artifacts/workloads/xsum_input_heavy_mixed_300.jsonl")
    args = parser.parse_args()
    if (not 0 < args.min_short_input <= args.chunk_tokens < args.min_long_input <= args.max_long_input
            or not 0 < args.min_output <= args.max_output or not args.min_input_output_ratio > 1
            or args.max_model_len < args.min_short_input + args.min_output):
        parser.error("Invalid input/output bounds")
    destination = Path(args.output)
    meta_path = destination.with_suffix(".meta.json")
    if destination.exists() or meta_path.exists():
        parser.error("Output already exists; use a new --output to preserve the frozen workload")
    # Heavy optional data tools are only needed to build, never to replay, this dataset.
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sources, source_metadata = [], []
    for split, shard, expected in SOURCES:
        source = Path(hf_hub_download(DATASET, shard, repo_type="dataset", revision=REVISION))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Source parquet checksum differs from the pinned source: {shard}")
        sources.append((split, source))
        source_metadata.append({"split": split, "file": shard, "sha256": digest})

    def batches():
        for split, source in sources:
            for batch in pq.ParquetFile(source).iter_batches(batch_size=128):
                yield split, batch

    candidates = {"short": [], "long": []}
    seen, excluded_ids = set(), set()
    exclusion = None
    if args.exclude_workload:
        excluded_bytes = Path(args.exclude_workload).read_bytes()
        for line in excluded_bytes.splitlines():
            if line.strip():
                row = json.loads(line)
                excluded_ids.add(row["source_id"])
                seen.add(tuple(row["prompt_token_ids"]))
        if not excluded_ids:
            parser.error("--exclude-workload contains no articles")
        exclusion = {"data_sha256": hashlib.sha256(excluded_bytes).hexdigest(),
                     "source_ids": len(excluded_ids), "distinct_tokenized_inputs": len(seen)}
    scanned = 0
    for split, batch in batches():
        pairs = []
        for row in batch.to_pylist():
            pair = render_pair(row)
            if pair:
                pairs.append((str(row["id"]), *pair))
            scanned += 1
        if not pairs:
            continue
        # One extra token rejects over-limit texts; no accepted text is truncated.
        inputs = tokenizer([p[1] for p in pairs], add_special_tokens=False,
                           truncation=True, max_length=args.max_long_input+1)["input_ids"]
        outputs = tokenizer([p[2] for p in pairs], add_special_tokens=False,
                            truncation=True, max_length=args.max_output+1)["input_ids"]
        for pair, ids, answer_ids in zip(pairs, inputs, outputs):
            group = bucket(len(ids), len(answer_ids), args)
            source_id = f"{split}:{pair[0]}"
            if group and source_id not in excluded_ids and tuple(ids) not in seen:
                seen.add(tuple(ids))
                candidates[group].append({"source_id": source_id,
                    "prompt": pair[1], "prompt_token_ids": ids, "input_tokens": len(ids),
                    "output_tokens": len(answer_ids), "reference_summary": pair[2]})
        if scanned % 2048 == 0:
            print(f"Scanned {scanned}; eligible short={len(candidates['short'])}, long={len(candidates['long'])}", flush=True)
    try:
        selected = select_balanced(candidates["short"], candidates["long"], args.requests,
                                   args.short_fraction, args.seed, args.mix_block_size)
    except ValueError as exc:
        parser.error(str(exc))
    data = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in selected).encode("utf-8")
    vocab = json.dumps(tokenizer.get_vocab(), ensure_ascii=False, sort_keys=True).encode("utf-8")
    groups = {"all": selected,
              "short": [r for r in selected if r["input_tokens"] <= args.chunk_tokens],
              "long": [r for r in selected if r["input_tokens"] > args.chunk_tokens]}
    metadata = {"format_version": 1, "dataset": DATASET, "revision": REVISION,
                "source_url": f"https://huggingface.co/datasets/{DATASET}", "source_files": source_metadata,
                "declared_license": "unknown (Hugging Face dataset card)",
                "tokenizer": args.model, "tokenizer_vocab_sha256": hashlib.sha256(vocab).hexdigest(),
                "tokenizer_add_special_tokens": False, "prompt_format": PROMPT_FORMAT,
                "output_length_definition": "Full original reference summary token count; replayed with ignore_eos, not a natural-generation length measurement",
                "selection": vars(args), "ordering": "Random without replacement within each stratum, then shuffled fixed-quota blocks",
                "scanned_rows": scanned, "eligible_short": len(candidates["short"]),
                "eligible_long": len(candidates["long"]),
                "short_requests": len(groups["short"]), "long_requests": len(groups["long"]),
                "data_sha256": hashlib.sha256(data).hexdigest(),
                "lengths": {key: describe(rows) for key, rows in groups.items()}}
    if exclusion:
        metadata["excluded_workload"] = exclusion
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(data)
    with meta_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
