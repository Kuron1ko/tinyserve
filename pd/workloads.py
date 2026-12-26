"""Read frozen, pretokenized length-replay workloads; no GPU/network access."""
import hashlib
import json
from pathlib import Path


def load_workload(path, tokenizer, requests):
    path = Path(path)
    data = path.read_bytes()
    metadata = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported workload format")
    digest = hashlib.sha256(data).hexdigest()
    if digest != metadata.get("data_sha256"):
        raise ValueError("Workload hash differs from its metadata")
    vocab = json.dumps(tokenizer.get_vocab(),ensure_ascii=False,sort_keys=True).encode("utf-8")
    if hashlib.sha256(vocab).hexdigest() != metadata.get("tokenizer_vocab_sha256"):
        raise ValueError("Workload tokenizer vocabulary differs from --model; rebuild the workload")
    limit = metadata["selection"]["max_model_len"]
    if type(limit) is not int or limit <= 0:
        raise ValueError("Invalid workload context limit")
    rows = []
    for line_number, line in enumerate(data.decode("utf-8").splitlines(),1):
        if not line.strip():
            continue
        row = json.loads(line)
        ids, target = row.get("prompt_token_ids"), row.get("output_tokens")
        if (not isinstance(ids,list) or not ids or any(type(i) is not int or not 0 <= i < len(tokenizer) for i in ids)
                or row.get("input_tokens") != len(ids) or type(target) is not int or target <= 0
                or len(ids)+target > limit or not isinstance(row.get("source_id"),str)):
            raise ValueError(f"Invalid workload sample at line {line_number}")
        rows.append(row)
    if not 0 < requests <= len(rows):
        raise ValueError(f"Requested {requests} samples, but workload contains {len(rows)}; samples are not repeated")
    # The file freezes both selection and order. The benchmark seed controls
    # arrival times only; all serving schemes replay the same prefix of this file.
    return rows[:requests], {"dataset": metadata["dataset"], "revision": metadata["revision"],
                            "data_sha256": digest, "total_samples": len(rows),
                            "replayed_samples": requests, "max_model_len": limit,
                            "output_mode": "reference_length_replay_ignore_eos"}
