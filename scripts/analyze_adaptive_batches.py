"""Inspect the token budget in P forwards whose adaptive long-slice cap bound."""
import argparse
from collections import Counter
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8") as f:
        yield from (json.loads(line) for line in f if line.strip())


def suffix_kind(pieces, lengths, budget, cap, short, block, delta):
    """Locate one curtailed slice by reconstructing its pre-selection proposal."""
    candidates = []
    for index, item in enumerate(pieces):
        length = lengths.get(item["rid"])
        if length is None:
            return "unknown"
        remaining = length - item["start"]
        wanted = min(remaining, cap)
        proposal = wanted if wanted <= budget else budget // block * block
        actual = item["tokens"]
        if remaining > short and actual == short and proposal - actual == delta:
            candidates.append(index)
        budget -= actual
    if len(candidates) != 1:
        return "unknown"
    suffix = pieces[candidates[0] + 1:]
    if not suffix:
        return "no_later_slice"
    if any(lengths[item["rid"]] <= short for item in suffix):
        return "later_original_short"
    return "later_only_original_long"


def analyze(directory):
    lengths = {r["request_id"]: r["prompt_tokens"] for r in rows(directory / "results.jsonl")
               if r.get("request_id") and isinstance(r.get("prompt_tokens"), int)}
    previous_step = previous_withheld = previous_limited = 0
    totals = Counter()
    suffix = Counter({key: 0 for key in ("later_original_short", "later_only_original_long",
                                         "no_later_slice", "unknown")})
    config = None
    for row in rows(directory / "P.steps.jsonl"):
        if row.get("kind") == "profile_config":
            config = row["config"]
        if row.get("kind") != "forward":
            continue
        totals["trace_forwards"] += 1
        q = row.get("queues", {})
        withheld = q.get("adaptive_withheld_proposal_tokens")
        limited = q.get("adaptive_limited_forwards")
        step = row["step"]
        if withheld is None or limited is None:
            totals["forwards_missing_counters"] += 1
            continue
        delta, triggers = withheld - previous_withheld, limited - previous_limited
        contiguous = step == previous_step + 1
        previous_step, previous_withheld, previous_limited = step, withheld, limited
        if not contiguous or triggers not in (0, 1) or (delta > 0) != bool(triggers):
            totals["unattributed_triggered_forwards"] += max(0, triggers)
            continue
        if triggers == 0:
            continue
        totals["traced_triggered_forwards"] += 1
        if not config:
            totals["unknown_budget"] += 1
            continue
        budget = config["max_batched_tokens"]
        unused = budget - row["new_tokens"]
        if unused >= delta:
            totals["unused_ge_delta"] += 1
        else:
            totals["unused_lt_delta"] += 1
            short = config["prefill_chunk_tokens"]
            cap = config.get("long_compute_chunk_tokens") or short
            pieces = row.get("requests", [])
            key = suffix_kind(pieces, lengths, budget, cap, short, config["block_size"], delta)
            suffix[key] += 1
    return {
        "trace_forwards": totals["trace_forwards"],
        "traced_triggered_forwards": totals["traced_triggered_forwards"],
        "unused_ge_delta": totals["unused_ge_delta"],
        "unused_lt_delta": totals["unused_lt_delta"],
        "when_unused_lt_delta": dict(suffix),
        "forwards_missing_counters": totals["forwards_missing_counters"],
        "unattributed_triggered_forwards": totals["unattributed_triggered_forwards"],
        "triggered_forwards_missing_config": totals["unknown_budget"],
        "scope": "All traced P forwards, including warmup. Original lengths come from matching results IDs. "
                 "A later slice shows co-batching; the counter compares proposed token counts, not time saved.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="contains P.steps.jsonl and results.jsonl")
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
