"""Recreate recorded P batches with real peer inputs and immutable page origins.

One scratch page per original writer. A promotion aliases its source rather
than executing DMA. Where a restored page's producer saw a different prefix
computation, compare the two reconstructed prefixes across all layers.
This validates a replay, not a byte dump of the original GPU or any D state.
"""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2_recheck_lineage import Lineage
from scripts.check_v2_trace_rows import PAGE, prompts


def extract(path):
    audit = Lineage(PAGE)
    steps, restored = [], []
    with path.open("rb", buffering=1 << 20) as stream:
        cfg = json.loads(next(stream))["config"]
        if (cfg["block_size"] != PAGE or cfg["attention_backend"] != "triton_split_decode"
                or not all(cfg[k] for k in ("prefill_tiles", "fused_rope", "fused_rms"))
                or cfg.get("prefill_history_mask")):
            raise ValueError("Unexpected P replay settings")
        for line in stream:
            if b'"P"' not in line:
                continue
            e = json.loads(line)
            audit.event(e)
            if e.get("role") != "P" or e["kind"] not in ("prefill_step", "prefill_reuse"):
                continue
            rid, start, n = e["rid"], e["start"], e["tokens"]
            if start % PAGE or n <= 0:
                raise ValueError("Expected a page-aligned start")
            before = [audit.origin(rid, i) for i in range(start // PAGE)]
            if None in before:
                raise ValueError("Unresolved cache reference before P forward")
            if e["kind"] == "prefill_step":
                written = audit.refs[rid][start // PAGE:(start+n+PAGE-1)//PAGE]
                if len(written) != (n+PAGE-1)//PAGE or any(
                        audit.allocations.get(slot) != (rid, start//PAGE+i)
                        for i, slot in enumerate(written)):
                    raise ValueError("Unknown or incomplete writer")
                steps.append((e["start_s"], rid, start, n, before, written))
            else:
                for p in audit.chunks[-1]["pages"]:
                    i = p["index"]
                    slot = audit.origin(rid, i)
                    if (p["status"] == "unproven" or p.get("reason") not in (None, "different_prefix_origin")
                            or slot is None or None in audit.parents[slot]):
                        raise ValueError("Cannot establish rechecked page origin")
                    prior = audit.parents[slot]
                    if len(prior) != len(before):
                        raise ValueError("Incorrect dependency depth")
                    diff = [(a, b) for a, b in zip(prior, before) if a != b]
                    restored.append((rid, i, slot, diff))
                    before.append(slot)
    return steps, restored


def layout(steps, ids):
    # Preserve both row order and the LM head sampling subset of every batch.
    pages, owner, position, batches = {}, {}, {}, []
    for _, rows in groupby(steps, key=lambda row: row[0]):
        batch = []
        for _, rid, start, n, before, written in rows:
            if (start != position.get(rid, start) or start+n > len(ids[rid])
                    or (start+n < len(ids[rid]) and n % PAGE)):
                raise ValueError("Invalid P cursor")
            for i, src in enumerate(before):
                producer, j = owner[src]
                if i != j or ids[producer][i*PAGE:(i+1)*PAGE] != ids[rid][i*PAGE:(i+1)*PAGE]:
                    raise ValueError("Mismatched tokens at cached position")
            for i, dst in enumerate(written, start//PAGE):
                if dst in pages:
                    raise ValueError("Writer generation reused")
                pages[dst] = len(pages) + 1
                owner[dst] = rid, i
            position[rid] = start+n
            batch.append((rid, start, n, [pages[s] for s in before+written]))
        batches.append(batch)
    if position != {rid: len(tokens) for rid, tokens in ids.items()}:
        raise ValueError("Incomplete prompt trace")
    return batches, pages


def replay(runner, folder, inputs, rows):
    import torch
    from serve import Request, SamplingParams, ScheduledRequest

    steps, restored = extract(folder / "events.jsonl")
    ids = {r["request_id"]: inputs[r["input_sha256"]] for r in rows}
    expected = {r["request_id"]: r["output_token_ids"][0] for r in rows}
    batches, pages = layout(steps, ids)
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    if len(pages) >= caches[0].shape[1]:
        raise RuntimeError("Insufficient scratch pages for original P writers")
    params = SamplingParams(temperature=0, ignore_eos=True)
    actual = {}
    for batch in batches:
        plan, finished = [], []
        for rid, start, n, table in batch:
            req = Request(rid, ids[rid], params)
            req.block_ids, req.num_computed_tokens = table, start+n
            plan.append(ScheduledRequest(req, start, n))
            if req.num_computed_tokens == req.prompt_len:
                finished.append(rid)
        tokens, _ = runner.run(plan)
        actual.update(zip(finished, tokens, strict=True))
    if actual.keys() != expected.keys():
        raise ValueError("Missing sample")
    # Compare each different pair once, even if it precedes many reused pages.
    equal = {}
    for _, _, _, deps in restored:
        for a, b in deps:
            if (a, b) not in equal:
                same = [torch.eq(c[:, pages[a]].view(torch.uint8), c[:, pages[b]].view(torch.uint8)).all()
                        for c in caches]
                equal[a, b] = torch.stack(same).all().item()
    by_id = {r["request_id"]: r["index"] for r in rows}
    reused = {rid for rid, *_ in restored}
    different = {r for r in ids if actual[r] != expected[r]}
    different_prefix = [(by_id[r], i) for r, i, _, deps in restored if any(not equal[k] for k in deps)]
    return dict(run=str(folder), batches=len(batches), computed_pages=len(pages), samples=len(rows),
                first_token_mismatch=sorted(by_id[r] for r in different), hit_requests=len(reused),
                hit_first_token_mismatch=sorted(by_id[r] for r in different & reused),
                rechecked_pages=len(restored), different_origin_pages=sum(bool(d) for *_, d in restored),
                different_prefix_pages=len(different_prefix), affected=different_prefix)


def main():
    import torch
    from serve import Config, ModelRunner

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roots", type=Path, nargs="+")
    cli.add_argument("--workload", type=Path, default=Path("artifacts/frozen/evaluation.jsonl"))
    cli.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    runs = {}
    for path in sorted({p for root in args.roots for p in root.glob("fixed*/s0/*/attempt_001")}):
        if json.loads((path/"reset.json").read_bytes())["config"]["prefill_chunk_recheck"]:
            runs[path] = [json.loads(line) for line in (path/"results.jsonl").read_bytes().splitlines()]
    if not runs:
        cli.error("No recheck-enabled trials")
    inputs = prompts(args.workload, {p: dict(turns=[dict(digest=r["input_sha256"]) for r in rows])
                                    for p, rows in runs.items()})
    torch.set_num_threads(1)
    with torch.inference_mode():
        runner = ModelRunner(Config(model=str(args.model), max_model_len=16384, max_num_seqs=32,
                                    block_size=PAGE, max_num_batched_tokens=1024, prefill_tiles=True,
                                    attention_backend="triton_split_decode", use_cuda_graphs=False,
                                    enable_prefix_caching=False, fused_rope=True, fused_rms=True))
        runner.packed_prefill = True
        runner.allocate_kv_cache()
        reports = []
        for path, rows in runs.items():
            report = replay(runner, path, inputs, rows)
            reports.append(report)
            print(json.dumps(report), flush=True)
    totals = Counter()
    for r in reports:
        totals.update({k: v if type(v) is int else len(v) for k, v in r.items() if k not in ("run", "affected")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(totals=totals, runs=reports), indent=2)+"\n", encoding="utf-8")
    if totals["first_token_mismatch"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
