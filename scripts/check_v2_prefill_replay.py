"""Compare P implementations on exactly the same recorded batches.

Use an unmodified off-side trace. Preserve original page indices during
forward. Save one copy per writer outside the measured region to replay
promotions. No transport, queueing, D execution or inter-batch idle time
enters a CUDA event interval.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.check_v2_prefill_swiglu import candidate
from scripts.check_v2_recheck_origins import extract, layout
from scripts.check_v2_trace_rows import PAGE, prompts


def destinations(batch):
    """Pages written by this batch only. Never poison a retained prefix."""
    prior, new, slots = set(), [], []
    if not batch or len({row[0] for row in batch}) != len(batch):
        raise ValueError("Empty batch or duplicate P request")
    for _, start, count, table in batch:
        if (start < 0 or start % PAGE or count <= 0 or min(table, default=0) <= 0
                or len(table) != (start+count+PAGE-1)//PAGE):
            raise ValueError("Invalid new KV extent")
        prior.update(table[:start//PAGE])
        new.extend(table[start//PAGE:])
        for t in range(start, start+count):
            slots.append(table[t//PAGE] * PAGE + t%PAGE)
    if len(set(new)) != len(new) or prior.intersection(new):
        raise ValueError("Scratch writes alias another row or the null page")
    return new, slots


def validate_control(cfg, rows):
    """Reject a replay with missing outputs or a different forward path."""
    if (cfg["max_batched_tokens"] != 1024 or cfg["max_model_len"] != 16384
            or cfg.get("input_staging") not in ("prefill", "both")
            or cfg.get("prefill_chunk_recheck") or cfg.get("prefill_history_mask")):
        raise ValueError("Expected the off-side 1,024-token control")
    if (not rows or len({r["request_id"] for r in rows}) != len(rows)
            or len({r["index"] for r in rows}) != len(rows)
            or not all(r["ok"] and r["output_token_ids"] for r in rows)):
        raise ValueError("Expected successful unique requests with first tokens")


def physical_layout(batches, refs, limit):
    """Restore original P indices. Shadow storage starts at limit + 1."""
    live, written = {}, set()
    for batch in batches:
        actual, restore, save, prior = [], {}, {}, {}
        for rid, start, count, table in batch:
            physical = refs[rid][:len(table)]
            if len(physical) != len(table) or not all(0 < p <= limit for p in physical):
                raise ValueError("Missing or out-of-range P reference")
            for i, (p, source) in enumerate(zip(physical, table, strict=True)):
                if i < start//PAGE:
                    if source not in written or prior.setdefault(p, source) != source:
                        raise ValueError("Conflicting or unwritten P prefix")
                    if live.get(p) != source:
                        restore[p] = limit + source
                else:
                    if source in written or p in save:
                        raise ValueError("Duplicate P writer")
                    save[p] = limit + source
            actual.append((rid, start, count, physical))
        if prior.keys() & save.keys():
            raise ValueError("Physical page read/write conflict")
        live.update(prior)
        for p, shadow in save.items():
            live[p] = shadow - limit
            written.add(live[p])
        yield actual, restore, save


def references(path):
    refs = defaultdict(list)
    with path.open("rb") as stream:
        limit = json.loads(next(stream))["config"]["gpu_pages_p"]
        for line in stream:
            if b'"cache_ref"' in line:
                e = json.loads(line)
                if e.get("role") == "P" and e["kind"] == "cache_ref" and e["action"] != "release":
                    refs[e["rid"]].append(e["page"])
    return refs, limit


def summarize(measured):
    result = dict(batches=len(measured), tokens=sum(x["tokens"] for x in measured),
                  sampled=sum(x["samples"] for x in measured))
    for mode in ("off", "on"):
        result[mode+"_ms"] = sum(x[mode] for x in measured)
    result["change_pct"] = 100*(result["on_ms"]/result["off_ms"]-1) if measured else None
    return result


def containing(measured, target):
    """The wall time covers peer requests too. Never apportion time by row."""
    group = [r for r in measured if any(i == target for i, _, _ in r["rows"])]
    return dict(**summarize(group), mixed_batches=sum(len(r["rows"]) > 1 for r in group),
                target_tokens=sum(n for r in group for i, _, n in r["rows"] if i == target))


def run(runner, folder, rows, inputs, mode):
    import torch
    from serve import Request, SamplingParams, ScheduledRequest

    ids = {r["request_id"]: inputs[r["input_sha256"]] for r in rows}
    indices = {r["request_id"]: r["index"] for r in rows}
    expected = {r["request_id"]: r["output_token_ids"][0] for r in rows}
    steps, restored = extract(folder / "events.jsonl")
    batches, pages = layout(steps, ids)
    if restored or not batches:
        raise ValueError("Expected P forward batches without chunk rechecks")
    layers = [layer.mlp for layer in runner.model.layers]
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    refs, limit = references(folder / "events.jsonl")
    if len(pages) + limit >= caches[0].shape[1]:
        raise ValueError("Insufficient scratch pages")

    def copy_pages(pairs):
        if not pairs:
            return
        dst, src = (torch.tensor(t, device="cuda") for t in zip(*pairs))
        for c in caches:
            c.index_copy_(1, dst, c.index_select(1, src))
    params = SamplingParams(temperature=0, ignore_eos=True)
    start_event, stop_event = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    records, actual, kv_bytes = [], {}, 0
    for batch, restore, save in physical_layout(batches, refs, limit):
        copy_pages(list(restore.items()))
        plan, finished = [], []
        for rid, start, count, table in batch:
            request = Request(rid, ids[rid], params)
            request.block_ids, request.num_computed_tokens = table, start + count
            plan.append(ScheduledRequest(request, start, count))
            if request.num_computed_tokens == request.prompt_len:
                finished.append(rid)
        fresh, slots = destinations(batch)
        new = torch.tensor(fresh, device="cuda")
        valid = torch.tensor(slots, device="cuda")

        def call(enabled, timed):
            runner.cfg.prefill_history_mask = enabled and mode == "mask"
            with candidate(layers) if enabled and mode == "swiglu" else nullcontext():
                if timed:
                    start_event.record()
                    runner.run(plan)
                    stop_event.record()
                    stop_event.synchronize()
                    return start_event.elapsed_time(stop_event)
                for cache in caches:
                    cache.index_fill_(1, new, 37. if enabled else -19.)
                tokens, logits = runner.run(plan)
                kv = torch.stack([c.flatten(1, 2).index_select(1, valid) for c in caches])
                scores = None if logits is None else logits.contiguous().view(torch.uint8).clone()
                return tokens, scores, kv.view(torch.uint8)

        # Every distinct shape is warmed and compared before timing either side.
        x, a, before = call(False, False)
        y, b, after = call(True, False)
        if (x != y or len(x) != len(finished) or not torch.equal(before, after)
                or (a is None) != (b is None) or (a is None) != (not finished)
                or (a is not None and not torch.equal(a, b))):
            raise ValueError(f"Numerical mismatch in {folder}, batch {len(records)}")
        kv_bytes += before.numel()
        del before, after, a, b
        if actual.keys() & set(finished):
            raise ValueError("Duplicate prompt sampling")
        actual.update(zip(finished, x, strict=True))
        # Two paired measurements for each identical shape, one per order.
        times = Counter()
        for enabled in (False, True, True, False):
            times["on" if enabled else "off"] += call(enabled, True)/2
        copy_pages([(shadow, p) for p, shadow in save.items()])
        records.append(dict(tokens=len(slots), samples=len(finished), restored_pages=len(restore),
                            wide=max(n for _, _, n, _ in batch) >= 256, **times,
                            rows=[(indices[rid], s, n) for rid, s, n, _ in batch]))
    if actual != expected:
        raise ValueError("Replayed prompt outputs differ from recorded P token IDs")
    return dict(folder=str(folder), kv_bytes=kv_bytes, identical=True, total=summarize(records),
                wide=summarize([r for r in records if r["wide"]]),
                narrow=summarize([r for r in records if not r["wide"]]),
                batches_containing_target={str(i): containing(records, i) for i in (25, 26)},
                batches=records)


def main():
    import torch
    from serve import Config, ModelRunner

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+", help="Off-side attempt directories")
    cli.add_argument("--mode", choices=("mask", "swiglu"), required=True)
    cli.add_argument("--model", default="models/Qwen2.5-1.5B")
    cli.add_argument("--workload", type=Path, default=Path("artifacts/frozen/evaluation.jsonl"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if len(set(args.folders)) != len(args.folders):
        cli.error("Do not repeat attempts")
    runs = {path: list(read_rows(path / "results.jsonl")) for path in args.folders}
    for path, rows in runs.items():
        with (path / "events.jsonl").open("rb") as stream:
            validate_control(json.loads(next(stream))["config"], rows)
    inputs = prompts(args.workload, {p: dict(turns=[dict(digest=r["input_sha256"]) for r in rows])
                                    for p, rows in runs.items()})
    torch.set_num_threads(1)
    with torch.inference_mode():
        runner = ModelRunner(Config(model=args.model, max_model_len=16384, max_num_seqs=32,
                                    block_size=PAGE, max_num_batched_tokens=1024, prefill_tiles=True,
                                    attention_backend="triton_split_decode", use_cuda_graphs=False,
                                    enable_prefix_caching=False, fused_rope=True, fused_rms=True))
        runner.packed_prefill = True
        runner.allocate_kv_cache()
        reports = []
        for path, rows in runs.items():
            report = run(runner, path, rows, inputs, args.mode)
            reports.append(report)
            print(args.mode, path, report["total"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(mode=args.mode, runs=reports), indent=2,
                                      allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
