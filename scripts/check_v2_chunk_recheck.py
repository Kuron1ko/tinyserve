"""Check exact Qwen2.5 KV reuse after an initial P cache miss.

python scripts/check_v2_chunk_recheck.py --model models/Qwen2.5-1.5B --output recheck.json

Strict checks run RadixKV under pressure, write history to CPU and recover
whole chunks after admission. Separate sensitivity checks intentionally mix
old CPU bytes with a recomputed prefix, which the production guard forbids.
Both run the real model on synthetic IDs. No IPC, scheduler or latency test.
"""
import argparse
import contextlib
import json
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.v2_cache import RadixKV
from pd.v2_storage import Done
from scripts.check_v2_overlap import require
from scripts.check_v2_rope import BLOCK, prompts
from serve import Config, ModelRunner, Request, SamplingParams, ScheduledRequest


# Each pair is (target tokens, preceding tokens from an unrelated request).
# In the second schedule only the last step can reuse the donor's pages.
SINGLE = ((512, 0), (256, 0))
MIXED = ((512, 255), (512, 257), (1024, 0))
CASES = {
    "same_one_page": (SINGLE, SINGLE),
    "same_four_pages": (MIXED, MIXED),
    "chunk_only": (((1024, 0), (512, 0)), ((512, 0), (512, 0), (512, 0))),
    "batch_only": (((512, 0), (512, 0)), ((512, 41), (512, 257))),
    "cross_chunk": (((1024, 0), (256, 0)), ((768, 41), (512, 193))),
    "long_mixed": (((1024, 0),) * 7 + ((512, 0),),
                   ((1024, 0),) * 6 + ((512, 257), (512, 41), (512, 193))),
}
TAIL = 257
DECODE_STEPS = 4


def bounds(donor, revisit):
    for steps in (donor, revisit):
        require(all(n > 0 and n % BLOCK == 0 and m >= 0 and n + m <= 1024
                    for n, m in steps), "Invalid chunk or P budget")
    history = sum(n for n, _ in donor)
    require(len(revisit) > 1 and history == sum(n for n, _ in revisit), "Invalid shared history")
    return history - revisit[-1][0], history


def compare(left, right, *, start=0, stop=None):
    """Compare logical rows from all layers, counting byte differences including signed zero."""
    require(len(left) == len(right) > 0, "Mismatched layers")
    total = changed = 0
    first = None
    maximum = 0.
    for i, (x, y) in enumerate(zip(left, right)):
        a, b = x[:, start:stop], y[:, start:stop]
        require(a.shape == b.shape and a.dtype == b.dtype and a.numel(), "Invalid comparison")
        delta = a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)
        total += delta.numel()
        if delta.any():
            changed += delta.sum().item()
            maximum = max(maximum, (a.float() - b.float()).abs().max().item())
            if first is None:
                rows = delta.transpose(0, 1).flatten(1).any(1)
                first = dict(tensor=i, row=start + rows.nonzero()[0, 0].item())
    return dict(equal=changed == 0, bytes=total, changed_bytes=changed,
                first_change=first, max_abs=maximum)


def replay(runner, caches, steps, *, donor=False, restore=None):
    history = sum(n for n, _ in steps)
    # Each short peer is a separate, completed request. Only the target
    # continues across forwards and therefore requires page-aligned chunks.
    requests, pages = prompts((history + TAIL, *(m for _, m in steps if m)))
    target, peers = requests[0], iter(requests[1:])
    # Separate physical layouts. Poison previous contents so no stale bytes
    # from the donor or the control can make a missing restore pass.
    if donor:
        target.token_ids[history:] = [t + 20000 for t in target.token_ids[history:]]
    else:
        target.block_ids.reverse()
    for cache in caches:
        require(cache.shape[1] > pages, "Insufficient KV pages")
        cache[:, 1:pages+1].fill_(float("nan"))

    device = caches[0].device
    pos = 0
    for j, (n, m) in enumerate(steps):
        batch = [ScheduledRequest(next(peers), 0, m)] if m else []
        if restore is not None and j == len(steps) - 1:
            ids = torch.tensor(target.block_ids[pos // BLOCK:history // BLOCK], device=device)
            require(len(restore) == len(caches) and ids.numel() * BLOCK == n, "Partial chunk")
            for cache, saved in zip(caches, restore):
                pages_cpu = saved[:, pos:history].unflatten(1, (-1, BLOCK))
                cache.index_copy_(1, ids, pages_cpu.contiguous().to(device))
        else:
            batch.append(ScheduledRequest(target, pos, n))
        if batch:
            tokens, logits = runner.run(batch)
            require(len(tokens) == int(m > 0) and (logits is None) == (m == 0),
                    "Only completed peers may sample before the suffix")
        pos += n

    return finish(runner, caches, target, history, donor=donor)


def finish(runner, caches, target, history, *, donor=False):
    device = caches[0].device
    pos = history
    # One real prompt completion, then greedy eager continuation on the same
    # runner to detect differences that only propagate past the first token.
    scores, samples = [], []
    for n in (TAIL,) + (1,) * (0 if donor else DECODE_STEPS):
        tokens, logits = runner.run([ScheduledRequest(target, pos, n)])
        require(len(tokens) == 1 and logits.argmax(-1).tolist() == tokens, "Invalid greedy sample")
        samples.extend(tokens)
        scores.append(logits.cpu())
        target.token_ids.extend(tokens)
        pos += n
    scores = torch.cat(scores)
    require(torch.isfinite(scores).all().item(), "Non-finite logits")

    # Save only the valid KV, in logical order. The final sampled token was
    # never forwarded. Neither the null page nor any page tail is compared.
    valid = history if donor else pos
    ids = torch.tensor(target.block_ids[:(valid + BLOCK - 1) // BLOCK], device=device)
    kv = [c.index_select(1, ids).flatten(1, 2)[:, :valid].cpu() for c in caches]
    require(all(torch.isfinite(t).all().item() for t in kv), "Missing or non-finite KV")
    return kv, scores, samples


def radix_replay(runner, caches, initial_pages, enabled):
    """Exercise real publication, L2 DMA and admission. Synchronize only for verification."""
    kv = RadixKV(caches, role="P", namespace="chunk-check", gpu_pages=8, cpu_pages=12,
                 gpu_high=.875, prefill_history_progress=True, prefill_chunk_recheck=enabled)
    device = caches[0].device
    history, chunk = 4 * BLOCK, 2 * BLOCK
    params = SamplingParams(temperature=0, ignore_eos=True)
    ids = list(range(100, 100 + history + TAIL))

    def poll():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        kv.poll()

    def compute(req):
        require(kv.allocate(req, chunk), "Failed to allocate recompute pages")
        tokens, logits = runner.run([ScheduledRequest(req, req.num_computed_tokens, chunk)])
        require(not tokens and logits is None, "History chunk sampled")
        req.num_computed_tokens += chunk
        fence = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else Done()
        kv.publish(req, req.num_computed_tokens, event=fence)
        poll()

    source = Request("donor", ids[:history] + [9999], params)
    require(kv.acquire(source, "session") == (0, 0), "Donor should start cold")
    compute(source)
    compute(source)
    kv.free_request(source)
    # Each leaf is eligible only after its child has completed writeback.
    for _ in range(4):
        kv.reclaim(kv.total)
        poll()
    require(kv.num_free == kv.total and kv.stats()["kv_host_history"] == 4,
            "Expected exactly four CPU-only history pages")
    for cache in caches:
        cache[:, 1:kv.total+1].fill_(float("nan"))
    poll()  # Finish poisoning before the independent transfer stream starts.

    # High watermark = 7. Admission can promote up to 6 resident pages.
    held = 6 - initial_pages
    other = Request("other", [77] * (held * BLOCK), params)
    require(kv.ensure(other, held), "Unable to inject admission pressure")
    req = Request("revisit", ids, params)
    hits = kv.acquire(req, "session")
    if hits is None:
        poll()
        hits = kv.acquire(req, "session")
    require(hits == (0, initial_pages), "Unexpected admission hits")
    req.num_computed_tokens = initial_pages * BLOCK
    require(not kv.try_recheck(req, req.num_computed_tokens, chunk), "Ignored high watermark")
    kv.free_request(other)
    restored = 0
    while req.num_computed_tokens < history:
        pos = req.num_computed_tokens
        submitted = kv.try_recheck(req, pos, chunk)
        require(submitted == enabled, "Unexpected recheck decision")
        if not submitted:
            compute(req)
            continue
        require(len(req.block_ids) * BLOCK == pos, "Exposed unfinished DMA")
        poll()
        require(kv.finish_recheck(req) and len(req.block_ids) * BLOCK == pos + chunk,
                "Recheck did not commit a whole chunk")
        req.num_computed_tokens += chunk
        restored += chunk // BLOCK

    require(kv.allocate(req, TAIL + DECODE_STEPS), "Missing suffix allocation")
    result = finish(runner, caches, req, history)
    kv.free_request(req)
    poll()
    stats = kv.stats()
    require(not (stats["kv_refs"] or stats["kv_io"] or stats["kv_pending"]), "Leaked KV lease")
    require(stats["kv_l2_hits"] == initial_pages and
            stats["kv_promotion_bytes"] == (initial_pages + restored) * kv.page_bytes and
            stats["kv_writeback_bytes"] == 4 * kv.page_bytes, "Incorrect transfer accounting")
    kv.retire_after_sync()
    return result, dict(initial_l2_pages=initial_pages, rechecked_pages=restored,
                        recomputed_pages=4 - initial_pages - restored,
                        writeback_bytes=stats["kv_writeback_bytes"], promotion_bytes=stats["kv_promotion_bytes"])


def strict_case(runner, caches, initial_pages):
    (ref, logits, tokens), off = radix_replay(runner, caches, initial_pages, False)
    (got, scores, samples), on = radix_replay(runner, caches, initial_pages, True)
    kv = compare(ref, got)
    output = compare([logits.unsqueeze(0)], [scores.unsqueeze(0)])
    require(kv["equal"] and output["equal"] and tokens == samples,
            f"Radix recheck mismatch with {initial_pages} initial hits: {kv}, {output}, {tokens}, {samples}")
    return dict(off=off, on=on, valid_kv=kv, logits=output, recompute_tokens=tokens,
                reuse_tokens=samples, tokens_equal=True, exact=True)


def check_case(runner, caches, donor, revisit):
    start, end = bounds(donor, revisit)
    saved, _, _ = replay(runner, caches, donor, donor=True)
    ref, logits, tokens = replay(runner, caches, revisit)
    got, scores, samples = replay(runner, caches, revisit, restore=saved)
    before = compare(saved, ref, stop=start)
    chunk = compare(saved, ref, start=start, stop=end)
    require(compare(ref, got, stop=start)["equal"], "Recomputed prefix changed between controls")
    require(compare(saved, got, start=start, stop=end)["equal"], "Restored CPU bytes changed")
    kv = compare(ref, got)
    # Align dimensions as [1, step, vocab] so first_change.row is a step index.
    output = compare([logits.unsqueeze(0)], [scores.unsqueeze(0)])
    exact = kv["equal"] and output["equal"] and tokens == samples
    if donor == revisit:
        require(before["equal"] and chunk["equal"], "Same-shape donor KV changed")
    if chunk["equal"]:
        require(exact, "Identical restored chunk changed downstream results")
    return dict(donor=donor, revisit=revisit, recheck_tokens=[start, end],
                same_schedule=donor == revisit, donor_vs_recomputed_prefix=before,
                donor_vs_recomputed_chunk=chunk, valid_kv=kv,
                suffix_kv=compare(ref, got, start=end), logits=output,
                recompute_tokens=tokens, reuse_tokens=samples, tokens_equal=tokens == samples,
                exact=exact)


@torch.inference_mode()
def run(model, *, history_mask=False):
    runner = ModelRunner(Config(model=model, max_model_len=16384, max_num_seqs=2,
                                block_size=BLOCK, max_num_batched_tokens=1024,
                                dtype=torch.bfloat16, attention_backend="triton_split_decode",
                                use_cuda_graphs=False, enable_prefix_caching=False,
                                fused_rope=True, fused_rms=True, prefill_tiles=True,
                                prefill_history_mask=history_mask))
    runner.packed_prefill = True
    runner.allocate_kv_cache()
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    strict = {f"initial_{n}": strict_case(runner, caches, n) for n in (0, 2)}
    checks = {k: check_case(runner, caches, *steps) for k, steps in CASES.items()}
    return dict(model=model, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                cuda=torch.version.cuda, dtype="bfloat16", prefill_history_mask=history_mask,
                fused_rope=True, fused_rms=True, prefill_tiles=True, packed_prefill=True,
                block_size=BLOCK, suffix_tokens=TAIL, eager_decode_steps=DECODE_STEPS,
                strict=strict, cases=checks, changed_cases=[k for k, row in checks.items() if not row["exact"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prefill-history-mask", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("Expected a local Qwen2.5 model directory")
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(sys.stderr):
        result = run(str(args.model), history_mask=args.prefill_history_mask)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
