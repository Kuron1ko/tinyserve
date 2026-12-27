"""Check the real P hooks, KV contents and logits before timing writeback progress."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.config import PDConfig
from pd.v2_workers import CacheWorker
from pd.worker import make_page_copier
from serve import Config, ModelRunner, Request, SamplingParams, ScheduledRequest


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


@torch.inference_mode()
def run(model):
    runner = ModelRunner(Config(model=model, max_model_len=16384, max_num_seqs=16,
        block_size=256, max_num_batched_tokens=1024, dtype=torch.bfloat16,
        attention_backend="triton_split_decode", fused_rms=True, fused_rope=True,
        prefill_tiles=True, enable_prefix_caching=True, use_cuda_graphs=False))
    require(runner.allocate_kv_cache() >= 13, "Need 12 usable pages")
    runner.packed_prefill = True
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    params = SamplingParams(temperature=0, ignore_eos=True)
    ids = list(range(100, 2148))
    worker = SimpleNamespace(engine=SimpleNamespace(runner=runner), caches=caches,
                             geometry=list(caches[0].shape), rank=0, role="P", event=lambda *a, **kw: None)

    def capture(pages):
        return torch.stack([pool[:, pages] for pool in caches]).contiguous().view(torch.uint8)

    def replay(enabled):
        worker.cfg = PDConfig(model=model, variant="B0", gpu_pages_p=12, gpu_high=1., gpu_low=.5,
            cpu_pages=12, history_warmup_pages=12, kv_page_copy="triton",
            retain_warm_pages=1, prefill_history_progress=enabled)
        worker.page_copier = make_page_copier(worker.cfg, 0, caches)
        CacheWorker.new_cache(worker)
        kv = worker.kv
        seed = Request("seed", ids.copy(), params)
        require(kv.ensure(seed, 8), "Cannot allocate seed")
        for start in (0, 1024):
            runner.run([ScheduledRequest(seed, start, 1024)])
            kv.publish(seed, start + 1024, torch.cuda.current_stream().record_event())
        original = capture(seed.block_ids)
        torch.cuda.synchronize()
        kv.free_request(seed)
        active = Request("independent", list(range(4100, 5124)), params)
        require(kv.ensure(active, 4), "Cannot allocate independent request")
        kv.poll()  # Full GPU pool. The first leaf starts a chain of six writebacks.
        tokens, scores = runner.run([ScheduledRequest(active, 0, 1024)])
        outputs = [scores.contiguous().view(torch.uint8).clone()]
        for _ in range(7):
            kv.transfers.stream.synchronize()
            kv.poll()
        pages = kv.stats()["kv_prefill_progress_pages"]
        require(bool(pages) == bool(enabled), "No writeback progressed in forward or unexpected progress")
        require(kv.num_free == 6 and kv.host_free == 6, "Drain did not stop at low watermark")
        # Emulate a private temporary batch and invalidate the old slots.
        torch.cuda.synchronize()
        kv.free_request(active)
        scratch = Request("scratch", [77], params)
        require(kv.ensure(scratch, 10), "Cannot borrow reclaimed pages")
        for pool in caches:
            pool[:, scratch.block_ids] = -313
        torch.cuda.synchronize()
        kv.free_request(scratch)
        resumed = Request("later", ids + [88, 89], params)
        require(kv.acquire(resumed) is None, "Missing restore fence")
        kv.transfers.stream.synchronize()
        kv.poll()
        require(kv.acquire(resumed) == (2, 6), "Wrong tier counts")
        require(torch.equal(original, capture(resumed.block_ids)), "Restored KV changed")
        require(kv.ensure(resumed, 9), "No tail page")
        more, scores = runner.run([ScheduledRequest(resumed, 2048, 2)])
        outputs.append(scores.contiguous().view(torch.uint8).clone())
        torch.cuda.synchronize()
        kv.free_request(resumed)
        require(kv.stats()["kv_refs"] == 0 and not kv.pending, "Leaked leases")
        kv.retire_after_sync()
        return original, torch.stack(outputs), tokens + more, pages

    off, on = replay(0), replay(1)
    require(torch.equal(off[0], on[0]) and torch.equal(off[1], on[1]) and off[2] == on[2],
            "Cross-mode KV, logits or greedy IDs differ")
    return dict(identical=True, kv_bytes=off[0].numel(), logits_bytes=off[1].numel(),
                greedy_tokens=len(on[2]), in_forward_pages=on[3])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    print(json.dumps(run(parser.parse_args().model)))
