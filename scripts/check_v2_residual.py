"""Before timing residual reuse, require byte-identical KV and graph decoding."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.page_copy import LayerPageCopier
from pd.v2_cache import RadixKV
from serve import Config, ModelRunner, Request, SamplingParams, ScheduledRequest


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@torch.inference_mode()
def run(model):
    runner = ModelRunner(Config(model=model, max_model_len=16384, max_num_seqs=4,
                                block_size=256, max_num_batched_tokens=1024,
                                dtype=torch.bfloat16, attention_backend="triton_split_decode",
                                use_cuda_graphs=True, enable_prefix_caching=False))
    require(runner.allocate_kv_cache() >= 17, "Need 16 usable KV pages")
    runner.capture_cuda_graphs()
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    copier = LayerPageCopier(caches)
    params = SamplingParams(temperature=0, ignore_eos=True)
    prompts = [[100+i*512+j for j in range(512)] for i in range(3)]

    def page_data(pages):
        return torch.stack([layer[:, pages] for layer in caches]).view(torch.uint8)

    def replay(reuse, overwrite):
        kv = RadixKV(caches, role="D", namespace=model, gpu_pages=16, cpu_pages=16,
                     retain_warm_pages=True, reuse_evicted_pages=reuse, page_copier=copier)
        kv.warm_host(16)
        original, first = [], []
        for i, ids in enumerate(prompts):
            r = Request(str(i), ids, params)
            require(kv.ensure(r, 2), "Prompt allocation failed")
            token, _ = runner.run([ScheduledRequest(r, 0, len(ids))])
            first.append(token[0])
            original.append(page_data(r.block_ids))
            kv.publish(r, 512)
            kv.free_request(r)
        torch.cuda.synchronize()
        for _ in range(8):
            if kv.reclaim(16):
                break
            torch.cuda.synchronize()
            kv.poll()
        require(kv.num_free == 16 and kv.host_free == 10, "Expected six idle L2 pages")
        if overwrite:
            scratch = Request("other", [42], params)
            require(kv.ensure(scratch, 16), "Scratch allocation failed")
            for layer in caches:
                layer[:, 1:17].fill_(-123)
            torch.cuda.synchronize()
            kv.free_request(scratch)
        batch = []
        for i, ids in enumerate(prompts):
            req = Request(str(i), ids, params)
            require(kv.acquire(req) is None, "Promotion bypassed its completion fence")
            torch.cuda.synchronize()
            kv.poll()
            require(kv.acquire(req) == (0, 2), "Invalid L2 hit")
            require(torch.equal(page_data(req.block_ids), original[i]), "Restored KV differs")
            req.token_ids.append(first[i])
            batch.append(req)
        stats = kv.stats()
        skip = stats["kv_promotion_elided_bytes"] // kv.page_bytes
        copied = stats["kv_promotion_bytes"] // kv.page_bytes
        require(skip == (6 if reuse and not overwrite else 0) and copied + skip == 6,
                "Unexpected reuse or fallback count")
        for req in batch:
            require(kv.ensure(req, 3), "Decode allocation failed")
        logits = []
        start = runner.decode_graph_replays
        for step in range(8):
            tokens, scores = runner.run([ScheduledRequest(r, 512+step, 1) for r in batch])
            require(torch.isfinite(scores).all().item(), "Nonfinite logits")
            logits.append(scores.contiguous().view(torch.uint8).clone())
            for r, token in zip(batch, tokens):
                r.token_ids.append(token)
        require(runner.decode_graph_replays == start + 8, "Missing CUDA graph replays")
        for req in batch:
            kv.free_request(req)
        require(kv.stats()["kv_refs"] == 0 and not kv.pending, "Leaked GPU lease")
        kv.retire_after_sync()
        return first, [r.token_ids[512:] for r in batch], torch.stack(logits), skip

    baseline = replay(False, False)
    checks = []
    for overwrite in (False, True):
        result = replay(True, overwrite)
        require(result[:2] == baseline[:2] and torch.equal(result[2], baseline[2]),
                "Generated tokens or logits differ from normal H2D")
        checks.append(dict(overwrite=overwrite, pages=6, elided=result[3],
                           kv_bytes_checked=6*copier.width*len(caches)*2*caches[0].element_size(),
                           exact_logit_rows=24, exact_greedy_tokens=27))
    return dict(model=model, gpu=torch.cuda.get_device_name(), checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.model)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))
