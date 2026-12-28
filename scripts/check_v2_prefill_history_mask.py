"""Compare identical BM32/BN64 P attention with and without the history fast path.

python scripts/check_v2_prefill_history_mask.py --output history_mask.json
Add --model models/Qwen2.5-1.5B to compare all live KV bytes and logits before
timing complete prefill forwards with the same prefixes.
The first cases use observed (new tokens, total context) shapes, synthetic BF16
data, scattered physical pages and a 64-column page table. No model required.
"""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.bench_v2_prefill_tiles import compare_outputs, summary
from tests.test_paged_attention import dense_oracle, make_case


CASES = {
    # fixedVisit first chunks, continuation misses, long hits and mixed final chunks.
    "first": [(1024, 1024)],
    "middle": [(1024, 4096)],
    "recompute": [(1024, 7680)],
    "recompute_pair": [(512, 4608), (512, 7680)],
    "mixed_tail": [(41, 1577), (512, 768), (256, 1792)],
    "long_pair": [(512, 6400), (512, 13056)],
    "long_mixed": [(210, 13266), (512, 6912)],
    "main_long": [(1024, 15616)],  # fixedQKV
    # Non-page-aligned prefixes; a query tile can span two masked BN tiles.
    "ragged": [(1, 64), (2, 257), (31, 94), (32, 255), (33, 288), (65, 384), (257, 8384)],
    "unaligned_long": [(513, 16384), (511, 16318)],
    "short_fallback": [(255, 8191)],
}


def check_launch(call, enabled, wide=True):
    import paged_attention as pa
    with patch.object(pa, "_paged_prefill") as op:
        call()
        launch = op.__getitem__.return_value
        launch.assert_called_once()
        kw = launch.call_args.kwargs
        if (kw.get("PAGE_ALIGNED", False) != wide or kw.get("HISTORY_MASK", False) != (enabled and wide)
                or kw["BM"] != (32 if wide else 16) or kw["BN"] != 64 or kw["num_warps"] != 4
                or (wide and kw.get("num_stages") != 2)):
            raise AssertionError(f"Unexpected P specialization: {kw}")
        return kw


@torch.inference_mode()
def measure(spec, repeats=0, warmup=5, inner=8, *, page_size=256, tiles=True, wide=True,
            strided=False, **kwargs):
    from paged_attention import paged_attention
    q, k, v, meta, dense = make_case(spec, page_size=page_size, **kwargs)
    if not strided:
        q = q.contiguous()
    # Production metadata uses a fixed table stride. Unused pages contain NaN,
    # and alternating rows use negative or oversized invalid page IDs.
    table = meta.block_table.new_full((len(spec), max(64, (meta.max_seq_len+page_size-1)//page_size)), -1)
    for i, (_, context) in enumerate(spec):
        n = (context+page_size-1)//page_size
        table[i, :n] = meta.block_table[i, :n]
        if i % 2:
            table[i, n:] = len(k)+100
    meta.block_table = table
    meta.prefill_tiles = tiles

    def call():
        return paged_attention(q, k, v, meta, q.shape[-1]**-.5, split_decode=True)

    outputs, launch = {}, {}
    for arm in ("off", "on"):
        meta.prefill_history_mask = arm == "on"
        launch[arm] = check_launch(call, meta.prefill_history_mask, wide)
        outputs[arm] = call()
    accuracy = compare_outputs(outputs["off"], outputs["on"], dense_oracle(q, meta, dense))
    if not accuracy["bitwise_equal"]:
        raise AssertionError(f"Changed output for {spec}: {accuracy}")
    result = dict(spec=spec, launch=launch, accuracy=accuracy)
    if repeats:
        def run(enabled):
            meta.prefill_history_mask = enabled
            call()

        result.update(time_pair(run, repeats, warmup, inner))
    return result


def time_pair(run, repeats, warmup, inner):
    # Compile, warm up and initialize both events before alternating arm order.
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(warmup):
        for enabled in (False, True):
            run(enabled)
    stop.record()
    stop.synchronize()
    pairs = []
    for i in range(repeats):
        order = ("on", "off") if i % 2 else ("off", "on")
        row = dict(first=order[0])
        for arm in order:
            start.record()
            for _ in range(inner):
                run(arm == "on")
            stop.record()
            stop.synchronize()
            row[arm] = 1000 * start.elapsed_time(stop) / inner
        pairs.append(row)
    return dict(**summary(pairs), paired_event_us=pairs)


def model_plan():
    # Each request appears in exactly one final batch. Build all of its
    # prefix in causal order, without staging synthetic per-layer cache data.
    lengths, prefill, final = [], [], {}
    for name in ("long_mixed", "mixed_tail", "main_long"):
        rows = []
        for n, context in CASES[name]:
            i = len(lengths)
            lengths.append(context)
            prefix = context - n
            for start in range(0, prefix, 1024):
                prefill.append(((i, min(1024, prefix - start)),))
            rows.append((i, n))
        final[name] = tuple(rows)
        prefill.append(final[name])
    return lengths, prefill, final


@torch.inference_mode()
def check_model(model, repeats):
    from scripts.check_v2_rope import DECODE, prompts, replay, require
    from serve import Config, ModelRunner, ScheduledRequest

    torch.set_num_threads(1)
    cfg = Config(model=model, block_size=256, max_model_len=16384, max_num_seqs=16,
                 max_num_batched_tokens=1024, attention_backend="triton_split_decode",
                 decode_tiles=True, decode_qkv=True, fused_rope=True, fused_rms=True,
                 prefill_tiles=True, enable_prefix_caching=False, gpu_memory_utilization=.8)
    runner = ModelRunner(cfg)
    runner.persistent_decode = True
    runner.allocate_kv_cache()
    runner.capture_cuda_graphs()
    lengths, prefill, final = model_plan()
    requests, pages = prompts(lengths)
    # replay uses different sentinels for unused slots in the two arms.
    a, x, before, _ = replay(runner, requests, pages, False, True, prefill)
    runner.cfg.prefill_history_mask = True
    b, y, after, _ = replay(runner, requests, pages, True, True, prefill)
    require(a == b and torch.equal(x, y), "Changed tokens or logits")
    require(len(before) == len(after) == len(runner.model.layers), "Missing layers")
    for i, (u, v) in enumerate(zip(before, after)):
        require(torch.equal(u, v), f"Changed KV at layer {i}")
    result = dict(model=model, layers=len(before), logits_rows=len(a), decode_steps=len(DECODE),
                  kv_bytes=sum(t.numel() for t in before), prefill_tokens=sum(lengths),
                  bitwise_equal=True, timing="CUDA events per ModelRunner.run, including final sampling",
                  cases={})
    del before, after, u, v
    if repeats:
        for name, rows in final.items():
            batch = [ScheduledRequest(requests[i], lengths[i]-n, n) for i, n in rows]

            def run(enabled):
                runner.cfg.prefill_history_mask = enabled
                runner.run(batch)

            result["cases"][name] = time_pair(run, repeats, 2, 1)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--model", help="Also verify Qwen2 KV bytes, logits and token IDs")
    p.add_argument("--repeats", type=int, default=40, help="Even count, or 0 for correctness only")
    p.add_argument("--inner", type=int, default=8)
    p.add_argument("--warmup", type=int, default=5)
    args = p.parse_args(argv)
    if args.repeats < 0 or args.repeats % 2 or min(args.inner, args.warmup) < 1:
        p.error("Use nonnegative even repeats, positive inner and warmup")
    import triton
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                  torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                  seed=17, dtype="bfloat16", q_heads=12, kv_heads=2, head_dim=128, page=256,
                  repeats=args.repeats, warmup=args.warmup, inner=args.inner, cases={},
                  timing="CUDA events per single-layer P call. Excludes compilation, schedule and transfers.")
    for name, spec in CASES.items():
        row = report["cases"][name] = measure(spec, args.repeats, args.warmup, args.inner,
                                              wide=max(n for n, _ in spec) >= 256)
        print(name, json.dumps({k: v for k, v in row.items() if k != "paired_event_us"}), flush=True)
    if args.model:
        report["full_model"] = check_model(args.model, args.repeats)
        print("model", {k: v for k, v in report["full_model"].items() if k != "cases"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
