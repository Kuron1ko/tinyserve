"""Check fused RoPE/KV against unfused, then time matched P and D forwards on one GPU.

python scripts/check_v2_rope.py --model models/Qwen2.5-1.5B --output rope.json
Use --repeats 0 for correctness only. Synthetic prompts, no serving or transport.
"""
import argparse
import contextlib
import json
from pathlib import Path
from statistics import median
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_v2_overlap import require
from serve import Config, ModelRunner, Request, SamplingParams, ScheduledRequest


BLOCK = 256
LENGTHS = (8191, 255, 256, 511, 1023, 257)
# Include noncontiguous logit selection, intermediate chunks and page crossings.
PREFILL = (((0, 512), (1, 255), (2, 256)), ((3, 511), (0, 512)),
           ((0, 512), (4, 512)), ((4, 511), (5, 257))) + (((0, 1024),),) * 6 + (((0, 511),),)
DECODE = ((0,), (0, 1, 2), (2, 0, 3, 1, 4), (4, 3, 2, 5), (5, 3), (3, 5), (5,), (5,))


def prompts():
    params = SamplingParams(temperature=0, ignore_eos=True)
    reqs = [Request(str(i), [100 + i * 10000 + k for k in range(n)], params)
            for i, n in enumerate(LENGTHS)]
    # Stripe only the needed pages across requests, reserving slot zero for padding.
    pages = 0
    for offset in range(0, max(LENGTHS) + len(DECODE), BLOCK):
        for r in reqs:
            if offset < r.prompt_len + len(DECODE):
                pages += 1
                r.block_ids.append(pages)
    return reqs, pages


def select(runner, fused, graphs):
    for layer in runner.model.layers:
        require(hasattr(layer.self_attn, "fused_rope"), "Runner does not expose fused_rope")
        layer.self_attn.fused_rope = fused
    runner.graphs = graphs


def replay(runner, reqs, pages, fused, packed):
    runner.packed_prefill = packed
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    for cache in caches:
        cache[:, 1:pages+1].fill_(-37 if fused else 19)
    pos = [0] * len(reqs)
    first, samples, scores = {}, [], []
    before = runner.decode_graph_replays
    for rows in PREFILL:
        batch = [ScheduledRequest(reqs[i], pos[i], n) for i, n in rows]
        tokens, logits = runner.run(batch)
        for i, n in rows:
            pos[i] += n
        ends = [i for i, _ in rows if pos[i] == LENGTHS[i]]
        require(len(tokens) == len(ends) and (logits is None) == (not ends), "Invalid P rows")
        if ends:
            first.update(zip(ends, tokens))
            samples.extend(tokens)
            scores.append(logits)
    require(tuple(pos) == LENGTHS and len(first) == len(reqs), "Incomplete P")
    previous, source = None, {}
    generated = []
    for order in DECODE:
        batch = [ScheduledRequest(reqs[i], pos[i], 1) for i in order]
        ids = tuple(-source[i]-1 if i in source else first[i] for i in order)
        previous, logits = runner.run(batch, overlap_ids=ids, previous_tokens=previous)
        generated.append(previous)
        scores.append(logits)
        source = {i: j for j, i in enumerate(order)}
        for i in order:
            pos[i] += 1
    require(runner.decode_graph_replays - before == len(DECODE), "Missing D graph replay")
    samples.extend(torch.cat(generated).tolist())
    logits = torch.cat(scores)
    require(torch.isfinite(logits).all().item() and logits.argmax(-1).tolist() == samples,
            "Non-finite scores or inconsistent greedy tokens")
    slots = [r.block_ids[t // BLOCK] * BLOCK + t % BLOCK for r, n in zip(reqs, pos) for t in range(n)]
    index = torch.tensor(slots, device=logits.device)
    # Exclude graph padding and uninitialized page tails. Include every P and D
    # token slot across all layers, even requests dropped by the final batch.
    valid = [c.flatten(1, 2).index_select(1, index).view(torch.uint8).cpu() for c in caches]
    return samples, logits.contiguous().view(torch.uint8).cpu(), valid, first


def benchmark(runner, graphs, reqs, first, repeats, rounds):
    runner.packed_prefill = True
    cases = {}
    for order in ((1,), (0,), (3, 2, 5), (2, 0, 3, 1, 4)):
        batch = [ScheduledRequest(reqs[i], LENGTHS[i], 1) for i in order]
        previous = torch.tensor([first[i] for i in order], device="cuda")
        cases[f"D{len(order)}_{max(LENGTHS[i] for i in order)}"] = (
            batch, dict(overlap_ids=tuple(-1-i for i in range(len(order))), previous_tokens=previous))
    # Intermediate chunks use the eager hidden-only path, without a CPU sample.
    cases["P512x2"] = ([ScheduledRequest(reqs[0], 1024, 512), ScheduledRequest(reqs[4], 0, 512)], {})
    cases["P1024_long"] = ([ScheduledRequest(reqs[0], 6656, 1024)], {})
    report = {}
    for name, (batch, kwargs) in cases.items():
        rows = [[], []]
        for step in range(rounds):
            for fused in ((True, False) if step % 2 else (False, True)):
                select(runner, fused, graphs[fused])
                runner.run(batch, **kwargs)
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(repeats):
                    runner.run(batch, **kwargs)
                stop.record()
                stop.synchronize()
                rows[fused].append(start.elapsed_time(stop) / repeats)
        a, b = rows
        report[name] = dict(baseline_ms=median(a), fused_ms=median(b), rounds_ms=rows,
                            paired_pct=median(100*(y/x-1) for x, y in zip(a, b)))
    return report


@torch.inference_mode()
def run(model, repeats, rounds):
    runner = ModelRunner(Config(model=model, max_model_len=16384, max_num_seqs=8,
                                block_size=BLOCK, max_num_batched_tokens=1024,
                                dtype=torch.bfloat16, attention_backend="triton_split_decode",
                                use_cuda_graphs=True, enable_prefix_caching=False))
    reqs, pages = prompts()
    require(runner.allocate_kv_cache() > pages, "Insufficient KV pages")
    graphs = {False: {}, True: {}}
    for fused, table in graphs.items():
        select(runner, fused, table)
        runner.capture_cuda_graphs()
        require(runner.graphs is table and set(table) == set(runner.graph_sizes()), "Missing graph buckets")
    checks = []
    for packed in (False, True):
        select(runner, False, graphs[False])
        tokens, logits, kv, first = replay(runner, reqs, pages, False, packed)
        select(runner, True, graphs[True])
        out, scores, valid, _ = replay(runner, reqs, pages, True, packed)
        for i, (a, b) in enumerate(zip(kv, valid)):
            require(torch.equal(a, b), f"Valid KV bytes differ at layer {i}, packed={packed}")
        require(torch.equal(logits, scores), f"Logit bytes differ, packed={packed}")
        require(tokens == out, f"Tokens differ, packed={packed}")
        checks.append(dict(packed_prefill=packed, kv_bytes=sum(t.numel() for t in kv),
                           exact_logit_rows=len(tokens), exact_greedy_tokens=len(tokens)))
        del kv, valid
    timing = benchmark(runner, graphs, reqs, first, repeats, rounds) if repeats else {}
    return dict(model=model, gpu=torch.cuda.get_device_name(), torch=torch.__version__, checks=checks,
                prefill_tokens=sum(LENGTHS), decode_steps=len(DECODE), decode_tokens=sum(map(len, DECODE)),
                buckets=runner.graph_sizes(), repeats=repeats, rounds=rounds, timing=timing,
                timing_scope="CUDA event span per runner.run. D includes graph and GPU greedy sampling. "
                             "P includes packed input and hidden forward. Excludes transport and scheduling.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.model.is_dir() or args.repeats < 0 or args.rounds < 1:
        parser.error("Expected a local model directory, nonnegative repeats and positive rounds")
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(sys.stderr):
        result = run(str(args.model), args.repeats, args.rounds)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
