"""Single-GPU experiment: serve a known suffix in CUDA Graph decode rows.

No server or scheduler changes. Uses fixed KV prefixes and a single repeated
step. Exercises the existing runner buffers directly, only for dense Triton
attention, private pages and greedy sampling. Does not time any P->D work.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import serve
from serve import Config, ModelRunner, Request, SamplingParams, ScheduledRequest


# (already decoding, valid KV prefix, number of known tokens to append).
# Include a page crossing, an exact fit, spare dummy rows, and bucket growth.
CASES = [(7, 255, 1), (11, 511, 5), (11, 2047, 5), (11, 4095, 5),
         (12, 512, 3), (9, 1023, 7), (11, 1023, 13), (16, 2047, 8)]


def bucket(runner, n):
    return min(b for b in runner.graphs if b >= n)


def graph_rows(runner, batch, width):
    # Positions, page table and visible KV length are per row. Each layer
    # writes all new K,V before attention. The final known row alone samples.
    if len(batch) > width or any(s.num_new != 1 for s in batch):
        raise ValueError("Expected one token per graph row within captured width")
    _, _, rows = runner._prepare(batch, pad_to=width, for_graph=True)
    graph, hidden = runner.graphs[width]
    graph.replay()
    logits = runner.model.logits(hidden[rows])
    return serve.sample(logits, [batch[i].req.params for i in rows]), logits


def run_case(runner, pool_size, samples, spec, args):
    n, prefix, q = spec
    rng = random.Random(args.seed)
    pages = list(range(1, pool_size))
    rng.shuffle(pages)
    bs = runner.cfg.block_size

    def make(rid, ids):
        req = Request(rid, ids, SamplingParams(temperature=0))
        req.block_ids = [pages.pop() for _ in range(math.ceil(len(ids) / bs))]
        return req

    def fill(req, count):
        for start in range(0, count, 1024):
            runner.run([ScheduledRequest(req, start, min(1024, count - start))])

    decode = []
    for i in range(n):
        ids = samples[i][:256 + i]
        req = make(str(i), ids + [1])
        req.prompt_len = len(ids)
        fill(req, len(ids))
        decode.append(ScheduledRequest(req, len(ids), 1))
    ids = next(s for s in samples[n:] if len(s) >= prefix + q)
    append = make("append", ids[:prefix + q])
    fill(append, prefix)
    single = ScheduledRequest(append, prefix, q)
    suffix = [ScheduledRequest(append, prefix + j, 1) for j in range(q)]
    width = bucket(runner, n + q)
    base_width = bucket(runner, n)
    flat = decode + suffix
    mixed = decode + [single]
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    slots = [append.block_ids[j // bs] * bs + j % bs for j in range(prefix, prefix + q)]
    if len(set(slots)) != q or min(slots) < bs:
        raise ValueError("Invalid or aliased destination slots")
    dst = torch.tensor(slots, device="cuda")

    def writable(c):
        return c.flatten(1, 2)

    def poison():
        for cache in caches:
            writable(cache).index_fill_(1, dst, float("nan"))

    def snapshot():
        return torch.stack([writable(c).index_select(1, dst) for c in caches])

    # Rebuild each suffix from the identical prefix. Poisoned future slots
    # also expose reads past each row's causal boundary in the serial path.
    poison()
    base_tokens, base_logits = runner.run(decode)
    eager_tokens, eager_logits = runner.run(mixed)
    eager_kv = snapshot()
    poison()
    for row in suffix:
        serial_tokens, serial_logits = graph_rows(runner, decode + [row], width)
    serial_kv = snapshot()
    poison()
    packed_tokens, packed_logits = graph_rows(runner, flat, width)
    packed_kv = snapshot()
    if len(packed_tokens) != n + 1:
        raise RuntimeError("Incorrect sample count")
    if not all(torch.isfinite(x).all().item() for x in (
            base_logits, serial_logits, serial_kv, packed_logits, packed_kv, eager_logits, eager_kv)):
        raise RuntimeError("Non-finite logits or KV")
    checks = dict(
        same_shape_serial_logits_equal=torch.equal(serial_logits, packed_logits),
        same_shape_serial_kv_equal=torch.equal(serial_kv, packed_kv),
        same_shape_serial_greedy_equal=packed_tokens == serial_tokens,
        prior_decodes_unchanged=packed_tokens[:-1] == base_tokens,
        mixed_eager_greedy_matches=sum(a == b for a, b in zip(eager_tokens, packed_tokens)),
        mixed_eager_rows=n + 1, append_token_matches_eager=packed_tokens[-1] == eager_tokens[-1],
        mixed_eager_max_logit_delta=(eager_logits.float() - packed_logits.float()).abs().max().item(),
        mixed_eager_max_kv_delta=(eager_kv.float() - packed_kv.float()).abs().max().item(),
    )
    # Repeated writes always replace the same tokens before they can be read.
    # Each path includes packing, logits, greedy sampling and list conversion.
    paths = {
        "decode_only": lambda: runner.run(decode),
        "mixed_eager": lambda: runner.run(mixed),
        "separate": lambda: (runner.run(decode), runner.run([single])),
        "graph_rows": lambda: graph_rows(runner, flat, width),
    }
    for _ in range(args.warmup):
        for fn in paths.values():
            fn()
    torch.cuda.synchronize()
    ms = {key: [] for key in paths}
    order = list(paths)
    for _ in range(args.repeats):
        rng.shuffle(order)
        for key in order:
            start = time.perf_counter_ns()
            paths[key]()
            ms[key].append((time.perf_counter_ns() - start) / 1e6)
    p50 = {key: round(statistics.median(vals), 4) for key, vals in ms.items()}
    return dict(decode=n, valid_prefix=prefix, append=q, original_bucket=base_width,
                used_bucket=width, checks=checks, p50_ms=p50, samples_ms=ms)


@torch.inference_mode()
def run(args):
    data = args.workload.read_bytes()
    samples = [json.loads(line)["prompt_token_ids"] for line in data.splitlines() if line.strip()]
    if len(samples) < 17 or min(map(len, samples[:16])) < 271 or max(map(len, samples[16:])) < 4100:
        raise ValueError("Need 16 prompts of at least 271 tokens each followed by a prompt of at least 4100 tokens")
    torch.cuda.set_device(args.device)
    cfg = Config(model=str(args.model.resolve()), attention_backend="triton",
                 block_size=256, max_num_seqs=32, max_num_batched_tokens=1024,
                 max_model_len=8192, gpu_memory_utilization=.65,
                 enable_prefix_caching=False, use_cuda_graphs=True)
    runner = ModelRunner(cfg)
    count = runner.allocate_kv_cache()
    if count < 64:
        raise RuntimeError("Need at least 64 KV blocks")
    runner.capture_cuda_graphs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cases = []
    with torch.cuda.stream(stream):
        for spec in CASES:
            report = run_case(runner, count, samples, spec, args)
            cases.append(report)
            print(spec, report["p50_ms"], report["checks"], flush=True)
    stream.synchronize()
    fields = ("same_shape_serial_logits_equal", "same_shape_serial_kv_equal",
              "same_shape_serial_greedy_equal")
    return dict(device=torch.cuda.get_device_name(args.device), model=args.model.name,
                torch=str(torch.__version__), cuda=torch.version.cuda, dtype=str(cfg.dtype),
                workload_sha256=hashlib.sha256(data).hexdigest(),
                code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             (Path(__file__), ROOT / "serve.py", ROOT / "paged_attention.py")},
                mode="teacher-forced single step; not serving latency",
                warmup=args.warmup, repeats=args.repeats, seed=args.seed,
                passed_serial_reference=all(c["checks"][k] for c in cases for k in fields),
                cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--workload", type=Path, required=True, help="JSONL containing prompt_token_ids")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if not args.model.is_dir() or args.output.exists() or min(args.warmup, args.repeats) < 1:
        p.error("Need local model, new output path and positive warmup and repeat counts")
    result = run(args)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    sys.exit(0 if result["passed_serial_reference"] else 1)
