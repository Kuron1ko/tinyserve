"""Validate a P-only SwiGLU candidate on equal Qwen2.5 eager batches.

Both arms use identical GEMMs. Only the gated activation changes. Captured
decode graphs remain the original ones. This is a kernel and model diagnostic,
not a service-level or scheduler performance measurement.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def plan():
    # Synthetic inputs at the observed prompt sizes of indices 26, 25 and 15.
    # Include a late 1,024-token recomputation, a mixed partial tail, and
    # both independent and batched final tokens. The first six prompts feed
    # the existing decode graph replay, including noncontiguous sample rows.
    lengths = (8448, 8158, 5971, 256, 512, 1)
    steps = []
    cases = {}

    def prefix(i, length):
        for pos in range(0, length, 1024):
            steps.append(((i, min(length - pos, 1024)),))

    def add(name, *rows):
        cases[name] = len(steps)
        steps.append(rows)

    prefix(0, 6656)
    add("recompute", (0, 1024))
    add("tail_768", (0, 768))
    prefix(1, 7680)
    add("mixed_990", (1, 478), (4, 512))
    prefix(2, 5888)
    add("tail_83", (2, 83))
    add("page", (3, 256))
    add("single", (5, 1))
    return lengths, steps, cases


def offsets(lengths, steps, cases):
    pos, result = [0] * len(lengths), {}
    for i, batch in enumerate(steps):
        if sum(n for _, n in batch) > 1024 or len(set(j for j, _ in batch)) != len(batch):
            raise ValueError("Invalid packed batch")
        for name, index in cases.items():
            if index == i:
                result[name] = [(j, pos[j], n) for j, n in batch]
        for j, n in batch:
            pos[j] += n
            if n <= 0 or (pos[j] < lengths[j] and pos[j] % 256):
                raise ValueError("Intermediate chunk must finish on a page boundary")
    if tuple(pos) != lengths or result.keys() != cases.keys():
        raise ValueError("Incomplete plan")
    return result


@contextmanager
def candidate(modules):
    from prefill_swiglu import prefill_swiglu

    def fused(self, x):
        return self.down_proj(prefill_swiglu(self.gate_proj(x), self.up_proj(x)))

    if any("forward" in vars(module) for module in modules):
        raise ValueError("Unexpected existing instance override")
    try:
        for module in modules:
            module.forward = fused.__get__(module)
        yield
    finally:
        for module in modules:
            if "forward" in vars(module):
                del module.forward


def pair(modules, evaluate, repeats):
    """Switch outside CUDA event boundaries and alternate which arm runs first."""
    from contextlib import nullcontext
    import torch
    from scripts.bench_v2_prefill_tiles import summary

    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    pairs = []
    for i in range(repeats + 4):
        order = ("on", "off") if i % 2 else ("off", "on")
        row = dict(first=order[0])
        for side in order:
            with candidate(modules) if side == "on" else nullcontext():
                start.record()
                evaluate()
                stop.record()
                stop.synchronize()
                row[side] = 1000 * start.elapsed_time(stop)
        if i >= 4:
            pairs.append(row)
    return dict(**summary(pairs), paired_event_us=pairs)


def run(model, repeats):
    import torch
    from scripts.check_v2_rope import DECODE, prompts, replay, require
    from serve import Config, ModelRunner, ScheduledRequest

    cfg = Config(model=model, block_size=256, max_model_len=16384, max_num_seqs=16,
                 max_num_batched_tokens=1024, attention_backend="triton_split_decode",
                 decode_tiles=True, decode_qkv=True, fused_rope=True, fused_rms=True,
                 prefill_tiles=True, enable_prefix_caching=False, gpu_memory_utilization=.8)
    runner = ModelRunner(cfg)
    runner.persistent_decode = True
    runner.allocate_kv_cache()
    runner.capture_cuda_graphs()
    layers = [layer.mlp for layer in runner.model.layers]
    lengths, prefill, cases = plan()
    table = offsets(lengths, prefill, cases)
    reqs, pages = prompts(lengths)
    a, x, old, _ = replay(runner, reqs, pages, False, True, prefill)
    with candidate(layers):
        b, y, new, _ = replay(runner, reqs, pages, True, True, prefill)
    require(a == b and torch.equal(x, y), "Changed token IDs or logits")
    require(len(old) == len(new) == len(layers), "Missing layers")
    for layer, (before, after) in enumerate(zip(old, new)):
        require(torch.equal(before, after), f"Changed KV at layer {layer}")
    report = dict(model=model, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  bitwise_equal=True, layers=len(layers), kv_bytes=sum(t.numel() for t in old),
                  logit_rows=len(a), decode_batches=len(DECODE), prefill_tokens=sum(lengths),
                  shapes=table, timings={}, peak_mlp_bytes={})
    del old, new, before, after
    if repeats:
        for name, rows in table.items():
            batch = [ScheduledRequest(reqs[j], start, n) for j, start, n in rows]
            report["timings"][name] = pair(layers, lambda: runner.run(batch), repeats)

        def peak():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            out = layers[0](hidden)
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() - baseline

        for size in (256, 512, 1024):
            hidden = torch.randn(size, runner.model.cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
            baseline = peak()
            with candidate(layers[:1]):
                fused = peak()
            report["peak_mlp_bytes"][size] = dict(off=baseline, on=fused, saved=baseline-fused)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=str, default="models/Qwen2.5-1.5B")
    cli.add_argument("--repeats", type=int, default=40)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.repeats < 0 or args.repeats % 2:
        cli.error("--repeats must be zero or a positive even number")
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(0)
    with torch.inference_mode():
        result = run(args.model, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print("exact", result["bitwise_equal"], "KV bytes", result["kv_bytes"])
    for name, metrics in result["timings"].items():
        print(name, metrics["paired_pct"], metrics["improved_pairs"])
