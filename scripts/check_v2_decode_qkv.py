"""Verify Qwen2 small-batch QKV in real decode graphs, then time unchanged batches."""

import argparse
from collections import Counter
import contextlib
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def capture(runner):
    import torch
    import pd.rope as rope

    tables = {}
    for enabled in (False, True):
        runner.graphs = {}
        runner.cfg.decode_qkv = enabled
        packed = Counter()
        original = rope.rotate_packed_and_store

        def probe(q, *args):
            if torch.cuda.is_current_stream_capturing():
                packed[len(q)] += 1
            return original(q, *args)

        with patch.object(rope, "rotate_packed_and_store", probe):
            runner.capture_cuda_graphs()
        expected = {n: len(runner.model.layers) for n in (2, 4)} if enabled else {}
        if packed != expected or set(runner.graphs) != {1, 2, 4, 8, 16}:
            raise RuntimeError(f"Unexpected QKV graph dispatch {packed}")
        tables[enabled] = runner.graphs
    return tables


def run(model, rounds, repeats):
    import torch
    from scripts.check_v2_rope import DECODE, LENGTHS, prompts, replay, require
    from serve import Config, ModelRunner, ScheduledRequest

    torch.set_num_threads(1)
    with torch.inference_mode():
        cfg = Config(model=model, block_size=256, max_model_len=16384, max_num_seqs=16,
                     max_num_batched_tokens=1024, attention_backend="triton_split_decode",
                     decode_tiles=True, decode_qkv=True, fused_rope=True, fused_rms=True,
                     prefill_tiles=True, enable_prefix_caching=False, gpu_memory_utilization=.8)
        runner = ModelRunner(cfg)
        runner.persistent_decode = True
        runner.allocate_kv_cache()
        tables = capture(runner)
        checks, cases = [], {}
        for name, lengths in (("boundary", LENGTHS), ("mixed", (7118, 5129, 4864, 2971, 1400, 257))):
            reqs, pages = prompts(lengths)
            prefill = tuple(((i, min(n-j, 1024)),) for i, n in enumerate(lengths)
                            for j in range(0, n, 1024))
            runner.graphs = tables[False]
            a, x, original, first = replay(runner, reqs, pages, False, True, prefill)
            runner.graphs = tables[True]
            b, y, packed, _ = replay(runner, reqs, pages, True, True, prefill)
            require(a == b and torch.equal(x, y), f"Token or logit mismatch in {name}")
            require(len(original) == len(packed) == len(runner.model.layers), "Missing layers")
            for idx, (u, v) in enumerate(zip(original, packed)):
                require(torch.equal(u, v), f"KV mismatch in {name} at layer {idx}")
            checks.append(dict(case=name, decode_steps=len(DECODE), logits_rows=len(a),
                               kv_bytes=sum(t.numel() for t in original)))
            del original, packed, u, v
            if not repeats:
                continue
            for n in (1, 2, 3, 4, 5):
                batch = [ScheduledRequest(reqs[i], lengths[i], 1) for i in range(n)]
                source = dict(overlap_ids=tuple(-i-1 for i in range(n)),
                              previous_tokens=torch.tensor([first[i] for i in range(n)], device="cuda"))
                times = [[], []]
                for r in range(rounds):
                    for side in (r % 2, 1-r % 2):
                        runner.graphs = tables[side]
                        runner.run(batch, **source)
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(repeats):
                            runner.run(batch, **source)
                        end.record()
                        end.synchronize()
                        times[side].append(start.elapsed_time(end)/repeats)
                delta = [100*(new/old-1) for old, new in zip(*times)]
                cases[f"{name}_{n}"] = dict(lengths=lengths[:n], off_ms=median(times[0]),
                                            on_ms=median(times[1]), paired_pct=median(delta),
                                            faster=sum(d < 0 for d in delta), times_ms=times)
        return dict(model=Path(model).name, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    checks=checks, cases=cases, repeats=repeats, rounds=rounds,
                    scope="CUDA events include staging, replay, vocabulary projection and greedy argmax.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen2.5-1.5B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 2 or args.repeats < 0:
        parser.error("Need at least two rounds, use zero repeats for correctness only")
    with contextlib.redirect_stdout(sys.stderr):
        report = run(args.model, args.rounds, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(report["checks"])
    for key, case in report["cases"].items():
        print(key, *(round(case[k], 4) for k in ("off_ms", "on_ms", "paired_pct", "faster")))
