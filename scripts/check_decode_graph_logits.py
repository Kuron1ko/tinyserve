"""Single-GPU, single-checkpoint teacher-forced decode graph vs eager comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import serve
from serve import Config, ModelRunner, Request, SamplingParams, ScheduledRequest


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            hasher.update(block)
    return hasher.hexdigest()


def compare(ref, actual, atol, rtol):
    diff = (actual - ref).abs()
    def top2(x):
        values, ids = torch.topk(x, 2)
        return {"argmax_id": int(x.argmax()), "top2_ids": ids.tolist(), "top2_logits": values.tolist(),
                "margin": (values[0] - values[1]).item()}
    return dict(vocab=int(ref.numel()), greedy_match=bool(ref.argmax() == actual.argmax()),
                bitwise_equal=torch.equal(actual, ref), within_tolerance=bool((diff <= atol + rtol*ref.abs()).all()),
                max_abs=diff.max().item(), mean_abs=diff.mean().item(), rms=diff.square().mean().sqrt().item(),
                eager=top2(ref), graph=top2(actual))


def eager_forward(runner, batch, bucket=None):
    # At bucket width this matches graph shapes/metadata including the padded null page.
    n, serve.ATTN_META, rows = runner._prepare(batch, pad_to=bucket or 0, for_graph=bucket is not None)
    h = runner.model(runner.input_ids[:n], runner.positions[:n])
    return runner.model.logits(h[rows]).cpu()


@torch.inference_mode()
def run(args):
    data = args.workload.read_bytes()
    samples = [json.loads(line) for line in data.splitlines() if line.strip()]
    # Match the largest required prefix first, then restore the graph test order.
    sizes = (255, 256, 513, 383)
    selected, used = {}, set()
    for size in sorted(sizes, reverse=True):
        row = next((r for r in samples if r["source_id"] not in used and len(r["prompt_token_ids"]) >= size), None)
        if row is None:
            raise ValueError(f"Need distinct source IDs with prompt lengths of at least {sizes} tokens")
        selected[size] = row
        used.add(row["source_id"])
    torch.cuda.set_device(args.device)
    cfg = Config(model=str(args.model.resolve()), attention_backend="triton", block_size=256,
                 max_num_seqs=4, max_num_batched_tokens=768, max_model_len=768,
                 dtype=torch.bfloat16, enable_prefix_caching=False, use_cuda_graphs=True)
    runner = ModelRunner(cfg)
    page_count = runner.allocate_kv_cache()
    runner.capture_cuda_graphs()
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    # Reserve disjoint noncontiguous pages including space for all test decode steps.
    pool = list(range(1, page_count))
    random.Random(17).shuffle(pool)
    reqs, manifest_samples = [], []
    for size in sizes:
        row = selected[size]
        ids = row["prompt_token_ids"][:size]
        req = Request(row["source_id"], ids, SamplingParams(temperature=0))
        req.block_ids = [pool.pop() for _ in range((size + 5 + 255)//256)]
        first, _ = runner.run([ScheduledRequest(req, 0, size)])
        req.token_ids.append(first[0])
        reqs.append(req)
        manifest_samples.append(dict(source_id=row["source_id"], prompt_prefix_length=size, pages=req.block_ids))
    # Distinct order/active rows per step; 3 real -> 4 padded, 4/2/1 are exact.
    plans = [(0, 1, 2, 3), (3, 0, 2), (2, 0), (1,), (3, 1, 0)]
    graph_stream = torch.cuda.Stream()
    graph_stream.wait_stream(torch.cuda.current_stream())
    records = []
    with torch.cuda.stream(graph_stream):
        for step, indices in enumerate(plans):
            batch = [ScheduledRequest(reqs[i], len(reqs[i].token_ids) - 1, 1) for i in indices]
            width = min(n for n in runner.graphs if n >= len(batch))
            # Restore every page before the comparison paths; stale eager writes cannot mask missed graph writes.
            checkpoint = [c.clone() for c in caches]
            real = eager_forward(runner, batch)
            # The following step starts from the canonical unpadded eager KV as well as its tokens.
            after_real = [c.clone() for c in caches]
            for c, saved in zip(caches, checkpoint):
                c.copy_(saved)
            padded = eager_forward(runner, batch, width)
            for c, saved in zip(caches, checkpoint):
                c.copy_(saved)
            tokens, logits = runner.run(batch)
            logits = logits.cpu()
            if not all(bool(torch.isfinite(x).all()) for x in (real, padded, logits)):
                raise ValueError("Non-finite logits")
            if tokens != logits.argmax(-1).tolist():
                raise RuntimeError("Reported greedy samples differ from graph argmax")
            for j, i in enumerate(indices):
                records.append(dict(step=step, request=i, context=batch[j].num_computed + 1,
                    real_batch=len(batch), graph_bucket=width, real_eager_vs_graph=compare(real[j], logits[j], args.atol, args.rtol),
                    bucket_eager_vs_graph=compare(padded[j], logits[j], args.atol, args.rtol)))
                reqs[i].token_ids.append(int(real[j].argmax()))
            for c, saved in zip(caches, after_real):
                c.copy_(saved)
            del checkpoint, after_real, saved
    graph_stream.synchronize()
    comparisons = [r["bucket_eager_vs_graph"] for r in records]
    metrics = runner.decode_metrics()
    passed = (metrics["decode_graph_replays"] == len(plans) and
              all(c["greedy_match"] and c["within_tolerance"] for c in comparisons))
    model_files = sorted(args.model.glob("*.safetensors"))
    manifest = dict(model=str(args.model.resolve()), model_sha256={p.name: sha(p) for p in [args.model/"config.json", *model_files]},
                    script_sha256=sha(Path(__file__)), workload_sha256=hashlib.sha256(data).hexdigest(), samples=manifest_samples,
                    fixed_request_order=plans, attention="triton", dtype="bfloat16",
                    atol=args.atol, rtol=args.rtol, torch=torch.__version__, cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name(args.device))
    return dict(passed=passed, manifest=manifest, runtime=metrics,
                checked_decisions=len(records), bucket_matched_greedy=sum(c["greedy_match"] for c in comparisons),
                unpadded_matched_greedy=sum(r["real_eager_vs_graph"]["greedy_match"] for r in records),
                method="One weight copy. Nondefault stream, fixed inputs, same pre-step KV for all three forwards. "
                       "Next input uses unpadded eager argmax. Pass checks compare identical batch shapes.",
                records=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--workload", type=Path, required=True, help="JSONL containing source_id and prompt_token_ids")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--atol", type=float, default=.015625)
    p.add_argument("--rtol", type=float, default=.015625)
    args = p.parse_args()
    if not args.model.is_dir() or args.output.exists():
        p.error("Expected a local checkpoint and a new output path")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: result[k] for k in ("passed", "checked_decisions", "bucket_matched_greedy", "unpadded_matched_greedy")}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
