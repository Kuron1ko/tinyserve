"""Check greedy GPU token chaining against serial decode with the same CUDA graph shapes."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import Config, ModelRunner, Request, SamplingParams, ScheduledRequest


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@torch.inference_mode()
def run(model, input_staging="legacy"):
    block = 256
    runner = ModelRunner(Config(model=model, max_model_len=16384, max_num_seqs=8,
                                block_size=block, max_num_batched_tokens=1024,
                                dtype=torch.bfloat16, attention_backend="triton_split_decode",
                                use_cuda_graphs=True, enable_prefix_caching=False))
    # Interleave physical pages across requests. Offset 255 crosses a page on
    # the second step, which must resolve an uncommitted previous GPU token.
    lengths = (255, 256, 510, 257, 511, 254)
    pages = 3 * len(lengths)
    require(runner.allocate_kv_cache() > pages, "Insufficient KV pages")
    runner.capture_cuda_graphs()
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    params = SamplingParams(temperature=0, ignore_eos=True)
    schedule = ((0, 1, 2), (2, 0, 3, 1, 4), (4, 3, 2), (3, 5), (5, 3), (5,), (5,))
    buckets = [min(b for b in runner.graphs if b >= len(ids)) for ids in schedule]
    require(any(b > len(ids) for b, ids in zip(buckets, schedule)), "Missing graph padding")

    def valid_kv(requests, positions):
        # Include every layer and every valid prompt/decode row, including
        # dropped requests. Never compare null-page padding or unwritten tails.
        slots = [req.block_ids[p // block] * block + p % block
                 for req, end in zip(requests, positions) for p in range(end)]
        index = torch.tensor(slots, dtype=torch.long, device="cuda")
        return torch.stack([c.flatten(1, 2).index_select(1, index) for c in caches]).view(torch.uint8)

    def replay(chain):
        # Distinct fills prevent stale serial KV from masking a missing write.
        for c in caches:
            c[:, 1:pages+1].fill_(-37 if chain else 19)
        requests, first = [], []
        for i, length in enumerate(lengths):
            ids = [100 + 600*i + j for j in range(length)]
            req = Request(str(i), ids, params)
            req.block_ids = list(range(i+1, pages+1, len(lengths)))
            tokens, _ = runner.run([ScheduledRequest(req, 0, length)])
            require(isinstance(tokens, list) and len(tokens) == 1, "Invalid prefill result")
            req.token_ids.append(tokens[0])
            req.num_computed_tokens = length
            requests.append(req)
            first.append(tokens[0])

        positions = list(lengths)
        previous, rows = None, {}
        outputs = []
        start = runner.decode_graph_replays
        for order in schedule:
            batch = [ScheduledRequest(requests[i], positions[i], 1) for i in order]
            if chain:
                # Keep host metadata at the committed prompt and first token.
                # No .item(), .tolist() or synchronization between GPU steps.
                ids = tuple(-1-rows[i] if i in rows else first[i] for i in order)
                tokens, logits = runner.run(batch, overlap_ids=ids, previous_tokens=previous)
                require(isinstance(tokens, torch.Tensor) and tokens.is_cuda and
                        tokens.dtype == torch.long and tokens.shape == (len(order),),
                        "Expected one CUDA long per real row")
                previous = tokens
                outputs.append((tokens.clone(), logits.clone()))
            else:
                tokens, logits = runner.run(batch)
                require(isinstance(tokens, list) and len(tokens) == len(order),
                        "Serial decode did not return the real rows")
                outputs.append((tokens, logits.clone()))
                for i, token in zip(order, tokens):
                    requests[i].token_ids.append(token)
                    requests[i].num_computed_tokens += 1
            for i in order:
                positions[i] += 1
            rows = {i: row for row, i in enumerate(order)}
        require(runner.decode_graph_replays == start + len(schedule), "Missing graph replay")
        return first, outputs, valid_kv(requests, positions)

    serial = replay(False)
    runner.packed_prefill = input_staging in ("prefill", "both")
    runner.persistent_decode = input_staging in ("decode", "both")
    chained = replay(True)
    require(serial[0] == chained[0], "Prefill tokens differ")
    for step, ((want, ref), (got, scores)) in enumerate(zip(serial[1], chained[1]), 1):
        require(got.tolist() == want, f"Greedy tokens differ at step {step}")
        require(ref.shape[0] == len(want) and torch.isfinite(ref).all().item(),
                f"Invalid serial logits at step {step}")
        require(ref.dtype == scores.dtype and ref.shape == scores.shape and
                torch.equal(ref.contiguous().view(torch.uint8), scores.contiguous().view(torch.uint8)),
                f"Logit bytes differ at step {step}")
    require(torch.equal(serial[2], chained[2]), "Valid KV bytes differ")
    count = sum(map(len, schedule))
    return dict(model=model, input_staging=input_staging, gpu=torch.cuda.get_device_name(), schedule=schedule, graph_buckets=buckets,
                steps=len(schedule), exact_prefill_tokens=len(lengths), exact_greedy_tokens=count,
                gpu_token_references=count-len(lengths), exact_logit_rows=count,
                valid_kv_tokens=sum(lengths)+count, kv_bytes_checked=serial[2].numel())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input-staging", choices=("legacy", "prefill", "decode", "both"), default="legacy")
    args = parser.parse_args()
    report = run(args.model, args.input_staging)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report))
