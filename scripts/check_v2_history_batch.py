"""Verify actual CUDA KV history transfers, including tail tasks and pinned host pages.

python scripts/check_v2_history_batch.py --batch-pages 4 --output history-check.json
"""
import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.page_copy import LayerPageCopier
from pd.v2_cache import RadixKV


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def drain(kv):
    deadline = time.monotonic() + 60
    while kv.pending:
        kv.poll()
        if time.monotonic() >= deadline:
            raise TimeoutError("History task did not complete")
        if kv.pending:
            time.sleep(.0001)


@torch.inference_mode()
def run(batch_pages=4):
    require(batch_pages > 1, "Supply a batch size larger than one for comparison")
    # Five distinct radix branches, each five pages deep. Each eviction wave
    # has five leaves, and each demand lookup restores five pages in order.
    width = depth = 5
    block = 256
    live = width * depth
    total = live + 3
    # Qwen2.5-1.5B BF16 geometry, with arbitrary payload bits including NaNs.
    gen = torch.Generator(device="cuda").manual_seed(572)
    expected = torch.randint(-32768, 32768, (28, 2, total+1, block, 2, 128),
                             dtype=torch.int16, device="cuda", generator=gen)
    storage = torch.empty_like(expected)
    layers = storage.view(torch.bfloat16).unbind(0)
    copier = LayerPageCopier(layers)
    producer = torch.cuda.Stream()

    def request(i):
        ids = list(range(i*block*depth, (i+1)*block*depth))
        return SimpleNamespace(request_id=str(i), prompt_len=len(ids), token_ids=ids,
                               num_computed_tokens=0, block_ids=[])

    def replay(n, dispatch):
        moves = []
        kv = RadixKV(layers, role="D", namespace="batch-check", cpu_pages=total,
                     gpu_high=1., cpu_high=1., page_copier=copier, retain_warm_pages=True,
                     history_batch_pages=n,
                     emit=lambda kind, **e: moves.append(e) if kind == "cache_move" else None)
        kv.warm_host(live)
        if dispatch:
            kv.transfers.start_dispatch()
        try:
            sources, nodes = {}, {}
            for i in range(width):
                r = request(i)
                require(kv.ensure(r, depth), "Failed to allocate the initial prefix")
                kv.publish(r, r.prompt_len)
                sources[i] = r.block_ids.copy()
                nodes.update((p, kv._owner[p]) for p in r.block_ids)
                kv.free_request(r)

            # The transfer stream must wait for this non-default producer.
            producer.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(producer):
                storage.copy_(expected)
                for wave in range(depth):
                    require(not kv.reclaim(total), "Reused an unfenced writeback page")
                    require(kv.pending == width, f"Missing leaves in eviction wave {wave}")
                    drain(kv)
            require(kv.num_free == total and kv.host_free == total-live, "Writeback lease mismatch")
            for p, node in nodes.items():
                require(node.host.is_pinned(), "History page is not pinned")
                require(torch.equal(node.host.view(torch.int16), expected[:, :, p].cpu()),
                        f"Incorrect D2H bytes at original page {p}")

            # Poison the entire destination, including page zero and neighbors.
            storage.fill_(-123)
            torch.cuda.current_stream().synchronize()
            waiting = [request(i) for i in reversed(range(width))]
            for r in waiting:
                require(kv.acquire(r) is None and not r.block_ids, "Unfenced prefix was published")
            require(kv.pending == live, "Missing promotion leases")
            drain(kv)
            used = set()
            for r in waiting:
                require(kv.acquire(r) == (0, depth), "Expected a full L2 hit")
                original = sources[int(r.request_id)]
                require(torch.equal(storage[:, :, r.block_ids], expected[:, :, original]),
                        f"Restored KV differs for branch {r.request_id}")
                used.update(r.block_ids)
                kv.free_request(r)
            unused = sorted(set(range(total+1)) - used)
            require(len(used) == live and 0 in unused and (storage[:, :, unused] == -123).all().item(),
                    "Null page, neighbor, or destination ownership was corrupted")
            stats = kv.stats()
            require(not kv.pending and not stats["kv_io"] and not stats["kv_refs"], "Leaked lease")
            require(Counter(e["direction"] for e in moves) == {"L1->L2": live, "L2->L1": live}
                    and all(e["bytes"] == kv.page_bytes for e in moves), "Missing physical copy")
            expected_tasks = depth * ceil(width/n) + width * ceil(depth/n)
            require(stats["kv_history_copy_pages"] == 2*live and
                    stats["kv_history_copy_tasks"] == expected_tasks, "Unexpected task count")
            return dict(batch_pages=n, async_history=dispatch, pages_per_direction=live,
                        tasks=expected_tasks, page_bytes=kv.page_bytes,
                        checked_bytes=2*live*kv.page_bytes, untouched_pages=len(unused))
        finally:
            kv.transfers.close_dispatch()
            torch.cuda.synchronize()
            kv.retire_after_sync()

    checks = [replay(n, dispatch) for dispatch in (False, True) for n in (1, batch_pages)]
    return dict(gpu=torch.cuda.get_device_name(), checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-pages", "--history-batch-pages", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.batch_pages)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report))
