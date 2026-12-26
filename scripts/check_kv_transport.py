"""Bit-exact 0-to-1 NCCL KV page handoff with Torch and fused gather/scatter.

CUDA_VISIBLE_DEVICES=0,1 python scripts/check_kv_transport.py --output artifacts/kv_transport.json
"""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import random
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


LAYERS, POOL, PAGE, HEADS, DIM = 28, 14, 256, 2, 128
SENTINEL = 0x5AA5
SEED = 20261202


def reference_bits(page_ids):
    """Each page contains all 65,536 bit patterns in its own cyclic order."""
    width = PAGE * HEADS * DIM
    elements = torch.arange(width, dtype=torch.int32)
    layer_kv = torch.arange(LAYERS * 2, dtype=torch.int32).reshape(LAYERS, 2, 1)
    physical = torch.tensor(page_ids, dtype=torch.int32)
    offsets = ((layer_kv * POOL + physical) * 997).unsqueeze(-1)
    return (elements + offsets).to(torch.int16).reshape(LAYERS, 2, len(page_ids), PAGE, HEADS, DIM)


def worker(rank, code, rendezvous, report_path):
    sys.path.insert(0, code)
    from pd.page_copy import LayerPageCopier
    from pd.transport import pack_pages, unpack_pages

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        with torch.inference_mode():
            if rank == 0:
                bits = reference_bits(range(POOL))
                caches = [layer.to(device).view(torch.bfloat16) for layer in bits]
                del bits
            else:
                caches = [torch.empty((2, POOL, PAGE, HEADS, DIM), device=device, dtype=torch.bfloat16)
                          for _ in range(LAYERS)]
            copier = LayerPageCopier(caches)
            rng = random.Random(SEED)
            cases = []
            dist.barrier(device_ids=[rank])
            for n in (1, 2, 4):
                # Physical positions differ across GPUs. Every destination page
                # has two sentinel neighbours; no destination pages are adjacent.
                src = rng.sample(range(1, POOL - 1, 2), n)
                dst = rng.sample(range(2, POOL - 1, 2), n)
                if rank == 1:
                    expected = reference_bits(src).to(device)
                    dst_indices = torch.tensor(dst, device=device)
                    untouched = torch.tensor(sorted(set(range(POOL)) - set(dst)), device=device)
                for gather in ("torch", "fused"):
                    for scatter in ("torch", "fused"):
                        if rank == 0:
                            wire = pack_pages(caches, src) if gather == "torch" else copier.pack(src)
                            dist.send(wire, dst=1)
                        else:
                            for cache in caches:
                                cache.view(torch.int16).fill_(SENTINEL)
                            wire = torch.empty_like(expected, dtype=torch.bfloat16)
                            dist.recv(wire, src=0)
                            wire_errors = (wire.view(torch.int16) != expected).sum().item()
                            if scatter == "torch":
                                unpack_pages(caches, dst, wire)
                            else:
                                copier.unpack(dst, wire)
                            # Integer comparison preserves NaN payloads, infinities,
                            # signed zero, subnormals and unused tails of whole pages.
                            actual = torch.stack(caches).view(torch.int16)
                            page_errors = (actual.index_select(2, dst_indices) != expected).sum().item()
                            sentinel_errors = (actual.index_select(2, untouched) != SENTINEL).sum().item()
                            cases.append(dict(pages=n, source_pages=src, destination_pages=dst,
                                gather=gather, scatter=scatter, wire_elements=expected.numel(),
                                sentinel_elements=LAYERS*2*len(untouched)*PAGE*HEADS*DIM,
                                wire_bitpattern_mismatches=wire_errors, destination_bitpattern_mismatches=page_errors,
                                sentinel_mismatches=sentinel_errors, passed=not any((wire_errors, page_errors, sentinel_errors))))
            dist.barrier(device_ids=[rank])
            if rank == 1:
                Path(report_path).write_text(json.dumps(cases), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Source root containing pd/transport.py and pd/page_copy.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = dict(passed=False, backend="nccl", direction="cuda:0 -> cuda:1", torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda, dtype="bfloat16", bitwise_dtype="int16", seed=SEED,
        layers=LAYERS, physical_pool_pages=POOL, page_size=PAGE, kv_heads=HEADS, head_dim=DIM, cases=[])
    try:
        if not dist.is_nccl_available() or torch.cuda.device_count() < 2:
            raise RuntimeError("This check requires NCCL and two visible CUDA devices")
        report["devices"] = [torch.cuda.get_device_name(i) for i in range(2)]
        report["nccl_version"] = torch.cuda.nccl.version()
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp)/"nccl_store").as_uri()
            path = Path(tmp)/"cases.json"
            mp.spawn(worker, args=(str(args.code.resolve(strict=True)), rendezvous, str(path)), nprocs=2, join=True)
            report["cases"] = json.loads(path.read_text(encoding="utf-8"))
        report["passed"] = len(report["cases"]) == 12 and all(case["passed"] for case in report["cases"])
    except Exception as exc:
        report["error"] = str(exc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "cases": len(report["cases"]),
                      "output": str(args.output), "error": report.get("error")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
