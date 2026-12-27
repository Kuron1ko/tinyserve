"""CPU-only cost of repeating a refused staging grant. No model or networking.

Run the same script against both checkouts with PYTHONPATH and cwd pointing
at the checkout under test. The fixture uses a real RadixKV with small tensors.
"""
from dataclasses import replace
import json
from pathlib import Path
import queue
from statistics import median
import sys
import time

import torch

sys.path[:0] = [str(Path.cwd() / "tests"), str(Path.cwd())]
from test_v2_deadlock import BLOCK, RadixKV, controller, enqueue, history, prompt, running


def trial():
    worker = controller("D", cpu_pages=192)
    worker.cfg = replace(worker.cfg, max_model_len=16384, efloor_blocks=2, pressure_factor=1.2)
    if hasattr(worker.cfg, "reuse_staging_refusal"):
        worker.cfg = replace(worker.cfg, reuse_staging_refusal=1)
    worker.caches = [torch.zeros(2, 97, BLOCK, 1, 1)]
    worker.kv = worker.engine.kv = RadixKV(worker.caches, role="D", namespace="test",
                                         cpu_pages=192, weighted=True, emit=worker.event)
    worker.kv.reuse_lookup_keys = True
    history(worker, 100000, 38)
    running(worker, "busy", 53)
    head = enqueue(worker, "waiting", prompt(100000, 48))
    worker.admit(time.monotonic())
    if head["req"].block_ids or head["phase"] != "waiting" or worker.kv.num_free != 5:
        raise RuntimeError("Expected the first attempt to release all provisional pins")
    worker.results = queue.Queue()
    start = time.perf_counter_ns()
    for _ in range(300):
        worker.admit(time.monotonic())
    elapsed = (time.perf_counter_ns() - start) / 1e6
    refs = sum(event["kind"] == "cache_ref" for event in worker.results.queue)
    if sum(worker.kv.ref_cnt) != 53 or head["req"].block_ids:
        raise RuntimeError("Retry leaked KV pins")
    worker.remove("busy")
    worker.admit(time.monotonic())
    if (head["phase"], len(head["req"].block_ids), head["layer"]) != ("receiving", 48, "gpu"):
        raise RuntimeError("A newly feasible grant was skipped")
    return elapsed, refs


if __name__ == "__main__":
    trial()
    rows = [trial() for _ in range(9)]
    print(json.dumps(dict(retries=300, median_ms=median(t for t, _ in rows),
                          elapsed_ms=[t for t, _ in rows], ref_events=[n for _, n in rows])))
