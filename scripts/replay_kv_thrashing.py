"""Reproduce the four-request example in docs/PD_V2_2.md with Python only.

Exercise the single-device scheduler, with an optional check before resuming
the one evicted request. No model, PD transport, or wall-clock measurement.
"""
from __future__ import annotations

import ast
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace


def load_scheduler():
    # Load the original definitions without importing torch or starting a server.
    source = Path(__file__).resolve().parents[1] / "serve.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    names = {"Request", "SamplingParams", "ScheduledRequest", "KVCacheManager", "Scheduler"}
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name in names]
    scope = dict(dataclass=dataclass, OrderedDict=OrderedDict, deque=deque, __name__=__name__)
    exec(compile(tree, str(source), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


def defer_resume(scheduler, window):
    if not window or not scheduler.waiting or not scheduler.waiting[0].output_ids:
        return False
    # In this trace only X can be waiting for recovery. Its private, partial
    # page must be rebuilt. The last sampled token has no KV yet.
    x = scheduler.waiting[0]
    size = scheduler.cfg.block_size
    assert len(scheduler.waiting) == 1 and x.request_id == "X" and x.num_tokens < size
    needed = 1
    for req in [*scheduler.running, x]:
        valid = x.num_tokens - 1 if req is x else req.num_computed_tokens
        allocated = 1 if req is x else len(req.block_ids)
        steps = min(window, req.params.max_tokens - len(req.output_ids))
        needed += max(0, (valid + steps + size - 1) // size - allocated)
    return scheduler.kv.num_free < needed


def replay(engine, pages, c_length, window):
    cfg = SimpleNamespace(max_num_batched_tokens=1024, max_num_seqs=32, block_size=256)
    kv = engine.KVCacheManager(pages + 1, cfg.block_size, enable_caching=True)
    scheduler = engine.Scheduler(cfg, kv)
    requests = []
    lengths = [(256, 8), (64, 2), (c_length, 11), (128, 10)]
    for i, (key, (prompt, output)) in enumerate(zip("ABCX", lengths), 1):
        params = engine.SamplingParams(max_tokens=output, ignore_eos=True)
        req = engine.Request(key, [i] * prompt, params)
        scheduler.add(req)
        requests.append(req)

    evictions, resumes, x_outputs = [], [], []
    step = 0
    while scheduler.has_work():
        step += 1
        assert step < 50, "Replay stalled"
        before = list(scheduler.running)
        # Keep X out of this step's admission phase if the batch would overflow.
        held = scheduler.waiting.popleft() if defer_resume(scheduler, window) else None
        batch = scheduler.schedule()
        if held is not None:
            scheduler.waiting.appendleft(held)
        for req in before:
            if req in scheduler.waiting:
                assert req.request_id == "X"
                evictions.append(step)
        for item in batch:
            req = item.req
            if req not in before and req.output_ids:
                resumes.append(step)
            if item.completes_prompt:
                req.token_ids.append(9)
                if req.request_id == "X":
                    x_outputs.append(step)
                if len(req.output_ids) == req.params.max_tokens:
                    scheduler.finish(req, "length")
        assert kv.num_free + sum(count > 0 for count in kv.ref_cnt) == pages
    assert kv.num_free == pages
    assert all(len(r.output_ids) == r.params.max_tokens for r in requests)
    gap = max(b - a for a, b in zip(x_outputs, x_outputs[1:]))
    print(f"{pages=} {c_length=} Q={window} {evictions=} {resumes=} max_gap_steps={gap} steps={step}")


if __name__ == "__main__":
    engine = load_scheduler()
    for pages, c_length in [(4, 252), (4, 220), (5, 252)]:
        for window in (0, 16):
            replay(engine, pages, c_length, window)
