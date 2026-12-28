"""Run V2 scheduling and lease transitions with real CPU pages, without a model."""
from collections import deque
from contextlib import nullcontext
from dataclasses import replace
import queue
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from pd.config import PDConfig
from pd.v2_cache import RadixKV
from pd.v2_storage import Done
from pd.v2_workers import V2Decode, V2Prefill
from serve import Request, SamplingParams


BLOCK = 256


def prompt(start, pages):
    return list(range(start, start + pages * BLOCK))


def controller(variant, cls=V2Decode, *, cpu_pages=50):
    # Only bypass model, IPC and CUDA stream startup. Scheduling, memory
    # allocation, history eviction, and metadata handling are production code.
    worker = cls.__new__(cls)
    worker.cfg = PDConfig(model="cpu", variant=variant, max_model_len=16*BLOCK,
                          headroom_tokens=0, efloor_blocks=0, prefetch_k=0, cpu_pages=cpu_pages)
    worker.profile = None
    worker.role = "D" if cls is V2Decode else "P"
    worker.device = torch.device("cpu")
    worker.caches = [torch.zeros(2, 11, BLOCK, 1, 1)]
    worker.results, worker.outgoing = queue.Queue(), queue.Queue()
    worker.kv = RadixKV(worker.caches, role=worker.role, namespace="regression",
                        cpu_pages=cpu_pages, emit=worker.event)
    worker.page_bytes, worker.block = worker.kv.page_bytes, BLOCK
    worker.engine = SimpleNamespace(kv=worker.kv, stop_ids=set())
    worker.jobs, worker.waiting = {}, deque()
    if cls is V2Decode:
        worker.new_policy()
        worker.imports = deque()
        worker.inflight, worker.decoding, worker.retracted = [], [], []
        worker.staged, worker.rebuilding = deque(), {}
        worker.import_stream = SimpleNamespace(record_event=Done)
        worker.page_copier = None
    else:
        worker.pending = {}
        worker.rechecks = {}
        worker.paused = False
    return worker


def enqueue(w, rid, ids, max_tokens=8):
    w.request(dict(rid=rid, ids=ids, deadline=time.monotonic()+60, session=rid, cached_tokens=0,
                   params=dict(temperature=0, ignore_eos=True, max_tokens=max_tokens)))
    return w.jobs[rid]


def running(w, rid, pages):
    job = enqueue(w, rid, prompt(5000, pages))
    req = job["req"]
    w.waiting.remove(rid)
    w.decoding.append(rid)
    job.update(phase="active", committed=True, entered=True, needs_import_wait=False)
    if not w.kv.ensure(req, pages):
        raise AssertionError("Failed to allocate fixture")
    req.num_computed_tokens = req.prompt_len
    req.token_ids.append(123)
    return req


def history(w, start, pages):
    req = Request("history", prompt(start, pages), SamplingParams())
    w.kv.acquire(req)
    if not w.kv.ensure(req, pages):
        raise AssertionError("Failed to allocate history")
    w.kv.publish(req, req.prompt_len)
    w.kv.free_request(req)


class V2DeadlockTests(unittest.TestCase):
    def test_guard_limits_only_speculation_for_first_staged_suffix(self):
        w = controller("B")
        for invalid in (2, -1, True, .5):
            with self.assertRaisesRegex(ValueError, "prefetch_guard"):
                replace(w.cfg, prefetch_guard=invalid)
        history(w, 100, 2)
        # Complete each leaf writeback before its parent becomes eligible.
        for _ in range(2):
            w.kv.reclaim(10)
            w.kv.poll()
        self.assertEqual(w.kv.num_free, 10)
        w.cfg = replace(w.cfg, efloor_blocks=1)
        a = enqueue(w, "staged", prompt(5000, 9))
        w.waiting.remove("staged")
        a["phase"] = "staged"
        w.staged.append("staged")
        self.assertTrue(w.kv.ensure(a["req"], 2))
        queued = enqueue(w, "queued", prompt(100, 2))["req"]
        self.assertEqual(w.prefetch_reserved(), 1)
        w.cfg = replace(w.cfg, prefetch_guard=1)
        self.assertEqual(w.prefetch_reserved(), 1 + (9 - 2))
        self.assertEqual(w.kv.prefetch([queued], 1, reserved=w.prefetch_reserved()), 0)
        self.assertEqual((w.kv.num_free, sum(w.kv.ref_cnt)), (8, 2))
        w.staged.clear()
        self.assertEqual(w.prefetch_reserved(), 1)
        self.assertEqual(w.kv.prefetch([queued], 1, reserved=w.prefetch_reserved()), 2)

    def test_guard_counts_missing_restore_pages_after_relock_without_extra_pins(self):
        w = controller("C")
        w.cfg = replace(w.cfg, prefetch_guard=1, efloor_blocks=1)
        history(w, 100, 2)
        running(w, "busy", 6)
        job = enqueue(w, "paused", prompt(100, 5))
        job["req"].num_computed_tokens = 5 * BLOCK
        job["req"].token_ids.append(123)
        w.waiting.remove("paused")
        job["phase"] = "paused"
        w.retracted.append("paused")
        w.admit(time.monotonic())
        self.assertEqual(w.prefetch_reserved(), 1 + (6 - 2))
        self.assertEqual(sum(w.kv.ref_cnt), 6)
        self.assertEqual(job["req"].block_ids, [])
        w.retracted.clear()
        self.assertEqual(w.prefetch_reserved(), 1)

    def test_cpu_guard_refusal_refreshes_lru_without_repinning(self):
        for variant in ("B", "C1", "C", "D"):
            with self.subTest(variant=variant):
                w = controller(variant)
                w.cfg = replace(w.cfg, reuse_staging_refusal=1)
                history(w, 100, 4)
                running(w, "busy", 4)
                job = enqueue(w, "head", prompt(100, 7))
                before = w.kv.ref_cnt.copy()
                now = time.monotonic()
                with patch.object(w.kv, "_clock", return_value=now) as clock:
                    w.admit(now)
                    pages = [e["page"] for e in w.results.queue if e.get("rid") == "head"
                             and e["kind"] == "cache_ref" and e["action"] == "hit"]
                    self.assertEqual(len(set(pages)), 4)
                    for tick in (now + 1, now + 2, now + 3):
                        clock.return_value = tick
                        w.admit(tick)
                        self.assertEqual([w.kv._owner[p].used for p in pages], [tick] * 4)
                        self.assertEqual(w.kv.ref_cnt, before)
                        self.assertFalse(job["req"].block_ids)
                        self.assertEqual(list(w.waiting), ["head"])
                events = [e for e in w.results.queue if e.get("rid") == "head"]
                self.assertEqual([e["action"] for e in events if e["kind"] == "cache_ref"],
                                 ["hit"] * 4 + ["release"] * 4)
                self.assertFalse(any(e["kind"] in ("cache_lookup", "stage_pages") for e in events))
                self.assertEqual(w.kv.host_free, 50)

    def test_cpu_guard_rechecks_after_unpinned_competitor_is_cancelled(self):
        w = controller("B")
        w.cfg = replace(w.cfg, reuse_staging_refusal=1)
        w.cfg = replace(w.cfg, pressure_factor=2.0)
        history(w, 100, 4)
        # This CPU landing has no prefix, so cancelling it changes contention
        # without releasing any GPU references or moving any cache entries.
        other = enqueue(w, "other", prompt(5000, 7))
        w.admit(time.monotonic())
        self.assertEqual(w.outgoing.get_nowait()["layer"], "cpu")
        self.assertFalse(other["req"].block_ids)
        job = enqueue(w, "head", prompt(100, 7))
        for _ in range(2):
            w.admit(time.monotonic())
        self.assertEqual(list(w.waiting), ["head"])
        self.assertEqual(w.kv.host_free, 43)
        w.message(dict(kind="cancel", rid="other"))
        w.admit(time.monotonic())
        grant = w.outgoing.get_nowait()
        self.assertEqual((grant["rid"], grant["layer"], grant["matched"]), ("head", "cpu", 4 * BLOCK))
        self.assertEqual(len(job["req"].block_ids), 4)
        self.assertEqual(w.kv.host_free, 47)
        self.assertFalse(w.waiting)

    def test_cpu_guard_rechecks_gpu_placement_while_still_contested(self):
        w = controller("B")
        w.cfg = replace(w.cfg, reuse_staging_refusal=1)
        history(w, 100, 4)
        running(w, "stay", 1)
        running(w, "leave", 3)
        job = enqueue(w, "head", prompt(100, 7))
        for _ in range(2):
            w.admit(time.monotonic())
        self.assertEqual(list(w.waiting), ["head"])
        # Free capacity after locking the prefix rises from 2 to 5, crossing
        # the GPU placement threshold (1.5 * 3) despite another active job.
        w.remove("leave")
        w.admit(time.monotonic())
        grant = w.outgoing.get_nowait()
        self.assertEqual((grant["rid"], grant["layer"], grant["matched"]), ("head", "gpu", 4 * BLOCK))
        self.assertEqual(len(job["req"].block_ids), 7)
        self.assertEqual(sum(w.kv.ref_cnt), 8)
        self.assertEqual(w.kv.host_free, 50)
        self.assertFalse(w.waiting)
        lookups = [e for e in w.results.queue if e.get("rid") == "head" and e["kind"] == "cache_lookup"]
        self.assertEqual([(e["l1_pages"], e["l2_pages"]) for e in lookups], [(4, 0)])

    def test_impossible_cpu_grant_fails_and_unblocks_fifo(self):
        w = controller("B", cpu_pages=4)
        # Even an idle GPU has F=10 <= 1.5*9. No amount of waiting can
        # make a nine-page CPU landing fit in this four-page host pool.
        enqueue(w, "impossible", prompt(100, 9))
        other = enqueue(w, "small", prompt(5000, 3))
        w.admit(time.monotonic())
        self.assertNotIn("impossible", w.jobs)
        self.assertFalse(w.waiting)
        self.assertEqual((other["phase"], other["layer"]), ("receiving", "gpu"))
        errors = [(e["rid"], e["error"]) for e in w.results.queue if e["kind"] == "error"]
        self.assertEqual(errors, [("impossible", "staging_too_large")])
        w.remove("small")
        self.assertEqual(w.kv.num_free, w.kv.total)
        self.assertEqual(w.kv.host_free, 4)

    def test_temporary_cpu_shortage_retries_on_gpu_after_pressure_drops(self):
        w = controller("B", cpu_pages=4)
        running(w, "active", 5)
        other = enqueue(w, "retry", prompt(100, 6))
        w.admit(time.monotonic())
        self.assertEqual(list(w.waiting), ["retry"])
        self.assertFalse(any(e["kind"] == "error" for e in w.results.queue))
        w.remove("active")
        w.admit(time.monotonic())
        self.assertEqual((other["phase"], other["layer"]), ("receiving", "gpu"))
        w.remove("retry")
        self.assertEqual(sum(w.kv.ref_cnt), 0)

    def test_ungranted_lookup_yields_to_active_expansion(self):
        w = controller("B0")
        history(w, 100, 2)
        req = running(w, "active", 8)
        other = enqueue(w, "waiting", prompt(100, 3))
        w.admit(time.monotonic())
        self.assertEqual(list(w.waiting), ["waiting"])
        self.assertFalse(other["req"].block_ids)
        self.assertEqual(w.kv.available, 2)
        # The first eviction may enqueue a writeback. It must make progress
        # without a timeout or the waiting request giving up.
        for _ in range(4):
            w.kv.poll()
            if w.expand():
                break
        self.assertEqual(len(req.block_ids), 9)
        self.assertFalse(w.decision)
        w.remove("active")
        for _ in range(4):
            w.kv.poll()
            w.admit(time.monotonic())
            if not w.waiting:
                break
        self.assertFalse(w.waiting)
        self.assertEqual(other["phase"], "receiving")
        self.assertEqual(sum(e["kind"] == "cache_lookup" and e["rid"] == "waiting"
                             for e in w.results.queue), 1)
        w.remove("waiting")
        self.assertEqual(sum(w.kv.ref_cnt), 0)

    def test_hidden_cpu_hit_yields_before_two_concurrent_expansions(self):
        w = controller("B0")
        history(w, 100, 1)
        self.assertFalse(w.kv.reclaim(10))
        w.kv.poll()
        self.assertEqual(w.kv.num_free, 10)
        a = running(w, "a", 7)
        b = running(w, "b", 1)
        pending = enqueue(w, "waiting", prompt(100, 3))
        w.admit(time.monotonic())
        self.assertFalse(pending["req"].block_ids)
        self.assertEqual(sum(w.kv.ref_cnt), 9)
        self.assertEqual(w.kv.pending, 1)
        # D polls DMA, then checks expansion before it retries admission.
        # The page is ready but its provisional hit is still a hidden pin.
        w.kv.poll()
        self.assertEqual(w.kv.num_free, 1)
        self.assertTrue(w.expand())
        self.assertEqual((len(a.block_ids), len(b.block_ids)), (8, 2))
        self.assertFalse(w.decision)
        for rid in ("a", "b", "waiting"):
            w.remove(rid)
        self.assertEqual(sum(w.kv.ref_cnt), 0)
        self.assertEqual(w.kv.num_free, 10)

    def test_recovery_drops_hidden_pins_but_waits_for_inflight_copy(self):
        w = controller("C")
        w.cfg = replace(w.cfg, prefetch_guard=1)
        history(w, 100, 1)
        w.kv.reclaim(10)
        w.kv.poll()
        enqueue(w, "waiting", prompt(100, 3))
        w.admit(time.monotonic())
        self.assertEqual((sum(w.kv.ref_cnt), w.kv.pending), (1, 1))
        resume = enqueue(w, "paused", prompt(5000, 9))
        resume["req"].num_computed_tokens = 9*BLOCK
        resume["req"].token_ids.append(999)
        resume["snapshot"] = [dict(handle=None, refs=1, owned=False) for _ in range(9)]
        resume["phase"] = "paused"
        w.waiting.remove("paused")
        w.retracted.append("paused")
        w.admit(time.monotonic())
        self.assertEqual((sum(w.kv.ref_cnt), w.kv.pending, w.kv.num_free), (0, 1, 9))
        self.assertEqual(resume["phase"], "paused")
        self.assertEqual(w.prefetch_reserved(), 10)
        w.kv.poll()
        w.admit(time.monotonic())
        self.assertEqual(resume["phase"], "receiving")
        self.assertEqual(w.prefetch_reserved(), 0)
        self.assertEqual(len(resume["req"].block_ids), 10)
        self.assertEqual(w.outgoing.get_nowait()["kind"], "rebuild")
        self.assertEqual(list(w.waiting), ["waiting"])
        w.remove("paused")
        w.remove("waiting")
        self.assertEqual(sum(w.kv.ref_cnt), 0)

    def test_two_cpu_suffixes_do_not_pin_each_others_promotion_space(self):
        w = controller("C")
        history(w, 100, 4)
        history(w, 2000, 4)
        a = enqueue(w, "a", prompt(100, 9), max_tokens=1)
        b = enqueue(w, "b", prompt(2000, 9), max_tokens=1)
        w.admit(time.monotonic())
        self.assertEqual(a["cpu_pages"], 5)
        self.assertEqual(len(a["req"].block_ids), 4)
        self.assertFalse(b["req"].block_ids)
        self.assertEqual(list(w.waiting), ["b"])
        # Finish the D2H receive synthetically, then run the real promotion
        # and commit. Only the stream context is a CPU stand-in.
        a.update(staging=[(4, torch.zeros(1, 2, 5, BLOCK, 1, 1))],
                 received_tokens=9*BLOCK, received_chunks=1, final=dict(chunks=1, first_token=5))
        w.maybe_commit(a)
        with patch("torch.cuda.stream", side_effect=lambda _: nullcontext()):
            for _ in range(12):
                w.kv.poll()
                w.copies(time.monotonic())
                w.admit(time.monotonic())
                if "a" not in w.jobs and not w.waiting:
                    break
        self.assertNotIn("a", w.jobs)
        self.assertEqual(b["phase"], "receiving")
        self.assertFalse(w.staged)
        w.remove("b")
        self.assertEqual(w.kv.stats()["kv_host_claimed"], 0)
        self.assertEqual(sum(w.kv.ref_cnt), 0)

    def test_rebuild_capacity_failure_reaches_original_request(self):
        d, p = controller("B0"), controller("B0", V2Prefill)
        job = enqueue(d, "original", prompt(50, 4))
        d.waiting.clear()
        job["req"].num_computed_tokens = 4*BLOCK
        job["req"].token_ids.append(123)
        job["snapshot"] = [dict(handle=None, refs=1, owned=False) for _ in range(4)]
        job["phase"] = "paused"
        d.retracted.append("original")
        d.recover("original")
        rebuild = d.outgoing.get_nowait()
        self.assertEqual(rebuild["kind"], "rebuild")
        self.assertEqual(rebuild["ids"], prompt(50, 4))
        # P is waiting for an ordinary grant. D cannot grant it while
        # recovery is pending. Neither side may wait for the other to time out.
        p.jobs["other"] = dict(req=Request("other", prompt(2000, 7), SamplingParams()),
                               committed=False, pending_sends=0, reservation=False, final_sent=False)
        p.waiting.append(rebuild)
        p.admit()
        self.assertFalse(p.waiting)
        self.assertFalse(p.pending)
        while not p.outgoing.empty():
            d.message(p.outgoing.get_nowait())
        errors = [(e["rid"], e["error"]) for e in d.results.queue if e["kind"] == "error"]
        self.assertEqual(errors, [("original", "insufficient_prefill_rebuild_capacity")])
        self.assertFalse(d.jobs or d.retracted or d.rebuilding)
        self.assertEqual(d.kv.num_free, d.kv.total)

    def test_rebuild_commit_skips_the_new_prefill_sample(self):
        d = controller("C")
        job = enqueue(d, "original", prompt(50, 4))
        d.waiting.clear()
        req = job["req"]
        # Original request has already delivered two tokens. Only the older
        # one has KV. A rebuild must leave the newest one for the next decode.
        req.token_ids.extend([123, 456])
        req.num_computed_tokens = req.prompt_len + 1
        job.update(phase="paused", committed=True, entered=True,
                   snapshot=[dict(handle=None, refs=1, owned=False) for _ in range(5)])
        d.retracted.append("original")
        d.stall("pause", "original")
        d.recover("original")
        rebuild = d.outgoing.get_nowait()
        self.assertEqual(rebuild["ids"], req.token_ids[:-1])
        d.message(dict(kind="final", rid=rebuild["rid"], first_token=999, chunks=1))
        self.assertFalse(d.decoding)
        # Simulate the already-announced transport completing after final.
        meta = dict(rid=rebuild["rid"], start=0, seq=0, valid_tokens=req.num_computed_tokens)
        with patch("torch.cuda.stream", side_effect=lambda _: nullcontext()):
            d.receive_chunk(dict(meta=meta, payload=torch.zeros(1, 2, 5, BLOCK, 1, 1)))
        d.poll_imports()
        self.assertFalse(d.retracted or d.rebuilding)
        self.assertEqual(d.decoding, ["original"])
        self.assertEqual(req.output_ids, [123, 456])
        self.assertFalse(any(e["kind"] == "token" for e in d.results.queue))
        d.executor = SimpleNamespace(submit=lambda *_: None, error=None)
        d.submit()
        self.assertEqual(d.inflight[0].num_computed, req.prompt_len + 1)
        d.decode_result = dict(done=Done(), tokens=[789])
        d.poll_decode()
        self.assertEqual(req.output_ids, [123, 456, 789])
        self.assertEqual([e["stall_event"] for e in d.results.queue if e["kind"] == "stall"],
                         ["pause", "resume", "progress"])
        d.remove("original")
        self.assertEqual(sum(d.kv.ref_cnt), 0)

    def test_snapshot_fence_then_resume_consumes_only_the_pending_token(self):
        w = controller("B0")
        a = running(w, "a", 6)
        running(w, "b", 4)
        for i, page in enumerate(a.block_ids):
            w.caches[0][:, page].fill_(i + 1)
        fence = SimpleNamespace(query=lambda: False)
        cpu = w.kv.transfers
        w.transfers = SimpleNamespace(
            host_page=cpu.host_page, stream=SimpleNamespace(record_event=lambda: fence),
            copy=lambda page, handle, to_host, stream=None: cpu.copy(page, handle, to_host=to_host))
        self.assertTrue(w.preempt(1, {"b": 1}))
        w.finish_preempt()
        self.assertEqual(w.kv.num_free, 0)
        self.assertEqual(w.decoding, ["b"])
        self.assertFalse(w.retracted)
        fence.query = lambda: True
        w.finish_preempt()
        self.assertEqual(w.kv.num_free, 6)
        self.assertEqual(w.retracted, ["a"])
        w.recover("a")
        self.assertEqual(w.jobs["a"]["phase"], "paused")
        self.assertFalse(a.block_ids)
        w.remove("b")
        w.caches[0].zero_()
        w.admit(time.monotonic())
        w.copies(time.monotonic())
        self.assertEqual(w.decoding, ["a"])
        self.assertFalse(w.retracted)
        self.assertEqual(a.output_ids, [123])
        for i, page in enumerate(a.block_ids[:6]):
            self.assertTrue(torch.all(w.caches[0][:, page] == i+1))
        self.assertEqual(w.kv.stats()["kv_host_claimed"], 0)
        w.executor = SimpleNamespace(submit=lambda *_: None, error=None)
        w.submit()
        self.assertEqual(len(w.inflight), 1)
        self.assertEqual(w.inflight[0].num_computed, a.prompt_len)
        w.decode_result = dict(done=Done(), tokens=[456])
        w.poll_decode()
        self.assertEqual(a.output_ids, [123, 456])
        self.assertEqual([(e["index"], e["token_id"]) for e in w.results.queue
                          if e["kind"] == "token"], [(1, 456)])
        w.remove("a")
        self.assertEqual(sum(w.kv.ref_cnt), 0)


if __name__ == "__main__":
    unittest.main()
