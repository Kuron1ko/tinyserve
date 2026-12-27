"""D-only recovery after a failed relock of an actively shared prefix."""
from copy import deepcopy
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

if __package__:
    from .test_v2_cache import Fence
    from .test_v2_deadlock import BLOCK, controller, enqueue, prompt, running
else:
    from test_v2_cache import Fence
    from test_v2_deadlock import BLOCK, controller, enqueue, prompt, running


def paused(w, rid, since):
    job = enqueue(w, rid, prompt(5000, 2))
    req = job["req"]
    assert w.kv.acquire(req, session=rid) == (2, 0)
    req.num_computed_tokens = 2 * BLOCK
    req.token_ids.append(123)
    w.kv.free_request(req, discard=True)
    w.waiting.remove(rid)
    job.update(phase="paused", committed=True, entered=True,
               snapshot=[dict(handle=None, refs=1, owned=False) for _ in range(2)])
    w.retracted.append(rid)
    w.stalls.pause(rid, since)
    return req


def fixture(variant="C"):
    w = controller(variant)
    w.cfg = replace(w.cfg, prefetch_guard=1)
    owner = running(w, "owner", 2)
    w.kv.publish(owner, owner.prompt_len)
    running(w, "busy", 8)
    return w, paused(w, "paused", time.monotonic())


class RestoreRetryTests(unittest.TestCase):
    def test_failed_relock_skips_redundant_pins_until_pages_are_released(self):
        for variant in ("B", "C1", "C", "D"):
            with self.subTest(variant=variant):
                w, req = fixture(variant)
                kv = w.kv
                with patch.object(kv, "relock", wraps=kv.relock) as relock:
                    w.admit(time.monotonic())
                    self.assertEqual(relock.call_count, 1)
                    self.assertFalse(req.block_ids)
                    before = kv.admission_epoch, kv.ref_cnt.copy(), deepcopy(kv._sessions)
                    lru = [node.used for node in kv._owner if node]
                    for _ in range(4):
                        w.admit(time.monotonic())
                        self.assertEqual(w.deferred_restore, ("paused", 1))
                        self.assertEqual(w.prefetch_reserved(), 1)
                    self.assertEqual(relock.call_count, 1)
                    self.assertEqual((kv.admission_epoch, kv.ref_cnt, kv._sessions), before)
                    self.assertEqual([node.used for node in kv._owner if node], lru)
                    w.remove("busy")
                    w.admit(time.monotonic())
                    self.assertEqual(relock.call_count, 2)
                    w.copies(time.monotonic())
                self.assertEqual(w.decoding[0], "paused")
                self.assertEqual(len(req.block_ids), 3)
                self.assertEqual(req.output_ids, [123])
                event, = [e for e in w.results.queue if e["kind"] == "recover"]
                self.assertEqual(event["restore_retries_skipped"], 4)
                self.assertNotIn("restore_refusal", w.jobs["paused"])

    def test_same_free_count_cannot_mask_a_lease_change_or_idle_page(self):
        w, req = fixture()
        w.admit(time.monotonic())
        # A transient reader touches the same prefix without changing free capacity.
        reader = enqueue(w, "reader", req.token_ids[:req.prompt_len])["req"]
        w.waiting.remove("reader")
        self.assertEqual(w.kv.acquire(reader), (2, 0))
        w.remove("reader")
        with patch.object(w.kv, "relock", wraps=w.kv.relock) as relock:
            w.admit(time.monotonic())
            self.assertEqual(relock.call_count, 1)
            w.remove("owner")
            self.assertEqual((w.kv.num_free, w.kv.available), (0, 2))
            for _ in range(2):
                w.admit(time.monotonic())
            self.assertEqual(relock.call_count, 3)
            self.assertNotIn("restore_refusal", w.jobs["paused"])

    def test_pending_io_or_decode_prevents_reuse(self):
        for work in ("cache", "decode", "stage", "import"):
            with self.subTest(work=work):
                w, req = fixture()
                w.admit(time.monotonic())
                if work == "cache":
                    w.kv._watch(Fence(), [], None)
                elif work == "decode":
                    w.inflight.append(object())
                elif work == "stage":
                    w.jobs["busy"]["pending_copy"] = Fence()
                else:
                    w.imports.append(object())
                with patch.object(w.kv, "relock", wraps=w.kv.relock) as relock:
                    w.recover("paused")
                    w.recover("paused")
                self.assertEqual(relock.call_count, 2)
                self.assertFalse(req.block_ids)

    def test_protected_head_and_cancellation_still_take_effect(self):
        w, req = fixture()
        now = time.monotonic()
        paused(w, "overdue", now - 4)
        w.admit(now)
        w.admit(now)
        self.assertEqual(w.deferred_restore, ("paused", 1))
        w.admit(now + 2)
        self.assertEqual(w.deferred_restore, ("overdue", 1))
        self.assertEqual(w.stalls.protected(now + 2), {"overdue"})
        w.remove("overdue")
        w.remove("paused")
        self.assertFalse(w.retracted or req.block_ids or w.stalls.protected(now + 2))
        self.assertEqual(sum(w.kv.ref_cnt), 10)

    def test_earlier_baselines_keep_their_retry_path(self):
        for variant in ("A", "B0"):
            w, _ = fixture(variant)
            with patch.object(w.kv, "relock", wraps=w.kv.relock) as relock:
                w.admit(time.monotonic())
                w.admit(time.monotonic())
            self.assertEqual(relock.call_count, 2)
