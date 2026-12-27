"""Exercise CPU staging with real tensors, events and a controllable copy fence."""
from contextlib import nullcontext
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

import torch

from pd.v2_cache import RadixKV
from pd.v2_storage import PageTransfers, Watermarks
from tests.test_v2_deadlock import BLOCK, controller, enqueue, prompt


class StageWorkerTest(unittest.TestCase):
    def fixture(self, *, variant="B", pooled=True, reuse=True, resident=0):
        w = controller(variant)
        w.cfg = replace(w.cfg, pressure_factor=20, headroom_tokens=BLOCK,
                        retain_warm_pages=int(pooled), reuse_staged_prefix=int(reuse))
        w.caches = [torch.zeros_like(w.caches[0]) for _ in range(3)]
        w.kv = w.engine.kv = RadixKV(w.caches, role="D", namespace="stage", cpu_pages=10,
                                     retain_warm_pages=pooled, emit=w.event)
        w.transfers = PageTransfers(w.caches)
        w.page_bytes = w.kv.page_bytes
        old = enqueue(w, "old", prompt(0, 2))["req"]
        w.kv.acquire(old)
        self.assertTrue(w.kv.ensure(old, 2))
        for i, page in enumerate(old.block_ids):
            for layer, cache in enumerate(w.caches):
                for slot in range(2):
                    cache[slot, page].fill_(1+100*i+10*layer+slot)
        w.kv.publish(old, 2*BLOCK)
        w.remove("old")
        for _ in range(2-resident):
            w.kv.reclaim(10-resident)
            w.kv.poll()
        self.assertEqual(w.kv.num_free, 10-resident)
        # No space for a normal history promotion under this watermark.
        w.kv.gpu = Watermarks(10, .1, 0)
        for cache in w.caches:
            for page in range(1, 11):
                if w.kv._owner[page] is None:
                    cache[:, page].fill_(-1)
        w.import_stream.record_event = lambda: self
        self.ready = True
        return w

    def query(self):
        return self.ready

    def start(self, w, ids):
        job = enqueue(w, "new", ids)
        w.admit(time.monotonic())
        grant = w.outgoing.get_nowait()
        self.assertEqual((grant["kind"], grant["layer"]), ("grant", "cpu"))
        return job, grant["matched"]

    def check_prefix(self, w, req):
        for i, page in enumerate(req.block_ids[:2]):
            for layer, cache in enumerate(w.caches):
                for slot in range(2):
                    self.assertTrue(torch.all(cache[slot, page] == 1+100*i+10*layer+slot))

    def assert_free(self, w):
        self.assertFalse(w.kv._stage_prefix_pins)
        self.assertEqual(w.kv.stats()["kv_host_claimed"], 0)
        self.assertFalse(w.jobs)
        self.assertEqual(sum(w.kv.ref_cnt), 0)

    def test_mixed_residency_suffix_layout_and_headroom(self):
        with patch("torch.cuda.stream", side_effect=lambda _: nullcontext()):
            for resident in (0, 1):
                w = self.fixture(resident=resident)
                job, matched = self.start(w, prompt(0, 4)[:-5])
                self.assertEqual((matched, len(job["stage_prefix"])), (2*BLOCK, 2-resident))
                self.assertEqual(w.kv.stats()["kv_host_claimed"], 2)
                wire = torch.arange(3*2*2*BLOCK, dtype=torch.float32).view(3, 2, 2, BLOCK, 1, 1)
                w.receive_chunk(dict(meta=dict(rid="new", start=matched, valid_tokens=2*BLOCK-5, seq=0),
                                     payload=wire.clone()))
                w.message(dict(kind="final", rid="new", chunks=1, first_token=5))
                self.assertFalse(w.staged)
                w.poll_imports()
                w.admit(time.monotonic())
                w.copies(time.monotonic())
                self.assertTrue(job["committed"])
                req = job["req"]
                self.assertEqual(len(req.block_ids), 5)
                self.check_prefix(w, req)
                for i, cache in enumerate(w.caches):
                    self.assertTrue(torch.equal(cache[:, req.block_ids[2:4]], wire[i]))
                w.remove("new")
                self.assert_free(w)

    def test_full_hit_needs_final_then_fence(self):
        for pooled in (False, True):
            w = self.fixture(pooled=pooled, variant="D")
            job, matched = self.start(w, prompt(0, 2))
            self.assertEqual(matched, 2*BLOCK)
            self.assertEqual(w.kv.stats()["kv_host_claimed"], 0)
            self.assertFalse(w.staged)
            w.message(dict(kind="final", rid="new", chunks=0, first_token=5))
            self.assertEqual(list(w.staged), ["new"])
            self.ready = False
            with patch("torch.cuda.stream", side_effect=lambda _: nullcontext()):
                w.admit(time.monotonic())
            w.copies(time.monotonic())
            self.assertFalse(job["committed"])
            self.assertEqual(len(w.kv._stage_prefix_pins), 2)
            self.ready = True
            w.copies(time.monotonic())
            self.assertTrue(job["committed"])
            self.check_prefix(w, job["req"])
            w.remove("new")
            self.assert_free(w)

    def test_cancel_during_receive_or_upload(self):
        for phase in ("receiving", "uploading"):
            w = self.fixture(variant="C")
            job, matched = self.start(w, prompt(0, 3))
            self.ready = False
            with patch("torch.cuda.stream", side_effect=lambda _: nullcontext()):
                w.receive_chunk(dict(meta=dict(rid="new", start=matched, valid_tokens=BLOCK, seq=0),
                                     payload=torch.zeros(3, 2, 1, BLOCK, 1, 1)))
                if phase == "uploading":
                    self.ready = True
                    w.poll_imports()
                    w.message(dict(kind="final", rid="new", chunks=1, first_token=5))
                    self.ready = False
                    w.admit(time.monotonic())
            w.remove("new")
            self.assertEqual(len(w.kv._stage_prefix_pins), 2)
            self.assertEqual(w.kv.stats()["kv_host_claimed"], 1)
            self.ready = True
            w.poll_imports()
            w.copies(time.monotonic())
            self.assertFalse(job["committed"])
            self.assert_free(w)

    def test_failed_claim_unpins_and_can_retry(self):
        for pooled in (False, True):
            w = self.fixture(pooled=pooled)
            enqueue(w, "new", prompt(0, 3))
            with patch.object(w.kv, "claim_stage" if pooled else "claim_host", return_value=None):
                w.admit(time.monotonic())
            self.assertFalse(w.kv._stage_prefix_pins)
            self.assertTrue(w.outgoing.empty())
            w.admit(time.monotonic())
            self.assertEqual(w.outgoing.get_nowait()["matched"], 2*BLOCK)
            w.remove("new")
            self.assert_free(w)

    def test_off_preserves_original_transfer(self):
        w = self.fixture(reuse=False)
        job, matched = self.start(w, prompt(0, 3))
        self.assertEqual((matched, job["cpu_pages"]), (0, 3))
        self.assertNotIn("stage_prefix", job)
        w.remove("new")
        self.assert_free(w)


if __name__ == "__main__":
    unittest.main()
