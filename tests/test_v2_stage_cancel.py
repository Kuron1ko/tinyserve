"""Cancel V2.1 CPU landings at controlled DMA/commit boundaries on the D worker."""
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import torch

from serve import Request, SamplingParams

if __package__:
    from .test_v2_cache import Fence
    from .test_v2_deadlock import BLOCK, controller, enqueue, history, prompt
else:  # unittest discover -s tests
    from test_v2_cache import Fence
    from test_v2_deadlock import BLOCK, controller, enqueue, history, prompt


class StageCancellationTests(unittest.TestCase):
    def setUp(self):
        self.w = w = controller("B", cpu_pages=7)
        self.job_id = "landing"
        # A separate owner holds one host slot, two shared GPU prefix pages
        # and a private tail. Cancelling the incoming suffix must spare them.
        kv = w.kv
        self.assertTrue(kv.claim_host(1))
        history(w, 100, 2)
        self.peer = Request("peer", prompt(100, 2) + [7], SamplingParams())
        self.assertEqual(kv.acquire(self.peer), (2, 0))
        self.assertTrue(kv.ensure(self.peer, 3))
        self.before_refs = kv.ref_cnt.copy()
        for i in range(kv.total + 1):
            w.caches[0][:, i].fill_(-1-i)
        self.before_data = w.caches[0].clone()

        self.job = enqueue(w, self.job_id, prompt(100, 8))
        w.admit(time.monotonic())
        self.assertEqual((self.job["layer"], self.job["phase"]), ("cpu", "receiving"))
        self.assertEqual(self.job["req"].block_ids, self.peer.block_ids[:2])
        self.assertEqual((self.job["cpu_pages"], kv.host_free), (6, 0))
        self.assertEqual(kv.num_free, 7)
        self.fences = [Fence(), Fence(), Fence()]
        w.import_stream = SimpleNamespace(record_event=iter(self.fences).__next__)
        # Use real CPU tensor copies and page tables. Only CUDA pinning and
        # the stream/fence boundary are replaced for deterministic control.
        stream = patch("torch.cuda.stream", side_effect=lambda _: nullcontext())
        stream.start()
        self.addCleanup(stream.stop)

    def receive(self, seq):
        payload = torch.full((1, 2, 3, BLOCK, 1, 1), float(seq + 1))
        meta = dict(rid=self.job_id, start=(2 + seq*3)*BLOCK, valid_tokens=3*BLOCK, seq=seq)
        empty_like = torch.empty_like
        with patch("torch.empty_like", side_effect=lambda x, **kw: empty_like(x, device="cpu")):
            self.w.receive_chunk(dict(meta=meta, payload=payload))

    def final(self):
        self.w.message(dict(kind="final", rid=self.job_id, chunks=2, first_token=77))

    def cancel(self):
        self.w.message(dict(kind="cancel", rid=self.job_id))

    def stage(self):
        for seq in range(2):
            self.receive(seq)
            self.fences[seq].ready = True
        self.final()
        self.w.poll_imports()
        self.assertEqual(self.job["phase"], "staged")
        self.assertEqual(list(self.w.staged), [self.job_id])

    def verify_released(self, suffix=()):
        w, job, kv = self.w, self.job, self.w.kv
        # Late final, repeated cancel and subsequent polls must be harmless.
        self.final()
        self.cancel()
        w.poll_imports()
        w.copies(time.monotonic())
        w.admit(time.monotonic())
        self.assertFalse(w.jobs or w.waiting or w.staged or w.decoding or w.imports)
        self.assertFalse(job["committed"] or job["pending_imports"] or job["pending_copy"])
        self.assertFalse(job["staging"] or job["req"].block_ids)
        self.assertEqual((job["cpu_pages"], job["occupancy"]), (0, 0))
        self.assertEqual((kv.host_free, kv.num_free, kv.pending), (6, 7, 0))
        self.assertEqual(kv.ref_cnt, self.before_refs)
        for page in set(range(kv.total + 1)) - set(suffix):
            self.assertTrue(torch.equal(w.caches[0][:, page], self.before_data[:, page]))

        events = [e for e in w.results.queue if e.get("rid") == self.job_id]
        self.assertFalse(any(e["kind"] in ("token", "error") or e.get("state") == "commit" for e in events))
        self.assertFalse(any(m["kind"] == "commit_ack" for m in w.outgoing.queue))
        self.assertEqual([e["delta"] for e in events if e["kind"] == "stage_pages"], [6, -6])
        self.assertEqual([e["delta"] for e in events if e["kind"] == "occupancy"],
                         [6, -6] if suffix else [])
        balance = Counter()
        for event in events:
            if event["kind"] == "cache_ref":
                key = (event["page"], event["version"])
                balance[key] += -1 if event["action"] == "release" else 1
        self.assertEqual(len(balance), 2 + len(suffix))
        self.assertFalse(any(balance.values()))

        # Exercise actual reuse, not just the scheduler's available counters.
        fresh = Request("fresh", prompt(5000, 7), SamplingParams())
        self.assertTrue(kv.ensure(fresh, 7))
        self.assertEqual(set(fresh.block_ids), set(range(1, kv.total+1)) - set(self.peer.block_ids))
        self.assertTrue(kv.claim_host(6))
        kv.release_host(7)
        kv.free_request(fresh)
        kv.free_request(self.peer)
        self.assertEqual((kv.host_free, kv.available, sum(kv.ref_cnt)), (7, 10, 0))

    def test_cancel_receiving_waits_for_every_pending_import(self):
        self.receive(0)
        self.receive(1)
        self.cancel()
        self.final()
        self.fences[0].ready = True
        self.w.poll_imports()
        self.assertEqual(self.job["pending_imports"], 1)
        self.assertEqual((self.w.kv.host_free, len(self.job["staging"])), (0, 2))
        self.assertEqual([self.w.kv.ref_cnt[p] for p in self.peer.block_ids], [2, 2, 1])
        self.fences[1].ready = True
        self.w.poll_imports()
        self.verify_released()

    def test_cancel_partial_receive_releases_unused_reservations(self):
        self.receive(0)
        self.fences[0].ready = True
        self.w.poll_imports()
        self.assertEqual(self.job["received_tokens"], 5*BLOCK)
        self.cancel()
        self.assertNotIn(self.job_id, self.w.jobs)
        # A later announced payload may still drain from the ordered wire.
        self.receive(1)
        self.verify_released()

    def test_cancel_before_promotion_never_allocates_destination(self):
        self.stage()
        self.cancel()
        self.assertFalse(self.w.staged)
        self.verify_released()

    def test_cancel_during_promotion_preserves_both_ends_until_fence(self):
        self.stage()
        self.w.admit(time.monotonic())
        self.assertEqual(self.job["phase"], "promoting")
        suffix = self.job["req"].block_ids[2:]
        self.assertEqual(len(suffix), 6)
        for i, page in enumerate(suffix):
            self.assertTrue(torch.all(self.w.caches[0][:, page] == 1 + i//3))
        self.cancel()
        self.w.copies(time.monotonic())
        self.assertEqual((self.w.kv.host_free, self.w.kv.num_free), (0, 1))
        self.assertEqual((len(self.job["staging"]), self.job["occupancy"]), (2, 6))
        self.assertTrue(all(self.w.kv.ref_cnt[p] == 1 for p in suffix))
        self.fences[2].ready = True
        self.w.copies(time.monotonic())
        self.verify_released(suffix)

    def test_cancel_after_dma_before_controller_commit(self):
        self.stage()
        self.w.admit(time.monotonic())
        suffix = self.job["req"].block_ids[2:]
        self.fences[2].ready = True
        self.cancel()
        self.assertEqual((self.w.kv.host_free, self.w.kv.num_free), (0, 1))
        self.w.copies(time.monotonic())
        self.verify_released(suffix)


if __name__ == "__main__":
    unittest.main()
