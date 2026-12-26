"""Exercise shared-prefix preemption through the D controller on CPU tensors."""
from contextlib import nullcontext
from dataclasses import replace
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

if __package__:
    from .test_v2_cache import Fence
    from .test_v2_deadlock import BLOCK, controller, enqueue, history, prompt, running
else:  # unittest discover -s tests
    from test_v2_cache import Fence
    from test_v2_deadlock import BLOCK, controller, enqueue, history, prompt, running


class JointReclaimTests(unittest.TestCase):
    def check_reclaim(self, backed):
        w = controller("C", cpu_pages=4)
        # Leave enough scheduling time even on a busy CI host. Five physical
        # pages hold A and B's common prefix, their two tails, and C's page.
        w.cfg = replace(w.cfg, gpu_pages_d=5, decision_budget_ms=1000)
        w.rank, w.geometry = 1, "cpu"
        w.new_cache()
        kv, pool = w.kv, w.caches[0]
        if backed:
            pool.fill_(1)
            history(w, 100, 1)
            self.assertFalse(kv.reclaim(5))
            kv.poll()
            self.assertEqual(kv.stats()["kv_host_history"], 1)

        def activate(rid, tail):
            job = enqueue(w, rid, prompt(100, 2) + prompt(tail * 1000, 1))
            req = job["req"]
            if kv.acquire(req) is None:
                kv.poll()
                self.assertIsNotNone(kv.acquire(req))
            hits = len(req.block_ids)
            self.assertTrue(kv.ensure(req, 3))
            for i in range(hits, 3):
                pool[:, req.block_ids[i]].fill_((1, 2, tail)[i])
            req.num_computed_tokens = req.prompt_len
            kv.publish(req, req.prompt_len)
            req.token_ids.append(123)
            w.waiting.remove(rid)
            w.decoding.append(rid)
            job.update(phase="active", committed=True, entered=True, needs_import_wait=False)
            return req

        a, b = activate("a", 3), activate("b", 4)
        running(w, "c", 1)
        self.assertEqual(a.block_ids[:2], b.block_ids[:2])
        self.assertEqual([kv.ref_cnt[p] for p in a.block_ids], [2, 2, 1])
        pages = set(a.block_ids + b.block_ids)
        self.assertEqual(len(pages), 4)
        writes = pages - ({a.block_ids[0]} if backed else set())
        fence, copied = Fence(), []

        def copy(page, handle, *, to_host, stream=None):
            if to_host:
                copied.append(page)
            return kv.transfers.copy(page, handle, to_host=to_host)

        w.transfers = SimpleNamespace(host_page=kv.transfers.host_page, copy=copy,
                                      stream=SimpleNamespace(record_event=lambda: fence))

        def events(kind):
            return [e for e in w.results.queue if e["kind"] == kind]

        # Every singleton can cover at most two of the three missing pages
        # (one released page and one cancelled expansion).
        self.assertFalse(w.expand())
        plan, = events("preempt_plan")
        self.assertEqual((plan["path"], plan["groups"]), ("subtree", [["a", "b"]]))
        self.assertEqual((plan["deficit"], plan["cancelled_need"], plan["residual"]), (3, 2, 0))
        self.assertEqual((plan["release_pages"], plan["writeback_pages"]), (4, len(writes)))
        self.assertCountEqual(copied, writes)
        self.assertEqual(w.decoding, ["c"])
        self.assertEqual(kv.host_free, 0)
        shared = w.jobs["a"]["snapshot"][:2]
        for i, entry in enumerate(shared):
            self.assertIs(entry, w.jobs["b"]["snapshot"][i])
            self.assertEqual(entry["refs"], 2)

        w.finish_preempt()
        self.assertEqual(kv.num_free, 0)
        self.assertFalse(w.retracted or events("preempt_done"))
        fence.ready = True
        w.finish_preempt()
        done, = events("preempt_done")
        self.assertEqual(done["decision_id"], plan["decision_id"])
        self.assertEqual((done["victims"], done["recompute"]), (["a", "b"], []))
        self.assertEqual((done["release_pages"], kv.num_free), (4, 4))
        self.assertEqual((done["writeback_pages"], done["bytes"]),
                         (len(writes), len(writes) * w.page_bytes))
        self.assertTrue(all(kv.ref_cnt[p] == 0 for p in pages))
        self.assertTrue(w.expand())  # C can make progress while both siblings wait.
        w.remove("c")
        pool.zero_()

        # A restores from host. B later relocks the published prefix and
        # only copies its private tail. Hold shared snapshots until B resumes.
        for rid, req, tail in (("a", a, 3), ("b", b, 4)):
            with patch("torch.cuda.stream", side_effect=lambda _: nullcontext()):
                w.admit(time.monotonic())
            kv.poll()
            w.copies(time.monotonic())
            self.assertEqual(w.decoding, [rid])
            self.assertEqual([p["refs"] for p in shared], [int(rid == "a")] * 2)
            for page, value in zip(req.block_ids[:3], (1, 2, tail), strict=True):
                self.assertTrue(torch.all(pool[:, page] == value))
            if rid == "a":
                self.assertEqual(kv.host_free, 1)
                self.assertFalse(kv.claim_host(2))
            w.remove(rid)
        self.assertEqual([(e["rid"], e["source"], e["tokens"]) for e in events("recover")],
                         [("a", "host", 3 * BLOCK), ("b", "host", BLOCK)])
        self.assertFalse(w.retracted or w.jobs)
        self.assertEqual(sum(kv.ref_cnt), 0)
        self.assertEqual(kv.stats()["kv_host_claimed"], 0)
        # B's allocation filled L1 and may have started a watermark
        # writeback of A's idle tail. Complete that independent DMA first.
        kv.poll()
        self.assertEqual(kv.pending, 0)
        self.assertTrue(kv.claim_host(4))  # Any old L2 copy is now evictable.
        kv.release_host(4)
        self.assertEqual(kv.host_free, 4)

    def test_shared_prefix_written_once(self):
        self.check_reclaim(backed=False)

    def test_existing_shared_host_copy_pinned_instead_of_rewritten(self):
        self.check_reclaim(backed=True)


if __name__ == "__main__":
    unittest.main()
