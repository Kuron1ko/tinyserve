"""Stage leases share both host capacity and storage with Radix history."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

from pd.v2_cache import RadixKV


def request(*tokens):
    return SimpleNamespace(request_id=str(tokens), token_ids=list(tokens),
                           prompt_len=len(tokens), block_ids=[])


class StagingPoolTests(unittest.TestCase):
    def cache(self, *, retain=True, history=True, device="cpu"):
        self.events = []
        self.now = 0
        self.allocated = []
        kv = RadixKV([torch.zeros(2, 7, 2, 1, 3, device=device) for _ in range(2)],
                     role="D", namespace="stage", cpu_pages=4, cpu_high=1.,
                     retain_warm_pages=retain, history=history, clock=lambda: self.now,
                     emit=lambda kind, **fields: self.events.append((kind, fields)))
        allocate = kv.transfers.host_page

        def tracked():
            page = allocate()
            self.allocated.append(weakref.ref(page))
            return page

        kv.transfers.host_page = tracked
        return kv

    def history(self, kv, *tokens):
        self.now += 1
        r = request(*tokens)
        pages = len(tokens) // 2
        self.assertTrue(kv.ensure(r, pages))
        kv.publish(r, len(tokens))
        kv.free_request(r)
        for _ in range(pages):
            self.assertFalse(kv.reclaim(kv.total))
            kv.poll()

    def test_requires_retention_and_history(self):
        for option in (dict(retain=False), dict(history=False)):
            with self.assertRaises(RuntimeError):
                self.cache(**option).claim_stage(1)
        kv = self.cache()
        for n in (True, -1, 1.5):
            with self.assertRaises(ValueError):
                kv.claim_stage(n)
        kv.warm_host(4)
        empty = kv.claim_stage(0)
        self.assertEqual(empty, [])
        kv.release_stage(empty)
        self.assertEqual(kv.host_free, 4)

    def test_partial_warmup_and_concurrent_stage_and_snapshot_claims(self):
        kv = self.cache()
        kv.warm_host(2)
        first = kv.claim_stage(3)
        self.assertEqual(len(self.allocated), 3)
        ids = set(map(id, first))
        self.assertEqual(ids, {id(ref()) for ref in self.allocated})
        self.assertTrue(all(p.shape == kv.transfers.shape for p in first))
        self.assertTrue(kv.claim_host(1))
        self.assertIsNone(kv.claim_stage(1))
        self.assertEqual(kv.stats()["kv_host_claimed"], 4)
        with self.assertRaises(ValueError):
            kv.release_host(2)
        kv.release_host(1)
        second = kv.claim_stage(1)
        self.assertNotIn(id(second[0]), ids)
        kv.release_stage(first)
        self.assertEqual(first, [])
        again = kv.claim_stage(3)
        self.assertEqual(set(map(id, again)), ids)
        self.assertEqual(len(self.allocated), 4)
        kv.release_stage(second)
        kv.release_stage(again)
        self.assertEqual((kv.host_free, kv.stats()["kv_host_peak"]), (4, 4))
        self.assertTrue(kv.claim_host(4))
        self.assertTrue(all(ref() is None for ref in self.allocated))

    def test_same_leaf_order_as_plain_claim_and_reuse_evicted_pages(self):
        def run(pooled):
            kv = self.cache()
            kv.warm_host(4)
            self.history(kv, 1, 2, 3, 4)
            self.history(kv, 5, 6)
            self.assertEqual(kv.host_free, 1)
            if pooled:
                pages = kv.claim_stage(3)
                self.assertEqual(len(pages), 3)
                self.assertEqual(len(self.allocated), 4)
                self.assertEqual(len(set(map(id, pages))), 3)
            else:
                self.assertTrue(kv.claim_host(3))
            self.assertEqual((kv.host_free, kv.stats()["kv_host_history"]), (0, 1))
            return [e["key"] for kind, e in self.events if kind == "cache_evict" and e["level"] == 2]

        baseline = run(False)
        self.assertEqual(len(baseline), 2)
        self.assertEqual(run(True), baseline)

    def test_allocation_failure_precedes_eviction_and_rolls_back_all_pages(self):
        for error in (MemoryError, RuntimeError):
            with self.subTest(error=error):
                kv = self.cache()
                self.history(kv, 1, 2)
                kv.warm_host(1)
                before, events = kv.stats(), self.events.copy()
                allocate = kv.transfers.host_page

                def failed():
                    if len(self.allocated) == 3:
                        raise error("allocation failed")
                    return allocate()

                # Need one victim, one already-warm page and two new pages.
                with patch.object(kv.transfers, "host_page", failed):
                    self.assertIsNone(kv.claim_stage(4))
                self.assertEqual(kv.stats(), before)
                self.assertEqual(self.events, events)
                self.assertEqual([p() is not None for p in self.allocated], [True, True, False])
                pages = kv.claim_stage(4)
                self.assertEqual(len(pages), 4)
                self.assertEqual(len(self.allocated), 5)
                kv.release_stage(pages)

    def test_no_partial_eviction_or_allocation_when_io_blocks_the_plan(self):
        kv = self.cache()
        self.history(kv, 1, 2)
        ready = False
        kv.transfers.submit_history = lambda *a, **kw: SimpleNamespace(query=lambda: ready)
        self.history(kv, 3, 4)
        before = kv.stats()
        self.assertIsNone(kv.claim_stage(4))
        self.assertEqual((len(self.allocated), kv.stats()), (2, before))
        ready = True
        kv.poll()
        ready = False
        reader = request(3, 4)
        self.assertIsNone(kv.acquire(reader))
        kv.free_request(reader)
        self.assertIsNone(kv.claim_stage(4))
        self.assertEqual(kv.stats()["kv_l2_evictions"], 0)
        ready = True
        kv.poll()
        kv.release_stage(kv.claim_stage(4))
        self.assertEqual(kv.host_free, 4)

    def test_release_is_single_owner_complete_and_exactly_once(self):
        kv, other = self.cache(), self.cache()
        a, b = kv.claim_stage(2), kv.claim_stage(2)
        for cache, pages in ((other, a), (kv, a.copy()), (kv, a[:1])):
            with self.assertRaises(ValueError):
                cache.release_stage(pages)
        a.reverse()
        with self.assertRaises(ValueError):
            kv.release_stage(a)
        a.reverse()
        self.assertEqual(kv.host_free, 0)
        kv.release_stage(a)
        with self.assertRaises(ValueError):
            kv.release_stage(a)
        self.assertEqual(kv.host_free, 2)
        kv.release_stage(b)

    def test_retirement_invalidates_leases_after_sync(self):
        kv = self.cache()
        kv.warm_host(4)
        pages = kv.claim_stage(3)
        kv.retire_after_sync()
        self.assertEqual(pages, [])
        self.assertTrue(all(ref() is None for ref in self.allocated))
        with self.assertRaises(ValueError):
            kv.release_stage(pages)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_cuda_two_page_wire_roundtrip_and_reuse(self):
        kv = self.cache(device="cuda")
        kv.warm_host(2)
        pages = kv.claim_stage(2)
        self.assertTrue(all(page.is_pinned() for page in pages))
        wire = torch.arange(2 * pages[0].numel(), dtype=pages[0].dtype, device="cuda")
        chunks = wire.view(2, *kv.transfers.shape)
        restored = torch.empty_like(chunks)
        for src, host, dst in zip(chunks, pages, restored):
            host.copy_(src, non_blocking=True)
            dst.copy_(host, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        kv.release_stage(pages)
        self.assertTrue(torch.equal(chunks, restored))
        kv.release_stage(kv.claim_stage(2))
        self.assertEqual(len(self.allocated), 2)


if __name__ == "__main__":
    unittest.main()
