"""An evicted physical page can save an H2D only while its bytes are unchanged."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from pd.v2_cache import RadixKV
from pd.v2_storage import Done, SubmittedCopy


def request(name, tokens=(1, 2)):
    return SimpleNamespace(request_id=name, token_ids=list(tokens), prompt_len=len(tokens),
                           num_computed_tokens=0, block_ids=[])


class ResidualPageTests(unittest.TestCase):
    def make(self, reuse=True, *, device="cpu", fused=False, dispatch=False, pooled=True):
        self.events = []
        caches = [torch.zeros((2, 6, 2, 1, 64), device=device, dtype=torch.bfloat16)
                  for _ in range(2)]
        copier = None
        if fused:
            from pd.page_copy import LayerPageCopier
            copier = LayerPageCopier(caches)
            torch.cuda.synchronize()
        # Omit the switch in the reference run to exercise the default.
        kwargs = {"reuse_evicted_pages": True} if reuse else {}
        kv = RadixKV(caches, role="D", namespace="test", cpu_pages=8,
                     retain_warm_pages=pooled, page_copier=copier,
                     emit=lambda kind, **data: self.events.append(dict(kind=kind, **data)),
                     **kwargs)
        if pooled:
            kv.warm_host(8)
        if dispatch:
            kv.transfers.start_dispatch()
            self.addCleanup(kv.transfers.close_dispatch)
        return kv

    def drain(self, kv):
        for fence, _, _ in kv._jobs:
            if isinstance(fence, SubmittedCopy):
                fence.future.result(timeout=30)
        if kv.transfers.stream is not None:
            kv.transfers.stream.synchronize()
        kv.poll()
        self.assertEqual(kv.pending, 0)

    def offload(self, kv, tokens=(1, 2)):
        req = request("source", tokens)
        self.assertEqual(kv.acquire(req), (0, 0))
        self.assertTrue(kv.allocate(req, req.prompt_len))
        ids = req.block_ids.copy()
        for layer, tensor in enumerate(kv.transfers.caches):
            for page in ids:
                tensor[0, page].fill_(10 * page + layer)
                tensor[1, page].fill_(10 * page + layer + 5)
        kv.publish(req, req.prompt_len)
        kv.free_request(req)
        for _ in ids:  # Single branch, only its last resident page is a leaf.
            self.assertFalse(kv.reclaim(kv.total))
            self.drain(kv)
        self.assertEqual(kv.num_free, kv.total)
        return ids

    def promotions(self):
        return [e for e in self.events if e["kind"] == "cache_move" and e["direction"] == "L2->L1"]

    def roundtrip(self, **kwargs):
        results = []
        for enabled in (False, True):
            kv = self.make(enabled, **kwargs)
            tokens = (1, 2, 3, 4)
            original = self.offload(kv, tokens)
            self.assertEqual(list(kv._free), [3, 4, 5, 2, 1])
            versions = kv.versions.copy()
            locations = lambda: [e for e in self.events if e["kind"] == "location"]
            before = locations()
            req = request("reader", tokens)
            with patch.object(kv.transfers, "submit_history", wraps=kv.transfers.submit_history) as submit:
                self.assertIsNone(kv.acquire(req))
                self.assertEqual(submit.call_count, 0 if enabled else 2)
            self.assertEqual(req.block_ids, [])
            self.assertEqual(locations(), before)
            self.assertEqual(kv.pending, 2)
            if enabled:
                self.assertTrue(all(isinstance(job[0], Done) for job in kv._jobs))
            self.assertEqual(list(kv._free), [5, 4, 3] if enabled else [5, 2, 1])
            self.drain(kv)
            self.assertEqual(kv.acquire(req), (0, 2))
            self.assertEqual(req.block_ids, original if enabled else [3, 4])
            self.assertEqual(len(locations()), len(before) + 2)
            for i, page in enumerate(req.block_ids):
                self.assertEqual(kv.versions[page], versions[page] + 1)
                self.assertTrue(kv.backed(page))
                for layer, tensor in enumerate(kv.transfers.caches):
                    self.assertTrue((tensor[0, page] == 10 * (i + 1) + layer).all())
                    self.assertTrue((tensor[1, page] == 10 * (i + 1) + layer + 5).all())
            results.append(torch.stack([tensor[:, req.block_ids].cpu() for tensor in kv.transfers.caches]))
            moves = self.promotions()
            self.assertEqual(len(moves), 2)
            for event in moves:
                self.assertEqual(event["copy_elided"], enabled)
                self.assertEqual(event["logical_bytes"], kv.page_bytes)
                self.assertEqual(event["bytes"], 0 if enabled else kv.page_bytes)
                if enabled:
                    self.assertEqual(event["copy_submit_ms"], 0)
            stats = kv.stats()
            self.assertEqual(stats["kv_writeback_bytes"], 2 * kv.page_bytes)
            self.assertEqual(stats["kv_promotion_bytes"], sum(e["bytes"] for e in moves))
            self.assertEqual(stats["kv_promotion_elided_bytes"], 2 * kv.page_bytes if enabled else 0)
            kv.free_request(req)
            self.assertTrue(kv.reclaim(kv.total))
            self.assertEqual(kv.num_free, kv.total)
        self.assertTrue(torch.equal(*results))

    def test_cpu_roundtrip(self):
        self.roundtrip(pooled=False)
        self.roundtrip(dispatch=True)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_cuda_roundtrip(self):
        self.roundtrip(device="cuda")
        self.roundtrip(device="cuda", fused=True, dispatch=True)

    def test_released_private_page_has_a_new_generation_even_when_free_again(self):
        kv = self.make()
        page, = self.offload(kv)
        other = request("writer")
        self.assertTrue(kv.ensure(other, kv.total))
        self.assertIn(page, other.block_ids)
        kv.transfers.caches[0][:, page].fill_(-7)
        kv.free_request(other)
        self.assertEqual(kv._free[0], page)
        req = request("return")
        self.assertIsNone(kv.acquire(req))
        self.drain(kv)
        self.assertEqual(kv.acquire(req), (0, 1))
        self.assertEqual(req.block_ids, [page])
        self.assertTrue((kv.transfers.caches[0][0, page] == 10).all())
        self.assertFalse(self.promotions()[0]["copy_elided"])

    def test_rejects_each_invalid_stamp_or_unsafe_page(self):
        for invalid in ("generation", "replica", "owner", "reference", "io", "not_free"):
            with self.subTest(invalid=invalid):
                kv = self.make()
                page, = self.offload(kv)
                node = kv._root.children[(1, 2)]
                # Isolate each guard. The normal allocation path would change
                # several of these conditions together.
                if invalid == "generation":
                    kv.versions[page] += 1
                elif invalid == "replica":
                    node.replicas[2] += 1
                elif invalid == "owner":
                    kv._owner[page] = kv._root
                elif invalid == "reference":
                    kv.ref_cnt[page] = 1
                elif invalid == "io":
                    kv._io[page] = 1
                else:
                    kv._free.remove(page)
                self.assertEqual(kv.prefetch([request("queued")], 1), 1)
                self.assertEqual(node.gpu, 2)
                self.drain(kv)
                self.assertFalse(self.promotions()[0]["copy_elided"])

    def test_evicted_host_page_reassigned_to_stage_invalidates_identity(self):
        kv = self.make()
        self.offload(kv)
        node = kv._root.children[(1, 2)]
        old_host = node.host
        staged = kv.claim_stage(8)
        self.assertTrue(any(buf is old_host for buf in staged))
        old_host.fill_(-1)
        self.assertIsNone(node.copy_stamp)
        self.assertEqual(kv.acquire(request("miss")), (0, 0))
        kv.release_stage(staged)
        self.assertEqual(kv.host_free, 8)
        self.assertFalse(self.promotions())

    def test_recomputed_same_prefix_does_not_certify_an_identical_copy(self):
        kv = self.make()
        self.offload(kv)
        req = request("recompute")
        self.assertTrue(kv.ensure(req, 1))
        kv.transfers.caches[0][:, req.block_ids[0]].fill_(98)
        kv.publish(req, 2)
        kv.free_request(req)
        self.assertTrue(kv.reclaim(kv.total))
        self.assertEqual(kv.prefetch([request("later")], 1), 1)
        self.drain(kv)
        move, = self.promotions()
        self.assertFalse(move["copy_elided"])
        self.assertTrue((kv.transfers.caches[0][0, move["page"]] == 10).all())

    def test_cancel_during_elided_prefetch_preserves_io_pin_and_host_lease(self):
        kv = self.make()
        page, = self.offload(kv)
        a, b = request("a"), request("b")
        self.assertEqual(kv.prefetch([a], 1, reserved=kv.total - 1), 0)
        self.assertEqual(kv.prefetch([a], 1), 1)
        self.assertEqual(kv.prefetch([b], 1), 0)
        self.assertIsNone(kv.acquire(a))
        self.assertIsNone(kv.acquire(b))
        self.assertEqual(kv.ref_cnt[page], 2)
        kv.abort_lookup(a)
        kv.abort_lookup(b)
        self.assertEqual(kv.ref_cnt[page], 0)
        self.assertTrue(kv.busy(page))
        self.assertNotIn(page, kv._free)
        self.assertFalse(kv.reclaim(kv.total))
        self.assertIsNone(kv.claim_stage(8))
        self.assertFalse(self.promotions())
        self.drain(kv)
        self.assertEqual(self.promotions()[0]["reason"], "prefetch")
        self.assertTrue(kv.reclaim(kv.total))
        self.assertEqual(kv._free.count(page), 1)
        self.assertEqual(kv.prefetch([a], 1), 1)
        self.drain(kv)
        self.assertEqual(kv.stats()["kv_promotion_elided_bytes"], 2 * kv.page_bytes)

    def test_elided_suffix_waits_for_actual_prefix_transfer(self):
        kv = self.make()
        tokens = (1, 2, 3, 4)
        first, second = self.offload(kv, tokens)
        kv.versions[first] += 1
        req = request("reader", tokens)
        ready = False
        copy = kv.transfers.submit_history

        def delayed(*args, **kwargs):
            copy(*args, **kwargs)
            return SimpleNamespace(query=lambda: ready)

        with patch.object(kv.transfers, "submit_history", delayed):
            self.assertIsNone(kv.acquire(req))
        kv.poll()
        self.assertEqual(kv.pending, 1)
        self.assertIsNone(kv.acquire(req))
        self.assertEqual(req.block_ids, [])
        ready = True
        self.drain(kv)
        self.assertEqual(kv.acquire(req), (0, 2))
        self.assertEqual(req.block_ids[1], second)
        self.assertEqual(kv.stats()["kv_promotion_bytes"], kv.page_bytes)
        self.assertEqual(kv.stats()["kv_promotion_elided_bytes"], kv.page_bytes)

    def test_retire_discards_stamps_and_unobserved_promotions(self):
        kv = self.make()
        self.offload(kv)
        node = kv._root.children[(1, 2)]
        self.assertIsNotNone(node.copy_stamp)
        kv.retire_after_sync()
        self.assertIsNone(node.copy_stamp)
        fresh = RadixKV(kv.transfers.caches, role="D", namespace="test", cpu_pages=8,
                        reuse_evicted_pages=True)
        self.assertEqual(fresh.acquire(request("new")), (0, 0))
        self.offload(fresh)
        self.assertEqual(fresh.prefetch([request("queued")], 1), 1)
        fresh.retire_after_sync()
        self.assertFalse(fresh.pending)
        self.assertEqual(fresh.stats()["kv_promotion_elided_bytes"], 0)
