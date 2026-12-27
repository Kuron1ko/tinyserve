"""History can reuse host storage only after its final reader is gone."""
from concurrent.futures import Future
from types import SimpleNamespace
import unittest
import weakref

import torch

from pd.v2_cache import RadixKV
from pd.v2_storage import SubmittedCopy


def request(key):
    return SimpleNamespace(request_id=str(key), token_ids=[key, key], prompt_len=2, block_ids=[])


class HostPoolTests(unittest.TestCase):
    def cache(self, capacity=2, *, device="cpu", **options):
        self.now = 0
        self.allocated = []
        cache = torch.zeros((2, 5, 2, 1, 3), device=device)
        kv = RadixKV([cache], role="D", namespace="storage", cpu_pages=capacity,
                     cpu_high=1, cpu_low=.5, clock=lambda: self.now, **options)
        allocate = kv.transfers.host_page

        def tracked():
            page = allocate()
            self.allocated.append(weakref.ref(page))
            return page

        kv.transfers.host_page = tracked
        return kv

    def live(self):
        return sum(ref() is not None for ref in self.allocated)

    def writeback(self, kv, key):
        self.now += 1
        req = request(key)
        self.assertTrue(kv.ensure(req, 1))
        page, = req.block_ids
        kv.transfers.caches[0][:, page].fill_(key)
        kv.publish(req, 2)
        kv.free_request(req)
        self.assertFalse(kv.reclaim(kv.total))
        return weakref.ref(kv._owner[page].host)

    def poll(self, kv):
        if kv.transfers.stream is not None:
            kv.transfers.stream.synchronize()
        kv.poll()

    def test_default_warms_allocator_only_and_no_history_skips_warmup(self):
        kv = self.cache()
        self.assertEqual(kv.warm_host(2), 2)
        self.assertEqual((self.live(), kv.host_free), (0, 2))
        kv = self.cache(history=False, retain_warm_pages=True)
        self.assertEqual(kv.warm_host(2), 0)
        self.assertFalse(self.allocated)

    def test_external_claim_returns_only_excess_idle_tensors(self):
        kv = self.cache(4, retain_warm_pages=True)
        before = kv.stats()
        for n in (3, 2, 3):
            self.assertEqual(kv.warm_host(n), n)
        self.assertEqual(kv.stats(), before)
        self.assertEqual((self.live(), len(self.allocated)), (3, 3))
        self.assertTrue(kv.claim_host(1))
        self.assertEqual(self.live(), 3)
        self.assertTrue(kv.claim_host(2))
        self.assertEqual((self.live(), kv.host_free), (1, 1))
        self.assertFalse(kv.claim_host(2))
        self.assertEqual(self.live(), 1)
        with self.assertRaises(ValueError):
            kv.warm_host(2)
        kv.release_host(3)
        self.assertEqual((self.live(), kv.host_free), (1, 4))
        self.assertTrue(kv.claim_host(4))
        self.assertEqual(self.live(), 0)

    def test_watermark_eviction_reuses_tensor_and_overwrites_all_data(self):
        self.roundtrip("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_cuda_retains_pinned_storage(self):
        self.roundtrip("cuda")

    def roundtrip(self, device):
        kv = self.cache(device=device, retain_warm_pages=True)
        kv.warm_host(1)
        first = self.writeback(kv, 1)
        self.assertIs(first(), self.allocated[0]())
        self.assertEqual(first().is_pinned(), device == "cuda")
        self.poll(kv)
        second = self.writeback(kv, 2)
        self.assertIsNot(first(), second())
        self.poll(kv)  # The high watermark evicts the older of two L2 leaves.
        self.assertEqual((kv.host_free, kv.stats()["kv_l2_evictions"]), (1, 1))
        third = self.writeback(kv, 3)
        self.assertIs(third(), first())
        self.poll(kv)
        self.assertEqual(len(self.allocated), 2)
        self.assertTrue((third() == 3).all())
        self.assertEqual(kv.acquire(request(1)), (0, 0))
        kv.transfers.caches[0].zero_()
        if device == "cuda":
            torch.cuda.synchronize()
        restored = request(3)
        self.assertIsNone(kv.acquire(restored))
        self.poll(kv)
        self.assertEqual(kv.acquire(restored), (0, 1))
        self.assertTrue((kv.transfers.caches[0][:, restored.block_ids[0]] == 3).all())

    def test_dispatch_and_device_fences_protect_cancelled_promotion(self):
        kv = self.cache(retain_warm_pages=True)
        kv.warm_host(2)
        future = Future()
        fence = SimpleNamespace(query=lambda: ready)
        ready = False
        kv.transfers.submit_history = lambda *args, **kwargs: SubmittedCopy(future)
        src = self.writeback(kv, 1)
        kv.poll()
        self.assertFalse(kv.claim_host(2))
        self.assertEqual(self.live(), 2)
        future.set_result((fence, 0, 0, 0))
        kv.poll()
        self.assertFalse(kv.claim_host(2))
        self.assertTrue(kv.claim_host(1))
        self.assertEqual(self.live(), 1)
        self.assertIsNotNone(src())
        kv.release_host(1)
        ready = True
        kv.poll()
        ready = False
        reader = request(1)
        self.assertIsNone(kv.acquire(reader))
        kv.free_request(reader)
        kv.poll()
        self.assertFalse(kv.claim_host(2))
        self.assertIsNotNone(src())
        ready = True
        kv.poll()
        self.assertTrue(kv.claim_host(2))
        self.assertIsNone(src())

    def test_snapshot_reader_blocks_eviction_until_read_completes(self):
        kv = self.cache(retain_warm_pages=True)
        src = self.writeback(kv, 1)
        kv.poll()
        reader = request(1)
        self.assertIsNone(kv.acquire(reader))
        kv.poll()
        self.assertEqual(kv.acquire(reader), (0, 1))
        pin = kv.retain_host(reader.block_ids[0])
        kv.free_request(reader, discard=True)
        dest = request(2)
        self.assertTrue(kv.ensure(dest, 1))
        ready = False
        kv.transfers.copy = lambda *args, **kwargs: SimpleNamespace(query=lambda: ready)
        kv.read_host(pin, dest.block_ids[0], None)
        with self.assertRaises(ValueError):
            kv.drop_host(pin)
        self.assertFalse(kv.claim_host(2))
        self.assertIsNotNone(src())
        ready = True
        kv.drop_host(pin)
        kv.poll()
        self.assertTrue(kv.claim_host(2))
        self.assertIsNone(src())

    def test_reset_releases_idle_resident_and_unpolled_storage(self):
        kv = self.cache(3, retain_warm_pages=True)
        kv.warm_host(3)
        self.writeback(kv, 1)
        kv.poll()
        self.writeback(kv, 2)
        self.assertEqual((self.live(), kv.pending), (3, 1))
        kv.retire_after_sync()
        self.assertEqual((self.live(), kv.pending), (0, 0))


if __name__ == "__main__":
    unittest.main()
