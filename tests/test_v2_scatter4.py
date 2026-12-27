"""Four-page history scatter selection, fences, aliasing and bitwise checks."""
import threading
import unittest

import torch

from pd.v2_storage import PageTransfers


class Scatter4Options(unittest.TestCase):
    def test_fallback_without_triton_copier(self):
        cache = torch.zeros((2, 7, 4, 1, 3))
        self.assertFalse(PageTransfers([cache]).scatter4)
        for flag in (1, "1", None):
            with self.assertRaisesRegex(ValueError, "scatter4"):
                PageTransfers([cache], scatter4=flag)
        transfers = PageTransfers([cache], scatter4=True)
        self.assertFalse(transfers.scatter4)
        pages = (3, 5, 1, 2)
        hosts = [transfers.host_page().fill_(i) for i in pages]
        event = transfers.submit_history_batch(pages, hosts, to_host=False)
        self.assertTrue(event.query())
        for i in pages:
            self.assertTrue(torch.all(cache[:, i] == i))
        self.assertEqual(transfers.scatter4_calls, 0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Scatter4CUDA(unittest.TestCase):
    def setup_path(self, *, enabled=True, dtype=torch.bfloat16):
        from pd.page_copy import LayerPageCopier

        # A non-tile-multiple page width exercises the masked final CTA.
        caches = [torch.full((2, 12, 17, 2, 32), -33, dtype=dtype, device="cuda") for _ in range(3)]
        path = PageTransfers(caches, copier=LayerPageCopier(caches), scatter4=enabled)
        path.stream.wait_stream(torch.cuda.current_stream())
        return path

    @staticmethod
    def sources(path, count):
        hosts = [path.host_page() for _ in range(count)]
        for h in hosts:
            h.view(torch.int16).random_(-32768, 32768)
        return hosts

    @torch.inference_mode()
    def test_only_exact_four_page_h2d_groups_use_new_scratch(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                path = self.setup_path(enabled=enabled)
                hosts = self.sources(path, 8)
                pages = (11, 1, 4, 8, 2, 3, 10, 5)
                for n in (4, 1, 2, 3, 5, 8):
                    path.submit_history_batch(pages[:n], hosts[:n], to_host=False).synchronize()
                    self.assertEqual(path.scatter4_calls, int(enabled))
                    self.assertEqual(len(path._scatter4_scratch), int(enabled))
                    if enabled and n == 4:
                        self.assertFalse(path._scratch)
                    restored = [path.host_page() for _ in range(n)]
                    path.submit_history_batch(pages[:n], restored, to_host=True).synchronize()
                    self.assertEqual(path.scatter4_calls, int(enabled))
                    for lhs, rhs in zip(hosts[:n], restored):
                        self.assertTrue(torch.equal(lhs.view(torch.int16), rhs.view(torch.int16)))

    @torch.inference_mode()
    def test_async_fifo_storage_reuse_and_guard_pages(self):
        path = self.setup_path(dtype=torch.float16)
        pages = (8, 4, 10, 7, 11, 1, 9, 3)
        hosts = self.sources(path, 8)
        path.start_dispatch()
        try:
            tickets = [path.submit_history_batch(pages[i:i+4], hosts[i:i+4], to_host=False)
                       for i in (0, 4)]
        finally:
            path.close_dispatch()
        self.assertTrue(all(t.query() for t in tickets))
        self.assertEqual(path.scatter4_calls, 2)
        self.assertEqual(len(path._scatter4_scratch), 1)
        self.assertFalse(path._scratch)
        for i, cache in enumerate(path.caches):
            expected = torch.full_like(cache, -33, device="cpu")
            for page, host in zip(pages, hosts):
                expected[:, page].copy_(host[i])
            self.assertTrue(torch.equal(cache.cpu().view(torch.int16), expected.view(torch.int16)))

    @torch.inference_mode()
    def test_bad_ids_and_slab_rejected(self):
        path = self.setup_path()
        slab = path.caches[0].new_empty((4, *path.shape))
        for bad in ((2, 3, 2, 4), (2, 3), (1, 2, 3, 4.0), (0, 3, 7, 4), (1, 3, 7, 12)):
            with self.assertRaises((ValueError, IndexError)):
                path.copier.scatter4(bad, slab)
        for bad in (slab[:3], slab.transpose(0, 1), slab.float(), slab.cpu()):
            with self.assertRaises(ValueError):
                path.copier.scatter4((3, 1, 9, 11), bad)

    @torch.inference_mode()
    def test_same_stream_concurrent_callers_keep_distinct_scratch(self):
        from pd.page_copy import LayerPageCopier

        staged, resume = threading.Event(), threading.Event()
        class PausingCopier(LayerPageCopier):
            def scatter4(self, pages, slab):
                if pages[0] == 1:
                    staged.set()
                    if not resume.wait(timeout=20):
                        raise TimeoutError("Interleaved scatter stalled")
                super().scatter4(pages, slab)

        cache = torch.zeros((2, 10, 8, 2, 16), device="cuda")
        path = PageTransfers([cache], copier=PausingCopier([cache]), scatter4=True)
        path.stream.wait_stream(torch.cuda.current_stream())
        hosts = [path.host_page().fill_(i) for i in range(1, 9)]
        path.start_dispatch()
        try:
            first = path.submit_history_batch((1, 2, 3, 4), hosts[:4], to_host=False)
            self.assertTrue(staged.wait(timeout=20))
            self.assertFalse(first.query())
            second = path._copy_history_batch((5, 6, 7, 8), hosts[4:], to_host=False)
        finally:
            resume.set()
            path.close_dispatch()
        self.assertTrue(first.query() and second.query())
        self.assertEqual(path.scatter4_calls, 2)
        self.assertEqual(len(path._scatter4_scratch), 2)
        for i, host in enumerate(hosts, 1):
            self.assertTrue(torch.equal(cache[:, i].cpu(), host[0]))
