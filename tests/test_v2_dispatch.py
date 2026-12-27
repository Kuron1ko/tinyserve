"""History copies may complete only after both host submission and device work."""
import threading
import unittest
from unittest.mock import patch

import torch

from pd.config import PDConfig
from pd.v2_storage import PageTransfers


class DispatchTests(unittest.TestCase):
    def cpu(self):
        return PageTransfers([torch.zeros((2, 4, 2, 1, 1))])

    def test_two_fences_and_fifo(self):
        transfers = self.cpu()
        transfers.start_dispatch()
        entered = threading.Event()
        release = threading.Event()
        completed = threading.Event()
        order = []

        class Fence:
            def query(self):
                return completed.is_set()

        def submit(page, host, **kwargs):
            order.append(page)
            entered.set()
            if not release.wait(timeout=3):
                raise TimeoutError()
            return Fence()

        with patch.object(transfers, "copy", submit):
            try:
                first = transfers.submit_history(2, transfers.host_page(), to_host=True)
                self.assertTrue(entered.wait(timeout=3))
                second = transfers.submit_history(1, transfers.host_page(), to_host=False)
                self.assertFalse(first.query())
                self.assertFalse(second.query())
                self.assertEqual(order, [2])
            finally:
                release.set()
                transfers.close_dispatch()
        self.assertEqual(order, [2, 1])
        self.assertFalse(first.query())
        completed.set()
        self.assertTrue(first.query() and second.query())
        self.assertGreaterEqual(first.durations()["worker_submit_ms"], 0)
        transfers.close_dispatch()

    def test_failed_launch_cannot_be_published_or_reset_silently(self):
        transfers = self.cpu()
        transfers.start_dispatch()
        with patch.object(transfers, "copy", side_effect=RuntimeError("copy fault")):
            ticket = transfers.submit_history(1, transfers.host_page(), to_host=False)
            with self.assertRaisesRegex(RuntimeError, "history transfer"):
                transfers.close_dispatch()
            with self.assertRaisesRegex(RuntimeError, "copy fault"):
                ticket.query()

    def test_default_and_bounds(self):
        self.assertEqual(PDConfig("test", variant="D").async_history, 0)
        for value in (-1, 2, False):
            with self.assertRaisesRegex(ValueError, "async_history"):
                PDConfig("test", variant="B0", async_history=value)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_handoff_from_nondefault_stream_and_roundtrip(self):
        from pd.page_copy import LayerPageCopier
        for fused in (False, True):
            caches = [torch.zeros((2, 18, 64, 1, 32), device="cuda", dtype=torch.bfloat16)
                      for _ in range(4)]
            transfers = PageTransfers(caches, copier=LayerPageCopier(caches) if fused else None)
            hosts = [transfers.host_page() for _ in range(8)]
            producer = torch.cuda.Stream()
            producer.wait_stream(torch.cuda.current_stream())
            transfers.start_dispatch()
            try:
                with torch.cuda.stream(producer):
                    for i, host in enumerate(hosts):
                        for j, cache in enumerate(caches):
                            cache[:, i+1].fill_(i*10+j+1)
                        transfers.submit_history(i+1, host, to_host=True)
                        transfers.submit_history(i+9, host, to_host=False)
            finally:
                transfers.close_dispatch()
            for layer in caches:
                self.assertTrue(torch.equal(layer[:, 1:9], layer[:, 9:17]))
