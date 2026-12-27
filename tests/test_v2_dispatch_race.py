"""Regression tests for history dispatch startup and concurrent page copies."""
import threading
import unittest
from unittest.mock import Mock, patch

import torch

from pd.v2_storage import PageTransfers


class DispatchRaceTests(unittest.TestCase):
    def test_device_setup_failure_is_reported_at_start_and_allows_retry(self):
        transfers = PageTransfers([torch.zeros((2, 3, 2, 1, 1))])
        self.addCleanup(transfers.close_dispatch)
        # Exercise device setup on CPU-only test hosts, before any copy task.
        with patch.object(transfers, "stream", Mock()), patch.object(
            torch.cuda, "set_device", side_effect=RuntimeError("device setup failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "device setup failed"):
                transfers.start_dispatch()

        # No broken executor may remain installed after a failed start.
        transfers.start_dispatch()
        ticket = transfers.submit_history(1, transfers.host_page(), to_host=True)
        transfers.close_dispatch()
        self.assertTrue(ticket.query())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_history_and_restore_on_same_stream_keep_distinct_scratch_pages(self):
        cache = torch.zeros((2, 3, 16, 2, 4), device="cuda")
        staged = threading.Event()
        resume = threading.Event()

        class PausingCopier:
            caches = (cache,)

            def copy_page(self, page, buffer, *, gather):
                if page == 1:
                    # The history H2D has already been enqueued. Allow the
                    # controller to enqueue a complete restore before scatter.
                    staged.set()
                    if not resume.wait(timeout=10):
                        raise TimeoutError("Controller did not finish its restore")
                cache[:, page].copy_(buffer[0])

        transfers = PageTransfers([cache], copier=PausingCopier())
        transfers.stream.wait_stream(torch.cuda.current_stream())
        history = transfers.host_page().fill_(11)
        restore = transfers.host_page().fill_(22)
        transfers.start_dispatch()
        try:
            first = transfers.submit_history(1, history, to_host=False)
            self.assertTrue(staged.wait(timeout=10))
            # Reproduce a recycled CUDA stream handle without relying on
            # the size or current position of PyTorch's stream pool.
            second = transfers.copy(2, restore, to_host=False, stream=transfers.stream)
        finally:
            resume.set()
            transfers.close_dispatch()

        self.assertTrue(first.query() and second.query())
        self.assertTrue(torch.equal(cache[:, 1].cpu(), history[0]))
        self.assertTrue(torch.equal(cache[:, 2].cpu(), restore[0]))
