"""P history I/O progress during eager forward, including cancellation fences."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from pd.config import PDConfig
from pd.v2_cache import RadixKV
from pd.v2_storage import Done


class Fence:
    ready = False

    def query(self):
        return self.ready


def request(name="a", size=8):
    return SimpleNamespace(request_id=name, token_ids=list(range(size)), prompt_len=size, block_ids=[])


def make_cache(device="cpu", **opts):
    return RadixKV([torch.zeros((2, 5, 2, 1, 4), device=device) for _ in range(2)],
                   role="P", namespace="test", cpu_pages=8, gpu_high=1., gpu_low=.5,
                   prefill_history_progress=True, **opts)


class ProgressTests(unittest.TestCase):
    def test_progress_hook_is_removed_on_reset_and_ignores_a_and_d_workers(self):
        from pd.v2_workers import CacheWorker
        layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(8))
        runner = SimpleNamespace(model=SimpleNamespace(layers=layers))
        worker = SimpleNamespace(rank=0, role="P", geometry=[2, 2, 256, 1, 4],
                                 engine=SimpleNamespace(runner=runner), event=lambda *a, **k: None,
                                 caches=[torch.zeros((2, 5, 256, 1, 4))],
                                 cfg=PDConfig("test", variant="B0", prefill_history_progress=1))
        CacheWorker.new_cache(worker)
        old = worker.kv
        old.progress_writeback = Mock()
        for layer in layers:
            layer(torch.ones(1))
        self.assertEqual(old.progress_writeback.call_count, 2)
        for rank, variant in ((0, "C"), (0, "A"), (1, "D")):
            worker.rank, worker.role = rank, ("P", "D")[rank]
            worker.cfg = replace(worker.cfg, variant=variant)
            CacheWorker.new_cache(worker)
            worker.kv.progress_writeback = Mock()
            for layer in layers:
                layer(torch.ones(1))
            self.assertEqual(worker.kv.progress_writeback.call_count, 2 if variant == "C" else 0)
            self.assertEqual(old.progress_writeback.call_count, 2)

    def test_configuration(self):
        cfg = PDConfig("test", variant="B0")
        self.assertEqual(cfg.prefill_history_progress, 0)
        for bad in (2, -1, True, 1.0):
            with self.assertRaisesRegex(ValueError, "prefill_history_progress"):
                replace(cfg, prefill_history_progress=bad)
        with self.assertRaisesRegex(ValueError, "prefill_history_progress"):
            replace(cfg, variant="V1", prefill_history_progress=1)
        with self.assertRaisesRegex(ValueError, "layered P"):
            make_cache(history=False)
        with self.assertRaisesRegex(ValueError, "producer fence"):
            make_cache().publish(request(), 0)

    def seed(self, kv):
        req = request()
        self.assertTrue(kv.ensure(req, 4))
        pages = req.block_ids.copy()
        for cache in kv.transfers.caches:
            for n, page in enumerate(pages):
                cache[:, page].fill_(n + 11)
        kv.publish(req, 8, Done())
        kv.free_request(req)
        self.assertEqual(kv.stats()["kv_gpu_idle"], 4)
        return pages

    def test_advances_existing_drain_to_low_only_after_completion(self):
        kv = make_cache()
        pages = self.seed(kv)
        pending = [Fence(), Fence()]
        kv.transfers.copy = Mock(side_effect=pending)
        kv.progress_writeback()
        kv.transfers.copy.assert_not_called()
        kv.poll()
        kv.progress_writeback()
        self.assertEqual(kv.transfers.copy.call_count, 1)
        self.assertEqual(kv.num_free, 0)
        pending[0].ready = True
        kv.progress_writeback()
        self.assertEqual(kv.num_free, 1)
        self.assertEqual([c.args[0] for c in kv.transfers.copy.call_args_list], pages[:1:-1])
        for call in kv.transfers.copy.call_args_list:
            self.assertEqual(call.kwargs, {"to_host": True, "producer_ready": True})
        pending[1].ready = True
        kv.progress_writeback()
        self.assertEqual((kv.num_free, kv.pending), (2, 0))
        self.assertEqual(kv.stats()["kv_prefill_progress_pages"], 2)
        self.assertFalse(kv._drain[1])
        kv.progress_writeback()
        self.assertEqual(kv.transfers.copy.call_count, 2)

    def test_cancel_reading_prefix_and_partial_tail(self):
        kv = make_cache()
        req, other = request("a", 3), request("b", 3)
        self.assertTrue(kv.ensure(req, 1))
        kv.publish(req, 2, Done())
        kv.poll()
        self.assertEqual(kv.acquire(other), (1, 0))
        self.assertTrue(kv.ensure(other, 2))
        head, tail = other.block_ids
        fence = Fence()
        kv.publish(other, 3, fence)  # no new complete KV page
        kv.trim(other, keep_pages=1)
        kv.free_request(req)
        kv.free_request(other)
        self.assertEqual((kv.num_free, kv.available), (2, 2))
        self.assertTrue(kv.busy(head) and kv.busy(tail))
        self.assertFalse(kv.reclaim(3))
        fence.ready = True
        kv.poll()
        self.assertEqual((kv.num_free, kv.available), (3, 4))

    def test_cancel_before_first_publication(self):
        kv, req, fence = make_cache(), request(), Fence()
        kv.ensure(req, 4)
        kv.publish(req, 8, fence)
        kv.free_request(req)
        kv.poll()
        self.assertEqual((kv.num_free, kv.available), (0, 0))
        fence.ready = True
        kv.poll()
        self.assertEqual((kv.num_free, len(set(kv._free)), kv.pending), (4, 4, 0))
        self.assertFalse(kv._root.children)

    def test_prefix_hit_while_copying_out_prevents_eviction(self):
        kv = make_cache()
        pages = self.seed(kv)
        kv.poll()
        hit = request("b", 9)
        self.assertEqual(kv.acquire(hit), (4, 0))
        kv.progress_writeback()
        self.assertEqual(hit.block_ids, pages)
        self.assertTrue(kv.backed(pages[-1]))
        self.assertEqual(kv.num_free, 0)
        kv.free_request(hit)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_real_stream_roundtrip(self):
        kv = make_cache("cuda")
        req = request()
        kv.ensure(req, 4)
        pages = req.block_ids.copy()
        expected = []
        for cache in kv.transfers.caches:
            cache.random_()
            expected.append(cache[:, pages].clone())
        event = torch.cuda.current_stream().record_event()
        kv.publish(req, 8, event)
        event.synchronize()
        kv.free_request(req)
        kv.poll()
        for _ in range(2):
            kv.transfers.stream.synchronize()
            kv.progress_writeback()
        self.assertEqual(kv.num_free, 2)
        for cache in kv.transfers.caches:
            for page in kv._free:
                cache[:, page].zero_()
        torch.cuda.current_stream().synchronize()
        hit = request("b", 7)
        self.assertIsNone(kv.acquire(hit))
        kv.transfers.stream.synchronize()
        kv.poll()
        self.assertEqual(kv.acquire(hit), (2, 1))
        for cache, original in zip(kv.transfers.caches, expected):
            self.assertTrue(torch.equal(cache[:, hit.block_ids], original[:, :3]))


if __name__ == "__main__":
    unittest.main()
