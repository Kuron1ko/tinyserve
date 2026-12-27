"""CPU landing pages must reconstruct the exact incremental NCCL wire."""
from contextlib import nullcontext
from dataclasses import replace
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from pd.v2_cache import RadixKV
from pd.v2_workers import V2Decode

if __package__:
    from .test_v2_deadlock import BLOCK, controller, enqueue, history, prompt
else:
    from test_v2_deadlock import BLOCK, controller, enqueue, history, prompt


class WireTests(unittest.TestCase):
    def test_layout_and_bounds(self):
        self.roundtrip("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_pinned_roundtrip_on_import_stream(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.roundtrip("cuda")

    @torch.inference_mode()
    def roundtrip(self, device):
        worker = V2Decode.__new__(V2Decode)
        worker.device = torch.device(device)
        buffers = [torch.empty(4, 2, 8, 3, 2, dtype=torch.int32, pin_memory=device=="cuda")
                   for _ in range(6)]
        job = dict(stage_buffers=buffers, stage_base=5)
        expected = []
        for pos, n in [(5, 2), (7, 3), (10, 1)]:
            shape = (4, 2, n, 8, 3, 2)
            wire = torch.arange(384*n, dtype=torch.int32, device=device).view(shape) + pos
            expected.append((wire, worker.stage_out(job, pos, wire)))
        for wire, pages in expected:
            self.assertTrue(torch.equal(wire, worker.stage_in(pages)))
        for pos in (4, 11):
            with self.assertRaisesRegex(ValueError, "reserved suffix"):
                worker.stage_out(job, pos, wire)

    def test_cancelled_import_keeps_borrowed_suffix_until_fence(self):
        worker = controller("B", cpu_pages=5)
        for invalid in (True, -1, 2, .5):
            with self.assertRaisesRegex(ValueError, "retain_warm_pages"):
                replace(worker.cfg, retain_warm_pages=invalid)
        worker.cfg = replace(worker.cfg, retain_warm_pages=1, pressure_factor=2.0)
        worker.kv = worker.engine.kv = RadixKV(worker.caches, role="D", namespace="test",
                                                cpu_pages=5, retain_warm_pages=True)
        worker.kv.warm_host(5)
        history(worker, 100, 4)
        job = enqueue(worker, "q", prompt(100, 7)[:-1])
        worker.admit(time.monotonic())
        self.assertEqual(worker.outgoing.get_nowait()["matched"], 4*BLOCK)
        self.assertEqual((job["stage_base"], len(job["stage_buffers"])), (4, 3))
        ready = False
        worker.import_stream = SimpleNamespace(record_event=lambda: SimpleNamespace(query=lambda: ready))
        msg = dict(rid="q", start=4*BLOCK, valid_tokens=2*BLOCK, seq=0)
        with patch("torch.cuda.stream", return_value=nullcontext()):
            worker.receive_chunk(dict(meta=msg, payload=torch.ones(1, 2, 2, BLOCK, 1, 1)))
        worker.remove("q")
        worker.poll_imports()
        self.assertEqual(worker.kv.host_free, 2)
        self.assertIn("q", worker.jobs)
        ready = True
        worker.poll_imports()
        self.assertEqual(worker.kv.host_free, 5)
        self.assertNotIn("q", worker.jobs)


if __name__ == "__main__":
    unittest.main()
