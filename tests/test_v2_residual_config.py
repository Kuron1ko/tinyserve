"""Only the D worker using a layered cache can opt into slot reuse."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from pd.config import PDConfig
from pd.v2_workers import CacheWorker


class ResidualConfigTests(unittest.TestCase):
    def test_reuse_requires_explicit_layered_d_worker(self):
        cfg = PDConfig(model="test", variant="B0")
        self.assertEqual(cfg.reuse_evicted_pages, 0)
        for bad in (-1, 2, True, 0.5):
            with self.assertRaisesRegex(ValueError, "reuse_evicted_pages"):
                replace(cfg, reuse_evicted_pages=bad)
        with self.assertRaisesRegex(ValueError, "reuse_evicted_pages"):
            PDConfig(model="test", variant="V1", reuse_evicted_pages=1)
        for rank in (0, 1):
            for variant in ("A", "B0", "B", "C", "D"):
                w = SimpleNamespace(rank=rank, role=("P", "D")[rank], geometry=[1, 2, 256, 1, 4],
                                    engine=SimpleNamespace(), event=lambda *a, **k: None,
                                    caches=[torch.zeros((2, 5, 256, 1, 4))],
                                    cfg=replace(cfg, variant=variant, reuse_evicted_pages=1))
                CacheWorker.new_cache(w)
                self.assertEqual(w.kv.reuse_evicted_pages, rank == 1 and variant != "A")
