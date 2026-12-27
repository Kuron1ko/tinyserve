import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from pd.config import PDConfig
from pd.runtime import PDRuntime
from pd.worker import Worker, make_page_copier
from pd_server import build_parser, config_from_args


class PageCopyOptions(unittest.TestCase):
    def test_v2_only_and_no_reset(self):
        parser = build_parser()
        args = parser.parse_args(["--model", "q", "--variant", "B0", "--kv-page-copy", "triton_cached"])
        with patch("torch.cuda.device_count", return_value=2):
            self.assertEqual(config_from_args(parser, args).kv_page_copy, "triton_cached")
        for name in ("layer", "triton"):
            PDConfig("q", kv_page_copy=name)
        with self.assertRaisesRegex(ValueError, "requires V2"):
            PDConfig("q", kv_page_copy="triton_cached")
        runtime = SimpleNamespace(config=PDConfig("q", variant="B0", experiment_reset=1))
        with self.assertRaisesRegex(ValueError, "policy changes"):
            asyncio.run(PDRuntime.reset_experiment(runtime, {"kv_page_copy": "triton_cached"}))

    def test_service_rejects_fallback_and_missed_warmup(self):
        cfg = PDConfig("q", variant="A", kv_page_copy="triton_cached")
        factory = Mock()
        with patch.dict("sys.modules", {"pd.page_copy": SimpleNamespace(LayerPageCopier=factory)}):
            for supported, reason in ((False, "3.2.0"), (True, "warmup")):
                factory.return_value = Mock(cache_launcher=supported, launcher_hits=0)
                with self.assertRaisesRegex(RuntimeError, reason):
                    make_page_copier(cfg, 0, [])
                self.assertTrue(factory.call_args.kwargs["cache_launcher"])

    def test_metrics_only_when_enabled(self):
        for role in ("P", "D"):
            for name in ("triton_cached", "triton", "layer"):
                worker = Worker.__new__(Worker)
                worker.cfg = PDConfig("q", variant="B0", kv_page_copy=name)
                worker.role, worker.jobs, worker.event = role, {}, Mock()
                worker.engine = SimpleNamespace(kv=SimpleNamespace(num_free=3, ref_cnt=[0]*4),
                    cfg=worker.cfg, runner=SimpleNamespace(decode_metrics=lambda: {}))
                worker.page_copier = SimpleNamespace(launcher_hits=0) if name != "layer" else None
                for n in (0, 7):
                    if worker.page_copier:
                        worker.page_copier.launcher_hits = n
                    worker.last_metrics = 0
                    worker.metrics()
                    self.assertEqual(worker.event.call_args.kwargs.get("launcher_hits"),
                                     n if name == "triton_cached" else None)

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
    def test_warmup_preserves_pool_and_hits_before_first_history_move(self):
        import triton
        if triton.__version__ != "3.2.0":
            self.skipTest("Triton 3.2.0 launcher ABI required")
        for rank in (0, 1):
            cfg = PDConfig("q", variant="B0", kv_page_copy="triton_cached")
            pool = [torch.randint(-32768, 32768, (2, 7, 19, 2, 16), device="cuda",
                                  dtype=torch.int16).view(torch.bfloat16) for _ in range(3)]
            expected = torch.stack(pool).view(torch.int16)
            copier = make_page_copier(cfg, rank, pool)
            self.assertTrue(torch.equal(torch.stack(pool).view(torch.int16), expected))
            self.assertEqual(copier.launcher_hits, 0)
            buf = copier.pack([3]).squeeze(2)
            copier.copy_page(2, buf, gather=True)
            copier.copy_page(5, buf, gather=False)
            copier.unpack([4, 6], copier.pack([6, 4]))
            self.assertEqual(copier.launcher_hits, 2)
            expected[:, :, 5].copy_(expected[:, :, 2])
            expected[:, :, [4, 6]] = expected[:, :, [6, 4]]
            self.assertTrue(torch.equal(torch.stack(pool).view(torch.int16), expected))
