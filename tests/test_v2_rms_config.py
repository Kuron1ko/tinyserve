import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pd.agentic import encode
from pd.config import PDConfig
from pd.runtime import PDRuntime
from pd.worker import make_engine
from pd_server import build_parser, config_from_args
from scripts import v2_series
from scripts.compare_v2_latency import load
from scripts.run_v2_matrix import check_fused_kernels, jobs
from tests.test_v2_recency_report import write_round


class FusedRMSOptions(unittest.TestCase):
    @patch("pd.worker.Engine")
    @patch("pd_server.torch.cuda.device_count", return_value=2)
    def test_cli_and_both_workers(self, devices, engine):
        parser = build_parser()
        base = ["--model", "q", "--variant", "B0"]
        self.assertEqual(parser.parse_args(base).fused_rms, 0)
        for rms in (0, 1):
            for rope in (0, 1):
                args = parser.parse_args(base + ["--fused-rms", str(rms), "--fused-rope", str(rope)])
                cfg = config_from_args(parser, args)
                for role in ("P", "D"):
                    make_engine(cfg, role)
                    model = engine.call_args.args[0]
                    self.assertIs(model.fused_rms, bool(rms))
                    self.assertIs(model.fused_rope, bool(rope))

    def test_launch_only_v2_cuda(self):
        for change in (dict(variant="V1"), dict(attention_backend="torch"),
                       *[dict(fused_rms=v) for v in (-1, 2, True, 1., "1")]):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "fused_rms"):
                PDConfig("q", **{"variant": "A", "fused_rms": 1, **change})
        runtime = SimpleNamespace(config=PDConfig("q", variant="A", experiment_reset=1))
        with self.assertRaisesRegex(ValueError, "V2 policy changes"):
            asyncio.run(PDRuntime.reset_experiment(runtime, {"fused_rms": 1}))

    def test_matrix_rejects_nested_values_and_invalid_modes(self):
        suite = dict(name="gpu", variants=["B0"])
        for bad in (dict(settings={"fused_rms": 0}), dict(suites=[dict(suite, fused_rms=1)]),
                    dict(suites=[dict(suite, settings={"fused_rms": 1})]),
                    dict(fused_rms=1, suites=[dict(suite, variants=["V1"])]),
                    *[dict(fused_rms=v) for v in (-1, 2, False, 1., "1")]):
            config = {"suites": [suite], **bad}
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "fused_rms"):
                list(jobs(config))
            with self.assertRaisesRegex(ValueError, "fused_rms"):
                v2_series.decode_mode(config)
        with self.assertRaisesRegex(ValueError, "fused_rms"):
            list(jobs(dict(suites=[suite], fused_rms=1, attention_backend="torch")))

    @patch("socket.socket")
    @patch("scripts.v2_series.subprocess.Popen", side_effect=RuntimeError("launch intercepted"))
    def test_series_passes_static_flags_only_at_launch(self, popen, socket):
        for enabled in (0, 1):
            config = dict(model="q", url="http://127.0.0.1:8000", decode_execution="graph",
                          suites=[dict(name="gpu", variants=["A", "B0"])],
                          fused_rope=1, fused_rms=enabled)
            for job in jobs(config):
                self.assertEqual(job["reset"], {"variant": job["variant"]})
            with TemporaryDirectory() as root, self.assertRaisesRegex(RuntimeError, "launch intercepted"):
                with v2_series.server(config, "0,1", "B0", Path(root) / "logs"):
                    self.fail("Server launch should have been intercepted")
            command = popen.call_args.args[0]
            args = build_parser().parse_args(command[3:])
            self.assertEqual((args.fused_rms, args.fused_rope), (enabled, 1))

    def test_latency_checks_reset_config_and_accepts_old_archives(self):
        matrix = dict(suites=[dict(name="gpu", variants=["B0"])])
        job = next(jobs(matrix))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for expected, effective in [({}, {}), ({"fused_rms": 0}, {}), ({"fused_rms": 1}, {"fused_rms": 1})]:
                (root / "matrix.json").write_bytes(encode(dict(matrix, **expected)))
                write_round(root, job, extra=effective)
                load(root, job, {})
            for mismatch in ({}, {"fused_rms": 0}, {"fused_rms": True}, {"fused_rms": "1"}):
                write_round(root, job, extra=mismatch)
                with self.assertRaisesRegex(ValueError, "fused_rms"):
                    load(root, job, {})
                with self.assertRaisesRegex(ValueError, "fused_rms"):
                    v2_series.main(["--root", str(root), "--config", str(root / "matrix.json"), "--resume"])
        with self.assertRaisesRegex(ValueError, "fused_rms"):
            check_fused_kernels({}, {"fused_rms": 1})
