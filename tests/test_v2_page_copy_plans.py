from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_v2_matrix as matrix, v2_series
from scripts.v2_plans import optimization_plans, plans


class PageCopyPlanTests(unittest.TestCase):
    def test_paired_page_plans(self):
        data = optimization_plans({}, plans("model", Path("frozen"), "slo")["limited"])
        for pair, count in (("01", 15), ("23", 10)):
            base = data["rmsOn" + pair]
            for arm, path in (("Off", "triton"), ("On", "triton_cached")):
                design = data["launch" + arm + pair]
                self.assertEqual(design, dict(base, url=design["url"], kv_page_copy=path))
                self.assertNotIn("resume_kv_bytes", design)
                self.assertEqual(len(list(matrix.jobs(design))), count)
                self.assertEqual(matrix.matrix_page_copy(design), path)

    def test_launch_only_and_checked_against_active_mode(self):
        self.assertEqual(matrix.matrix_page_copy({}), "triton")
        for cfg in (dict(kv_page_copy="bad"), dict(settings={"kv_page_copy": "triton"}),
                    dict(suites=[dict(kv_page_copy="triton")]),
                    dict(suites=[dict(settings={"kv_page_copy": "triton"})]),
                    dict(kv_page_copy="triton_cached", suites=[dict(variants=["V1"])])):
            with self.assertRaises(ValueError):
                v2_series.decode_mode(cfg)
            with self.assertRaises(ValueError):
                list(matrix.jobs(cfg))
        with self.assertRaisesRegex(ValueError, "kv_page_copy"):
            matrix.check_launch_settings(dict(kv_page_copy="triton_cached"), dict(kv_page_copy="triton"))
        matrix.check_launch_settings({}, {})  # legacy result

    @patch("socket.socket")
    @patch("scripts.v2_series.subprocess.Popen", side_effect=RuntimeError("intercepted"))
    def test_static_path_forwarded(self, child, socket):
        config = dict(model="q", url="http://127.0.0.1:8000", kv_page_copy="triton_cached")
        with TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            with self.assertRaisesRegex(RuntimeError, "intercepted"):
                with v2_series.server(config, "0,1", "B0", logs):
                    self.fail("No worker should be running")
            cmd = matrix.read(logs / "command.json")["command"]
            self.assertEqual(cmd, child.call_args.args[0])
            self.assertEqual(cmd[cmd.index("--kv-page-copy") + 1], "triton_cached")
