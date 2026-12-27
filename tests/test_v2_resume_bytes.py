from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_v2_matrix as matrix, v2_series
from scripts.compare_v2_trials import compare
from scripts.v2_plans import optimization_plans, plans
from tests.test_v2_trials import make_matrix


class ResumeThresholdTests(unittest.TestCase):
    suite = dict(name="gpu", variants=["B0"])
    high = 256 << 20

    def test_resume_only_changes_low_threshold(self):
        designs = optimization_plans({}, plans("model", Path("frozen"), "slo")["limited"])
        for suffix, rounds in (("01", 15), ("23", 10)):
            base = designs[f"rmsOn{suffix}"]
            for arm, mib in (("Low", 128), ("High", 224)):
                cfg = designs[f"resume{arm}{suffix}"]
                self.assertEqual(cfg, dict(base, url=cfg["url"], resume_kv_bytes=mib << 20))
                self.assertEqual(len(list(matrix.jobs(cfg))), rounds)

    def test_static_integer_only(self):
        self.assertEqual(matrix.matrix_resume_bytes({}), self.high // 2)
        for value in (0, self.high - 1):
            cfg = dict(suites=[self.suite], resume_kv_bytes=value)
            self.assertEqual(next(matrix.jobs(cfg))["reset"], {"variant": "B0"})
        for bad in (dict(settings={"resume_kv_bytes": 0}), dict(pending_kv_bytes=self.high),
                    dict(suites=[dict(self.suite, resume_kv_bytes=1)]),
                    dict(suites=[dict(self.suite, settings={"resume_kv_bytes": 0})]),
                    *[dict(resume_kv_bytes=n) for n in (-1, self.high, False, 0., "0")]):
            cfg = {"suites": [self.suite], **bad}
            with self.assertRaisesRegex(ValueError, "kv_bytes"):
                list(matrix.jobs(cfg))
            with self.assertRaisesRegex(ValueError, "kv_bytes"):
                v2_series.decode_mode(cfg)

    @patch("socket.socket")
    @patch("scripts.v2_series.subprocess.Popen", side_effect=RuntimeError("intercepted"))
    def test_zero_is_forwarded_and_recorded(self, child, socket):
        cfg = dict(model="q", url="http://127.0.0.1:8000", suites=[self.suite], resume_kv_bytes=0)
        with TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            with self.assertRaisesRegex(RuntimeError, "intercepted"):
                with v2_series.server(cfg, "0,1", "B0", logs):
                    self.fail("Expected intercepted launch")
            argv = matrix.read(logs / "command.json")["command"]
            self.assertEqual(argv, child.call_args.args[0])
            self.assertEqual(argv[argv.index("--resume-kv-bytes")+1], "0")

    def test_compare_requires_matching_reset_and_explicit_allowance(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "before", Path(tmp) / "after"
            for root, value in ((a, self.high // 2), (b, 0)):
                make_matrix(root, [("gpu", 0, 0)], service=dict(
                    resume_kv_bytes=value, pending_kv_bytes=self.high))
            plan = b / "matrix.json"
            matrix.save(plan, dict(matrix.read(plan), resume_kv_bytes=0))
            with self.assertRaisesRegex(ValueError, "Unexpected service setting"):
                compare(a, b, "gpu")
            allow = ["resume_kv_bytes"]
            result = compare(a, b, "gpu", allow=allow)["versions"]["C"]
            self.assertEqual(result["changes"], {"resume_kv_bytes": [self.high // 2, 0]})
            matrix.save(plan, dict(matrix.read(plan), resume_kv_bytes=1))
            with self.assertRaisesRegex(ValueError, "Server resume_kv_bytes"):
                compare(a, b, "gpu", allow=allow)
            with self.assertRaisesRegex(ValueError, "Server pending_kv_bytes"):
                matrix.check_launch_settings({"resume_kv_bytes": 0}, {"resume_kv_bytes": 0})
