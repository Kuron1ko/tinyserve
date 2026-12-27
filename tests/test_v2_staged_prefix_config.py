import asyncio
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pd.config import PDConfig
from pd.runtime import PDRuntime
from pd_server import build_parser, config_from_args
from scripts.run_v2_matrix import check_launch_settings, jobs


class StagedPrefixConfigTests(unittest.TestCase):
    @patch("pd_server.torch.cuda.device_count", return_value=2)
    def test_default_off_and_shared_v2_config(self, _):
        parser = build_parser()
        self.assertEqual(parser.get_default("reuse_staged_prefix"), 0)
        for variant in ("A", "B0", "B", "C1", "C", "D"):
            args = parser.parse_args(["--model", "q", "--variant", variant, "--reuse-staged-prefix", "1"])
            config = config_from_args(parser, args)
            self.assertEqual(config.reuse_staged_prefix, 1)
        for flag in (-1, 2, 1.0, False, "1"):
            with self.assertRaisesRegex(ValueError, "reuse_staged_prefix"):
                replace(config, reuse_staged_prefix=flag)
        with self.assertRaisesRegex(ValueError, "reuse_staged_prefix"):
            PDConfig("q", reuse_staged_prefix=1)

    def test_reset_enables_and_clears_both_workers(self):
        cfg = PDConfig("q", variant="B", experiment_reset=1)
        metrics = {k: dict(time=float("inf"), requests=0, physical_capacity=1) for k in "PD"}
        runtime = SimpleNamespace(config=cfg, base_config=cfg, metrics=metrics, resetting=False,
                                  streams={}, fatal=None, generation=0, confirmed=set())
        runtime.commands = [Mock(put=Mock(side_effect=lambda msg, r=r: runtime.confirmed.add(r))) for r in "PD"]
        for changes, value in (({"reuse_staged_prefix": 1}, 1), ({}, 0)):
            answer = asyncio.run(PDRuntime.reset_experiment(runtime, changes))
            self.assertEqual(answer["config"]["reuse_staged_prefix"], value)
            for q in runtime.commands:
                self.assertEqual(q.put.call_args.args[0]["changes"]["reuse_staged_prefix"], value)
        with self.assertRaisesRegex(ValueError, "reuse_staged_prefix"):
            asyncio.run(PDRuntime.reset_experiment(runtime, {"reuse_staged_prefix": True}))

    def test_matrix_reset_only_and_legacy_off(self):
        flag = "reuse_staged_prefix"
        suite = dict(name="gpu", variants=["B"])
        cfg = dict(settings={flag: 1}, suites=[suite, dict(suite, name="control", settings={flag: 0})])
        self.assertEqual([job["reset"][flag] for job in jobs(cfg)], [1, 0])
        for bad in ({flag: 1}, dict(suites=[dict(suite, **{flag: 0})]),
                    dict(settings={flag: True}), dict(suites=[dict(suite, settings={flag: 2})])):
            with self.assertRaisesRegex(ValueError, flag):
                list(jobs({**cfg, **bad}))
        check_launch_settings({}, {}, {})
        check_launch_settings({}, {flag: 1}, {flag: 1})
        for effective, reset in (({}, {flag: 1}), ({flag: True}, {flag: 1}), ({flag: 1}, {})):
            with self.assertRaisesRegex(ValueError, flag):
                check_launch_settings({}, effective, reset)


if __name__ == "__main__":
    unittest.main()
