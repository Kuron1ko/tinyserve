import unittest
from unittest.mock import patch

from pd.config import PDConfig
from pd_server import build_parser, config_from_args
from scripts.run_v2_matrix import jobs
from scripts.v2_plans import optimization_plans


class RecencySettingsTests(unittest.TestCase):
    def test_cli_default_and_explicit_opt_in(self):
        parser = build_parser()
        with patch("pd_server.torch.cuda.device_count", return_value=2):
            for extra, flag in (([], 0), (["--l2-recency", "1"], 1)):
                args = parser.parse_args(["--model", "q", "--variant", "D", *extra])
                self.assertEqual(config_from_args(parser, args).l2_recency, flag)
        for variant in ("V1", "A", "B0", "B", "C1", "C"):
            with self.assertRaisesRegex(ValueError, "l2_recency"):
                PDConfig("q", variant=variant, l2_recency=1)
        for value in (-1, 2, True, 1., "1"):
            with self.assertRaisesRegex(ValueError, "l2_recency"):
                PDConfig("q", variant="D", l2_recency=value)

    def test_l2_only_cli_and_twinned_experiments(self):
        parser = build_parser()
        with patch("pd_server.torch.cuda.device_count", return_value=2):
            for value in (0, 1):
                extra = ["--l2-lru", "1"] if value else []
                args = parser.parse_args(["--model", "q", "--variant", "D", *extra])
                cfg = config_from_args(parser, args)
                self.assertEqual((cfg.l2_lru, cfg.l2_recency), (value, 0))
        plans = optimization_plans({}, {"settings": {}, "roots_file": "main.roots"})
        for suffix in ("01", "23"):
            plan = plans["lru" + suffix]
            old = plans["recency" + suffix]
            self.assertEqual(plan["fused_rope"], 1)
            self.assertEqual(plan["roots_file"], old["roots_file"])
            self.assertEqual(len(list(jobs(plan))), 15)
            for job, previous in zip(jobs(plan), jobs(old)):
                flag = previous["reset"]["l2_recency"]
                self.assertEqual(job["suite"], previous["suite"].replace("recency", "lru"))
                self.assertEqual(job["reset"], dict(previous["reset"], l2_recency=0, l2_lru=flag))

    def test_control_off_on_rotate_without_other_policy_changes(self):
        plans = optimization_plans({}, {"settings": {}, "roots_file": "main.roots"})
        self.assertNotEqual(plans["recency01"]["roots_file"], plans["recency23"]["roots_file"])
        for name in ("recency01", "recency23"):
            group = list(jobs(plans[name]))
            self.assertEqual(len(group), 15)
            for seed in range(5):
                arms = {j["suite"]: j["reset"] for j in group if j["seed"] == seed}
                base = arms[f"recency{seed}control"]
                self.assertEqual(base["input_staging"], "prefill")
                self.assertEqual(base["variant"], "C")
                self.assertEqual(base["l2_recency"], 0)
                for arm, enabled in (("on", 1), ("off", 0)):
                    self.assertEqual(arms[f"recency{seed}{arm}"], dict(base, variant="D", l2_recency=enabled))
            self.assertEqual({(item["variant"], item["reset"]["l2_recency"]) for item in group[::3]},
                             {("C", 0), ("D", 0), ("D", 1)})
