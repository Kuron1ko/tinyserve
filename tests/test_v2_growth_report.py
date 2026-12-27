import unittest
from unittest.mock import patch

from scripts.compare_v2_growth import COUNTS, pool, report


def part(times, seconds=1):
    return dict(times=times, duration_s=seconds, outputs={i: "same" for i in range(len(times))},
                counts=dict.fromkeys(COUNTS, 0), stalls=[])


def matrix(seed):
    return {name: {"runs": {seed: {v: {"plan_sha256": "plan"} for v in ("B", "C")}}}
            for name in ("shared1", "shared2", "disjoint0", "disjoint1", "disjoint2")}


class GrowthTests(unittest.TestCase):
    def test_sum_elapsed_and_pool_raw_observations(self):
        m = pool([part([[.01, .11]], 1), part([[.02, .03, .05, .08], [.03]], 9)])
        self.assertAlmostEqual(m["output_tokens_per_s"], .7)
        self.assertAlmostEqual(m["ttft_mean_ms"], 20)
        self.assertAlmostEqual(m["ttft_p99_ms"], 29.8)
        self.assertAlmostEqual(m["itl_mean_ms"], 40)
        self.assertAlmostEqual(m["itl_p99_ms"], 97.9)
        self.assertAlmostEqual(m["tpot_mean_ms"], 60)
        self.assertAlmostEqual(m["tpot_p99_ms"], 99.2)

    @patch("scripts.compare_v2_growth.replay", side_effect=lambda root, run, name, sig:
           part([[.01, .02]] * (2 if name.startswith("shared") else 3)))
    @patch("scripts.compare_v2_growth.build")
    def test_merge_only_disjoint_seeds(self, build, replay):
        build.side_effect = [matrix(0), matrix(1)]
        groups = report(["hold", "confirm"])["groups"]
        self.assertEqual(groups["all"]["greedy_matches"], 26)
        self.assertEqual(groups["shared"]["totals"]["B"]["requests"], 8)
        self.assertEqual(groups["disjoint"]["totals"]["C"]["requests"], 18)
        self.assertEqual(groups["all"]["metrics"]["itl_p99_ms"]["n"], 2)
        build.side_effect = [matrix(0), matrix(0)]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            report(["hold", "repeat"])
        partial = matrix(1)
        partial.pop("disjoint2")
        build.side_effect = [matrix(0), partial]
        with self.assertRaisesRegex(ValueError, "13 requests"):
            report(["hold", "partial"])
