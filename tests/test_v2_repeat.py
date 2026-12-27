"""Regression tests for single-service V2.1 repeatability checks."""
from copy import deepcopy
import unittest

from scripts.run_v2_matrix import jobs
from scripts.v2_repeat import check_empty, differences, repeat_config, spread, stats


class RepeatTest(unittest.TestCase):
    def test_fixed_plan(self):
        source = dict(settings={"overlap_schedule": 1}, prefill_tiles=1, suites=[
            dict(name="gpu", variants=["A", "B", "C"], rate=30, seeds=[0, 1])])
        before = deepcopy(source)
        matrix = repeat_config(source)
        self.assertEqual(source, before)
        rounds = list(jobs(matrix))
        self.assertEqual([x["suite"] for x in rounds], [f"aa{i:02d}" for i in range(1, 11)])
        self.assertEqual(matrix["prefill_tiles"], 1)
        for x in rounds:
            self.assertEqual(x["reset"], {"overlap_schedule": 1, "variant": "B"})
            self.assertEqual(x["seed"], 0)
            self.assertEqual(x["options"]["rate"], 30)
        for invalid in (dict(count=1), dict(seed=3), dict(suite="other")):
            with self.assertRaises(ValueError):
                repeat_config(source, **invalid)

    def test_pair_direction_and_sample_variance(self):
        d = differences([100, 120, 90])
        self.assertEqual(d["chronological_count"], 3)
        self.assertAlmostEqual(d["high_pct"], 20)
        self.assertAlmostEqual(d["low_pct"], -25)
        self.assertAlmostEqual(d["max_over_min_pct"], 100/3)
        self.assertAlmostEqual(d["median_abs_pct"], 20)
        self.assertEqual(len(d["consecutive_pct"]), 2)
        self.assertEqual(stats([2, 3, 4])["sample_sd"], 1)
        self.assertIsNone(stats([0, 0])["cv_pct"])

    def test_schedule_slip_is_measured_by_client_across_rounds(self):
        row = dict(turn=1, prefill_tokens=300, matched_d_tokens=256, send_s=5, client_ttft_ms=60, output="a")
        data = {"id": [row, dict(row, send_s=5.5, prefill_tokens=556, client_ttft_ms=71)]}
        self.assertEqual(spread(data, True), {"requests": 0})
        later = spread(data, False)
        self.assertEqual(later["median_send_span_ms"], 500)
        self.assertEqual(later["median_ttft_span_ms"], 11)
        self.assertEqual(later["varying_prefill"], 1)
        self.assertEqual(later["varying_d_hits"], 0)

    def test_reset_requires_free_pages_and_empty_history(self):
        cfg = dict(gpu_pages_p=192, gpu_pages_d=96, cpu_pages=192)
        before = dict(variant="B", inflight_requests=0, directory={"entries": 0}, workers={})
        for role, count in [("P", 192), ("D", 96)]:
            cache = dict(kv_gpu_available=count, kv_host_free=192, kv_refs=0, kv_gpu_idle=0,
                         kv_host_history=0, kv_pending=0, kv_io=0, kv_host_claimed=0,
                         kv_l1_hits=0, kv_l2_hits=0)
            before["workers"][role] = dict(requests=0, cache=cache)
        check_empty(before, cfg)
        for role, field in [("P", "kv_gpu_idle"), ("D", "kv_l2_hits"), ("D", "kv_host_free")]:
            altered = deepcopy(before)
            altered["workers"][role]["cache"][field] += 1
            with self.assertRaises(ValueError):
                check_empty(altered, cfg)


if __name__ == "__main__":
    unittest.main()
