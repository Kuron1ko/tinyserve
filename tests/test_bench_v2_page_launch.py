import unittest

import torch

from scripts.bench_v2_page_launch import DIRECTIONS, MODES, benchmark, summarize, trials


class PageLaunchBenchTests(unittest.TestCase):
    def test_reproducible_pairs_exclude_null_and_preserve_guards(self):
        plan = list(trials(9, 4, 8, 47))
        self.assertEqual(plan, list(trials(9, 4, 8, 47)))
        self.assertGreater(len({ids[0] for _, ids, _ in plan}), 1)
        for pair, ids, order in plan:
            self.assertEqual(order, (True, False) if pair % 2 else (False, True))
            self.assertEqual(len(set(ids)), 4)
            self.assertTrue(all(1 <= i <= 9 for i in ids))
        for args in ((2, 2, 8), (3, 1, 8), (3, 2, 0), (3, 2, 3)):
            with self.assertRaises(ValueError):
                list(trials(*args, seed=47))

    def test_summary_uses_matched_per_page_samples_and_total_wall(self):
        rows = [dict(mode=mode, direction=direction, pair=i, cache_launcher=flag, ids=[1, 2],
                     submit_us=[x, x * 3], stream_us=[x, x], wall_us=20 * x)
                for mode in MODES for direction in DIRECTIONS
                for i, _, order in trials(4, 2, 2, 47) for flag in order
                for x in [1 if flag else 2]]
        stats = summarize(rows)
        self.assertEqual(stats["writeback_burst"]["submit_us"]["on_p50"], 2)
        self.assertEqual(stats["promotion_burst"]["wall_us"]["off_p50"], 40)
        self.assertEqual(stats["promotion_instrumented"]["stream_us"]["paired_pct"], -50)
        self.assertNotIn("stream_us", stats["writeback_single"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        rows[-1]["ids"] = [2, 1]
        with self.assertRaises(ValueError):
            summarize(rows)

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "requires NVIDIA CUDA")
    def test_production_geometry_randomized_both_directions(self):
        import triton
        if triton.__version__ != "3.2.0":
            self.skipTest("requires Triton 3.2.0")
        report = benchmark(pool=5, pages=3, repeats=4, warmup=1)
        self.assertEqual(report["page_bytes"], 7 * 1024**2)
        self.assertTrue(report["verified_before_and_after"])
        self.assertEqual(len(report["samples"]), 4 * 2 * len(DIRECTIONS) * len(MODES))
        for row in report["samples"]:
            n = 1 if row["mode"] in ("copy_page", "single") else 3
            self.assertEqual(len(row["ids"]), n)
            self.assertEqual(len(row["submit_us"]), n)
            self.assertEqual(row["launcher_hits"], n if row["cache_launcher"] else 0)
            self.assertEqual(len(row["stream_us"]), n if row["mode"] == "instrumented" else 0)
            self.assertGreater(row["wall_us"], 0)
            self.assertTrue(all(t > 0 for t in row["stream_us"]))


if __name__ == "__main__":
    unittest.main()
