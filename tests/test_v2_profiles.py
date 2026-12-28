import unittest

from scripts.summarize_v2_profiles import compare, expansion_cases, signature, CORE


def rounds(values):
    return {i: {"B": dict.fromkeys(CORE, 100), "C": dict.fromkeys(CORE, x)}
            for i, x in enumerate(values)}


class ProfileTests(unittest.TestCase):
    def test_boundary_and_direction(self):
        for x in (95, 105):
            for row in compare(rounds([x]*10), "B", "C").values():
                self.assertFalse(row["stable"] or row["regression"] or row["mean_regression"])
        rows = compare(rounds([105.01]*10), "B", "C")
        self.assertTrue(rows["output_tokens_per_s"]["stable"])
        self.assertTrue(rows["ttft_mean_ms"]["regression"])
        self.assertTrue(rows["ttft_mean_ms"]["mean_regression"])

    def test_require_eight_and_track_outlier(self):
        for n in (7, 8):
            runs = rounds([90]*n + [100]*(9-n) + [300])
            r = compare(runs, "B", "C")["ttft_p99_ms"]
            self.assertEqual(r["stable"], n == 8)
            self.assertFalse(r["regression"])
            self.assertTrue(r["mean_regression"])
            self.assertAlmostEqual(r["paired_pct"], -10)
            self.assertAlmostEqual(r["by_round"][9], 200)

    def test_bad_round(self):
        for values in ([100]*9, [100]*9+[0], [100]*9+[float("nan")]):
            with self.assertRaises(ValueError):
                compare(rounds(values), "B", "C")

    def test_expansion_identity_and_lost_deadline(self):
        req = dict(input_sha256="abc", input_tokens=123, requested_output_tokens=45,
                   slo_met=True, ttft_ms=10., max_gap_ms=12.)
        versions = {"B": [req]*10, "C": [dict(req, slo_met=False, max_gap_ms=60.)]*10}
        groups = {("disjoint0", 1): versions}
        case, = expansion_cases(groups)
        self.assertEqual(case["B"]["met"], 10)
        self.assertEqual(case["C"]["met"], 0)
        self.assertEqual(case["C"]["mean_max_gap_ms"], 60.)
        versions["B"][0] = dict(req, input_sha256="def")
        with self.assertRaises(ValueError):
            expansion_cases(groups)
        versions["B"].pop(0)
        with self.assertRaises(ValueError):
            expansion_cases(groups)

    def test_identical_queue_and_only_expand_with_zero_reserve(self):
        cfg = dict(variant="C", p_send_done_queue_size=32, gpu_pages_d=96,
                   headroom_tokens=256, efloor_blocks=2, decode_qkv=True)
        growth = dict(cfg, gpu_pages_d=20, headroom_tokens=0, efloor_blocks=0,
                      variant="B", p_send_done_batch=2)
        self.assertEqual(signature(cfg), signature(growth, growth=True))
        self.assertNotEqual(signature(cfg), signature(dict(cfg, decode_qkv=False)))
        with self.assertRaises(ValueError):
            signature(cfg, growth=True)
        for invalid in (dict(cfg, p_send_done_batch=32), dict(cfg, p_send_done_queue_size=2), growth):
            with self.assertRaises(ValueError):
                signature(invalid)
