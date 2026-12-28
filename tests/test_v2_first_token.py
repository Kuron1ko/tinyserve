import unittest

from scripts.analyze_v2_first_token import STAGES, split, tail


class FirstTokenTest(unittest.TestCase):
    def test_only_exposed_grant_wait_is_charged(self):
        row = dict(index=17, request_id="r", token_times_s=[.1], ttft_ms=100)
        for grant, expected in ((.020, [5, 50, 0, 25, 20]), (.075, [5, 50, 10, 15, 20])):
            events = [dict(kind="request", time=.010),
                      dict(kind="cache_lookup", role="P", time=.015, levels=[2]),
                      dict(kind="prefill_step", time=.025),
                      dict(kind="prefill_step", time=.065),
                      dict(kind="reserve_decision", time=grant),
                      dict(kind="token", index=0, time=.090),
                      dict(kind="token", index=1, time=.120)]
            parts = split([row], (dict(e, rid="r") for e in events))[17]
            for stage, value in zip(STAGES, expected):
                self.assertAlmostEqual(parts[stage], value)
            self.assertEqual(parts["p_hits"], 1)
            row_with_bad_clock = dict(row, token_times_s=[.070], ttft_ms=70)
            with self.assertRaises(ValueError):
                split([row_with_bad_clock], (dict(e, rid="r") for e in events))

    def test_p99_uses_the_same_two_rows_for_all_intervals(self):
        rows = {n: dict(ttft=n, a=n, b=0) for n in range(57)}
        rows[56].update(a=0, b=56)
        indices, parts = tail(rows)
        self.assertEqual(indices, [55, 56])
        self.assertAlmostEqual(parts["a"], .56 * 55)
        self.assertAlmostEqual(parts["b"], .44 * 56)
        self.assertAlmostEqual(parts["ttft"], parts["a"] + parts["b"])
