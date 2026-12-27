import unittest

from scripts.analyze_v2_stalls import analyze


def token(rid, i, t):
    return dict(kind="token", role="D", rid=rid, index=i, time=t)


def copy(t, ms, direction="L1->L2", role="D"):
    return dict(kind="cache_move", role=role, time=t, elapsed_ms=ms, direction=direction)


class StallsTest(unittest.TestCase):
    def test_overlap_counts_each_request_gap_once(self):
        trace = [token("a", 0, 0), token("b", 0, .02), token("b", 1, .04)]
        trace += [dict(kind="cache_ref", role="D", time=.07)] * 101
        # Both completions arrive after the slow gap. The first spans the fast gap too.
        trace += [token("a", 1, .2), copy(.21, 200), copy(.22, 100)]
        result = analyze(iter(trace), {"a": ("client-a", 2), "b": ("client-b", 2)})
        c = result["counts"]
        self.assertEqual((c["requests"], c["gaps"], c["writebacks"]), (2, 2, 2))
        self.assertEqual((c["slow"], c["slow_writeback"], c["slow_both"]), (1, 1, 1))
        self.assertEqual((c["fast"], c["fast_writeback"], c["slow_ref_only"]), (1, 1, 0))
        self.assertEqual(result["worst"], dict(client_id="client-a", token_index=1, ms=200,
                                               writebacks=2, cache_ref=101))

    def test_excludes_other_roles_promotions_and_threshold_ties(self):
        trace = [token("a", 0, 1), token("a", 1, 1.1), copy(1.2, 90, role="P"),
                 copy(1.2, 90, "L2->L1")]
        trace += [dict(kind="cache_ref", role="D", time=1.2)] * 100
        trace += [dict(kind="cache_ref", role="P", time=1.2), token("a", 2, 1.3)]
        trace += [dict(kind="cache_ref", role="D", time=1.4)] * 101
        trace += [token("a", 3, 1.5), token("a", 4, 1.55)]
        c = analyze(trace, {"a": ("client", 5)})["counts"]
        self.assertEqual((c["writebacks"], c["gaps"], c["slow"], c["fast"]), (0, 4, 2, 0))
        self.assertEqual((c["slow_ref_burst"], c["slow_ref_only"], c["slow_neither"]), (1, 1, 1))

    def test_rejects_missing_duplicate_or_reordered_tokens(self):
        for trace in ([token("a", 0, 0)], [token("a", 0, 0)] * 2,
                      [token("a", 0, 2), token("a", 1, 1)]):
            with self.assertRaises(ValueError):
                analyze(trace, {"a": ("client", 2)})
