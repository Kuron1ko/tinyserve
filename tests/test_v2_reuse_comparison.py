import unittest

from scripts.compare_v2_reuse import balanced, check_sequence, traffic


class ReuseComparisonTests(unittest.TestCase):
    def test_geometric_pairs_before_median_and_two_round_wins(self):
        # The second seed improves overall despite a slower second ON run.
        row = balanced("itl_p99_ms", {0: (4, 8, 32, 16), 1: (1, 4, 9, 16)})
        self.assertEqual((row["n"], row["n_pct"], row["improved"], row["both_improved"]), (2, 2, 2, 1))
        self.assertAlmostEqual(row["before"], 11)
        self.assertAlmostEqual(row["after"], 6)
        self.assertAlmostEqual(row["seed_pct"][0], -50)
        self.assertAlmostEqual(row["seed_pct"][1], -100 / 3)
        self.assertAlmostEqual(row["paired_pct"], -125 / 3)
        rate = balanced("output_tokens_per_s", {0: (20, 10, 40, 80), 1: (1, 1, 1, 1)})
        self.assertEqual((rate["improved"], rate["both_improved"]), (1, 1))
        self.assertAlmostEqual(rate["seed_pct"][0], 100)

    def test_invalid_pair_cannot_be_dropped_or_averaged(self):
        for bad in ((-1, 1, 1, -1), (1, 0, 1, 1), (1, 1, None, 1), (1, 1, 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                balanced("ttft_mean_ms", {0: (1, 2, 3, 4), 1: bad})

    def test_only_unconfirmed_elisions_evicted_in_same_d_batch_count(self):
        def event(kind, **fields):
            return dict(kind=kind, role="D", rid="r", **fields)

        reused = event("cache_move", direction="L2->L1", key="k", page=1, reason="prefetch",
                       copy_elided=True, bytes=0, logical_bytes=12, elapsed_ms=0)
        evict = event("cache_evict", key="k", page=1, level=1, reason="capacity")
        batch = event("decode_batch")
        hit = event("cache_ref", page=1, version=5, action="hit")
        events = [
            batch, reused, dict(batch, role="P"), evict,  # Counts once.
            reused, hit, event("cache_lookup", keys=["k"], levels=[1], l1_pages=1, l2_pages=0),
            dict(hit, action="release"), evict,           # Confirmed.
            reused, dict(evict, level=2), batch, evict,   # L1 eviction is too late.
            dict(reused, role="P"), dict(reused, reason="demand"), hit,
            dict(hit, action="release"), evict,           # Temporary demand pin only.
            dict(reused, copy_elided=False, bytes=12), evict,
            dict(reused, reason="demand", copy_elided=False, bytes=12),
            event("cache_move", direction="L1->L2", reason="watermark", bytes=12),
            event("stage_copy", direction="L1->L2", bytes=7),
            event("stage_copy", direction="L2->L1", bytes=11),
            event("transfer", bytes=200),
        ]
        counts = traffic([dict(e, time=i) for i, e in enumerate(events)])
        self.assertEqual(counts["elided_prefetch_evicted_before_next_batch"], 1)
        self.assertEqual(counts["prefetch_elided_pages"], 3)
        self.assertEqual(counts["confirmed_elided_prefetch"], 1)
        self.assertEqual(counts["confirmed_elided_demand"], 0)
        self.assertEqual(counts["promotion_saved_bytes"], 48)
        self.assertEqual(counts["promotion_bytes"], 24)
        self.assertEqual(counts["demand_bytes"], 12)
        self.assertEqual(counts["total_copy_bytes"], 54)
        with self.assertRaises(ValueError):
            traffic([dict(reused, time=0), dict(evict, time=1, page=2)])

    def test_only_strictly_ordered_matched_on_off_off_on_runs(self):
        states = [dict(seed=3, variant="B", plan_sha256="a" * 64,
                       start_unix_ns=t, end_unix_ns=t + 5, reset=dict(reuse_evicted_pages=flag))
                  for t, flag in zip((10, 20, 30, 40), (1, 0, 0, 1))]
        check_sequence(states)
        for change in (dict(start_unix_ns=15), dict(start_unix_ns=14), dict(end_unix_ns=20),
                       dict(seed=4), dict(variant="D"), dict(plan_sha256="b" * 64),
                       dict(reset=dict(reuse_evicted_pages=1))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_sequence([states[0], dict(states[1], **change), *states[2:]])
        with self.assertRaises(ValueError):
            check_sequence(states[:3])
