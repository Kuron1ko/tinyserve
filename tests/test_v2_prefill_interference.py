import unittest
from unittest.mock import patch

from scripts.analyze_v2_prefill_interference import OUTCOMES, analyze, batches, build, summarize


def example():
    rows, events, inventory = [], [], {}
    # #25 and #26 share a batch. Their separate post-run markers are 1 ms
    # apart. #20 arrives during it, pins before lookup confirmation, and
    # shares a later batch with #26.
    for i, t, walk, confirm, steps in (
            (25, 0, 1, 2, [(3, 11)]),
            (26, 1, 1, 1, [(3, 10), (14, 17), (24, 32)]),
            (20, 6, 12, 5, [(24, 33)])):
        rid = f"r{i}"
        rows.append(dict(request_id=rid, client_id=rid, index=i, token_times_s=[.060], ttft_ms=60.))
        counts = dict.fromkeys(OUTCOMES, 0)
        counts.update(total=2, confirmed=2, hit_l1=2, hit_l2=0)
        inventory[rid] = dict(counts=counts, wait_ms=walk, confirm_ms=confirm)

        def put(kind, role, ms, **fields):
            events.append(dict(kind=kind, role=role, rid=rid, time=ms/1000, **fields))

        put("request", "global", t)
        put("cache_lookup", "P", t+walk+confirm, levels=[1, 1])
        put("cache_lookup", "D", 22, levels=[])
        put("reserve_decision", "D", 22)
        for start, end in steps:
            put("prefill_step", "P", end, start_s=start/1000)
        put("token", "D", 40, index=0)
    return rows, sorted(events, key=lambda e: e["time"]), inventory


class PrefillInterferenceTests(unittest.TestCase):
    def test_wait_intersects_unique_batches_up_to_first_pin(self):
        rows, events, inventory = example()
        result = analyze(rows, events, inventory)
        row = result["requests"][20]
        # [6,18) intersects [3,10) and [14,17). Neither the second
        # notification nor the confirmation delay is forward time.
        self.assertAlmostEqual(row["wait_forward_ms"], 7)
        self.assertAlmostEqual(row["wait_with_26_ms"], 7)
        self.assertAlmostEqual(row["to_lookup"], 17)
        self.assertAlmostEqual(row["forward_ms"], 8)
        self.assertTrue(result["focus"]["shared_20_26"])
        self.assertTrue(result["focus"]["last_26_after_20"])
        self.assertTrue(result["focus"]["full_hit_20"])
        self.assertAlmostEqual(result["focus"]["ttft_20_25_26_ms"], 180)

    def test_wait_excludes_confirmation_and_other_batches(self):
        rows, events, inventory = example()
        # The second batch is now entirely during confirmation. Only #25
        # participates in the first batch. #26 still shares the final batch.
        events = [e for e in events if not (e["kind"] == "prefill_step" and e["time"] == .010)]
        inventory["r20"].update(wait_ms=6, confirm_ms=11)
        row = analyze(rows, events, inventory)["requests"][20]
        self.assertAlmostEqual(row["wait_forward_ms"], 5)
        self.assertEqual(row["wait_with_26_ms"], 0)

    def test_paired_deltas_and_focus_counts(self):
        a = analyze(*example())
        b = analyze(*example())
        b["requests"][20]["ttft"] += 12
        b["focus"]["shared_20_26"] = False
        stats = summarize({"one": {"C": a, "D": b}, "two": {"C": a, "D": a}})
        self.assertEqual(stats["versions"]["D"]["focus"]["shared_20_26"], 1)
        self.assertEqual(stats["versions"]["C"]["focus"]["shared_20_26"], 2)
        self.assertEqual(stats["delta"]["requests"][20]["ttft"],
                         dict(mean=6, median=6, increased=1))

    def test_reject_invalid_or_duplicate_intervals_and_wrong_clocks(self):
        e = dict(rid="r", kind="prefill_step", role="P", start_s=1., time=3.)
        for extra in (e, dict(e, start_s=2.), dict(e, start_s=4.), dict(e, time=float("nan"))):
            with self.assertRaises(ValueError):
                batches([e, extra], {"r": 0})
        rows, events, inventory = example()
        inventory["r20"]["wait_ms"] += 1
        with self.assertRaisesRegex(ValueError, "chronology"):
            analyze(rows, events, inventory)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analyze(rows, [e for e in events if e["kind"] != "prefill_step"], inventory)

    @patch("scripts.analyze_v2_prefill_interference.fixed")
    def test_reject_unrelated_arrivals(self, audit):
        audit.return_value = dict(source_checked=True, source_plan_sha256="different")
        with self.assertRaisesRegex(ValueError, "visit replay"):
            build(["a", "b"], "source")
        audit.assert_called_once_with(["a", "b"], "source")
