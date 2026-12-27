import unittest

from scripts.analyze_v2_prefix_lifetime import OUTCOMES, classify, pair_pages, replay
from tests.test_v2_prefix_gap import location, lookup, pin, request


class PrefixLifetimeTests(unittest.TestCase):
    def test_conserves_unavailable_wait_loss_partial_and_orphan_pages(self):
        arrival = [(3, 2), (2, 1), (0, 0), (1, 1), (0, 0), (0, 2), (2, 1)]
        walk = [(1, 2), (2, 1), (2, 1), (0, 1), (0, 0), (0, 2), (2, 1)]
        row = classify(arrival, walk, [1], walk)
        self.assertEqual(row["outcomes"], ["confirmed", "partial_promotion", "partial_promotion",
                                           "lost_waiting", "never_published", "previously_evicted", "broken_chain"])
        c = row["counts"]
        self.assertEqual(sum(c[k] for k in OUTCOMES), 7)
        self.assertEqual((c["arrival_visible"], c["arrival_never"], c["arrival_evicted"]), (4, 2, 1))
        self.assertEqual((c["added_waiting"], c["added_then_hit"], c["broken_by_lost_waiting"]), (1, 0, 1))

    def run_trace(self, events, levels=()):
        # Three pages with the last aligned page excluded from P reuse.
        entries = [dict(client_id=str(i), turn=i, session_id="s", prompt_tokens=768,
                        reusable_pages=3*i, requested_output_tokens=1) for i in range(2)]
        results = [dict(e, request_id=str(i), ok=True) for i, e in enumerate(entries)]
        head = [dict(request(0), role="global", time=0), dict(lookup("P", 0), time=.1),
                dict(kind="prefill_step", role="P", rid="0", time=.2, start=0, tokens=768),
                lookup("D", 0), dict(kind="token", role="D", rid="0", index=0),
                dict(request(1), role="global", time=1)]
        matched = 256*len(levels)
        tail = [dict(lookup("P", 1, len(levels)), levels=levels, time=2, l1_pages=levels.count(1),
                     l2_pages=levels.count(2)),
                dict(kind="prefill_step", role="P", rid="1", time=3, start=matched, tokens=768-matched),
                lookup("D", 1), dict(kind="token", role="D", rid="1", index=0)]
        return replay([*head, *events, *tail], entries, results, 256)["requests"]["1"]

    def test_clock_join_and_first_pin_not_async_confirmation(self):
        # A metadata packet with time .8 was written after the global request.
        row = self.run_trace([
            dict(location(1, "a", 2, role="P"), time=.8),
            dict(location(2, "b", 2, role="P"), time=1.2),
            dict(pin(), role="P", time=1.25),
            dict(location(3, "a", role="P"), time=1.5),
            dict(kind="cache_move", role="P", time=1.51, key="a", reason="prefetch"),
            dict(location(4, "b", 2, remove=2, role="P"), time=1.75)], [2])
        c = row["counts"]
        self.assertEqual((row["wait_ms"], row["confirm_ms"]), (250, 750))
        self.assertEqual((c["total"], c["confirmed"], c["hit_l2"]), (2, 1, 1))
        self.assertEqual((c["arrival_visible"], c["added_waiting"], c["added_then_hit"]), (1, 1, 0))
        self.assertEqual((c["lost_waiting"], c["lost_during_confirmation"], c["partial_promotion"]), (0, 1, 1))

    def test_release_and_repin_uses_new_walk_and_counts_visible_addition_once(self):
        row = self.run_trace([dict(location(1, "a", 2, role="P"), time=1.1),
                              dict(pin(), role="P", time=1.2), dict(pin("release"), role="P", time=1.4),
                              dict(location(2, "a", role="P"), time=1.5),
                              dict(pin(), role="P", time=1.75)], [1])
        self.assertEqual(row["wait_ms"], 750)
        self.assertEqual((row["counts"]["added_waiting"], row["counts"]["added_then_hit"]), (1, 1))
        self.assertEqual(pair_pages({"x": row}, {"x": row})["confirmed->confirmed"], 1)
        with self.assertRaisesRegex(ValueError, "keys"):
            pair_pages({"x": row}, {"x": dict(row, prefix_sha256="changed")})

    def test_zero_hit_and_corrupt_logs(self):
        row = self.run_trace([dict(location(1, "a", 2, role="P"), time=.9)])
        self.assertEqual((row["counts"]["partial_zero_hit"], row["wait_ms"]), (1, 1000))
        for events in ([dict(location(2, "a", 2, role="P"), time=.9)],
                       [dict(location(1, "a", role="P"), time=.9)],
                       [dict(location(1, "a", 2, role="P"), time=.9),
                        dict(location(2, "b", 2, role="P"), time=.8)]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                self.run_trace(events)
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_trace([dict(pin(), role="P", time=1.25), dict(location(1, "a", role="P"), time=1.5)], [1])


if __name__ == "__main__":
    unittest.main()
