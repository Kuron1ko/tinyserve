import unittest

from scripts.analyze_v2_return_pair import analyze, prefix_history, summarize


def publish(k, level, version, t):
    return dict(kind="location", key=k, level=level, time=t, version=version,
                present=True, replica_version=version)


def evict(k, level, version, t):
    return [dict(kind="cache_evict", key=k, level=level, time=t, version=version,
                 reason="watermark", score=2., session=["s"]),
            dict(kind="location", key=k, level=level, time=t, present=False,
                 version=version+10, replica_version=version)]


class ReturnPairTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.events = [], []
        for i, rid in enumerate(("a", "b")):
            at = 2*i
            self.rows.append(dict(index=i+5, client_id=rid, request_id=rid, session_id="s", turn=i,
                                  depends_on=["a"] if i else [], reusable_pages=i*2,
                                  token_times_s=[1.0], ttft_ms=1000))
            for kind, role, offset, extra in [
                    ("request", "global", 0., dict(session="s", turn=i, block_size=256)),
                    ("cache_lookup", "P", .2, dict(keys=list("abc"), session="s", limit=2,
                                                    l1_pages=0, l2_pages=0, levels=[])),
                    ("cache_lookup", "D", .3, dict(levels=[1])),
                    ("prefill_step", "P", .4, dict(start_s=at+.3, tokens=512)),
                    ("prefill_step", "P", .7, dict(start_s=at+.5, tokens=256)),
                    ("reserve_decision", "D", .8, {}),
                    ("token", "D", .9, dict(index=0)),
                    ("state", "P", 1., dict(state="done"))]:
                self.events.append(dict(kind=kind, role=role, time=at+offset, rid=rid, **extra))
        metadata = [publish("a", 2, 1, .5), publish("b", 1, 2, .6), publish("b", 2, 3, .7),
                    *evict("a", 2, 1, 1.25), *evict("b", 2, 3, 2.1)]
        self.events += [dict(e, role="P") for e in metadata]
        self.events.sort(key=lambda e: e["time"])

    def test_active_wall_and_last_copy_are_distinct(self):
        result = analyze(self.rows, self.events, (5, 6))
        second = result["second"]
        self.assertEqual(second["d_hits"], 1)
        for k, expected in dict(to_walk_ms=200, p_span_ms=500, forward_wall_ms=300,
                                between_ms=200, late_grant_ms=100, handoff_ms=100).items():
            self.assertAlmostEqual(second[k], expected)
        self.assertEqual(result["arrival_interval_ms"], 2000)
        self.assertEqual(result["release_to_return_ms"], 1000)
        a, b = result["l2_removals"]
        self.assertEqual((a["phase"], a["last_p_copy"], a["until_return_ms"]), ("before_return", True, 750))
        self.assertEqual((b["phase"], b["last_p_copy"], b["at_walk"]), ("queued", False, "broken_chain"))
        self.assertAlmostEqual(b["until_return_ms"], -100)
        metrics = summarize([result, result])
        self.assertEqual((metrics["l2_before_return"], metrics["l2_queued"], metrics["last_copy_before_return"]),
                         (2, 2, 2))

    def test_first_pin_precedes_confirmation_and_l2_can_be_republished(self):
        events = [publish("x", 2, 1, .5), *evict("x", 2, 1, 1.1), publish("x", 2, 12, 1.2),
                  publish("y", 2, 13, 1.3), publish("x", 1, 14, 2.4), *evict("y", 2, 13, 2.5)]
        counts, rows = prefix_history(events, ["x", "y"], 2., 2.2, dict(time=2.6, levels=[2]), 1., "s")
        self.assertEqual((counts["confirmed"], counts["partial_promotion"]), (1, 1))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["at_walk"], "confirmed")
        with self.assertRaisesRegex(ValueError, "Stale"):
            prefix_history([events[0], *evict("x", 2, 2, 1.1)], ["x"], 2., 2.2,
                           dict(time=2.2, levels=[]), 1., "s")

    def test_reject_unrelated_turns_and_invalid_forward_timestamps(self):
        for change in (dict(session_id="other"), dict(depends_on=[]), dict(turn=2)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "adjacent"):
                analyze([self.rows[0], dict(self.rows[1], **change)], self.events, (5, 6))
        with self.assertRaisesRegex(ValueError, "distinct"):
            analyze(self.rows, self.events, (5, 5))
        step = next(e for e in self.events if e["kind"] == "prefill_step")
        step["start_s"] = 1.
        with self.assertRaisesRegex(ValueError, "forward"):
            analyze(self.rows, self.events, (5, 6))


if __name__ == "__main__":
    unittest.main()
