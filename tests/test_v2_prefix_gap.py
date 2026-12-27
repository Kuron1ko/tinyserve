import unittest

from scripts.analyze_v2_prefix_gap import replay


def request(i):
    return dict(kind="request", rid=str(i), client_id=str(i), session="s", turn=i,
                prompt_tokens=768, block_size=256)


def lookup(role, i, hits=0):
    return dict(kind="cache_lookup", rid=str(i), role=role, session="s", keys=["a", "b", "c"],
                limit=2 if role == "P" else 3, levels=[1]*hits, matched_tokens=256*hits,
                l1_pages=hits, l2_pages=0)


def location(v, key, level=1, remove=None, role="D"):
    return dict(kind="location", role=role, version=v, replica_version=remove or v,
                key=key, level=level, present=remove is None)


def pin(action="hit"):
    return dict(kind="cache_ref", role="D", rid="1", action=action, page=1, version=4)


class PrefixGapTests(unittest.TestCase):
    def setUp(self):
        self.entries = [dict(client_id=str(i), turn=i, session_id="s", prompt_tokens=768,
                             reusable_pages=3*i, requested_output_tokens=1) for i in range(2)]
        self.results = [dict(e, request_id=str(i), ok=True) for i, e in enumerate(self.entries)]
        self.head = [request(0), lookup("P", 0), lookup("D", 0),
                     dict(kind="token", role="D", rid="0", index=0), request(1)]
        self.tail = [lookup("P", 1), dict(kind="token", role="D", rid="1", index=0)]

    def run_trace(self, *events):
        return replay([*self.head, *events, *self.tail], self.entries, self.results, 256)

    def test_retry_uses_last_pin_and_counts_a_duplicate_replica_once(self):
        item = self.run_trace(location(1, "a"), pin(), pin("release"),
                              location(2, "b"), location(3, "b", 2), location(4, "c", 2),
                              pin(), location(5, "b", remove=2), lookup("D", 1, 1))
        c = item["counts"]["D"]
        self.assertEqual((c["total"], c["confirmed"], c["visible_unused"], c["remaining_gap"]),
                         (3, 1, 2, 0))
        self.assertEqual(c["visible_stable"], 2)
        # P cannot reuse a full final page of an aligned prompt or count D's copies.
        p = item["requests"][1]["P"]
        self.assertEqual((p["total"], p["excluded_by_limit"], p["remaining_gap"]), (2, 1, 2))

    def test_async_republication_is_not_a_stable_replica(self):
        c = self.run_trace(location(1, "a"), location(2, "b", 2), pin(),
                           location(3, "b", 2, remove=2), location(4, "b", 2),
                           location(5, "c"), lookup("D", 1, 1))["counts"]["D"]
        self.assertEqual((c["visible_unused"], c["visible_stable"], c["visible_changed"]), (2, 0, 2))

    def test_zero_hit_stops_at_gap_and_late_publication_cannot_fill_it(self):
        c = self.run_trace(location(1, "a", 2), location(2, "c"), lookup("D", 1),
                           location(3, "b"))["counts"]["D"]
        self.assertEqual((c["visible_no_pin"], c["visible_unused"], c["remaining_gap"]), (1, 1, 2))

    def test_broken_log_and_wrong_plan_fail_closed(self):
        for events in ([], [location(2, "a"), lookup("D", 1)],
                       [location(1, "a"), location(2, "a", remove=9), lookup("D", 1)],
                       [lookup("D", 1, 1)], [dict(kind="reset"), lookup("D", 1)]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                self.run_trace(*events)
        self.results[-1]["prompt_tokens"] = 700
        with self.assertRaisesRegex(ValueError, "plan"):
            self.run_trace(lookup("D", 1))
        self.results[-1]["prompt_tokens"] = 768
        self.tail.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.run_trace(lookup("D", 1))
