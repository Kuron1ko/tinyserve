import unittest

from scripts.analyze_v2_queued_leaves import lower_bound, replay
from tests.test_v2_prefix_gap import location, lookup, request


class QueuedLeavesTests(unittest.TestCase):
    def test_exclude_potential_writeback_children_and_all_unlocated_busy_pages(self):
        parents = dict(a="", b="", c="", d="", e="d", f="c")
        host = set("abcde")
        # c has a GPU-only child. d has a host child. b is the sole alternative.
        args = ({"f"}, host, parents)
        self.assertEqual(lower_bound(*args, 5, set(), {"a", "e"}), 1)
        self.assertEqual(lower_bound(*args, 4, set(), {"a", "e"}), 0)
        self.assertEqual(lower_bound(*args, 4, {"e"}, {"a", "e"}), 1)
        self.assertEqual(lower_bound(*args, 4, {"b"}, {"a", "e"}), 0)
        with self.assertRaises(ValueError):
            lower_bound(*args, 5, {"b"}, {"a"})

    @staticmethod
    def trace(arrival=2.5):
        entries, results, events = [], [], []
        for i, t in enumerate((0, 1, 1.1, arrival)):
            session = "s" if i < 3 else "t"
            turn = i if i < 3 else 0
            entry = dict(client_id=str(i), session_id=session, turn=turn, prompt_tokens=768,
                         requested_output_tokens=1, reusable_pages=3 if turn else 0)
            entries.append(entry)
            results.append(dict(entry, request_id=str(i), ok=True))
            # Global request records need not be interleaved in P time order.
            events.append(dict(request(i), role="global", time=t, session=session, turn=turn))

        def query(i, t):
            keys = list("abc" if i < 3 else "xyz")
            session = entries[i]["session_id"]
            events.extend([dict(lookup("P", i), time=t, keys=keys, session=session),
                           dict(kind="prefill_step", role="P", rid=str(i), start=0, tokens=768, time=t+.1),
                           dict(lookup("D", i), keys=keys, session=session),
                           dict(kind="token", role="D", rid=str(i), index=0)])

        query(0, .1)
        for v, key in enumerate("ax", 1):
            events.append(dict(kind="cache_idle", role="P", level=2, pages=v, time=.3*v))
            events.append(dict(location(v, key, 2, role="P"), time=.3*v+.01, parent=""))
        events.extend([dict(kind="cache_evict", role="P", level=2, page=0, key="a", version=1,
                            reason="watermark", time=2),
                       dict(location(3, "a", 2, remove=1, role="P"), time=2.01, parent=""),
                       dict(kind="cache_idle", role="P", level=2, pages=1, time=2.02)])
        for i in range(1, 4):
            query(i, 3+i)
        return events, entries, results, 256

    def test_shared_loss_counts_one_deletion_and_two_pages(self):
        report = replay(*self.trace())
        self.assertEqual(report["counts"]["certified_l2_pages"], 2)
        self.assertEqual(report["counts"]["certified_loss_events"], 1)
        self.assertEqual(report["decisions"][0]["losses"],
                         [dict(client_id="1", index=0), dict(client_id="2", index=0)])

    def test_only_already_submitted_requests_exclude_their_full_prompts(self):
        # The first turn of t has no same-session reuse, but may share x.
        self.assertEqual(replay(*self.trace(2.5))["decisions"][0]["alternatives_min"], 1)
        self.assertEqual(replay(*self.trace(1.5))["decisions"][0]["alternatives_min"], 0)

    def test_missing_metadata_or_truncation_fails_closed(self):
        for kind in ("cache_idle", "cache_evict", "location", "token"):
            events, *args = self.trace()
            events.pop(next(i for i, e in enumerate(events) if e["kind"] == kind))
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                replay(events, *args)


if __name__ == "__main__":
    unittest.main()
