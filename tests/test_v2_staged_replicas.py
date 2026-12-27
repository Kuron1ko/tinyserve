import unittest

from scripts.analyze_v2_staged_replicas import replay, summary


def event(kind, **fields):
    return dict(kind=kind, role="D", rid="r", **fields)


def place(key, version, *, remove=None, level=2):
    return event("location", key=key, version=version, level=level, present=remove is None,
                 replica_version=remove or version)


def receive(seq, end):
    return [event("stage_copy", direction="L1->L2", bytes=16),
            event("state", state="received_chunk", chunk_seq=seq, received_tokens=end)]


def trace():
    # One GPU hit, then two staged chunks of two pages each. The final page is partial.
    return [
        dict(kind="request", rid="r", block_size=4, prompt_tokens=17),
        place("a", 1, level=1), place("b", 2), place("c", 3), place("d", 4),
        event("stage_pages", delta=4),
        event("cache_lookup", keys=list("abcd"), matched_tokens=4),
        event("reserve_decision", matched=4, cpu_pages=4, page_bytes=8, layer="cpu"),
        *receive(0, 12), *receive(1, 17),
        event("occupancy", reason="promotion"),
        event("stage_copy", direction="L2->L1", bytes=32), event("stage_pages", delta=-4),
    ]


class StagedReplicasTest(unittest.TestCase):
    def test_whole_pages_chunks_and_lifetime(self):
        events = trace()
        events.insert(-3, place("d", 5, remove=4))
        events.insert(-2, place("c", 6, remove=3))
        result = summary(replay(events))
        self.assertEqual(result["staged_pages"], 4)
        self.assertEqual(result["full_pages"], 3)
        self.assertEqual(result["grant_pages"], 3)
        self.assertEqual(result["stable_pages"], 3)
        self.assertEqual(result["stable_bytes"], 24)
        self.assertEqual(result["stable_pct"], 75)
        self.assertEqual(result["whole_chunk_pages"], 2)
        self.assertEqual(result["through_promotion_pages"], 2)
        self.assertEqual(result["through_h2d_pages"], 1)

    def test_same_key_republished_before_reception_does_not_count(self):
        events = trace()
        events[8:8] = [place("c", 5, remove=3), place("c", 6)]
        result = replay(events)
        self.assertEqual(result["grant_pages"], 3)
        self.assertEqual(result["stable_pages"], 2)
        self.assertEqual(result["stable_prefix_pages"], 1)
        self.assertEqual(result["whole_chunk_pages"], 0)
        self.assertEqual(result["through_h2d_pages"], 2)

    def test_publication_after_grant_is_not_retroactive(self):
        events = trace()
        events.insert(7, events.pop(4))
        result = replay(events)
        self.assertEqual(result["grant_pages"], 2)
        self.assertEqual(result["stable_pages"], 2)

    def test_rejects_lost_events_and_bad_page_counts(self):
        for idx in (2, 8, 9, -1):
            events = trace()
            del events[idx]
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                replay(events)
        events = trace()
        events[8]["bytes"] = 8
        with self.assertRaisesRegex(ValueError, "chunk"):
            replay(events)

    def test_rejects_reuse_instead_of_counting_it_as_wire_traffic(self):
        events = trace()
        events[7]["staged_l2_pages"] = 1
        with self.assertRaisesRegex(ValueError, "control trace"):
            replay(events)

    def test_direct_only_has_no_denominator(self):
        events = [dict(kind="request", rid="r", block_size=4, prompt_tokens=4),
                  event("cache_lookup", keys=["a"], matched_tokens=0),
                  event("reserve_decision", matched=0, cpu_pages=0, layer="gpu")]
        self.assertIsNone(summary(replay(events))["stable_pct"])


if __name__ == "__main__":
    unittest.main()
