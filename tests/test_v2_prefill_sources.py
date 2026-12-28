import unittest

from scripts.refine_v2_prefill_sources import PAGE, direct_owners, producers


def req(rid, action, page=7, generation=1):
    return dict(kind="cache_ref", role="D", rid=rid, action=action, page=page, version=generation)


def grant(rid, n=0):
    return dict(kind="reserve_decision", role="D", rid=rid, layer="gpu",
                locked_pages=n, matched=n*PAGE)


class OriginTests(unittest.TestCase):
    def test_failed_attempt_and_reused_physical_page(self):
        events = [req("a", "allocate"), grant("a"), req("r", "hit"), req("r", "release"),
                  req("a", "release"), req("b", "allocate", generation=2), grant("b"),
                  req("r", "hit", generation=2), grant("r", 1)]
        self.assertEqual(direct_owners(events, "r", 1), ["b"])

    def test_direct_only(self):
        events = [req("a", "allocate"), grant("a"), req("r", "hit"), grant("r", 1)]
        with self.assertRaises(ValueError):
            direct_owners(events, "r", 2)
        events[1]["layer"] = "cpu"
        with self.assertRaises(ValueError):
            direct_owners(events, "r", 1)
        with self.assertRaises(ValueError):
            direct_owners([dict(role="D", kind="preempt_plan")] + events, "r", 1)

    def test_d_sender_can_reuse_another_writer(self):
        steps = [(1, "a", 0, PAGE, [], [(7, 1)]),
                 (1, "b", 0, PAGE, [], [(8, 1)]),
                 (2, "p", PAGE, 3, [(8, 1)], [(7, 2)]),
                 (3, "t", PAGE, 1, [(7, 1)], [(9, 1)])]
        records = {rid: dict(input_sha256=rid, input_tokens=start+n) for _, rid, start, n, _, _ in steps}
        turns, decode = producers(steps, records, "t", ["p"])
        self.assertEqual([r["digest"] for r in turns], ["b", "a", "t"])
        self.assertEqual(turns[-1]["source_turns"], [1])
        self.assertEqual(decode, [[0, 0]])
        self.assertEqual(turns[0]["batches"][0][0], [False, 0, PAGE, PAGE])
        with self.assertRaises(ValueError):
            producers(steps, records, "t", ["p", "a"])
