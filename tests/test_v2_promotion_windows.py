from collections import Counter
import unittest

from scripts.analyze_v2_promotion_windows import OUTCOMES, Pool, account_window, replay, window
from tests.test_v2_prefix_gap import location, lookup, request


CFG = dict(gpu_pages_p=4, gpu_high=.75, gpu_low=.25, block_size=256)


def ref(p, action="allocate", version=1):
    return dict(kind="cache_ref", page=p, action=action, version=version, refs=int(action != "release"))


class PromotionWindowsTests(unittest.TestCase):
    def test_strict_upper_never_restarts_after_a_gap(self):
        host = dict(a=1, b=2, c=3, d=4, e=5)
        suffix = list(host.items())
        row = Counter()
        for offset, size, slots in [(0, 1, 5), (1, 1, 2), (2, 2, 1), (4, 1, 1)]:
            account_window(row, offset, window(suffix[offset:], size, host, {}, (), slots, None, not offset))
        self.assertEqual((row["promotable"], row["whole_chunks"], row["whole_chunk_pages"]), (4, 3, 3))
        self.assertEqual((row["strict_chunks_upper"], row["strict_chunk_pages_upper"],
                          row["strict_requests_upper"]), (2, 2, 1))

    def test_ineligible_first_chunk_blocks_even_a_complete_later_chunk(self):
        host = dict(a=1, b=2, c=3)
        suffix = list(host.items())
        for gpu, incoming, slots, drain in [({"b": 2}, (), 3, None), ({}, {"b"}, 3, None),
                                             ({}, (), 1, None), ({}, (), 3, "uncertain"), ({}, (), 3, "drain")]:
            with self.subTest(gpu=gpu, incoming=incoming, slots=slots, drain=drain):
                row = Counter()
                account_window(row, 0, window(suffix, 2, host, gpu, incoming, slots, drain, True))
                account_window(row, 2, window(suffix[2:], 1, host, {}, (), 3, None, False))
                self.assertEqual(row["whole_chunks"], 1)
                self.assertEqual((row["strict_chunks_upper"], row["strict_chunk_pages_upper"],
                                  row["strict_requests_upper"]), (0, 0, 0))

    def test_skip_replaced_in_flight_and_discontinuous_copies(self):
        host = dict(a=1, b=2, c=3, d=4, e=5)
        suffix = list(host.items())
        host["b"] = 6
        row = window(suffix, 5, host, {"c": 7}, {"d"}, 5, None, True)
        self.assertEqual([row[k] for k in OUTCOMES], [1, 0, 0, 0, 1, 1, 1, 1])
        # Page e is reachable once the earlier chunk has actually run.
        tail = window(suffix[4:], 1, host, {}, (), 2, None, False)
        self.assertEqual((tail["promotable"], tail["whole_chunks"], tail["first_chunk"]), (1, 1, 0))

    def test_first_suffix_is_separate_and_partial_chunk_does_not_count_as_whole(self):
        host = dict(a=1, b=2, c=3)
        row = window(list(host.items()), 1, host, {}, (), 2, None, True)
        self.assertEqual((row["first_chunk"], row["first_suffix"], row["candidates"]), (1, 2, 1))
        partial = window(list(host.items()), 4, host, {}, (), 2, None, True)
        self.assertEqual((partial["promotable"], partial["watermark"], partial["whole_chunks"]), (2, 1, 0))
        blocked = window(list(host.items()), 3, host, {}, (), 2, "drain", True)
        self.assertEqual((blocked["drain"], blocked["watermark"]), (2, 1))

    def test_host_removal_must_match_the_current_replica(self):
        pool = Pool(CFG, [])
        pool.location([location(8, "x", 2, role="P")], 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pool.location([location(9, "x", 2, role="P")], 0)
        with self.assertRaisesRegex(ValueError, "Stale"):
            pool.location([location(10, "x", 2, remove=7, role="P")], 0)

    def test_unpublished_h2d_uses_a_slot_and_versions_must_match(self):
        move = dict(kind="cache_move", direction="L2->L1", key="x", page=1, time=1.1, elapsed_ms=200)
        pool = Pool(CFG, [move])
        self.assertEqual(pool.before_alloc(2, 1), (1, None))
        self.assertEqual(pool.pending, {1: "x"})
        pool.ref(ref(2), "a")
        pool.location([location(1, "x", role="P"), move], 0)
        self.assertEqual((pool.pending, pool.gpu), ({}, {"x": 1}))
        with self.assertRaisesRegex(ValueError, "Stale"):
            pool.ref(ref(2, "release", version=2), "a")
        with self.assertRaisesRegex(ValueError, "FIFO"):
            Pool(CFG, []).before_alloc(2, 1)
        with self.assertRaisesRegex(ValueError, "H2D"):
            Pool(CFG, [move]).before_alloc(2, .2)
        with self.assertRaisesRegex(ValueError, "FIFO"):
            Pool(dict(CFG, reuse_evicted_pages=1), [])

    def test_drain_after_high_until_low_and_private_page_return(self):
        pool = Pool(CFG, [])
        for p in range(1, 4):
            self.assertEqual(pool.before_alloc(p, 1), (3-p, None))
            pool.ref(ref(p), str(p))
        pool.ref(ref(3, "release"), "3")
        self.assertEqual(pool.before_alloc(4, 2), (0, "uncertain"))
        pool.ref(ref(2, "release"), "2")
        self.assertEqual(pool.before_alloc(4, 3), (1, None))

    def test_backed_eviction_proves_drain_in_the_hysteresis_band(self):
        pool = Pool(dict(CFG, gpu_pages_p=5, gpu_high=.8, gpu_low=.2), [])
        for p in range(1, 5):
            pool.before_alloc(p, 1)
            pool.ref(ref(p), str(p))
            pool.location([location(p, str(p), role="P")], 0)
            pool.ref(ref(p, "release"), str(p))
        for p, expected in [(4, (0, "drain")), (3, (1, "drain")), (2, (2, None))]:
            pool.location([location(p, str(p), 2, role="P"),
                           dict(kind="cache_evict", page=p, key=str(p), reason="watermark"),
                           location(10+p, str(p), remove=p, role="P")], 2)
            self.assertEqual(pool.before_alloc(5, 2), expected)

    def test_replay_uses_first_pin_and_same_l2_generation(self):
        # Two turns share three whole pages. P needs the last token for logits.
        entries = [dict(client_id=str(i), index=i, turn=i, session_id="s", prompt_tokens=768,
                        reusable_pages=3*i, requested_output_tokens=1) for i in range(2)]
        results = [dict(e, request_id=str(i), ok=True) for i, e in enumerate(entries)]
        events = []

        def add(i, *rows):
            for row in rows:
                events.append(dict({"rid": str(i), "role": "P"}, **row, time=len(events)))

        add(0, dict(request(0), role="global"), lookup("P", 0), ref(1), ref(2), ref(3),
            dict(kind="prefill_step", start=0, tokens=768))
        for p, key in enumerate("abc", 1):
            add(0, location(p, key, role="P"), ref(p, "release"))
        for version, key, page in ((4, "c", 3), (6, "b", 2)):
            add(0, location(version, key, 2, role="P"),
                dict(kind="cache_evict", page=page, key=key, reason="watermark"),
                location(version+1, key, remove=page, role="P"))
        add(0, lookup("D", 0), dict(kind="token", role="D", index=0))
        add(1, dict(request(1), role="global"), ref(1, "hit"),
            location(8, "b", 2, remove=6, role="P"), location(9, "b", 2, role="P"),
            lookup("P", 1, 1), ref(4), ref(3, version=2),
            dict(kind="prefill_step", start=256, tokens=512), ref(3, "release", 2),
            ref(4, "release"), ref(1, "release"), lookup("D", 1), dict(kind="token", role="D", index=0))
        row = replay(events, entries, results, CFG)[1]
        self.assertEqual((row["eligible"], row["confirmed"], row["candidates"]), (2, 1, 1))
        self.assertEqual((row["lost_replica"], row["promotable"]), (1, 0))
        self.assertEqual(row["strict_chunk_pages_upper"], 0)
        with self.assertRaisesRegex(ValueError, "Unfinished"):
            replay([e for e in events if e.get("action") != "release" or e["rid"] != "1"],
                   entries, results, CFG)


if __name__ == "__main__":
    unittest.main()
