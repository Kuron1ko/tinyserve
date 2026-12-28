import unittest

from scripts.check_v2_prefill_replay import (PAGE, containing, destinations, physical_layout,
                                            summarize, validate_control)


class ReplayTests(unittest.TestCase):
    def test_shared_prefix_and_partial_tail(self):
        batch = [("a", PAGE, PAGE+1, [1, 4, 3]), ("b", PAGE, 2, [1, 2])]
        pages, slots = destinations(batch)
        self.assertEqual(pages, [4, 3, 2])
        self.assertEqual(slots, list(range(4*PAGE, 5*PAGE)) + [3*PAGE, 2*PAGE, 2*PAGE+1])

    def test_reject_aliases_and_invalid_shapes(self):
        for bad in ([], [("a", 0, 1, [0])], [("a", 1, 1, [2])],
                    [("a", 0, PAGE+1, [1])], [("a", PAGE, 1, [1, 1])],
                    [("a", 0, 1, [3]), ("b", PAGE, 1, [3, 4])],
                    [("a", 0, 1, [3]), ("b", 0, 1, [3])],
                    [("a", 0, 1, [3]), ("a", 0, 1, [4])]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                destinations(bad)

    def test_restore_overwritten_page_and_keep_resident_prefix(self):
        batches = [[("a", 0, PAGE, [1])], [("b", 0, PAGE, [2])],
                   [("a2", PAGE, PAGE, [1, 3])], [("a2", 2*PAGE, 1, [1, 3, 4])]]
        refs = {"a": [3], "b": [3], "a2": [3, 1, 2]}
        out = list(physical_layout(batches, refs, 3))
        self.assertEqual(out[0][2], {3: 4})
        self.assertEqual(out[2], ([("a2", PAGE, PAGE, [3, 1])], {3: 4}, {1: 6}))
        self.assertEqual(out[3][1], {})

    def test_fail_closed_on_physical_collisions_and_missing_sources(self):
        batches = [[("a", 0, PAGE, [1])], [("b", PAGE, PAGE, [1, 2])]]
        for table in ([1, 1], [1], [1, 3], [0, 1]):
            with self.assertRaises(ValueError):
                list(physical_layout(batches, {"a": [1], "b": table}, 2))
        with self.assertRaises(ValueError):
            list(physical_layout(batches[1:], {"b": [1, 2]}, 2))

    def test_control_only(self):
        cfg = dict(max_batched_tokens=1024, max_model_len=16384, input_staging="prefill")
        item = dict(request_id="a", index=0, output_token_ids=[0], ok=True)
        validate_control(cfg, [item])
        for override in (dict(prefill_history_mask=1), dict(prefill_chunk_recheck=1),
                         dict(max_batched_tokens=512), dict(input_staging="decode")):
            with self.assertRaises(ValueError):
                validate_control(cfg | override, [item])
        for bad in ([], [item, item], [dict(item, ok=False)], [dict(item, output_token_ids=[])]):
            with self.assertRaises(ValueError):
                validate_control(cfg, bad)

    def test_use_total_time_not_average_percentage(self):
        result = summarize([dict(tokens=1, samples=1, off=1, on=2),
                            dict(tokens=512, samples=0, off=9, on=6)])
        self.assertEqual((result["tokens"], result["sampled"]), (513, 1))
        self.assertAlmostEqual(result["change_pct"], -20)
        self.assertIsNone(summarize([])["change_pct"])

    def test_target_keeps_peer_cost_separate_from_token_count(self):
        rows = [dict(tokens=768, samples=1, off=9, on=6, rows=[(25, 0, 512), (4, 0, 256)])]
        target = containing(rows, 25)
        self.assertEqual((target["tokens"], target["target_tokens"]), (768, 512))
        self.assertEqual((target["mixed_batches"], target["off_ms"]), (1, 9))
        self.assertEqual(containing(rows, 26)["target_tokens"], 0)
