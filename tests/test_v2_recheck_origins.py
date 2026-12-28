import unittest

from scripts.check_v2_recheck_origins import PAGE, layout


class RecheckOriginsTest(unittest.TestCase):
    def test_promoted_history_uses_original_writer_not_latest_generation(self):
        a, b, c, d = (1, 1), (1, 2), (2, 2), (3, 1)
        rows = [(0., "a", 0, PAGE, [], [a]), (1., "b", 0, PAGE, [], [b]),
                (1., "c", PAGE, 1, [a], [c]), (2., "d", PAGE, 1, [b], [d])]
        ids = {"a": [1]*PAGE, "b": [1]*PAGE, "c": [1]*PAGE+[2], "d": [1]*PAGE+[3]}
        batches, pages = layout(rows, ids)
        self.assertEqual([len(batch) for batch in batches], [1, 2, 1])
        self.assertEqual(batches[1][1][-1], [pages[a], pages[c]])
        self.assertEqual(batches[2][0][-1], [pages[b], pages[d]])
        ids["d"][8] = 7
        with self.assertRaisesRegex(ValueError, "Mismatched tokens"):
            layout(rows, ids)

    def test_duplicate_writes_and_truncation_are_not_replayable(self):
        row = (1., "a", 0, PAGE, [], [(4, 1)])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            layout([row], {"a": [1]*(PAGE+1)})
        with self.assertRaisesRegex(ValueError, "generation"):
            layout([row, (2., "b", 0, PAGE, [], [(4, 1)])], {"a": [1]*PAGE, "b": [1]*PAGE})
