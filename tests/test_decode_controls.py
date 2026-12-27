from collections import Counter
from itertools import permutations
import unittest

from scripts.analyze_v2_decode_tasks import summarize
from scripts.run_v2_matrix import jobs
from scripts.v2_plans import optimization_plans


class DecodeControlTests(unittest.TestCase):
    def test_three_arms_balanced_on_each_pair(self):
        plans = optimization_plans({}, {"settings": {}})
        orders = []
        for name in ("dual01", "dual23"):
            runs = list(jobs(plans[name]))
            self.assertEqual(len(runs), 9)
            for i in range(3):
                self.assertEqual(Counter(r["suite"][0] for r in runs[i::3]), Counter("bop"))
            for i in range(0, 9, 3):
                group = runs[i:i+3]
                self.assertEqual(len({r["seed"] for r in group}), 1)
                orders.append(tuple(r["suite"][0] for r in group))
                self.assertEqual({(r["reset"]["overlap_schedule"], r["reset"]["history_batch_pages"])
                                  for r in group}, {(0, 1), (1, 1), (0, 4)})
        self.assertEqual(set(orders), set(permutations("bop")))

    def test_scatter_counts_only_full_uploads(self):
        page = dict(role="D", kind="cache_move", bytes=8, direction="L2->L1",
                    history_batch_id=1, history_batch_size=4, copy_submit_ms=.25)
        pages = [dict(page, history_batch_index=i) for i in range(4)]
        moves = pages + [dict(p, direction="L1->L2", history_batch_id=2) for p in pages]
        moves += [dict(page, history_batch_size=1), dict(page, bytes=0)]
        self.assertEqual(summarize(moves, 0, 4)["triton_scatter_estimate"], 5)
        sample = dict(role="D", kind="metrics", cache=dict(kv_history_scatter4_calls=1))
        stats = summarize(moves + [sample], 0, 4, scatter4=True)
        self.assertEqual((stats["h2d_pages"], stats["h2d_four_page_tasks"]), (5, 1))
        self.assertEqual(stats["triton_scatter_estimate"], 2)
        self.assertEqual(stats["scatter4_sampled"], 1)
        self.assertEqual(stats["h2d_submit_ms"], 1.25)
        with self.assertRaisesRegex(ValueError, "counter"):
            summarize([sample], 0, 4)
        with self.assertRaisesRegex(ValueError, "counter"):
            summarize([sample, dict(sample, cache=dict(kv_history_scatter4_calls=0))], 0, 4, scatter4=True)
        with self.assertRaises(ValueError):
            summarize([], 0, 1, scatter4=True)

    def test_count_tasks_and_future_rows(self):
        first = dict(role="D", kind="decode_batch", rids=["a", "b"], batch_id=1,
                     lookahead=False, future_rows=0)
        second = dict(first, rids=["b", "c"], batch_id=2, lookahead=True, future_rows=1)
        page = dict(role="D", kind="cache_move", bytes=1024, direction="L1->L2",
                    history_batch_id=3, history_batch_index=0, history_batch_size=2)
        tail = dict(page, history_batch_index=1)
        events = [first, second, page, tail, dict(page, bytes=0), dict(page, role="P")]
        stats = summarize(events, 1, 4)
        self.assertEqual((stats["lookahead"], stats["future_rows"]), (1, 1))
        self.assertEqual((stats["pages"], stats["tasks"], stats["copied_bytes"]), (2, 1, 2048))
        for bad in ([page], [page, page], [page, dict(tail, direction="L2->L1")],
                    [first, dict(second, future_rows=2)]):
            with self.assertRaises(ValueError):
                summarize(bad, 1, 4)
