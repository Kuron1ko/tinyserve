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
