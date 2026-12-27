import unittest

from scripts.analyze_v2_polling import checkpoints, measure, shifted, summary, timeline


def pin(p, generation=1, rid="a"):
    return [
        dict(kind="cache_idle", level=2, pages=1),
        dict(kind="cache_idle", level=2, pages=0),
        dict(kind="cache_ref", action="hit", rid=rid, page=p, version=generation, refs=1, time=p),
    ]


def publish(p, *, reason="demand", size=16):
    return [
        dict(kind="location", level=1, present=True, key=str(p)),
        dict(kind="cache_move", direction="L2->L1", page=p, key=str(p), reason=reason, bytes=size),
    ]


class PollingTests(unittest.TestCase):
    def test_overlapped_submissions_have_no_unique_poll_target(self):
        with self.assertRaisesRegex(ValueError, "overlap scheduling"):
            timeline([dict(kind="decode_batch", batch_id=1)])

    def test_submission_order_not_callback_order(self):
        # The prefetch is pinned before its publication. A zero-byte demand
        # has the same lifetime as a physical copy but no submission.
        events = ([dict(kind="decode_batch")] + pin(1) + pin(2) + pin(3) + pin(4)
                  + pin(5, rid="b") + publish(2, size=0) + publish(4)
                  + publish(3, reason="prefetch") + publish(1) + publish(5)
                  + [dict(kind="decode_step", runner_end=.5, time=6)])
        groups, steps = timeline(events)
        self.assertEqual(sorted([t for _, _, t in g] for g in groups), [[1, 4], [5]])
        self.assertEqual(checkpoints(groups, steps, 1, 0), {1: 5000})
        self.assertEqual(checkpoints(groups, steps, 2, 0), {})

    def test_reassignment_and_shared_pin(self):
        events = (pin(1) + publish(1) + pin(1, 2, "b") + pin(1, 2, "c") + publish(1))
        groups, _ = timeline(events)
        self.assertEqual(sorted(g[0][0] for g in groups), [2, 7])
        with self.assertRaisesRegex(ValueError, "Cannot match"):
            timeline(pin(1) + publish(1) + publish(1))
        with self.assertRaisesRegex(ValueError, "Cannot match"):
            timeline(pin(1, 2) + publish(1))
        with self.assertRaisesRegex(ValueError, "generation"):
            timeline([dict(kind="cache_ref", action="allocate", page=1, version=2)])

    def test_cut_must_have_following_page_and_result_eligible(self):
        groups = [[(i, 1, i / 1000) for i in range(1, 10)]]
        steps = {1: (.0038, .010)}
        self.assertAlmostEqual(checkpoints(groups, steps, 4, 0)[1], 6)
        self.assertAlmostEqual(checkpoints(groups, steps, 4, .5)[1], 2)
        self.assertEqual(checkpoints(groups, steps, 9, 0), {})
        self.assertEqual(checkpoints(groups, {1: (.009, .010)}, 4, 0), {})
        self.assertEqual(checkpoints(groups, {1: (.001, .004)}, 4, 0), {})

    def test_conserve_per_request_and_allow_tail_to_worsen(self):
        rows = [dict(client_id=rid, batch_id=b, client_ms=t)
                for b, rid, t in [(1, "a", 20), (1, "b", 1), (2, "b", 10), (3, "a", 18)]]
        self.assertEqual(shifted(rows, {}, "client_ms"), [20, 1, 10, 18])
        self.assertEqual(shifted(rows, {1: 5}, "client_ms"), [15, 0, 11, 23])
        m = measure(rows, {1: 5}, "client_ms")
        self.assertEqual(m["mean_ms"], m["shifted_mean_ms"])
        self.assertGreater(m["shifted_p99_ms"], m["p99_ms"])
        self.assertEqual((m["left_tail"], m["entered_tail"]), (1, 1))

    def test_adjacent_advances_and_last_token(self):
        rows = [dict(client_id="a", batch_id=b, d_ms=10) for b in range(1, 4)]
        self.assertEqual(shifted(rows, {1: 6, 2: 5, 3: 1}, "d_ms"), [4, 11, 14])

    def test_repeat_is_not_an_independent_seed(self):
        def sample(ms):
            values = dict(p99_ms=10, mean_ms=10, shifted_p99_ms=ms, shifted_mean_ms=ms,
                          left_tail=1, entered_tail=0)
            return dict(polling={t: dict(counts=dict(gaps=4), d=values, client=values)
                                 for t in ("0", "0.5", "1")})

        rows = [sample(i) for i in (8, 9, 16, 2)]
        report = summary({0: rows}, repeated=True)
        self.assertEqual(report["on"]["0"]["client_p99_ms"]["after"], 4)
        self.assertEqual(report["off"]["1"]["d_p99_ms"]["after"], 12)
        self.assertEqual(report["on"]["0.5"]["d_p99_ms"]["n"], 1)
        self.assertEqual(report["off"]["0"]["counts"]["gaps"], 8)
        single = summary({0: rows[:2]}, repeated=False)
        self.assertEqual(single["on"]["0"]["client_p99_ms"]["after"], 9)
