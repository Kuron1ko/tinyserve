import unittest

from scripts.compare_v2_sessions import compare, timeline


def records(wait=1.0):
    a = dict(client_id="a", root_id="root", root_arrival_s=1.0, depends_on=[], ok=True,
             planned_arrival_s=1.0, actual_send_s=1.0, duration_s=wait+1.,
             completion_s=2.+wait, token_times_s=[wait])
    b = dict(a, client_id="b", depends_on=["a"], dependency_wait_s=2.,
             planned_arrival_s=4.+wait, actual_send_s=4.+wait, duration_s=.5,
             completion_s=4.5+wait, token_times_s=[.1])
    return [a, b]


class SessionTimeline(unittest.TestCase):
    def test_later_send_moves_first_token_and_end_without_changing_own_ttft(self):
        a, b = timeline(records(1)), timeline(records(2))
        result = compare({0: (a, b)})
        r = result["requests"]["b"]
        self.assertEqual(r["send_ms"]["delta_ms"], 1000)
        self.assertEqual(r["ttft_ms"]["delta_ms"], 0)
        self.assertEqual(r["first_ms"]["delta_ms"], 1000)
        self.assertEqual(result["mean_root_ms"]["delta_ms"], 1000)
        self.assertEqual(result["requests"]["a"]["replace_one_ttft_p99_ms"]["paired_pct"], 0)
        self.assertGreater(r["replace_one_ttft_p99_ms"]["paired_pct"], 0)
        self.assertEqual(b["last"], "b")

    def test_reject_invalid_clock_and_unpaired_sessions(self):
        for change in (dict(planned_arrival_s=15), dict(completion_s=11), dict(ok=False),
                       dict(client_id="a"), dict(token_times_s=[1]), dict(root_arrival_s=2)):
            rows = records()
            rows[1].update(change)
            with self.assertRaises(ValueError):
                timeline(rows)
        with self.assertRaisesRegex(ValueError, "Different requests"):
            compare({0: (timeline(records()), timeline(records()[:1]))})
