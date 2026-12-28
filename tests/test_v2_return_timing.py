import unittest

from scripts.analyze_v2_return_timing import classify, credits, summarize


def turn(i, due, *, session="a", length=768, reusable=2):
    return dict(index=i, client_id=f"{session}-{i}", request_id=str(i), session_id=session, turn=i,
                depends_on=[f"{session}-{i-1}"] if i else [], fixed_arrival_s=due,
                planned_arrival_s=due, actual_send_s=due+10*i, ok=True, token_times_s=[.02],
                ttft_ms=20, prompt_tokens=length, reusable_pages=reusable if i else 0)


def lookup(r, hits):
    rid, sid, length = r["request_id"], r["session_id"], r["prompt_tokens"]
    return [dict(kind="request", rid=rid, role="global", block_size=256, session=sid, turn=r["turn"],
                 client_id=r["client_id"], time=r["actual_send_s"]),
            dict(kind="cache_lookup", rid=rid, role="P", session=sid, keys=list("abc")[:length//256],
                 limit=(length-1)//256, levels=[1]*hits, matched_tokens=hits*256)]


def step(r, start=0, stop=None, kind="prefill_step"):
    return dict(kind=kind, role="P", rid=r["request_id"], start=start,
                tokens=(stop or r["prompt_tokens"])-start, time=r["actual_send_s"]+1)


class ReturnTimingTests(unittest.TestCase):
    def test_prior_intervals_and_boundaries(self):
        rows = [turn(i, t) for i, t in enumerate([0, 4, 7, 13, 14])]
        stats = classify(rows[::-1], 1)
        self.assertEqual([stats[i]["bucket"] for i in range(len(rows))],
                         ["initial", "first_return", "within", "late", "early"])
        self.assertEqual(stats[3]["prior_mean_s"], 3.5)
        self.assertEqual(stats[3]["interval_s"], 6)
        self.assertIsNone(stats[1]["prior_mean_s"])
        rows[2] = turn(2, 9)
        self.assertEqual(classify(rows[:3], 1)[2]["bucket"], "within")

    def test_inconsistent_schedule_or_session(self):
        a, b = turn(0, 0), turn(1, 2)
        for bad in (dict(b, session_id="wrong"), dict(b, fixed_arrival_s=1),
                    dict(b, depends_on=["another"]), dict(b, turn=2), dict(b, index=0)):
            with self.assertRaises(ValueError):
                classify([a, bad], 1)
        with self.assertRaises(ValueError):
            classify([a, b], 0)

    def test_arrivals_overlap_and_rechecks_are_credited_once(self):
        a, b = turn(0, 0), turn(1, 2, reusable=3)
        events = lookup(a, 0) + [step(a, 0, 256)] + lookup(b, 0)
        events += [step(a, 256), step(b, 0, 512, "prefill_reuse"), step(b, 512)]
        stats, _ = credits([a, b], events, 256)
        # The identical last page is excluded by the P sampling boundary.
        self.assertEqual(stats[1]["plan_pages"], 2)
        # At lookup only one full page had been computed by this session.
        self.assertEqual(stats[1]["reusable_pages"], 1)
        self.assertEqual(stats[1]["hit_pages"], 2)
        self.assertEqual(stats[1]["saved_pages"], 1)
        self.assertEqual(stats[1]["forward_tokens"], 256)

    def test_cross_session_hit_and_invalid_progress(self):
        a = turn(0, 0)
        events = lookup(a, 1) + [step(a, 256)]
        stats, _ = credits([a], events, 256)
        self.assertEqual((stats[0]["hit_pages"], stats[0]["saved_pages"]), (1, 0))
        for invalid in (lookup(a, 1)+[step(a, 0)], events[:-1], events + [events[1]],
                        [dict(events[0], turn=1), *events[1:]], [events[0], dict(events[1], session="b"), events[2]]):
            with self.assertRaises(ValueError):
                credits([a], invalid, 256)

    def test_sum_pages_but_average_ttft(self):
        def pair(n):
            a = dict(ttft_ms=20, plan_pages=2, reusable_pages=2, saved_pages=1,
                     hit_pages=1, forward_tokens=512, slo_met=1)
            return {"C": a, "D": dict(a, ttft_ms=20+n*5, saved_pages=1+n, hit_pages=1+n,
                                       forward_tokens=512-n*256, slo_met=int(n <= 0))}
        groups = {"fixed01": {"requests": {2: pair(-1), 3: pair(1)}},
                  "fixed02": {"requests": {2: pair(-1), 3: pair(0)}}}
        stats = summarize(groups, [2, 3])
        self.assertEqual(stats["paired_requests"], 4)
        self.assertEqual(stats["saved_pages_delta"], -1)
        self.assertEqual(stats["met_delta"], -1)
        self.assertEqual(stats["most_slo_losses"][0]["index"], 3)
        self.assertEqual(stats["ttft_mean_delta_ms"], -1.25)
        self.assertEqual(stats["ttft_faster_rounds"], 1)
        self.assertEqual(stats["most_lost"][0]["index"], 2)
        self.assertEqual(stats["most_gained"][0]["index"], 3)


if __name__ == "__main__":
    unittest.main()
