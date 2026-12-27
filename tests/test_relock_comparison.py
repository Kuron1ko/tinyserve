import unittest

from scripts.compare_v2_relock import recoveries
from scripts.run_v2_matrix import jobs
from scripts.v2_plans import optimization_plans


class RelockComparisonTests(unittest.TestCase):
    def test_match_by_client_and_count_each_released_prefix_once(self):
        def event(kind, **kw):
            return dict(kind=kind, role="D", rid="a", **kw)

        def page(action, idx):
            return event("cache_ref", action=action, page=idx, version=1)

        events = [event("request", client_id="s"), page("hit", 4)]
        for skipped in [4, 7]:
            events += [
                event("preempt_done", victims=["a"], recompute=[], writeback_pages=2),
                page("hit", 1), page("hit", 2), page("release", 2), page("release", 1),
                page("hit", 1), page("allocate", 3),
                event("recover", source="host", restore_retries_skipped=skipped)]
        victims, resumes, counts = recoveries(events)
        self.assertEqual(victims, [["s"], ["s"]])
        self.assertEqual(resumes, ["s", "s"])
        self.assertEqual(counts, dict(writeback_pages=4, hits=6, released=4, failed_relocks=2,
                                      restored_hits=2, skipped=7))
        with self.assertRaises(ValueError):
            recoveries(events[:-1])
        events[5]["version"] += 1
        with self.assertRaises(ValueError):
            recoveries(events)

    def test_overlap_chains_keep_controls_matched(self):
        plans = optimization_plans({}, {"settings": {}})
        for names, versions in [(("olchain01", "olchain23"), {"A", "B0", "B", "C", "D"}),
                                (("stageChain01", "stageChain23"), {"A", "B0", "B", "C", "D"}),
                                (("stageReturn23",), {"C", "D"}),
                                (("retryChain01", "retryChain23"), {"A", "B0", "B", "C", "D"}),
                                (("olstage01",), {"B0", "B"}), (("olreturn23",), {"C", "D"})]:
            group = [job for name in names for job in jobs(plans[name])]
            self.assertEqual(len(group), 5 * len(versions))
            self.assertEqual({(job["seed"], job["variant"]) for job in group},
                             {(s, v) for s in range(5) for v in versions})
            for job in group:
                self.assertEqual(job["reset"]["overlap_schedule"], 1)
                self.assertEqual(job["reset"].get("reuse_staging_refusal", 0),
                                 int(names[0].startswith(("stage", "retryChain"))))
                self.assertEqual(job["reset"].get("input_staging", "legacy"),
                                 "prefill" if names[0].startswith("stage") else "legacy")
                self.assertEqual(job["reset"].get("history_batch_pages", 1), 1)
