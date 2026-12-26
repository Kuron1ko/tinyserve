import unittest

from pd.policy import PrefillJob, PrefillPolicy


def make_policy(policy="adaptive", budget=1024):
    return PrefillPolicy(512, budget, block_size=256,
                         long_compute_chunk_tokens=1024, policy=policy)


def counts(plan):
    return [(s.request_id, s.count) for s in plan]


class AdaptivePrefillTests(unittest.TestCase):
    def test_contested_long_turn_makes_room_for_waiting_short(self):
        def setup(mode):
            scheduler = make_policy(mode)
            scheduler.add(PrefillJob("first_short", 64))
            scheduler.schedule()  # the next turn prefers a long request
            scheduler.add(PrefillJob("long", 3500))
            scheduler.add(PrefillJob("short", 512))
            return scheduler

        fixed = setup("mixed")
        adaptive = setup("adaptive")
        self.assertEqual(counts(fixed.schedule()), [("long", 1024)])
        self.assertEqual(counts(adaptive.schedule()), [("long", 512), ("short", 512)])
        self.assertEqual(counts(adaptive.schedule()), [("long", 1024)])
        self.assertEqual(adaptive.adaptive_stats.metrics(), {
            "adaptive_contended_forwards": 1,
            "adaptive_limited_forwards": 1,
            "adaptive_limited_long_slices": 1,
            "adaptive_withheld_proposal_tokens": 512,
        })

    def test_budget_already_limits_long_in_mixed_batch(self):
        scheduler = make_policy()
        scheduler.add(PrefillJob("short", 450))
        scheduler.add(PrefillJob("long", 2000))
        self.assertEqual(counts(scheduler.schedule()), [("short", 450), ("long", 512)])
        self.assertEqual(scheduler.adaptive_stats.contended_forwards, 1)
        self.assertEqual(scheduler.adaptive_stats.limited_forwards, 0)

    def test_uncontended_preserves_single_request_and_multi_long_caps(self):
        scheduler = make_policy(budget=1536)
        scheduler.add(PrefillJob("a", 5000))
        self.assertEqual(counts(scheduler.schedule()), [("a", 1536)])
        scheduler.add(PrefillJob("b", 5000))
        self.assertEqual(counts(scheduler.schedule()), [("a", 1024), ("b", 512)])
        self.assertEqual(scheduler.adaptive_stats.contended_forwards, 0)

    def test_cancelled_short_does_not_cap_long(self):
        scheduler = make_policy()
        scheduler.add(PrefillJob("short", 300))
        scheduler.add(PrefillJob("long", 3500))
        scheduler.remove("short")
        self.assertEqual(counts(scheduler.schedule()), [("long", 1024)])
        self.assertEqual(scheduler.adaptive_stats.limited_forwards, 0)

    def test_memory_rejection_does_not_count_a_limited_slice(self):
        scheduler = make_policy()
        scheduler.add(PrefillJob("long", 3500))
        scheduler.add(PrefillJob("short", 140))
        self.assertEqual(scheduler.schedule(lambda *_: False), [])
        self.assertEqual(scheduler.adaptive_stats.contended_forwards, 0)
        self.assertEqual(counts(scheduler.schedule(lambda rid, n: rid == "short")),
                         [("short", 140)])
        self.assertEqual(scheduler.adaptive_stats.contended_forwards, 1)
        self.assertEqual(scheduler.adaptive_stats.limited_long_slices, 0)

    def test_promoted_long_tail_triggers_short_queue_protection(self):
        scheduler = make_policy()
        scheduler.add(PrefillJob("tail", 1124))
        self.assertEqual(counts(scheduler.schedule()), [("tail", 1024)])
        scheduler.add(PrefillJob("long", 2200))
        self.assertEqual(counts(scheduler.schedule()), [("tail", 100), ("long", 512)])
        self.assertEqual(scheduler.adaptive_stats.withheld_proposal_tokens, 256)


if __name__ == "__main__":
    unittest.main()
