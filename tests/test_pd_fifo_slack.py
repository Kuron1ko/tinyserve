import random
import unittest

from pd.policy import PrefillJob, PrefillPolicy


def scheduler(*jobs, cap=1024, max_seqs=16):
    policy = PrefillPolicy(512, 1024, long_compute_chunk_tokens=cap,
                           max_seqs=max_seqs, policy="fifo_slack")
    for job in jobs:
        policy.add(PrefillJob(*job))
    return policy


def batch(plan):
    return [(s.request_id, s.count) for s in plan]


class FifoSlackTests(unittest.TestCase):
    def test_nominal_forward_bound_at_page_and_budget_boundaries(self):
        for remaining, can_share in [(2500, True), (2048, False), (3072, False), (3073, True),
                                     (2560, True), (2561, False)]:
            with self.subTest(remaining=remaining):
                p = scheduler(("head", remaining), ("short", 400))
                plan = batch(p.schedule())
                self.assertEqual(plan, [("head", 512), ("short", 400)] if can_share else [("head", 1024)])
                self.assertEqual(p.policy_metrics(), {
                    "fifo_slack_bypasses": int(can_share),
                    "fifo_slack_short_tokens": 400 if can_share else 0,
                })

    def test_earliest_original_short_uses_its_uncached_remainder(self):
        p = scheduler(("head", 2500), ("cached_long", 1100, 1024), ("s1", 450, 256), ("s2", 64))
        self.assertEqual(batch(p.schedule()), [("head", 768), ("s1", 194)])
        self.assertEqual(list(p.fifo), ["head", "cached_long", "s2"])
        self.assertEqual(p.policy_metrics()["fifo_slack_short_tokens"], 194)
        p.remove("head")
        self.assertEqual(batch(p.schedule()), [("cached_long", 76), ("s2", 64)])

    def test_fifo_does_not_bypass_unfit_earlier_short(self):
        p = scheduler(("head", 2816), ("s1", 512), ("s2", 64))
        self.assertEqual(batch(p.schedule()), [("head", 1024)])
        self.assertEqual(list(p.fifo), ["head", "s1", "s2"])
        p.remove("s1")
        self.assertEqual(batch(p.schedule()), [("head", 768), ("s2", 64)])

    def test_strict_fifo_when_one_slot_cap_below_budget_or_partial_batch(self):
        p = scheduler(("long", 2500), ("short", 400), max_seqs=1)
        self.assertEqual(batch(p.schedule()), [("long", 1024)])
        p = scheduler(("long", 2500), ("short", 400), cap=512)
        self.assertEqual(batch(p.schedule()), [("long", 512)])
        p = scheduler(("first", 100), ("long", 2500), ("short", 100))
        self.assertEqual(batch(p.schedule()), [("first", 100), ("long", 768)])
        self.assertEqual(p.policy_metrics()["fifo_slack_bypasses"], 0)

    def test_kv_denial_preserves_progress_and_accounting(self):
        for head_capacity in [0, 512, 1024]:
            with self.subTest(head_capacity=head_capacity):
                p = scheduler(("long", 2500), ("short", 400))
                allocated = {}
                def allocate(rid, count):
                    if rid == "short" or count > head_capacity:
                        return False
                    # The KV allocator grows to an absolute target relative
                    # to the start of this forward. Growing reuses prior pages.
                    allocated[rid] = max(allocated.get(rid, 0), count)
                    return True
                pieces = batch(p.schedule(allocate))
                self.assertEqual(dict(pieces), allocated)
                self.assertEqual(pieces, [("long", head_capacity)] if head_capacity else [])
                self.assertEqual(p.jobs["long"].computed_tokens, head_capacity)
                self.assertEqual(list(p.fifo), ["long", "short"])
                self.assertEqual(p.policy_metrics()["fifo_slack_bypasses"], 0)

    def test_repeated_bypasses_preserve_tokens_and_nominal_head_rounds(self):
        rng = random.Random(107)
        lengths = {"0": 3073, "1": 400}
        lengths.update({str(i): rng.randint(1, 5000) for i in range(2, 140)})
        completed = dict.fromkeys(lengths, 0)
        p = scheduler(*lengths.items())
        bypasses = bypassed_tokens = 0
        while p.jobs:
            head = p.jobs[p.fifo[0]]
            before = head.remaining
            earliest_short = next((rid for rid in p.fifo if lengths[rid] <= p.chunk), None)
            plan = p.schedule()
            self.assertTrue(plan)
            self.assertEqual(plan[0].request_id, head.request_id)
            self.assertLessEqual(sum(s.count for s in plan), p.budget)
            self.assertEqual(len({s.request_id for s in plan}), len(plan))
            if head.remaining and len(plan) > 1:
                self.assertEqual(len(plan), 2)
                self.assertEqual(plan[1].request_id, earliest_short)
                self.assertEqual((head.remaining + p.budget - 1) // p.budget, (before - 1) // p.budget)
                bypasses += 1
                bypassed_tokens += plan[1].count
            for piece in plan:
                self.assertEqual(piece.start, completed[piece.request_id])
                completed[piece.request_id] += piece.count
                if completed[piece.request_id] < lengths[piece.request_id]:
                    self.assertEqual(piece.count % p.block, 0)
        self.assertEqual(completed, lengths)
        self.assertGreater(bypasses, 1)
        self.assertEqual(p.policy_metrics(), {"fifo_slack_bypasses": bypasses,
                                             "fifo_slack_short_tokens": bypassed_tokens})


if __name__ == "__main__":
    unittest.main()
