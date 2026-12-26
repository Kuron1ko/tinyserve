import unittest
import random
from pd.policy import Backpressure, DecodeMemoryPolicy, PrefillJob, PrefillPolicy
from pd.config import PDConfig


class PrefillTests(unittest.TestCase):
    def test_fifo_keeps_partial_head_ahead_of_later_shorter_jobs(self):
        policy = PrefillPolicy(512, 1024, policy="fifo")
        for rid, length in [("long", 1100), ("short", 80), ("cached", 1025)]:
            cached = 1024 if rid == "cached" else 0
            policy.add(PrefillJob(rid, length, cached))
        def next_batch():
            return [(s.request_id, s.start, s.count) for s in policy.schedule()]
        self.assertEqual(next_batch(), [("long", 0, 512)])
        self.assertEqual(next_batch(), [("long", 512, 512)])
        self.assertEqual(next_batch(), [("long", 1024, 76), ("short", 0, 80), ("cached", 1024, 1)])
        self.assertEqual(next_batch(), [])

    def test_fifo_page_budget_and_sequence_bound(self):
        policy = PrefillPolicy(512, 1024, long_compute_chunk_tokens=1024, max_seqs=2, policy="fifo")
        for rid, length in [("s", 300), ("l", 1200), ("tail1", 30), ("tail2", 40)]:
            policy.add(PrefillJob(rid, length))
        def next_batch():
            return [(s.request_id, s.count) for s in policy.schedule()]
        self.assertEqual(next_batch(), [("s", 300), ("l", 512)])
        self.assertEqual(next_batch(), [("l", 688), ("tail1", 30)])
        self.assertEqual(next_batch(), [("tail2", 40)])

    def test_fifo_inherits_single_request_budget_and_allocation_fallback(self):
        policy = PrefillPolicy(512, 1024, policy="fifo")
        policy.add(PrefillJob("l", 3000))
        self.assertEqual(policy.schedule()[0].count, 1024)
        allowed = lambda _, count: count <= 512
        self.assertEqual(policy.schedule(allowed)[0].count, 512)

    def test_fifo_stops_at_blocked_head_until_release_or_cancellation(self):
        policy = PrefillPolicy(512, 1024, policy="fifo")
        for rid in ("a", "b", "c"):
            policy.add(PrefillJob(rid, 256))
        self.assertEqual(policy.schedule(lambda rid, n: rid != "a"), [])
        self.assertEqual(policy.jobs["a"].computed_tokens, 0)
        policy.remove("a")
        self.assertEqual([s.request_id for s in policy.schedule()], ["b", "c"])
        self.assertFalse(policy.jobs)

    def test_runtime_policy_defaults_and_validation(self):
        self.assertEqual(PDConfig(model="x").prefill_policy, "mixed")
        self.assertEqual(PDConfig(model="x", prefill_policy="fifo").prefill_policy, "fifo")
        with self.assertRaises(ValueError):
            PDConfig(model="x", prefill_policy="unknown")
        with self.assertRaises(ValueError):
            PrefillPolicy(512, 1024, policy="unknown")

    def test_separate_long_compute_and_short_queue_threshold(self):
        p = PrefillPolicy(512, 1024, long_compute_chunk_tokens=1024)
        p.add(PrefillJob("a", 1800))
        p.add(PrefillJob("b", 1500))
        self.assertEqual([(s.request_id, s.count) for s in p.schedule()], [("a", 1024)])
        self.assertEqual(list(p.active), ["b", "a"])  # 776 remaining is still long
        self.assertEqual([(s.request_id, s.count) for s in p.schedule()], [("b", 1024)])
        self.assertEqual(list(p.short), ["b"])  # 476 remaining now fits short
        self.assertEqual([(s.request_id, s.count) for s in p.schedule()], [("b", 476), ("a", 512)])

    def test_competing_long_allocation_falls_back_to_base_chunk(self):
        p = PrefillPolicy(512, 1024, long_compute_chunk_tokens=1024)
        for rid in ("a", "b"):
            p.add(PrefillJob(rid, 1600))
        self.assertEqual([(s.request_id, s.count) for s in p.schedule(lambda rid, n: n <= 512)],
                         [("a", 512), ("b", 512)])

    def test_alternation_and_donation(self):
        p = PrefillPolicy(256, 1024)
        p.add(PrefillJob("s1", 80)); p.add(PrefillJob("s2", 90))
        p.add(PrefillJob("l1", 1024)); p.add(PrefillJob("l2", 1024))
        result = p.schedule()
        self.assertEqual([s.request_id for s in result], ["s1", "l1", "s2", "l2"])
        self.assertEqual(sum(s.count for s in result), 682)

    def test_active_limit_and_tail_to_short(self):
        p = PrefillPolicy(256, 256)
        for i in range(6): p.add(PrefillJob(str(i), 512))
        self.assertEqual(list(p.active), ["0", "1", "2", "3"])
        self.assertEqual(list(p.waiting), ["4", "5"])
        p.schedule()
        self.assertEqual(list(p.short), ["0"])
        self.assertEqual(list(p.active), ["1", "2", "3", "4"])

    def test_shrink_only_whole_pages(self):
        p = PrefillPolicy(512, 768)
        p.add(PrefillJob("short", 300)); p.add(PrefillJob("long", 1200))
        r = p.schedule()
        self.assertEqual([(s.request_id, s.count) for s in r], [("short", 300), ("long", 256)])

    def test_last_partial_page_is_not_padding_tokens(self):
        p = PrefillPolicy(256, 256)
        p.add(PrefillJob("a", 263))
        self.assertEqual(p.schedule()[0].count, 256)
        self.assertEqual(p.schedule()[0].count, 7)
        self.assertFalse(p.jobs)

    def test_cache_hits_reduce_remaining_work(self):
        p = PrefillPolicy(256, 512)
        p.add(PrefillJob("hit", 800, 768))
        self.assertEqual([(s.start, s.count) for s in p.schedule()], [(768, 32)])

    def test_cached_long_request_preserves_waiting_admission_order(self):
        p = PrefillPolicy(256, 512)
        for i in range(4):
            p.add(PrefillJob(str(i), 1024))
        p.add(PrefillJob("cached", 800, 768))
        self.assertEqual(list(p.waiting), ["cached"])
        p.remove("0")
        self.assertEqual(list(p.short), ["cached"])

    def test_memory_failure_donates_to_other_queue(self):
        p = PrefillPolicy(256, 512)
        p.add(PrefillJob("s", 80)); p.add(PrefillJob("l", 800))
        self.assertEqual([s.request_id for s in p.schedule(lambda rid, n: rid != "s")], ["l"])

    def test_single_request_uses_budget_in_one_slice(self):
        p = PrefillPolicy(256, 4096)
        p.add(PrefillJob("l", 4096))
        self.assertEqual([(s.request_id, s.start, s.count) for s in p.schedule()], [("l", 0, 4096)])
        self.assertFalse(p.jobs)

    def test_single_long_uses_1024_then_moves_partial_tail_to_short(self):
        p = PrefillPolicy(512, 1024)
        p.add(PrefillJob("l", 1300))
        self.assertEqual([(s.start, s.count) for s in p.schedule()], [(0, 1024)])
        self.assertEqual(list(p.short), ["l"])
        self.assertEqual([(s.start, s.count) for s in p.schedule()], [(1024, 276)])
        self.assertFalse(p.jobs)

    def test_single_final_slice_above_chunk_is_not_padded(self):
        p = PrefillPolicy(512, 1024)
        p.add(PrefillJob("l", 769))
        self.assertEqual([(s.start, s.count) for s in p.schedule()], [(0, 769)])
        self.assertFalse(p.jobs)

    def test_multi_request_limit_is_fixed_at_schedule_entry(self):
        p = PrefillPolicy(512, 2048)
        p.add(PrefillJob("s", 100)); p.add(PrefillJob("l", 2048))
        self.assertEqual([(s.request_id,s.count) for s in p.schedule()], [("s",100),("l",512)])
        self.assertEqual([(s.start,s.count) for s in p.schedule()], [(512,1536)])

    def test_waiting_jobs_count_as_competition_even_with_one_batch_slot(self):
        p = PrefillPolicy(512, 1024, active_limit=1, max_seqs=1)
        p.add(PrefillJob("a", 2048)); p.add(PrefillJob("b", 2048))
        self.assertEqual(list(p.waiting), ["b"])
        self.assertEqual([(s.request_id,s.count) for s in p.schedule()], [("a",512)])

    def test_new_arrival_restores_chunk_limit_on_next_forward(self):
        p = PrefillPolicy(512, 1024)
        p.add(PrefillJob("l", 4096))
        self.assertEqual(p.schedule()[0].count,1024)
        p.add(PrefillJob("s",256))
        self.assertEqual([(s.request_id,s.count) for s in p.schedule()], [("s",256),("l",512)])

    def test_enlarged_allocation_failure_falls_back_without_losing_progress(self):
        p = PrefillPolicy(512, 1024)
        p.add(PrefillJob("l", 2048))
        attempts = []
        def allocate(rid, n):
            attempts.append((rid,n))
            return n <= 512
        self.assertEqual([(s.start,s.count) for s in p.schedule(allocate)], [(0,512)])
        self.assertEqual(attempts,[("l",1024),("l",512)])
        self.assertEqual(p.schedule(lambda *_: False),[])
        self.assertEqual(p.jobs["l"].computed_tokens,512)
        self.assertEqual([(s.start,s.count) for s in p.schedule()], [(512,1024)])

    def test_finite_mixed_workload_completes_without_losing_tokens(self):
        rng = random.Random(42)
        lengths = {str(i): rng.randint(1, 4096) for i in range(100)}
        computed = dict.fromkeys(lengths, 0)
        p = PrefillPolicy(512, 2048)
        for rid, length in lengths.items():
            p.add(PrefillJob(rid, length))
        for _ in range(2000):
            if not p.jobs:
                break
            plan = p.schedule()
            self.assertTrue(plan)
            self.assertLessEqual(sum(s.count for s in plan), 2048)
            self.assertEqual(len({s.request_id for s in plan}), len(plan))
            self.assertLessEqual(len(p.active), 4)
            for s in plan:
                self.assertEqual(s.start, computed[s.request_id])
                computed[s.request_id] += s.count
                if computed[s.request_id] < lengths[s.request_id]:
                    self.assertEqual(s.count % 256, 0)
        self.assertEqual(computed, lengths)


class MemoryTests(unittest.TestCase):
    def test_strict_floor_and_no_double_reservation(self):
        p = DecodeMemoryPolicy(8, 2)
        p.reserve("a", 1024, 256, 0); p.reserve("a", 1024, 256, 0)
        self.assertEqual([(e.kind, e.blocks) for e in p.service(0)], [("reserved", 5)])
        self.assertEqual(p.free, 3)
        p.reserve("b", 256, 0, 0)
        self.assertEqual(p.service(0), [])  # F == R + floor is not enough
        p.release("a")
        self.assertEqual(p.service(1)[0].request_id, "b")

    def test_expand_uses_floor_fifo(self):
        p = DecodeMemoryPolicy(6, 2)
        p.reserve("a", 256, 0, 0); p.reserve("b", 256, 0, 0)
        p.service(0)
        p.expand("b", 1); p.expand("a", 2)
        self.assertEqual([e.request_id for e in p.service(2)], ["b", "a"])
        self.assertEqual(p.free, 2)
        p.expand("a", 3); p.expand("b", 3)
        p.service(3)
        self.assertEqual(p.free, 0)

    def test_timeout_releases_capacity_without_preemption(self):
        p = DecodeMemoryPolicy(4, 0, timeout_s=5)
        p.reserve("a", 768, 0, 0); p.service(0)
        p.expand("a", 0); p.service(0)
        self.assertEqual(p.free, 0)
        p.expand("a", 1)
        p.reserve("b", 256, 0, 1)
        events = p.service(6)
        self.assertEqual([e.kind for e in events], ["expand_timeout", "reserved"])
        self.assertEqual(p.free, 3)

    def test_impossible_reservation_does_not_block_fifo_forever(self):
        p = DecodeMemoryPolicy(4, 1)
        p.reserve("large", 768, 0, 0); p.reserve("small", 256, 0, 0)
        self.assertEqual([e.kind for e in p.service(0)], ["reservation_too_large", "reserved"])

    def test_backpressure_resumes_only_after_draining(self):
        p = Backpressure(100, 50)
        self.assertFalse(p.update(100))
        self.assertTrue(p.update(101))
        self.assertTrue(p.update(70))
        self.assertFalse(p.update(50))


if __name__ == "__main__":
    unittest.main()
