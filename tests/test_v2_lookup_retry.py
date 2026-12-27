"""A provisional zero-page hit is valid only while the cache is unchanged."""
import time
import unittest
from unittest.mock import patch

from serve import Request, SamplingParams

if __package__:
    from .test_v2_deadlock import BLOCK, controller, enqueue, prompt, running
else:
    from test_v2_deadlock import BLOCK, controller, enqueue, prompt, running


class LookupRetryTests(unittest.TestCase):
    def test_gpu_pressure_drop_rechecks_l2_without_counting_a_second_visit(self):
        for variant in ("B0", "B", "C1", "C", "D"):
            with self.subTest(variant=variant):
                w = controller(variant, cpu_pages=3)
                kv = w.kv
                kv.weighted = variant == "D"
                old = Request("old", prompt(100, 2), SamplingParams())
                kv.acquire(old, session="head", arrived_at=time.monotonic()-100)
                self.assertTrue(kv.ensure(old, 2))
                kv.publish(old, old.prompt_len)
                kv.free_request(old)
                for _ in range(2):
                    kv.reclaim(kv.total)
                    kv.poll()
                self.assertEqual((kv.num_free, kv.host_free), (10, 1))

                # At 9/10 occupancy even the first L2 page cannot be promoted.
                # The four-page suffix is also too large for CPU staging.
                running(w, "active", 9)
                head = enqueue(w, "head", prompt(100, 4))
                with patch.object(w, "acquire_history", wraps=w.acquire_history) as lookup:
                    w.admit(time.monotonic())
                    self.assertEqual(head["hit"], (0, 0))
                    session = kv._sessions["head"]
                    visit = session.last
                    for _ in range(10):
                        w.admit(time.monotonic())
                    self.assertEqual(lookup.call_count, 1)
                    self.assertTrue(w.outgoing.empty())
                    w.remove("active")
                    kv.poll()
                    w.admit(time.monotonic())
                    self.assertEqual((kv.pending, head["req"].block_ids), (2, []))
                    self.assertTrue(w.outgoing.empty())
                    kv.poll()
                    w.admit(time.monotonic())
                self.assertEqual(head["hit"], (0, 2))
                self.assertEqual(w.outgoing.get_nowait()["matched"], 2*BLOCK)
                self.assertEqual((session.last, session.intervals, session.reused, session.computed),
                                 (visit, 1, 2, 2))
                self.assertEqual(sum(e["kind"] == "cache_lookup" and e["rid"] == "head"
                                     for e in w.results.queue), 1)
                w.release("head")
                self.assertEqual((sum(kv.ref_cnt), kv.pending), (0, 0))

    def test_new_matching_publication_with_unchanged_free_count(self):
        for variant in ("A", "B0", "D"):
            with self.subTest(variant=variant):
                w = controller(variant, cpu_pages=1)
                w.kv.history = variant != "A"
                active = running(w, "active", 8)
                head = enqueue(w, "head", prompt(5000, 3))
                w.admit(time.monotonic())
                self.assertEqual(head["hit"], (0, 0))
                available = w.kv.available
                w.kv.publish(active, 2*BLOCK)
                self.assertEqual(w.kv.available, available)
                w.admit(time.monotonic())
                self.assertEqual(head["hit"], (2, 0))
                self.assertEqual(w.outgoing.get_nowait()["matched"], 2*BLOCK)

    def test_host_capacity_is_rechecked_even_when_the_cached_miss_is_current(self):
        w = controller("D", cpu_pages=3)
        running(w, "active", 9)
        self.assertTrue(w.kv.claim_host(3))
        head = enqueue(w, "head", prompt(100, 3))
        with patch.object(w, "acquire_history", wraps=w.acquire_history) as lookup:
            w.admit(time.monotonic())
            self.assertEqual(head["hit"], (0, 0))
            self.assertTrue(w.outgoing.empty())
            epoch = w.kv.admission_epoch
            w.kv.release_host(3)
            self.assertEqual(epoch, w.kv.admission_epoch)
            w.admit(time.monotonic())
            self.assertEqual(lookup.call_count, 1)
        self.assertEqual(w.outgoing.get_nowait()["layer"], "cpu")
        self.assertEqual(head["cpu_pages"], 3)
