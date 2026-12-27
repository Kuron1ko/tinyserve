"""D can skip a refused L1 reserve only until the resources change."""
import time
import unittest

if __package__:
    from .test_v2_deadlock import BLOCK, controller, enqueue, history, prompt, running
else:
    from test_v2_deadlock import BLOCK, controller, enqueue, history, prompt, running


class ReserveRetryTests(unittest.TestCase):
    def test_unchanged_pressure_does_not_repin_the_fifo_head(self):
        for variant in ("A", "B0"):
            with self.subTest(variant=variant):
                w = controller(variant)
                w.kv.history = variant != "A"
                history(w, 100, 2)
                running(w, "active", 7)
                head = enqueue(w, "head", prompt(100, 3))
                enqueue(w, "later", prompt(3000, 1))
                for _ in range(100):
                    w.kv.poll()
                    w.admit(time.monotonic())
                # F = x = 1 after locking the two hits. No pins can be held.
                self.assertEqual(list(w.waiting), ["head", "later"])
                self.assertEqual(sum(w.kv.ref_cnt), 7)
                self.assertFalse(head["req"].block_ids)
                events = [e for e in w.results.queue if e["rid"] == "head"]
                self.assertEqual([e["action"] for e in events if e["kind"] == "cache_ref"],
                                 ["hit", "hit", "release", "release"])
                self.assertFalse(any(e["kind"] == "cache_lookup" for e in events))
                w.remove("active")
                w.admit(time.monotonic())
                self.assertEqual([m["rid"] for m in w.outgoing.queue], ["head", "later"])
                self.assertEqual(head["hit"], (2, 0))
                self.assertEqual(sum(e["kind"] == "cache_lookup" and e["rid"] == "head"
                                     for e in w.results.queue), 1)

    def test_new_shared_prefix_unblocks_without_more_available_pages(self):
        w = controller("B0")
        history(w, 5000, 2)
        active = running(w, "active", 7)
        head = enqueue(w, "head", prompt(5000, 3))
        w.admit(time.monotonic())
        self.assertTrue(w.waiting)
        available = w.kv.available
        w.kv.publish(active, 3*BLOCK)
        self.assertEqual(w.kv.available, available)
        w.admit(time.monotonic())
        self.assertEqual(head["hit"], (3, 0))
        self.assertEqual(w.outgoing.get_nowait()["matched"], 3*BLOCK)

    def test_writeback_invalidates_refusal_and_demand_copy_still_completes(self):
        w = controller("B0")
        history(w, 100, 1)
        running(w, "active", 8)
        head = enqueue(w, "head", prompt(100, 2))
        w.admit(time.monotonic())
        self.assertFalse(w.kv.reclaim(2))
        self.assertEqual(w.kv.poll(), 1)
        w.admit(time.monotonic())
        self.assertEqual(w.kv.pending, 1)
        self.assertFalse(head["req"].block_ids)
        self.assertEqual(w.kv.poll(), 1)
        w.remove("active")
        w.admit(time.monotonic())
        self.assertEqual(head["hit"], (0, 1))
        self.assertEqual(w.outgoing.get_nowait()["matched"], BLOCK)

    def test_refused_head_can_time_out_without_a_cache_change(self):
        w = controller("B0")
        history(w, 100, 2)
        running(w, "active", 7)
        head = enqueue(w, "head", prompt(100, 3))
        enqueue(w, "later", prompt(3000, 1))
        w.admit(time.monotonic())
        head["deadline"] = 0
        w.copies(time.monotonic())
        w.admit(time.monotonic())
        self.assertEqual([m["kind"] for m in w.outgoing.queue], ["failed", "grant"])
        self.assertNotIn("head", w.jobs)
        self.assertEqual(w.jobs["later"]["phase"], "receiving")
