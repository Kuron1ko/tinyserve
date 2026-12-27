"""CPU-only checks of decode preemption over physical page snapshots."""

from collections import Counter
import json
import random
import unittest

from pd.v2_preemption import Active, PageState, StallTracker, choose_victims


def snapshot(rows, *, backs=(), busy=(), external=()):
    refs = Counter(p for row in rows for p in row.pages)
    refs.update(external)
    return {p: PageState(n, p in backs, p in busy) for p, n in refs.items()}


class TestStallTracker(unittest.TestCase):
    def test_disable_only_protection_in_a_cost_policy_control(self):
        from pd.config import PDConfig
        settings = dict(model="test", variant="C", recovery_wait_weight=1.)
        self.assertEqual(PDConfig(**settings).recovery_slots, 1)
        self.assertEqual(PDConfig(**settings, recovery_slots=0).recovery_wait_weight, 1.)
        for bad in (-1, False, 0.5):
            with self.assertRaisesRegex(ValueError, "recovery_slots"):
                PDConfig(**settings, recovery_slots=bad)

    def test_repeated_retraction_does_not_restart_clock(self):
        tracker = StallTracker()
        events = [tracker.pause("a", 1), tracker.resume("a", 4), tracker.pause("a", 5)]
        self.assertFalse(tracker.protected(6))
        self.assertEqual(tracker.protected(6.01), {"a"})
        events.extend([tracker.resume("a", 8), tracker.progress("a", 9)])
        self.assertEqual([e["stall_since"] for e in events], [1] * 5)
        self.assertEqual([e["resume_result"] for e in events if e["resume_result"]],
                         ["preempted", "progress"])
        self.assertEqual(sum(e["no_progress"] for e in events), 1)
        self.assertTrue(events[-1]["was_protected"])
        self.assertEqual(events[-1]["stall_ms"], 8000)
        self.assertFalse(tracker.protected(10))
        self.assertEqual(tracker.progress("a", 11), {})
        self.assertEqual(tracker.pause("a", 12)["stall_since"], 12)

    def test_oldest_first_until_new_token_or_cancellation(self):
        tracker = StallTracker()
        for rid in "zyx":
            tracker.pause(rid, 1)
        queue = ["x", "y", "z"]
        order = sorted(queue, key=lambda rid: tracker.priority(rid, 6))
        self.assertEqual(order, queue)
        order = sorted(queue, key=lambda rid: tracker.priority(rid, 7))
        self.assertEqual(order, ["z", "x", "y"])
        tracker.resume("z", 8)
        self.assertEqual(tracker.protected(9), {"z"})
        event = tracker.finish("z", 10)
        self.assertEqual(event["resume_result"], "unfinished")
        self.assertTrue(event["over_threshold"])
        self.assertFalse(event["no_progress"])
        self.assertEqual(tracker.protected(10), {"y"})
        self.assertIsNone(tracker.finish("y", 11)["resume_result"])
        self.assertEqual(tracker.protected(11), {"x"})
        tracker.finish("x", 11)
        self.assertFalse(tracker.protected(11))

    def test_duplicate_events_and_unprotected_control(self):
        tracker = StallTracker(slots=0)
        self.assertEqual(tracker.resume("b", 0), {})
        tracker.pause("b", 0)
        self.assertEqual(tracker.pause("b", 1), {})
        self.assertFalse(tracker.protected(6))
        self.assertTrue(tracker.resume("b", 7)["over_threshold"])
        self.assertEqual(tracker.resume("b", 7), {})
        self.assertFalse(tracker.progress("b", 8)["was_protected"])
        self.assertEqual(tracker.finish("b", 9), {})

    def test_protection_slots_and_invalid_arguments(self):
        tracker = StallTracker(slots=2)
        for t, rid in enumerate("abc"):
            tracker.pause(rid, t)
        self.assertEqual(tracker.protected(10), {"a", "b"})
        with self.assertRaises(ValueError):
            tracker.resume("c", 1)
        with self.assertRaises(ValueError):
            StallTracker(slots=-1)
        with self.assertRaises(ValueError):
            StallTracker(threshold_s=float("nan"))


class TestPreemption(unittest.TestCase):
    def test_restored_request_survives_retraction_until_first_new_token(self):
        # The restored request occupies 2 pages (510 KV tokens). A survivor
        # just reached 2048 KV tokens and needs page 11 before its next step.
        for slots, wait, protected in ((0, 5.2, False), (1, 5.0, False), (1, 5.2, True)):
            with self.subTest(slots=slots, wait=wait):
                tracker = StallTracker(slots=slots)
                tracker.pause("restored", 0)
                tracker.priority("restored", wait - .02)
                tracker.resume("restored", wait - .01)
                active = tracker.protected(wait)
                self.assertEqual("restored" in active, protected)
                rows = [Active("restored", 11, 500, [1, 2], protected="restored" in active),
                        Active("runner", 257, 1792, list(range(3, 11)), need=1)]
                state = snapshot(rows)
                self.assertEqual(len(state), 10)
                for joint in (False, True):
                    plan = choose_victims(rows, state, 1, joint=joint)
                    self.assertEqual(plan.victims, ("runner" if protected else "restored",))
                    self.assertEqual(plan.residual, 0)
                if protected:
                    event = tracker.progress("restored", wait + .1)
                    self.assertTrue(event["was_protected"])
                    self.assertFalse(tracker.protected(wait + .1))
                else:
                    event = tracker.pause("restored", wait)
                    self.assertTrue(event["no_progress"])
                    self.assertEqual(event["stall_since"], 0)

    def test_release_wait_keeps_near_completion_request_running(self):
        rows = [Active("soon", 100, 3, [0], remaining=2),
                Active("later", 100, 5, [1, 2], remaining=70),
                Active("last", 100, 7, [3, 4, 5], remaining=120)]
        state = snapshot(rows)
        off = choose_victims(rows, state, 1, joint=True)
        self.assertEqual(off.victims, ("soon",))
        self.assertEqual(off.wait_cost, 0)
        on = choose_victims(rows, state, 1, joint=True, wait_weight=.5, t_step=10)
        self.assertEqual(on.victims, ("later",))
        self.assertEqual((on.release_steps, on.metrics()["wait_cost"]), (2, 10))
        self.assertAlmostEqual(on.cost, 2 + 10 * (1 + 100 / 356) + 10)
        fallback = choose_victims(rows, state, 1, joint=True, budget_ms=0, wait_weight=1)
        self.assertEqual(fallback.wait_cost, 0)
        self.assertEqual(fallback.victims, choose_victims(rows, state, 1).victims)

    def test_release_wait_counts_survivors_outside_subtree(self):
        rows = [Active("a", 10, 5, [0, 1], remaining=1),
                Active("b", 20, 5, [0, 2], remaining=2),
                Active("c", 20, 5, [3, 4, 5, 6, 7], remaining=80)]
        state = snapshot(rows)
        original = choose_victims(rows, state, 3, joint=True)
        self.assertEqual(set(original.victims), {"a", "b"})
        chosen = choose_victims(rows, state, 3, joint=True, wait_weight=1)
        self.assertEqual(chosen.victims, ("c",))
        self.assertEqual(chosen.release_steps, 1)
        rows[2] = Active("c", 20, 5, [3, 4, 5, 6, 7], protected=True, remaining=80)
        forced = choose_victims(rows, state, 3, joint=True, wait_weight=1)
        self.assertEqual(forced.wait_cost, 160)
        self.assertEqual(forced.victims, original.victims)
        rows[2] = Active("c", 20, 5, [3, 4, 5, 6, 7])
        missing = choose_victims(rows, state, 3, joint=True, wait_weight=1)
        self.assertEqual((missing.victims, missing.wait_cost), (original.victims, 0))
        with self.assertRaises(ValueError):
            choose_victims(rows, state, 1, wait_weight=-1)

    def test_no_per_token_traversal_and_single_survivor(self):
        rows = [Active("a", 1, 4, (1,)), Active("b", 1, 4, (2,))]
        no_gap = choose_victims(rows, None, 0, joint=True)
        self.assertEqual(no_gap.path, "none")
        self.assertEqual(no_gap.cost, 0)
        for joint in (False, True):
            single = choose_victims(rows[:1], snapshot(rows), 1, joint=joint)
            self.assertEqual(single.victims, ())
            self.assertEqual(single.residual, 1)
            shortage = choose_victims(rows, snapshot(rows), 10, joint=joint)
            self.assertEqual(len(shortage.victims), 1)
            self.assertEqual(shortage.residual, 9)

    def test_baseline_order_and_fallback_respect_protection(self):
        rows = [Active("p", 0, 20, (1,), protected=True), Active("b", 1, 9, (2,)),
                Active("c", 1, 10, (3,)), Active("d", 1, 10, (4,)),
                Active("e", 2, 100, (5,)), Active("w", 0, 20, (6,), busy=True)]
        base = choose_victims(rows, snapshot(rows), 3)
        self.assertEqual(base.victims, ("d", "c", "b"))
        self.assertEqual(base.groups, (("d",), ("c",), ("b",)))
        self.assertEqual(base.release, {4, 3, 2})
        limited = choose_victims(rows, snapshot(rows), 3, joint=True, budget_ms=0)
        self.assertEqual(limited.path, "baseline")
        self.assertEqual(limited.fallback, "budget")
        self.assertEqual(limited.victims, base.victims)

    def test_baseline_counts_last_reference_and_cancelled_expansion(self):
        rows = [Active("a", 1, 10, (1, 2)), Active("b", 2, 10, (1, 3), need=1),
                Active("c", 3, 10, (4,)), Active("d", 4, 10, (5,))]
        plan = choose_victims(rows, snapshot(rows, backs={1}), 4)
        self.assertEqual(plan.victims, ("a", "b"))
        self.assertEqual(plan.release, {1, 2, 3})
        self.assertEqual(plan.writeback, {2, 3})
        self.assertEqual(plan.cancelled_need, 1)
        self.assertEqual(plan.residual, 0)

    def test_single_fast_path_minimum_cost(self):
        rows = [Active("a", 1, 10, (1, 2)), Active("b", 200, 8, (1, 3)),
                Active("c", 0, 4, (4,), protected=True)]
        plan = choose_victims(rows, snapshot(rows, backs={3}), 1, joint=True)
        self.assertEqual(plan.path, "single")
        self.assertEqual(plan.active_nodes, 0)
        self.assertEqual(plan.victims, ("b",))
        self.assertEqual(plan.release, {3})
        self.assertFalse(plan.writeback)

    def test_cancelled_need_does_not_count_as_release(self):
        rows = [Active("a", 0, 10, (1,), need=1), Active("b", 2, 10, (1,))]
        for joint in (False, True):
            plan = choose_victims(rows, snapshot(rows), 1, joint=joint)
            self.assertEqual(plan.victims, ("a",))
            self.assertEqual(plan.cancelled_need, 1)
            self.assertFalse(plan.release)
            self.assertFalse(plan.writeback)
            self.assertEqual(plan.residual, 0)

    def test_worked_example_and_bounded_cost(self):
        rows = [Active("a", 0, 10, (1, 2, 3)), Active("b", 10, 10, (1, 2, 4)),
                Active("c", 10, 10, (5,))]
        plan = choose_victims(rows, snapshot(rows, backs={2}), 3, joint=True,
                              G=10, lam=.5, t_step=4, t_out=3)
        self.assertEqual(plan.path, "subtree")
        self.assertEqual(plan.groups, (("a", "b"),))
        self.assertEqual(plan.release, {1, 2, 3, 4})
        self.assertEqual(plan.writeback, {1, 3, 4})
        self.assertEqual(plan.cost, 3*3 + .5*4*(1 + 1.5))
        metrics = json.loads(json.dumps(plan.metrics()))
        self.assertEqual(metrics["selected"], 2)
        self.assertEqual(metrics["release_pages"], 4)
        self.assertEqual(metrics["writeback_pages"], 3)
        self.assertGreaterEqual(metrics["decision_ms"], 0)

    def test_protected_descendant_blocks_whole_group_but_not_siblings(self):
        rows = [Active("a", 1, 10, (1, 2, 3)), Active("b", 1, 9, (1, 2), protected=True),
                Active("c", 1, 9, (4, 5, 6), busy=True)]
        plan = choose_victims(rows, snapshot(rows), 3, joint=True)
        self.assertEqual(plan.groups, (("a",),))
        self.assertEqual(plan.release, {3})
        self.assertEqual(plan.residual, 2)

    def test_single_page_can_require_joint_retraction(self):
        rows = [Active("a", 0, 1, (1,)), Active("b", 1, 1, (1,)),
                Active("c", 1, 1, (2,), protected=True)]
        plan = choose_victims(rows, snapshot(rows), 1, joint=True)
        self.assertEqual(plan.path, "subtree")
        self.assertEqual(plan.groups, (("a", "b"),))
        self.assertEqual(plan.release, {1})

    def test_no_futile_retraction_when_nothing_can_be_freed(self):
        rows = [Active("a", 0, 1, (1,)), Active("b", 1, 1, (1,), need=1, protected=True)]
        for joint in (True, False):
            plan = choose_victims(rows, snapshot(rows), 1, joint=joint)
            self.assertFalse(plan.victims)
            self.assertEqual(plan.residual, 1)

    def test_largest_then_cheapest_and_external_refs(self):
        rows = [Active("a", 1, 10, (1, 2, 3, 4, 5)), Active("b", 2, 10, (6, 7)),
                Active("c", 3, 10, (8, 9)), Active("d", 4, 10, (10,))]
        state = snapshot(rows, busy={2}, external=(1,), backs={8, 9})
        plan = choose_victims(rows, state, 5, joint=True)
        self.assertEqual(plan.groups, (("a",), ("c",)))
        self.assertEqual(plan.release, {3, 4, 5, 8, 9})
        self.assertEqual(plan.writeback, {3, 4, 5})
        self.assertEqual(plan.residual, 0)

    def test_compact_long_chains_and_ignore_historical_pages(self):
        prefix = tuple(range(4096))
        rows = [Active("a", 1, 10, prefix), Active("b", 0, 8, (*prefix, 4096)),
                Active("c", 1, 10, (5000,))]
        state = snapshot(rows)
        state[6000] = PageState(0)
        plan = choose_victims(rows, state, 2, joint=True)
        self.assertEqual(plan.groups, (("a", "b"),))
        self.assertEqual(plan.active_nodes, 4)
        self.assertEqual(len(plan.release), 4097)
        self.assertNotIn(6000, plan.release)

    def test_missing_refs_duplicate_page_and_inconsistent_topology(self):
        rows = [Active("a", 0, 10, (1, 2, 3, 3)), Active("b", 1, 8, (1, 4)),
                Active("c", 2, 10, (5,))]
        state = snapshot(rows)
        state[1] = PageState(1)
        del state[2]
        plan = choose_victims(rows, state, 2, joint=True)
        self.assertEqual(plan.fallback, "incomplete")
        self.assertEqual(plan.release, {4})
        self.assertEqual(plan.residual, 1)
        rows = [Active("a", 0, 10, (1, 2)), Active("b", 1, 8, (1,)), Active("c", 2, 10, (2,))]
        plan = choose_victims(rows, snapshot(rows), 2, joint=True)
        self.assertEqual(plan.fallback, "topology")
        self.assertEqual(plan.release, {1})

    def test_invalid_input_rejected(self):
        rows = [Active("a", 1, 1, (1,)), Active("b", 1, 1, (2,))]
        state = snapshot(rows)
        for kwargs in ({"G": 0}, {"t_step": -1}, {"lam": float("nan")}, {"budget_ms": -1}):
            with self.assertRaises(ValueError):
                choose_victims(rows, state, 1, **kwargs)
        with self.assertRaises(ValueError):
            choose_victims([rows[0], rows[0]], state, 1)
        with self.assertRaises(ValueError):
            choose_victims(rows, state, -1)

    def test_random_prefixes_match_direct_reference_counting(self):
        rng = random.Random(82)
        for _ in range(150):
            rows = []
            for i in range(rng.randint(2, 12)):
                path = "".join(rng.choice("xyz") for _ in range(rng.randint(1, 7)))
                pages = [path[:k+1] for k in range(len(path))]
                rows.append(Active(str(i), rng.randrange(200), len(path), pages,
                                   rng.randrange(2), rng.random() < .1, rng.random() < .1))
            pages = sorted(snapshot(rows))
            state = snapshot(rows, backs=pages[::3], external=pages[::7], busy=pages[::5])
            deficit = rng.randint(1, 16)
            for joint in (True, False):
                result = choose_victims(rows, state, deficit, joint=joint)
                self.assertIsNone(result.fallback)
                self.assertLessEqual(result.active_nodes, 2 * len(rows) - 1)
                victims = [rows[int(i)] for i in result.victims]
                self.assertEqual(len(victims), len(set(result.victims)))
                self.assertFalse(any(r.protected or r.busy for r in victims))
                selected = Counter(p for row in victims for p in row.pages)
                released = {p for p in selected if selected[p] == state[p].refs and not state[p].busy}
                self.assertEqual(result.release, released)
                self.assertEqual(result.writeback, {p for p in released if not state[p].backed})
                gap = deficit - len(released) - sum(row.need for row in victims)
                self.assertEqual(result.residual, max(0, gap))


if __name__ == "__main__":
    unittest.main()
