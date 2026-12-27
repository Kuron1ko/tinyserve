"""Offline checks for the staging FIFO bounds and snapshot accounting."""
import unittest

from scripts.analyze_v2_staging_fifo import (
    backed_leaves, busy_windows, identify_pages, observe, opportunity, stats,
)


def event(kind, time, rid=None, **fields):
    return dict(kind=kind, time=time, role="D", rid=rid, **fields)


def location(key, version, *, level=1, remove=None, t=1):
    return event("location", t, key=key, parent="root", level=level, version=version,
                 replica_version=remove or version, present=remove is None)


def metrics(t, idle=3, io=0):
    # Three leases on two physical pages leave six available slots.
    return event("metrics", t, total_kv_blocks=8, wait_promote=2, free_kv_blocks=6-idle,
                 cache=dict(kv_refs=3, kv_gpu_idle=idle, kv_gpu_available=6,
                            kv_io=io, kv_pending=io, kv_evicting=0))


INDICES = {"head": 34, "next": 52, "owner": 16}


def trace(*samples, idle=3, backed=False):
    # With floor=2 the head needs four additional slots and cannot pass
    # at available=6. The next request needs three, including its L2 prefix.
    events = [location(f"k{i}", i) for i in range(1, idle+1)]
    if backed:
        events.append(location("k1", idle+1, level=2))
    events.extend([
        event("cache_idle", 1, level=1, pages=idle),
        event("cache_ref", 1, "owner", page=7, refs=1, action="allocate"),
        event("cache_ref", 1, "owner", page=8, refs=1, action="allocate"),
        event("cache_ref", 1, "head", page=7, refs=2, action="hit"),
        event("reserve_decision", 1, "head", layer="cpu", x=5, locked_pages=0,
              restored_pages=1, staged_l2_pages=0, cpu_pages=3),
        event("reserve_decision", 1, "next", layer="cpu", x=3, locked_pages=0,
              restored_pages=0, staged_l2_pages=1, cpu_pages=1),
        event("state", 1.5, "head", state="wait_promote"),
        event("state", 2, "next", state="wait_promote"),
        *samples,
        event("cache_ref", 5, "owner", page=8, refs=0, action="release"),
        event("cache_ref", 5, "owner", page=7, refs=1, action="release"),
        event("state", 5, "owner", state="done"),
        event("occupancy", 6, "head", reason="promotion", delta=4),
        event("cache_ref", 7, "head", page=7, refs=0, action="release"),
        event("state", 7, "head", state="done"),
        event("occupancy", 8, "next", reason="promotion", delta=3),
        event("state", 9, "next", state="done"),
    ])
    return events


class StagingBoundsTest(unittest.TestCase):
    def test_strict_available_but_free_may_equal_need(self):
        self.assertIsNone(opportunity(4, 3, 2, 7, 3, 0))  # Head fits.
        self.assertIsNone(opportunity(4, 3, 2, 5, 5, 0))  # Follower at floor.
        self.assertEqual(opportunity(4, 3, 2, 6, 3, 0), "free")
        self.assertEqual(opportunity(4, 3, 2, 6, 2, 1), "backed")
        self.assertEqual(opportunity(4, 3, 2, 6, 2, 0), "unproven")

    def test_active_or_dirty_child_blocks_parent_but_not_sibling(self):
        gpu = {"a": ("root", 1), "b": ("a", 2), "c": ("a", 3)}
        host, physical = set(gpu), {1: 7, 2: 8, 3: 9}
        self.assertEqual(backed_leaves(gpu, host, {}, physical), 3)
        self.assertEqual(backed_leaves(gpu, host, {8: 2}, physical), 1)
        self.assertEqual(backed_leaves(gpu, host-{"b"}, {}, physical), 1)
        missing = {1: 7, 3: 9}
        self.assertEqual(backed_leaves(gpu, host, {}, missing), 1)
        self.assertEqual(backed_leaves(gpu, host, {}, missing, optimistic=True), 3)

    def test_physical_page_and_key_reuse_are_scoped_to_replica(self):
        events = [location("a", 1),
                  event("cache_evict", 1, key="a", level=1, page=4, version=1),
                  location("a", 2, remove=1), location("b", 3),
                  event("cache_move", 1, key="b", page=4),
                  location("a", 4)]
        self.assertEqual(identify_pages(events), {1: 4, 3: 4})  # New a has no known page.
        events.append(event("cache_move", 1, key="a", page=7))
        self.assertEqual(identify_pages(events), {1: 4, 3: 4, 4: 7})
        with self.assertRaises(ValueError):
            identify_pages(events + [event("cache_move", 1, key="a", page=8)])
        with self.assertRaises(ValueError):
            identify_pages(events + [location("a", 5, remove=1)])

    def test_overlapping_io_and_guard_endpoints(self):
        busy = busy_windows([event("cache_move", 2, elapsed_ms=500),
                             event("cache_move", 1.75, elapsed_ms=125),
                             event("cache_move", 3, elapsed_ms=250)], guard_s=.125)
        for t in (1.375, 1.5, 1.9, 2.125, 2.625, 3.125):
            self.assertTrue(busy(t))
        for t in (1.374, 2.5, 3.126):
            self.assertFalse(busy(t))
        self.assertFalse(busy_windows([])(1))


class StagingTraceTest(unittest.TestCase):
    def test_one_candidate_per_head_keeps_first_proven_sample(self):
        run = observe(trace(metrics(2.5, io=1), metrics(3), metrics(4)), INDICES, 2)
        self.assertEqual((run["staged"], run["sampled_heads"]), (2, 1))
        self.assertEqual(run["snapshots"]["busy_skipped"], 1)
        self.assertEqual(run["snapshots"]["free"], 2)
        candidate, = run["candidates"]
        self.assertEqual((candidate["head"], candidate["follower"], candidate["kind"]), (34, 52, "free"))
        self.assertEqual((candidate["head_pages"], candidate["follower_pages"]), (4, 3))
        self.assertEqual((candidate["until_head_ms"], candidate["slack_ms"]), (3000, 2000))
        self.assertIsNone(candidate["concurrent_margin_pages"])
        self.assertEqual(stats({"round": run})["pairs"], {"34->52": 1})

    def test_concurrent_capacity_charges_only_additional_pages(self):
        def replay(extra, size=4):
            sample = metrics(3)
            sample["total_kv_blocks"] += extra
            # Keep the sampled head blocked at six unreferenced pages.
            owner = [event("cache_ref", 2.5, "owner", page=9+i, refs=1, action="allocate")
                     for i in range(extra)]
            release = [dict(e, time=4, refs=0, action="release") for e in owner]
            sample["cache"]["kv_refs"] += extra
            events = trace(*owner, sample, *release)
            for i in range(size):
                events.extend([event("cache_ref", 5.5, "head", page=1+i, refs=1, action="allocate"),
                               event("cache_ref", 6.5, "head", page=1+i, refs=0, action="release")])
            return observe(sorted(events, key=lambda e: e["time"]), INDICES, 2)["candidates"][0]

        row = replay(2)
        self.assertEqual(row["upper_before_head"], 9)
        self.assertEqual(row["concurrent_margin_pages"], 0)  # 9 - 4 - 3 - 2
        self.assertEqual((row["free_upper_before_head"], row["backed_upper_before_head"]), (6, 0))
        self.assertEqual((row["concurrent_reclaim_min"], row["concurrent_shortfall_min"]), (1, 1))
        self.assertEqual(replay(3)["concurrent_margin_pages"], 1)
        self.assertEqual(replay(3)["concurrent_reclaim_min"], 0)
        with self.assertRaisesRegex(ValueError, "Incomplete promotion"):
            replay(3, size=3)

    def test_unknown_id_is_not_proof_and_unbacked_is_shortfall(self):
        for backed, status in ((True, "unproven"), (False, "shortfall")):
            with self.subTest(status=status):
                run = observe(trace(metrics(3, 4), idle=4, backed=backed), INDICES, 2)
                row, = run["candidates"]
                self.assertEqual(row["kind"], status)
                self.assertEqual(row["backed_lower_bound"], 0)
                self.assertEqual(row["backed_upper_bound"], int(backed))
                self.assertEqual(stats({"round": run})["candidates"], 0)

    def test_later_eviction_proves_backing_at_earlier_idle_snapshot(self):
        eviction = event("cache_evict", 4, key="k1", page=1, level=1, version=1)
        events = trace(metrics(3, 4), eviction, location("k1", 6, remove=1, t=4),
                       event("cache_idle", 4, level=1, pages=3), metrics(4.5), idle=4, backed=True)
        row, = observe(events, INDICES, 2)["candidates"]
        self.assertEqual((row["kind"], row["backed_lower_bound"], row["until_head_ms"]), ("backed", 1, 3000))

    def test_proven_sample_replaces_earlier_shortfall_once(self):
        events = trace(metrics(3, 4), event("cache_evict", 4, key="k1", page=1, level=1, version=1),
                       location("k1", 5, remove=1, t=4), event("cache_idle", 4, level=1, pages=3),
                       metrics(4.5), metrics(4.75), idle=4)
        run = observe(events, INDICES, 2)
        row, = run["candidates"]
        self.assertEqual((row["kind"], row["until_head_ms"]), ("free", 1500))
        self.assertEqual((run["snapshots"]["shortfall"], run["snapshots"]["free"]), (1, 2))

    def test_batch_path_excludes_io_and_does_not_repeat_metrics(self):
        events = trace(metrics(2.5), event("decode_batch", 3),
                       event("cache_move", 3.125, key="k1", page=1, direction="L1->L2", elapsed_ms=250),
                       event("decode_batch", 4))
        run = observe(events, INDICES, 2, use_batches=True)
        self.assertEqual(run["snapshots"]["two_waiting"], 2)
        self.assertEqual(run["snapshots"]["busy_skipped"], 1)
        self.assertEqual(run["candidates"][0]["until_head_ms"], 2000)
        self.assertEqual([r["held_pages"] for r in run["requests"]], [1, 0])
        self.assertEqual([r["history_writes"] for r in run["requests"]], [1, 1])
        self.assertEqual(run["releases"][0]["index"], 16)
        self.assertEqual(run["releases"][0]["unreferenced"], 7)

    def test_reject_bad_fifo_or_lifecycle(self):
        events = trace(metrics(3))
        promotions = [e for e in events if e["kind"] == "occupancy"]
        promotions[0].update(rid="next", delta=3)
        promotions[1].update(rid="head", delta=4)
        with self.assertRaises(ValueError):
            observe(events, INDICES, 2)
        with self.assertRaises(ValueError):
            observe(trace(metrics(3))[:-1], INDICES, 2)
        with self.assertRaises((KeyError, ValueError)):
            observe(trace(metrics(3)), {"head": 34}, 2)


if __name__ == "__main__":
    unittest.main()
