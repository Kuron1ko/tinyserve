import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

import torch

from pd.v2_cache import RadixKV
from pd.v2_global import Directory
from pd.v2_storage import Watermarks


def req(rid="a", tokens=(1, 2, 3, 4, 5)):
    return SimpleNamespace(request_id=rid, prompt_len=len(tokens), token_ids=list(tokens),
                           block_ids=[], num_computed_tokens=0)


class Fence:
    ready = False

    def query(self):
        return self.ready


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.now = 0.

    def make(self, *, pages=8, role="D", namespace="example", device="cpu", **kwargs):
        caches = [torch.zeros((2, pages + 1, 2, 1, 3), device=device) for _ in range(2)]
        return RadixKV(caches, role=role, namespace=namespace,
                       clock=lambda: self.now,
                       emit=lambda kind, **info: self.events.append(dict(kind=kind, role=role, **info)),
                       **kwargs)

    def write(self, kv, r, session="", event=None):
        self.assertIsNotNone(kv.acquire(r, session))
        r.num_computed_tokens = 2 * len(r.block_ids)
        self.assertTrue(kv.allocate(r, r.prompt_len - r.num_computed_tokens))
        for layer, tensor in enumerate(kv.transfers.caches):
            for i, page in enumerate(r.block_ids[r.num_computed_tokens//2:]):
                tensor[0, page].fill_(i + layer + 17)
                tensor[1, page].fill_(i + layer + 31)
        r.num_computed_tokens = r.prompt_len
        kv.publish(r, r.prompt_len, event)
        return list(r.block_ids)

    def _events(self, kind):
        return [e for e in self.events if e["kind"] == kind]

    def test_refresh_once_per_node_and_expose_parent_on_each_tier(self):
        kv = self.make(cpu_pages=8, weighted=True)
        a = req(tokens=(1, 2, 3, 4))
        first, last = self.write(kv, a)
        parent, leaf = kv._owner[first], kv._owner[last]
        kv.free_request(a)
        for _ in range(2):
            kv.reclaim(kv.total)
            kv.poll()
        self.assertEqual(kv.prefetch([a], 1), 2)
        kv.poll()
        self.assertEqual(kv._leaves, {1: {leaf}, 2: {leaf}})

        with patch.object(kv, "_refresh", wraps=kv._refresh) as refresh:
            kv._evict(leaf, 1, "capacity")
            self.assertEqual(refresh.call_args_list, [call(leaf), call(parent)])
            self.assertIs(parent.children[leaf.tokens], leaf)
            self.assertEqual(kv._leaves, {1: {parent}, 2: {leaf}})

            refresh.reset_mock()
            kv._evict(leaf, 2, "capacity")
            self.assertEqual(refresh.call_args_list, [call(leaf), call(parent), call(kv._root)])
            self.assertFalse(parent.children)
            self.assertEqual(kv._leaves, {1: {parent}, 2: {parent}})

    def test_provisional_retry_only_caches_exact_input_hashes(self):
        kv = self.make(reuse_lookup_keys=True)
        a = req()
        self.assertEqual(kv.acquire(a, provisional=True), (0, 0))
        keys = a._v2_lease.keys.copy()
        kv.abort_lookup(a)
        # A competing grant may publish pages while the admission waits.
        other = req("other")
        self.write(kv, other)
        kv.free_request(other)
        self.assertEqual(kv.acquire(a, provisional=True), (2, 0))
        self.assertEqual(a._v2_lease.keys, keys)
        kv.abort_lookup(a)
        a.token_ids[3] += 1
        self.assertEqual(kv.acquire(a, provisional=True), (1, 0))
        self.assertEqual(a._v2_lease.keys[0], keys[0])
        self.assertNotEqual(a._v2_lease.keys[1], keys[1])
        changed = a._v2_lease.keys.copy()
        kv.abort_lookup(a)
        other_kv = self.make(namespace="another", reuse_lookup_keys=True)
        self.assertEqual(other_kv.acquire(a, provisional=True), (0, 0))
        self.assertNotEqual(a._v2_lease.keys, changed)
        other_kv.confirm(a)
        self.assertIsNone(a._v2_lookup_keys)

    def test_reset_drops_old_host_tensors_and_pending_callbacks(self):
        import weakref
        kv = self.make(cpu_pages=4, pages=4)
        a = req(tokens=(1, 2, 3, 4))
        self.write(kv, a)
        kv.free_request(a)
        kv.reclaim(kv.total)
        leaf = next(n for n in kv._owner if n and n.host is not None)
        ref = weakref.ref(leaf.host)
        self.assertIsNotNone(ref())
        self.assertTrue(kv.pending)
        kv.retire_after_sync()
        self.assertIsNone(ref())
        self.assertFalse(kv.pending)
        self.assertFalse(kv._root.children)
        self.assertIsNone(leaf.parent)

    def test_warmup_never_takes_a_lease_or_creates_a_directory_entry(self):
        from pd.config import PDConfig
        kv = self.make(cpu_pages=4, pages=4)
        self.assertEqual(kv.warm_host(4), 4)
        self.assertEqual(kv.host_free, 4)
        self.assertFalse(self.events)
        self.assertEqual(self.make(cpu_pages=4, history=False).warm_host(4), 0)
        with self.assertRaises(ValueError):
            kv.warm_host(5)
        for count in (True, 1.5, -1, 5):
            with self.assertRaises(ValueError):
                PDConfig(model="demo", variant="B", cpu_pages=4, history_warmup_pages=count)

    def test_move_timings_separate_allocation_enqueue_and_poll(self):
        kv = self.make(cpu_pages=4, pages=4)
        a = req(tokens=(1, 2))
        self.write(kv, a)
        kv.free_request(a)
        alloc, copy = kv.transfers.host_page, kv.transfers.copy

        def delayed_alloc():
            self.now += .003
            return alloc()

        def delayed_copy(*args, **kwargs):
            self.now += .005
            return copy(*args, **kwargs)

        kv.transfers.host_page = delayed_alloc
        kv.transfers.copy = delayed_copy
        kv.reclaim(kv.total)
        self.assertFalse(self._events("cache_move"))
        self.now += .007
        kv.poll()
        self.assertEqual(kv.prefetch([req("b", (1, 2))], 1), 1)
        self.now += .011
        kv.poll()
        out, back = self._events("cache_move")
        for event, host, waiting in ((out, 3, 7), (back, 0, 11)):
            self.assertAlmostEqual(event["host_alloc_ms"], host)
            self.assertAlmostEqual(event["copy_submit_ms"], 5)
            self.assertAlmostEqual(event["submit_to_observed_ms"], waiting)
            self.assertAlmostEqual(event["elapsed_ms"], host + 5 + waiting)

    def test_p_keeps_logits_token_d_can_hit_all(self):
        for role, expected in (("P", 1), ("D", 2)):
            kv = self.make(role=role)
            a, b = req(tokens=range(4)), req("b", range(4))
            ids = self.write(kv, a)
            self.assertEqual(kv.acquire(b), (expected, 0))
            event = self._events("cache_lookup")[-1]
            self.assertEqual((len(event["keys"]), event["limit"]), (2, expected))
            self.assertEqual(b.block_ids, ids[:expected])
            self.assertEqual(kv.ref_cnt[ids[0]], 2)
            with self.assertRaises(ValueError):
                kv.allocate(b, 1)  # would overwrite a shared page
            kv.free_request(a)
            kv.free_request(b)
            kv.free_request(b)
            self.assertEqual((kv.num_free, kv.available, sum(kv.ref_cnt)), (6, 8, 0))

    def test_exact_content_private_tail_and_relock(self):
        kv = self.make()
        a, b = req(), req("b")
        x = self.write(kv, a)
        y = self.write(kv, b)
        self.assertEqual(x[:2], y[:2])
        self.assertNotEqual(x[-1], y[-1])
        self.assertIsNone(kv.key(y[-1]))
        wrong = req("wrong", (1, 2, 3, 9, 5))
        self.assertEqual(kv.acquire(wrong, session="a"), (1, 0))
        kv.free_request(wrong)
        before = len(self._events("cache_lookup"))
        kv.free_request(a, discard=True)
        self.assertEqual(kv.num_free, 5)
        self.assertEqual(kv.relock(a, 5), 2)
        self.assertEqual(len(self._events("cache_lookup")), before)
        kv.free_request(a, discard=True)
        kv.free_request(b, discard=True)
        self.assertEqual(kv.num_free, kv.total)

    def test_duplicate_inflight_writer_and_cancellation(self):
        kv = self.make()
        a, b, c = req(), req("b"), req("c")
        fence = Fence()
        ids = self.write(kv, a, event=fence)
        self.assertTrue(kv.busy(ids[0]))
        self.assertIsNone(kv.key(ids[0]))
        winners = self.write(kv, b)
        self.assertNotEqual(ids, winners)
        fence.ready = True
        kv.poll()
        self.assertEqual(kv.acquire(c), (2, 0))
        self.assertEqual(c.block_ids, winners[:2])
        self.assertEqual(a.block_ids, ids)
        kv.free_request(a)
        kv.free_request(b)
        kv.free_request(c)
        self.assertEqual(kv.num_free, kv.total - 2)

        cancelled = req("cancel", (7, 8))
        fence = Fence()
        page, = self.write(kv, cancelled, event=fence)
        kv.free_request(cancelled)
        self.assertTrue(kv.busy(page))
        self.assertEqual(kv.num_free, kv.total - 3)
        fence.ready = True
        kv.poll()
        self.assertFalse(kv.busy(page))
        self.assertIsNone(kv.key(page))
        self.assertEqual(kv.num_free, kv.total - 2)

    def test_publications_are_ordered_and_ack_can_precede_poll(self):
        kv = self.make()
        a = req()
        self.assertTrue(kv.ensure(a, 3))
        first, last = Fence(), Fence()
        kv.publish(a, 2, first)
        kv.publish(a, 4, last)
        last.ready = True
        kv.poll()
        self.assertFalse(self._events("location"))
        first.ready = True
        kv.free_request(a)
        self.assertEqual(len(self._events("location")), 2)
        self.assertEqual(kv.pending, 0)

    def test_versioned_directory_on_reuse(self):
        kv = self.make(pages=1)
        a, b = req(tokens=(1, 2)), req("b", (3, 4))
        page, = self.write(kv, a)
        old = kv.versions[page]
        kv.free_request(a)
        self.assertEqual(self.write(kv, b), [page])
        self.assertGreater(kv.versions[page], old)
        directory = Directory()
        add, remove, replace = self._events("location")
        for event in (add, remove, replace):
            directory.update(event)
        self.assertEqual(directory.stats()["D_gpu"], 1)
        self.assertEqual(directory.replicas(add["key"], add["parent"]), 0)
        self.assertNotEqual(add["key"], replace["key"])
        other = self.make(namespace="other")
        other_page, = self.write(other, req(tokens=(3, 4)))
        self.assertNotEqual(kv.key(page), other.key(other_page))

    def test_lru_and_leaf_before_parent(self):
        kv = self.make(pages=4)
        a, b = req(tokens=range(4)), req("b", (5, 6))
        parent, leaf = self.write(kv, a)
        kv.free_request(a)
        self.now = 1
        second, = self.write(kv, b)
        kv.free_request(b)
        self.now = 2
        self.assertTrue(kv.reclaim(2))
        self.assertEqual([e["page"] for e in self._events("cache_evict")], [leaf])
        self.assertTrue(kv.reclaim(3))
        self.assertEqual([e["page"] for e in self._events("cache_evict")], [leaf, parent])
        self.assertIsNotNone(kv.key(second))

    def test_round_trip(self):
        self._round_trip("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_round_trip(self):
        with torch.inference_mode():
            self._round_trip("cuda")

    def _round_trip(self, device):
        kv = self.make(cpu_pages=8, device=device)
        a = req()
        self.write(kv, a)
        kv.free_request(a)
        for _ in range(2):
            self.assertFalse(kv.reclaim(kv.total))
            self.assertEqual(kv.evicting, 1)
            if device == "cuda":
                kv.transfers.stream.synchronize()
            kv.poll()
        self.assertEqual(kv.num_free, kv.total)
        self.assertEqual(kv.host_free, 6)
        for tensor in kv.transfers.caches:
            tensor.zero_()
        if device == "cuda":
            torch.cuda.synchronize()
        b = req("b")
        self.assertIsNone(kv.acquire(b))
        self.assertEqual(b.block_ids, [])
        self.assertEqual(sum(kv.ref_cnt), 2)
        self.assertEqual(kv.pending, 2)
        if device == "cuda":
            kv.transfers.stream.synchronize()
        kv.poll()
        self.assertEqual(kv.acquire(b), (0, 2))
        for i, page in enumerate(b.block_ids):
            self.assertTrue(kv.backed(page))
            for layer, tensor in enumerate(kv.transfers.caches):
                self.assertTrue((tensor[0, page] == 17 + i + layer).all())
                self.assertTrue((tensor[1, page] == 31 + i + layer).all())
        kv.free_request(b)
        self.assertTrue(kv.reclaim(kv.total))
        self.assertEqual(kv.host_free, 6)
        self.assertEqual(kv.pending, 0)
        self.assertEqual(kv.stats()["kv_writeback_bytes"], 2 * kv.page_bytes)
        self.assertEqual(kv.stats()["kv_promotion_bytes"], 2 * kv.page_bytes)

    def test_writeback_race_preserves_reader_and_host_pin(self):
        kv = self.make(cpu_pages=2)
        a = req(tokens=(1, 2))
        page, = self.write(kv, a)
        kv.free_request(a)
        self.assertFalse(kv.reclaim(kv.total))
        self.assertFalse(kv.backed(page))
        b = req("b", (1, 2))
        self.assertEqual(kv.acquire(b), (1, 0))
        self.assertEqual(kv.evicting, 0)
        kv.poll()
        self.assertTrue(kv.backed(page))
        pin = kv.retain_host(page)
        kv.free_request(b, discard=True)
        self.assertEqual(kv.num_free, kv.total)
        self.assertFalse(kv.claim_host(2))
        self.assertTrue(kv.claim_host(1))
        kv.release_host(0)
        self.assertEqual(kv.host_free, 0)
        self.assertTrue(kv.ensure(b, 1))
        dest, = b.block_ids
        self.assertTrue(kv.read_host(pin, dest, None).query())
        self.assertTrue((kv.transfers.caches[1][1, dest] == 32).all())
        kv.drop_host(pin)
        kv.poll()
        kv.release_host(1)
        self.assertTrue(kv.claim_host(2))
        self.assertEqual(kv.stats()["kv_host_history"], 0)
        kv.release_host(2)
        kv.free_request(b)
        self.assertEqual(kv.host_free, 2)
        with self.assertRaises(ValueError):
            kv.drop_host(pin)
        with self.assertRaises(ValueError):
            kv.release_host(1)

    def test_failure_to_claim_multiple_pages_has_no_side_effect(self):
        kv = self.make(cpu_pages=3)
        a = req(tokens=range(4))
        self.write(kv, a)
        kv.free_request(a)
        for _ in range(2):
            kv.reclaim(kv.total)
            kv.poll()
        self.assertEqual(kv.host_free, 1)
        self.assertTrue(kv.claim_host(1))
        self.assertFalse(kv.claim_host(3))
        self.assertEqual(kv.stats()["kv_host_history"], 2)
        self.assertTrue(kv.claim_host(2))
        self.assertEqual(kv.stats()["kv_host_history"], 0)
        self.assertEqual(kv.host_free, 0)
        kv.release_host(3)

    def test_prefetch_skips_impossible_walks_but_retries_after_release(self):
        from unittest.mock import patch

        kv = self.make(cpu_pages=8, pages=4, gpu_high=.75, gpu_low=.25)
        r = req(tokens=(1, 2, 3, 4))
        self.write(kv, r)
        kv.free_request(r)
        with patch.object(kv, "_pieces", wraps=kv._pieces) as pieces:
            self.assertEqual(kv.prefetch([r], 1), 0)  # no L2 replica
            with self.assertRaises(ValueError):
                kv.prefetch([r], 1, reserved=-1)
            for _ in range(2):
                kv.reclaim(kv.total)
                kv.poll()
            self.assertEqual(kv.stats()["kv_host_history"], 2)
            self.assertEqual(kv.prefetch([r], 1, reserved=2), 0)
            kv._drain[1] = True
            self.assertEqual(kv.prefetch([r], 1), 0)
            pieces.assert_not_called()
            kv.poll()
            # The first promotion exhausts this tighter speculative budget.
            self.assertEqual(kv.prefetch([r], 1, reserved=1), 1)
            pieces.assert_called_once()
            kv.poll()
            self.assertEqual(kv.prefetch([r], 1), 1)
            self.assertEqual(pieces.call_count, 2)

    def test_promotion_cancel_prefetch_and_headroom(self):
        kv = self.make(cpu_pages=4, pages=4, gpu_high=.75, gpu_low=.25)
        a = req(tokens=(1, 2))
        self.write(kv, a)
        kv.free_request(a)
        kv.reclaim(kv.total)
        kv.poll()
        self.assertEqual(kv.pending, 0)
        b = req("b", (1, 2))
        self.assertEqual(kv.prefetch([req("miss", (4, 5)), b], 1), 0)
        self.assertEqual(kv.prefetch([b], 1, reserved=2), 0)
        self.assertEqual(kv.prefetch([b], 1), 1)
        self.assertEqual(kv.prefetch([b], 1), 0)
        self.assertEqual(sum(kv.ref_cnt), 0)
        self.assertIsNone(kv.acquire(b))
        self.assertEqual(sum(kv.ref_cnt), 1)
        kv.free_request(b)
        self.assertEqual(sum(kv.ref_cnt), 0)
        kv.poll()
        self.assertTrue(kv.reclaim(kv.total))
        self.assertEqual(kv.relock(b, 2), 0)
        self.assertEqual(kv.pending, 0)
        self.assertEqual(len(self._events("cache_lookup")), 1)

    def test_hysteresis_for_both_tiers(self):
        kv = self.make(pages=4, cpu_pages=4, gpu_high=.75, gpu_low=.25,
                       cpu_high=.5, cpu_low=.25)
        a = req(tokens=range(6))
        self.write(kv, a)
        kv.poll()
        kv.poll()
        self.assertEqual(kv.pending, 0)
        self.assertEqual(len(self._events("cache_blocked")), 1)
        kv.free_request(a)
        for _ in range(5):
            kv.poll()
        self.assertEqual((kv.num_free, kv.host_free), (3, 3))
        # The second pending write already consumes an L2 slot. Reclaim the
        # first host leaf before the second GPU writeback has completed.
        self.assertEqual([e["level"] for e in self._events("cache_evict")], [1, 2, 1])
        self.assertEqual(kv.stats()["kv_host_peak"], 2)
        self.assertEqual(kv.ssd.capacity, 0)
        with self.assertRaises(ValueError):
            Watermarks(1, .5, .5)

    def test_a_only_uses_host_budget_for_snapshots(self):
        kv = self.make(cpu_pages=2, pages=2, history=False)
        a = req(tokens=range(4))
        self.write(kv, a)
        kv.free_request(a)
        kv.poll()
        self.assertEqual(kv.num_free, 0)
        self.assertTrue(kv.reclaim(1))
        self.assertEqual(kv.pending, 0)
        self.assertTrue(kv.claim_host(2))

    def test_saturated_host_never_discards_on_watermark(self):
        kv = self.make(pages=3, gpu_high=2/3, gpu_low=1/3, cpu_pages=1)
        self.assertTrue(kv.claim_host(1))
        active, history = req("active", [7, 8]), req("history", [3, 4])
        self.write(kv, active)
        idle_page, = self.write(kv, history)
        kv.free_request(history)
        kv.poll()
        self.assertEqual(kv.num_free, 1)
        self.assertTrue(kv.reclaim(2))
        self.assertEqual(kv.num_free, 2)
        evict, = self._events("cache_evict")
        self.assertEqual((evict["reason"], evict["page"]), ("host_saturated", idle_page))
        self.assertFalse(kv.reclaim(3))
        self.assertEqual(kv.stats()["kv_host_claimed"], 1)

    def test_weighted_uses_past_only_and_handles_zero_reuse(self):
        for weighted in (False, True):
            kv = self.make(pages=3, weighted=weighted)
            self.now = 0.
            for when, rid, session, ids in (
                (0., "1", "predictable", [1, 2]),
                (10., "2", "predictable", [1, 2]),
                (12., "3", "rewritten", [3, 4]),
                (17., "4", "rewritten", [5, 6]),
            ):
                self.now = when
                r = req(rid, ids)
                self.write(kv, r, session)
                kv.free_request(r)
            self.now = 20.
            self.assertTrue(kv.reclaim(1))
            evicted = self._events("cache_evict")[-1]
            self.assertEqual(evicted["session"], ["rewritten" if weighted else "predictable"])
            self.assertEqual(evicted["zero_reuse"], weighted)

    def test_v23_revisit_cost_and_shared_leaf(self):
        kv = self.make(pages=3, weighted=True)
        for time, rid, session, ids in (
            (0., "1", "alpha", [1, 2, 3, 4]),
            (3., "2", "beta", [8, 9]),
            (5., "3", "beta", [1, 2]),
            (10., "4", "alpha", [1, 2]),
        ):
            self.now = time
            r = req(rid, ids)
            self.write(kv, r, session)
            kv.free_request(r)
        self.now = 20.
        self.assertTrue(kv.reclaim(3))
        events = self._events("cache_evict")
        self.assertEqual(events[0]["session"], ["beta"])
        self.assertEqual(events[-1]["session"], ["alpha", "beta"])
        # alpha has historical q=1/2, mean=10, variance=0, age=10, epsilon=1.
        self.assertAlmostEqual(events[-1]["score"], 2 * (1 + 10 / 101))


if __name__ == "__main__":
    unittest.main()
