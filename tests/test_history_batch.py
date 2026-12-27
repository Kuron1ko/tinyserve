"""Grouping changes submission granularity, not page identity or ownership."""
from collections import Counter
from contextlib import nullcontext
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from pd.v2_cache import RadixKV
from pd.v2_storage import PageTransfers, SubmittedCopy


def layers():
    gen = torch.Generator().manual_seed(37)
    return [torch.randint(-32768, 32768, (2, 13, 2, 2, 3), dtype=torch.int16,
                          generator=gen).view(torch.bfloat16) for _ in range(3)]


def request(i, count=1):
    ids = list(range(i*100, i*100 + count*2))
    return SimpleNamespace(request_id=str(i), token_ids=ids, prompt_len=len(ids),
                           num_computed_tokens=0, block_ids=[])


class BatchSubmissionTests(unittest.TestCase):
    def test_invalid_batches_never_launch_a_partial_copy(self):
        tx = PageTransfers(layers())
        h = tx.host_page()
        cases = (((), (), ValueError), ((1, 2), (h,), ValueError),
                 ((1, 1), (h, h), ValueError), ((1, 0), (h, h), IndexError),
                 ((1, -1), (h, h), IndexError), ((1, 13), (h, h), IndexError))
        with patch.object(tx, "_copy_page") as copy:
            for pages, hosts, exc in cases:
                with self.subTest(pages=pages), self.assertRaises(exc):
                    tx.submit_history_batch(pages, hosts, to_host=False)
            with self.assertRaises(ValueError):
                tx.submit_history_batch((1, 2), (h, h), to_host=True)
            copy.assert_not_called()

    def test_ordered_stream_records_only_one_event_after_last_page(self):
        tx = PageTransfers(layers())
        hosts = [tx.host_page() for _ in range(3)]
        stream, producer = Mock(), Mock()
        order = []
        stream.wait_stream.side_effect = lambda s: order.append(("wait", s))
        stream.record_event.side_effect = lambda: order.append("fence") or object()
        with patch.object(tx, "stream", stream), patch.object(
                torch.cuda, "stream", return_value=nullcontext()), patch.object(
                torch.cuda, "current_stream", return_value=producer), patch.object(
                tx, "_copy_page", side_effect=lambda p, h, **kw: order.append((p, kw["stream"]))):
            tx.submit_history_batch([1, 5, 2], hosts, to_host=True)
        self.assertEqual(order, [("wait", producer), (1, stream), (5, stream), (2, stream), "fence"])

    def test_distinct_directions_and_untouched_neighbors(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                pools = layers()
                expected = torch.stack(pools).view(torch.int16)
                tx = PageTransfers(pools)
                src, dst = (9, 1, 5), (4, 11, 3)
                hosts = [tx.host_page() for _ in src]
                if asynchronous:
                    tx.start_dispatch()
                try:
                    out = tx.submit_history_batch(src, hosts, to_host=True)
                    back = tx.submit_history_batch(dst, hosts, to_host=False)
                finally:
                    tx.close_dispatch()
                self.assertTrue(out.query() and back.query())
                for i, h in zip(src, hosts):
                    self.assertTrue(torch.equal(h.view(torch.int16), expected[:, :, i]))
                expected[:, :, dst] = expected[:, :, src]
                self.assertTrue(torch.equal(torch.stack(pools).view(torch.int16), expected))

    def test_one_fifo_task_per_group_and_no_interleaving_with_single_copy(self):
        tx = PageTransfers(layers())
        hosts = [tx.host_page() for _ in range(3)]
        entered, release = threading.Event(), threading.Event()
        order = []

        def visit(page, host, *, to_host, stream):
            order.append((page, to_host))
            if page == 3:
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("Blocked group was not released")

        tx.start_dispatch()
        with patch.object(tx, "_copy_page", visit), patch.object(
                tx._pool, "submit", wraps=tx._pool.submit) as enqueue:
            try:
                a = tx.submit_history_batch([3, 2], hosts[:2], to_host=True)
                self.assertTrue(entered.wait(5))
                b = tx.submit_history(1, hosts[2], to_host=True)
                pages, buffers = [7, 4], hosts[:2]
                c = tx.submit_history_batch(pages, buffers, to_host=False)
                pages.clear()
                buffers.clear()
                self.assertEqual(enqueue.call_count, 3)
                self.assertTrue(all(isinstance(f, SubmittedCopy) and not f.query() for f in (a, b, c)))
                self.assertEqual(order, [(3, True)])
            finally:
                release.set()
                tx.close_dispatch()
        self.assertEqual(order, [(3, True), (2, True), (1, True), (7, False), (4, False)])
        self.assertTrue(all(f.query() for f in (a, b, c)))

    def test_dispatch_failure_is_visible_on_ticket_and_shutdown(self):
        tx = PageTransfers(layers())
        tx.start_dispatch()
        with patch.object(tx, "_copy_page", side_effect=[None, RuntimeError("second page")]):
            ticket = tx.submit_history_batch((2, 3), (tx.host_page(), tx.host_page()), to_host=True)
            with self.assertRaisesRegex(RuntimeError, "history transfer"):
                tx.close_dispatch()
            with self.assertRaisesRegex(RuntimeError, "second page"):
                ticket.query()


class BatchCacheTests(unittest.TestCase):
    def make(self, n=3, *, reuse=False, cpu=12, role="D"):
        self.events = []
        return RadixKV(layers(), role=role, namespace="tasks", cpu_pages=cpu, gpu_high=1.,
                       cpu_high=1., history_batch_pages=n, reuse_evicted_pages=reuse,
                       emit=lambda kind, **data: self.events.append(dict(kind=kind, **data)))

    def moves(self, direction):
        return [e for e in self.events if e["kind"] == "cache_move" and e["direction"] == direction]

    def publish(self, kv, i, depth=1):
        r = request(i, depth)
        self.assertTrue(kv.ensure(r, depth))
        pages = r.block_ids.copy()
        kv.publish(r, r.prompt_len)
        kv.free_request(r)
        return pages

    def offload_chain(self, kv, depth):
        pages = self.publish(kv, 1, depth)
        for _ in pages:
            self.assertFalse(kv.reclaim(kv.total))
            kv.poll()
        self.assertEqual(kv.num_free, kv.total)
        return pages

    def test_writeback_leases_cover_whole_batch_and_a_reread_keeps_its_page(self):
        kv = self.make()
        pages = [self.publish(kv, i)[0] for i in range(3)]
        gate = Mock(side_effect=[False, True])
        submit = kv.transfers.submit_history_batch

        def delay(*args, **kwargs):
            submit(*args, **kwargs)
            return SimpleNamespace(query=gate)

        with patch.object(kv.transfers, "submit_history_batch", side_effect=delay) as enqueue:
            self.assertFalse(kv.reclaim(kv.total))
            self.assertEqual(enqueue.call_count, 1)
        self.assertEqual((kv.pending, kv.evicting, kv.host_free), (3, 3, 9))
        self.assertFalse(kv.claim_host(10))
        self.assertTrue(all(kv.busy(p) and not kv.backed(p) for p in pages))
        reader = request(1)
        self.assertEqual(kv.acquire(reader), (1, 0))
        self.assertEqual(kv.poll(), 0)
        self.assertFalse(self.moves("L1->L2"))
        self.assertEqual(gate.call_count, 1)
        self.assertEqual(kv.poll(), 3)
        self.assertEqual(gate.call_count, 2)
        self.assertEqual(len(self.moves("L1->L2")), 3)
        self.assertEqual(reader.block_ids, [pages[1]])
        self.assertTrue(kv.backed(pages[1]))
        self.assertEqual(kv.num_free, kv.total-1)
        kv.free_request(reader)
        self.assertTrue(kv.reclaim(kv.total))
        self.assertEqual(kv.stats()["kv_history_copy_tasks"], 1)

    def test_writeback_tail_and_single_page_fallback(self):
        for n, role, tasks in ((3, "D", 3), (1, "D", 7), (3, "P", 7)):
            with self.subTest(n=n, role=role):
                kv = self.make(n, role=role)
                for i in range(7):
                    self.publish(kv, i)
                self.assertFalse(kv.reclaim(kv.total))
                self.assertEqual(kv.pending, 7)
                kv.poll()
                moves = self.moves("L1->L2")
                self.assertEqual(len(moves), 7)
                self.assertEqual(kv.stats()["kv_history_copy_tasks"], tasks)
                self.assertEqual(kv.stats()["kv_history_copy_pages"], 7)
                self.assertEqual(kv.stats()["kv_writeback_bytes"], kv.page_bytes*7)
                self.assertEqual(kv.num_free, kv.total)
                if tasks == 3:
                    self.assertEqual(Counter(e.get("history_batch_size", 1) for e in moves),
                                     {3: 6, 1: 1})
                    grouped = [e for e in moves if e.get("history_batch_size", 1) == 3]
                    self.assertEqual([e["history_batch_index"] for e in grouped], [0, 1, 2]*2)
                    self.assertEqual(sorted(Counter(e["history_batch_id"] for e in grouped).values()),
                                     [3, 3])

    def test_demand_and_prefetch_restore_bytes_and_flush_short_tail(self):
        for prefetch in (False, True):
            with self.subTest(prefetch=prefetch):
                kv = self.make()
                original = self.offload_chain(kv, 5)
                pool = kv.transfers.caches
                bits = torch.stack(pool).view(torch.int16)[:, :, original]
                for cache in pool:
                    cache.fill_(-17)
                r = request(1, 5)
                if prefetch:
                    self.assertEqual(kv.prefetch([r], 1), 5)
                else:
                    self.assertIsNone(kv.acquire(r))
                self.assertEqual((kv.pending, r.block_ids), (5, []))
                self.assertEqual(kv.stats()["kv_refs"], 0 if prefetch else 5)
                self.assertFalse(self.moves("L2->L1"))
                kv.poll()
                self.assertEqual(kv.acquire(r), (5, 0) if prefetch else (0, 5))
                self.assertTrue(torch.equal(torch.stack(pool).view(torch.int16)[:, :, r.block_ids], bits))
                moves = self.moves("L2->L1")
                self.assertEqual([e["history_batch_size"] for e in moves], [3, 3, 3, 2, 2])
                self.assertEqual({e["reason"] for e in moves}, {"prefetch" if prefetch else "demand"})
                self.assertEqual(kv.stats()["kv_history_copy_tasks"], 7)
                self.assertEqual(kv.stats()["kv_history_copy_pages"], 10)
                kv.free_request(r)

    def test_cancel_inflight_promotion_never_frees_unfenced_pages(self):
        kv = self.make()
        self.offload_chain(kv, 3)
        ready = threading.Event()
        r = request(1, 3)
        with patch.object(kv.transfers, "submit_history_batch",
                          return_value=SimpleNamespace(query=ready.is_set)):
            self.assertIsNone(kv.acquire(r))
        kv.free_request(r)
        self.assertEqual(kv.poll(), 0)
        self.assertEqual((kv.stats()["kv_refs"], kv.stats()["kv_io"], kv.pending), (0, 3, 3))
        self.assertFalse(kv.reclaim(kv.total))
        self.assertFalse(kv.claim_host(10))
        self.assertFalse(self.moves("L2->L1"))
        ready.set()
        kv.poll()
        self.assertTrue(kv.reclaim(kv.total))
        self.assertEqual((kv.stats()["kv_io"], kv.pending), (0, 0))

    def test_failed_sync_writeback_does_not_publish_or_leak_the_batch(self):
        kv = self.make()
        for i in range(3):
            self.publish(kv, i)
        with patch.object(kv.transfers, "_copy_page", side_effect=[None, RuntimeError("fault")]):
            with self.assertRaisesRegex(RuntimeError, "fault"):
                kv.reclaim(kv.total)
        self.assertEqual((kv.host_free, kv.pending, kv.evicting, kv.stats()["kv_io"]), (12, 0, 0, 0))
        self.assertFalse(self.moves("L1->L2"))
        self.assertFalse(kv.reclaim(kv.total))
        kv.poll()
        self.assertEqual(kv.num_free, kv.total)

    def test_failed_demand_drops_all_provisional_pins_and_can_retry_from_l2(self):
        kv = self.make()
        self.offload_chain(kv, 3)
        r = request(1, 3)
        nodes = list(kv._idle[2])
        hosts = [node.host for node in nodes]
        self.assertEqual(len(nodes), 3)
        with patch.object(kv.transfers, "_copy_page", side_effect=[None, RuntimeError("second upload")]):
            with self.assertRaisesRegex(RuntimeError, "second upload"):
                kv.acquire(r, provisional=True)
        self.assertEqual((kv.pending, kv.num_free, kv.stats()["kv_refs"]), (0, kv.total, 0))
        self.assertFalse(self.moves("L2->L1"))
        self.assertTrue(all(not n.moving and not n.gpu and n.host is host and 2 in n.replicas
                            for n, host in zip(nodes, hosts)))
        self.assertIsNone(kv.acquire(r))
        self.assertEqual(kv.poll(), 3)
        self.assertEqual(kv.acquire(r), (0, 3))
        kv.free_request(r)

    def test_partial_demand_failure_preserves_earlier_task_and_drops_provisional_pins(self):
        kv = self.make(2)
        self.offload_chain(kv, 4)
        r = request(1, 4)
        original = kv.transfers._copy_page
        submitted = []

        def copy(page, *args, **kw):
            submitted.append(page)
            if len(submitted) == 4:
                raise RuntimeError("last upload failed")
            original(page, *args, **kw)

        with patch.object(kv.transfers, "_copy_page", side_effect=copy):
            with self.assertRaisesRegex(RuntimeError, "last upload failed"):
                kv.acquire(r)
        self.assertEqual((kv.pending, kv.num_free, kv.stats()["kv_refs"]), (2, kv.total-2, 0))
        self.assertEqual(kv.poll(), 2)
        self.assertEqual(len(self.moves("L2->L1")), 2)
        self.assertIsNone(kv.acquire(r))
        kv.poll()
        self.assertEqual(kv.acquire(r), (2, 2))
        kv.free_request(r)
        self.assertTrue(kv.reclaim(kv.total))

    def test_host_pressure_flushes_reserved_tail(self):
        kv = self.make(4, cpu=2)
        for i in range(3):
            self.publish(kv, i)
        self.assertFalse(kv.reclaim(kv.total))
        self.assertEqual((kv.pending, kv.evicting, kv.host_free), (2, 2, 0))
        self.assertEqual(kv.poll(), 2)
        self.assertEqual([m["history_batch_size"] for m in self.moves("L1->L2")], [2, 2])

    def test_residual_hits_are_excluded_from_a_real_upload_tail(self):
        kv = self.make(4, reuse=True)
        pages = self.offload_chain(kv, 5)
        scratch = request(4)
        self.assertTrue(kv.ensure(scratch, kv.total-3))
        self.assertEqual(set(scratch.block_ids).intersection(pages), set(pages[-2:]))
        kv.free_request(scratch)
        r = request(1, 5)
        self.assertIsNone(kv.acquire(r))
        self.assertEqual(kv.poll(), 5)
        self.assertEqual(kv.acquire(r), (0, 5))
        moves = self.moves("L2->L1")
        self.assertEqual([m["copy_elided"] for m in moves], [True]*3 + [False]*2)
        self.assertEqual([m.get("history_batch_size") for m in moves], [None]*3 + [2, 2])
        self.assertEqual(kv.stats()["kv_history_copy_pages"], 7)
        self.assertEqual(kv.stats()["kv_history_copy_tasks"], 6)
        kv.free_request(r)

    def test_elided_promotions_have_lifetimes_but_no_copy_task(self):
        kv = self.make(reuse=True)
        pages = self.offload_chain(kv, 4)
        r = request(1, 4)
        self.assertIsNone(kv.acquire(r))
        self.assertEqual(kv.pending, 4)
        kv.poll()
        self.assertEqual(kv.acquire(r), (0, 4))
        self.assertEqual(r.block_ids, pages)
        self.assertEqual([e["bytes"] for e in self.moves("L2->L1")], [0]*4)
        self.assertEqual(kv.stats()["kv_history_copy_pages"], 4)
        self.assertEqual(kv.stats()["kv_history_copy_tasks"], 4)
        kv.free_request(r)
