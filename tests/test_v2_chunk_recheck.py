"""P-side late promotion only extends a verified, untouched admission prefix."""
import unittest
from unittest.mock import patch

import torch

from pd.v2_cache import RadixKV
from pd.v2_storage import Done
from tests.test_v2_cache import Fence, req


class ChunkRecheckTest(unittest.TestCase):
    def make(self, enabled=True, **settings):
        self.events = []
        self.layers = [torch.zeros(2, 9, 2, 1, 2) for _ in range(2)]
        cfg = dict(role="P", namespace="chunk", cpu_pages=12,
                   prefill_history_progress=True, prefill_chunk_recheck=enabled)
        return RadixKV(self.layers, emit=lambda kind, **e: self.events.append(dict(e, kind=kind)),
                       **{**cfg, **settings})

    def history(self, enabled=True):
        kv = self.make(enabled)
        old = req("old", range(9))
        self.assertEqual(kv.acquire(old, "s", arrived_at=1.), (0, 0))
        kv.ensure(old, 4)
        for i, layer in enumerate(self.layers):
            for j, page in enumerate(old.block_ids):
                layer[:, page].fill_(10*i + j + 1)
        self.original = [x[:, old.block_ids].clone() for x in self.layers]
        kv.publish(old, 8, Done())
        kv.poll()
        self.nodes = [kv._owner[p] for p in old.block_ids]
        kv.free_request(old)
        for _ in range(4):
            kv.reclaim(kv.total)
            kv.poll()
        self.assertTrue(all(n.host is not None and not n.gpu for n in self.nodes))
        self.events.clear()
        return kv

    def blocked(self, kv, length=9):
        current = req("new", range(length))
        kv._drain[1] = True
        self.assertEqual(kv.acquire(current, "s", arrived_at=2.), (0, 0))
        self.assertFalse(kv.try_recheck(current, 0, 2))
        kv.poll()
        return current

    def test_role_default_and_missing_history(self):
        for option in [dict(role="D"), dict(history=False), dict(enabled=1)]:
            with self.assertRaises(ValueError):
                self.make(**option)
        kv = self.history(False)
        current = self.blocked(kv)
        self.assertFalse(kv.try_recheck(current, 0, 4))
        self.assertEqual(kv.num_free, kv.total)
        kv = self.make()
        current = self.blocked(kv)
        self.assertFalse(kv.try_recheck(current, 0, 2))

    def test_two_chunks_extend_original_prefix_without_a_second_lookup(self):
        kv = self.history()
        current = self.blocked(kv)
        for start in (0, 4):
            retained = current.block_ids.copy()
            self.assertTrue(kv.try_recheck(current, start, 4))
            self.assertEqual(current.block_ids, retained)
            self.assertFalse(kv.try_recheck(current, start, 4))
            self.assertFalse(kv.finish_recheck(current))
            with self.assertRaises(ValueError):
                kv.ensure(current, 4)
            with self.assertRaises(ValueError):
                kv.acquire(current, "s")
            kv.poll()
            self.assertTrue(kv.finish_recheck(current))
            self.assertFalse(kv.finish_recheck(current))
            self.assertEqual(current.num_computed_tokens, start)
            self.assertEqual(current.block_ids[:len(retained)], retained)
            current.num_computed_tokens += 4
        for layer, old in zip(self.layers, self.original):
            self.assertTrue(torch.equal(layer[:, current.block_ids], old))
        self.assertTrue(kv.allocate(current, 1))
        kv.publish(current, 9, Done())
        kv.free_request(current)
        self.assertEqual((kv._sessions["s"].intervals, len(kv._sessions["s"].previous)), (1, 4))
        self.assertEqual(kv.stats()["kv_refs"], 0)
        self.assertEqual((kv.stats()["kv_l1_hits"], kv.stats()["kv_l2_hits"]), (0, 0))
        self.assertEqual(sum(e["kind"] == "cache_lookup" for e in self.events), 1)
        self.assertEqual(sum(e.get("recheck", False) for e in self.events), 4)
        self.assertEqual(sum(e.get("reason") == "chunk_recheck" for e in self.events), 4)

    def test_whole_chunk_preflight_no_partial_reservation(self):
        kv = self.history()
        current = self.blocked(kv, length=8)
        for start, tokens in [(0, 0), (0, 3), (0, 8), (2, 2), (0, -2)]:
            self.assertFalse(kv.try_recheck(current, start, tokens))
        other = req("other", range(12))
        kv.ensure(other, 6)
        # One page would fit below high, but the proposed chunk needs two.
        self.assertFalse(kv.try_recheck(current, 0, 4))
        self.assertEqual(kv.num_free, 2)
        kv.free_request(other)
        current.token_ids[2] = 777
        self.assertFalse(kv.try_recheck(current, 0, 4))
        current.token_ids[2] = 2
        self.nodes[1].replicas[2] += 1000
        self.assertFalse(kv.try_recheck(current, 0, 4))
        self.assertEqual(kv.num_free, kv.total)
        self.assertFalse(kv.pending)

    def test_incoming_resident_and_evicted_pages_are_not_reused(self):
        kv = self.history()
        current = self.blocked(kv)
        self.assertEqual(kv.prefetch([current], 1), 4)
        self.assertFalse(kv.try_recheck(current, 0, 2))
        kv.poll()
        self.assertFalse(kv.try_recheck(current, 0, 2))
        kv = self.history()
        current = self.blocked(kv)
        kv._evict(self.nodes[-1], 2, "capacity")
        self.assertFalse(kv.try_recheck(current, 0, 8))
        self.assertEqual(kv.num_free, kv.total)

    def test_first_walk_survives_async_admission_but_recomputation_breaks_chain(self):
        kv = self.history()
        other = req("other", range(12))
        kv.ensure(other, 6)
        current = req("new", range(9))
        self.assertIsNone(kv.acquire(current, "s"))
        self.assertFalse(kv.try_recheck(current, 0, 2))
        kv.free_request(other)
        kv.poll()
        self.assertEqual(kv.acquire(current, "s"), (0, 1))
        current.num_computed_tokens = 2
        first, = current.block_ids
        current.token_ids[0] = -1
        self.assertFalse(kv.try_recheck(current, 2, 2))
        current.token_ids[0] = 0
        self.assertTrue(kv.try_recheck(current, 2, 2))
        kv.poll()
        self.assertTrue(kv.finish_recheck(current))
        current.num_computed_tokens = 4
        kv.allocate(current, 2)
        prior = current.block_ids.copy()
        self.layers[0][:, prior[-1]].fill_(999)  # Deliberately unlike the L2 copy.
        before = self.layers[0][:, prior].clone()
        current.num_computed_tokens = 6
        producer = Fence()
        kv.publish(current, 6, producer)
        self.assertFalse(kv.try_recheck(current, 6, 2))
        producer.ready = True
        kv.poll()
        self.assertFalse(kv.try_recheck(current, 6, 2))
        self.assertEqual(current.block_ids, prior)
        self.assertEqual(current.block_ids[0], first)
        self.assertTrue(torch.equal(self.layers[0][:, prior], before))

    def test_cancel_during_dma_and_failure_on_second_copy_release_pins(self):
        for fail in (False, True):
            kv = self.history()
            current = self.blocked(kv)
            first = Fence()
            second = RuntimeError("submit") if fail else Done()
            with patch.object(kv.transfers, "submit_history", side_effect=[first, second]):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "submit"):
                        kv.try_recheck(current, 0, 4)
                    self.assertEqual(kv.stats()["kv_refs"], 0)
                else:
                    self.assertTrue(kv.try_recheck(current, 0, 4))
                    kv.poll()
                    self.assertFalse(kv.finish_recheck(current))
            kv.free_request(current)
            self.assertEqual(kv.stats()["kv_refs"], 0)
            self.assertTrue(kv.pending)
            first.ready = True
            kv.poll()
            self.assertFalse(kv.pending)
            self.assertFalse(kv.finish_recheck(current))
            self.assertEqual(current.block_ids, [])


if __name__ == "__main__":
    unittest.main()
