"""CPU-only checks for the Decode controller's history-to-staging handoff."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from pd.v2_cache import RadixKV


def request(*ids):
    return SimpleNamespace(request_id=str(ids), token_ids=list(ids), prompt_len=len(ids), block_ids=[])


class StagedPrefixTests(unittest.TestCase):
    def setUp(self):
        self.events = []

    def cache(self, role="D", **kwargs):
        return RadixKV([torch.zeros(2, 9, 2, 1, 3) for _ in range(2)], namespace="prefix", role=role,
                       gpu_high=1, cpu_high=1, cpu_pages=6, retain_warm_pages=True,
                       emit=lambda kind, **data: self.events.append((kind, data)), **kwargs)

    def seed(self, kv, *ids, drain=True):
        req = request(*ids)
        self.assertTrue(kv.ensure(req, len(ids) // 2))
        for i, page in enumerate(req.block_ids):
            for j, cache in enumerate(kv.transfers.caches):
                cache[0, page].fill_(100*i + 10*j + 1)
                cache[1, page].fill_(100*i + 10*j + 2)
        kv.publish(req, len(ids))
        nodes = [kv._owner[p] for p in req.block_ids]
        kv.free_request(req)
        if drain:
            for _ in nodes:
                kv.reclaim(kv.total)
                kv.poll()
        return nodes

    def test_full_prompt_including_last_page_and_zero_new_stage_slots(self):
        kv = self.cache(weighted=True)
        nodes = self.seed(kv, 1, 2, 3, 4)
        self.assertTrue(kv.ensure(request(), 7))  # another live batch prevents normal promotion
        req = request(1, 2, 3, 4)
        self.assertEqual(kv.acquire(req, "visit", provisional=True), (0, 0))
        before = [(n.used, n.sessions.copy()) for n in nodes]
        with patch.object(kv, "_move", side_effect=AssertionError("unexpected copy")):
            pins = kv.pin_stage_prefix(req)
        self.assertEqual(len(pins), 2)
        self.assertIs(pins[0].host, nodes[0].host)
        self.assertIs(pins[1].host, nodes[1].host)
        self.assertEqual(pins[1].host[:, :, 0, 0, 0].tolist(), [[101, 102], [111, 112]])
        self.assertEqual(before, [(n.used, n.sessions) for n in nodes])
        empty = kv.claim_stage(0)
        self.assertEqual(empty, [])
        self.assertEqual(kv.confirm(req, staged=len(pins)), (0, 2))
        self.assertEqual(req.block_ids, [])
        lease = req._v2_lease
        self.assertEqual((lease.published, lease.scheduled, lease.levels), (0, 0, []))
        event = self.events[-1][1]
        self.assertEqual((event["levels"], event["staged_l2_pages"], event["matched_tokens"]),
                         ([2, 2], 2, 4))
        self.assertEqual((kv.stats()["kv_l2_hits"], kv.stats()["kv_promotion_bytes"]), (2, 0))
        kv.release_stage(empty)
        kv.release_stage_prefix(pins)
        kv.free_request(req)
        self.assertEqual(kv.stats()["kv_cpu_idle"], 2)

    def test_existing_gpu_hit_and_promoted_page_precede_staged_tail(self):
        kv = self.cache()
        nodes = self.seed(kv, 1, 2, 3, 4, 5, 6)
        self.assertEqual(kv.prefetch([request(1, 2)], 1), 1)
        kv.poll()
        busy = request()
        self.assertTrue(kv.ensure(busy, 5))
        req = request(1, 2, 3, 4, 5, 6, 7)
        self.assertIsNone(kv.acquire(req, provisional=True))
        with self.assertRaises(ValueError):
            kv.pin_stage_prefix(req)
        kv.poll()
        self.assertEqual(kv.acquire(req, provisional=True), (1, 1))
        table = list(req.block_ids)
        pins = kv.pin_stage_prefix(req)
        self.assertEqual(len(pins), 1)
        self.assertIs(pins[0].host, nodes[2].host)
        suffix = kv.claim_stage(1)
        self.assertEqual(kv.confirm(req, staged=1), (1, 2))
        self.assertEqual(req.block_ids, table)
        self.assertEqual((req._v2_lease.levels, req._v2_lease.published), ([1, 2], 2))
        event = self.events[-1][1]
        self.assertEqual((event["levels"], event["matched_tokens"]), ([1, 2, 2], 6))
        self.assertEqual((kv.host_free, kv.stats()["kv_host_claimed"]), (2, 1))
        kv.release_stage_prefix(pins)
        kv.release_stage(suffix)
        kv.free_request(req)
        kv.free_request(busy)

    def test_stop_at_token_mismatch_partial_or_missing_page(self):
        kv = self.cache()
        nodes = self.seed(kv, 1, 2, 3, 4, 5, 6)
        for ids, expected in (((1,), 0), ((1, 2, 3), 1), ((1, 2, 8, 4, 5, 6), 1),
                              ((1, 9, 3, 4, 5, 6), 0), ((1, 2, 3, 4, 5), 2)):
            with self.subTest(ids=ids):
                req = request(*ids)
                req.token_ids.extend([5, 6])  # generated tokens cannot widen the original prompt
                pins = kv.pin_stage_prefix(req)
                self.assertEqual(len(pins), expected)
                for pin, node in zip(pins, nodes):
                    self.assertIs(pin.host, node.host)
                kv.release_stage_prefix(pins)
        # A canonical GPU page for another prefix must not authorize this tail.
        other = self.seed(kv, 7, 8, drain=False)[0]
        req = request(1, 2, 3, 4)
        req.block_ids.append(other.gpu)
        self.assertEqual(kv.pin_stage_prefix(req), ())

    def test_shared_pins_survive_capacity_claim_and_watermarks(self):
        kv = self.cache()
        nodes = self.seed(kv, 1, 2, 3, 4)
        a, b = [kv.pin_stage_prefix(request(1, 2, 3, 4)) for _ in range(2)]
        self.assertIs(a[-1].host, b[-1].host)
        self.assertEqual(kv.host_free, 4)
        self.assertEqual([n.pins for n in nodes], [2, 2])
        self.assertIsNone(kv.claim_stage(5))
        held = kv.claim_stage(4)
        self.assertTrue(all(x is not pin.host for x in held for pin in a))
        kv.poll()
        kv.release_stage_prefix(a)
        kv.poll()
        self.assertEqual([n.pins for n in nodes], [1, 1])
        self.assertEqual(kv.stats()["kv_l2_evictions"], 0)
        self.assertEqual(b[0].host[0, 0, 0, 0, 0].item(), 1)
        kv.release_stage_prefix(b)
        kv.poll()
        self.assertEqual(kv.stats()["kv_l2_evictions"], 2)
        kv.release_stage(held)
        self.assertEqual(kv.host_free, 6)

    def test_cancel_and_failed_claim_do_not_count_a_hit_or_mutate_lease(self):
        kv = self.cache()
        nodes = self.seed(kv, 1, 2, 3, 4)
        self.assertTrue(kv.ensure(request(), 7))
        req = request(1, 2, 3, 4, 5)
        kv.acquire(req, provisional=True)
        pins = kv.pin_stage_prefix(req)
        self.assertIsNone(kv.claim_stage(5))
        kv.release_stage_prefix(pins)
        kv.abort_lookup(req)
        self.assertEqual([n.pins for n in nodes], [0, 0])
        self.assertEqual(kv.stats()["kv_l2_hits"], 0)
        self.assertFalse(any(kind == "cache_lookup" for kind, _ in self.events))
        lease = kv.claim_stage(6)
        self.assertEqual(len(lease), 6)
        kv.release_stage(lease)

    def test_unpublished_d2h_and_hole_rejected_but_immutable_h2d_source_allowed(self):
        kv = self.cache()
        req = request(1, 2, 3, 4)
        nodes = self.seed(kv, *req.token_ids, drain=False)
        kv.reclaim(kv.total)
        self.assertEqual(nodes[1].moving, "out")
        self.assertIsNotNone(nodes[1].host)
        # The first page is on L1, the second has only an unfinished D2H target.
        held = request(*req.token_ids)
        held.block_ids.append(nodes[0].gpu)
        kv._pin(held, nodes[0].gpu, "hit")
        self.assertEqual(kv.pin_stage_prefix(held), ())
        kv.poll()
        self.assertEqual(kv.pin_stage_prefix(req), ())  # never jump over missing L2
        pins = kv.pin_stage_prefix(held)
        self.assertEqual(len(pins), 1)
        kv.release_stage_prefix(pins)
        kv.free_request(held)
        kv.reclaim(kv.total)
        kv.poll()
        self.assertEqual(kv.prefetch([req], 1), 2)
        self.assertEqual(nodes[0].moving, "in")
        pins = kv.pin_stage_prefix(req)
        self.assertEqual(len(pins), 2)
        kv.poll()
        self.assertIs(pins[1].host, nodes[1].host)
        kv.release_stage_prefix(pins)

    def test_reject_foreign_duplicate_stale_and_retired_pins(self):
        kv, other = self.cache(), self.cache()
        nodes = self.seed(kv, 1, 2, 3, 4)
        pins = kv.pin_stage_prefix(request(1, 2, 3, 4))
        with self.assertRaises(ValueError):
            other.release_stage_prefix(pins)
        with self.assertRaises(ValueError):
            kv.release_stage_prefix((*pins, pins[0]))
        self.assertEqual([n.pins for n in nodes], [1, 1])
        kv.release_stage_prefix(pins)
        with self.assertRaises(ValueError):
            kv.release_stage_prefix(pins)
        with self.assertRaises(ValueError):
            _ = pins[0].host
        pending = kv.pin_stage_prefix(request(1, 2))
        kv.retire_after_sync()
        self.assertEqual(nodes[0].pins, 0)
        with self.assertRaises(ValueError):
            _ = pending[0].host

    def test_confirm_preserves_limits_and_default_event_shape(self):
        kv = self.cache()
        self.seed(kv, 1, 2, 3, 4)
        self.assertTrue(kv.ensure(request(), 7))
        req = request(1, 2, 3, 4)
        kv.acquire(req, limit=3, provisional=True)
        pins = kv.pin_stage_prefix(req)
        self.assertEqual(len(pins), 1)
        for count in (-1, 2, 1.5, True):
            with self.assertRaises(ValueError):
                kv.confirm(req, staged=count)
        with self.assertRaises(ValueError):
            kv.confirm(req, count=0, staged=1)
        self.assertEqual(kv.stats()["kv_l2_hits"], 0)
        kv.release_stage_prefix(pins)
        self.assertEqual(kv.confirm(req), (0, 0))
        self.assertNotIn("staged_l2_pages", self.events[-1][1])
        p = self.cache(role="P")
        req = request(1, 2, 3, 4)
        p.acquire(req, provisional=True)
        with self.assertRaises(ValueError):
            p.pin_stage_prefix(req)
        with self.assertRaises(ValueError):
            p.confirm(req, staged=1)
        self.assertEqual(p._limit(req, None), 1)


if __name__ == "__main__":
    unittest.main()
