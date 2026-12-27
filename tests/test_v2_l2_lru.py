"""Variant D can select C's L2 leaf LRU independently of L1 scoring."""
import math
from types import SimpleNamespace
import unittest

import torch

from pd.config import PDConfig
from pd.v2_cache import _Node, _Session
from pd.v2_workers import CacheWorker
from tests.test_v2_l2_recency import fill, make


class L2LRUTests(unittest.TestCase):
    def test_switch_validation(self):
        for variant in ("V1", "A", "B0", "B", "C1", "C", "D"):
            self.assertEqual(PDConfig(model="test", variant=variant).l2_lru, 0)
            if variant != "D":
                with self.assertRaisesRegex(ValueError, "l2_lru"):
                    PDConfig(model="test", variant=variant, l2_lru=1)
        for invalid in (True, 1., 2, -1, "1"):
            with self.assertRaisesRegex(ValueError, "l2_lru"):
                PDConfig(model="test", variant="D", l2_lru=invalid)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            PDConfig(model="test", variant="D", l2_lru=1, l2_recency=1)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            make([], l2_lru=True, l2_recency=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            make([], l2_lru=1)
        self.assertFalse(make([]).l2_lru)

    def test_worker_rebuilds_both_roles_with_selected_policy(self):
        for rank, role in enumerate(("P", "D")):
            worker = SimpleNamespace(rank=rank, role=role, engine=SimpleNamespace(),
                                     geometry=(), caches=[torch.zeros(2, 9, 2, 1, 4)], event=None)
            for enabled in (0, 1, 0):
                worker.cfg = PDConfig(model="test", variant="D", l2_lru=enabled, cpu_pages=4)
                CacheWorker.new_cache(worker)
                self.assertTrue(worker.kv.weighted)
                self.assertIs(worker.kv.l2_lru, bool(enabled))

    def test_capacity_and_watermark_use_c_on_host_and_d_on_gpu(self):
        def run(role, trigger, count, **policy):
            events = []
            kv = make(events, role=role, high=.75 if trigger == "watermark" else 1., **policy)
            fill(kv)
            if trigger == "capacity":
                self.assertTrue(kv.claim_host(count + 1))
            evicted = [e for kind, e in events if kind == "cache_evict"]
            # Replica versions can differ because L1 eviction order differs.
            host = [(e["session"][0], e["key"], e["reason"], e["score"], e["zero_reuse"])
                    for e in evicted if e["level"] == 2]
            return [e for e in evicted if e["level"] == 1], host

        for role in ("P", "D"):
            for trigger, count in (("capacity", 1), ("capacity", 2), ("watermark", 1)):
                with self.subTest(role=role, trigger=trigger, count=count):
                    gpu_c, host_c = run(role, trigger, count, weighted=False)
                    gpu_d, host_d = run(role, trigger, count)
                    gpu, host = run(role, trigger, count, l2_lru=True)
                    self.assertEqual(gpu, gpu_d)
                    self.assertNotEqual(gpu[0]["key"], gpu_c[0]["key"])
                    self.assertEqual(host, host_c)
                    self.assertEqual([e[0] for e in host], ["warm", "cold"][:count])
                    self.assertEqual(host_d[0][0], "recent")
                    self.assertTrue(all(e[2] == trigger for e in host))

    def test_zero_reuse_and_ties_use_ordered_timestamp_and_key_on_host_only(self):
        kv = make([], l2_lru=True)
        kv._sessions["zero"] = _Session(computed=8)
        recent = _Node("a", used=99., sessions={"zero"})
        older = _Node("b", used=98.)
        tied = _Node("c", used=98.)
        leaves = [recent, tied, older]
        self.assertIs(kv._victim(leaves, 1), recent)
        self.assertTrue(math.isinf(kv._score(recent, 100., 1)))
        self.assertIs(kv._victim(leaves, 2), older)
        self.assertEqual(kv._score(recent, 100., 2), 2.)
        recent.used = 98.
        self.assertIs(kv._victim(reversed(leaves), 2), recent)


if __name__ == "__main__":
    unittest.main()
