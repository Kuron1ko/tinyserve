from collections import deque
from types import SimpleNamespace
import unittest

from pd.config import PDConfig
from pd.v2_global import Directory, placement, trim_ungranted


class GlobalTest(unittest.TestCase):
    def test_ordered_replica_events_and_hash_collision_chain(self):
        d = Directory()
        def update(k, r, v, present=True, level=1):
            d.update(dict(role=r, key=k, parent="base", version=v, present=present, level=level))
        update("ffffab", "P", 2)
        update("ffffab", "D", 1, level=2)
        update("ffffac", "P", 3)
        update("ffffab", "P", 4, False)
        update("ffffab", "P", 2)
        self.assertEqual(d.replicas("ffffab", "base"), 8)
        self.assertEqual(d.replicas("ffffac", "base"), 1)
        self.assertEqual(d.stats()["entries"], 2)
        update("ffffab", "D", 2, False, 2)
        self.assertEqual(d.stats()["entries"], 1)

    def test_strict_pressure_threshold(self):
        self.assertEqual(placement("B", 9, 6, 1.5), "cpu")
        self.assertEqual(placement("B", 10, 6, 1.5), "gpu")
        self.assertEqual(placement("B0", 9, 6, 1.5), "gpu")
        self.assertIsNone(placement("A", 6, 6, 1.5))
        self.assertEqual(PDConfig(model="a", variant="C1").reserve_timing, "admission")
        with self.assertRaises(ValueError):
            PDConfig(model="a", variant="D", cpu_high=.6, cpu_low=.9)

    def test_partial_grant_rebuilds_ack_set(self):
        chunks = deque(dict(meta=dict(start=i*512, seq=i, valid_tokens=n),
                            page_ids=[2*i+1, 2*i+2]) for i, n in enumerate([512,512,384]))
        job = dict(req=SimpleNamespace(prompt_len=1408), reservation=False, pending_sends=0,
                   ready_chunks=chunks, next_token=1408, seq=3)
        trim_ungranted(job, 768, 256)
        self.assertEqual(job["unacked"], {0:[4],1:[5,6]})
        self.assertEqual(chunks[0]["meta"], dict(start=768, seq=0, valid_tokens=256))
        self.assertEqual(chunks[1]["meta"], dict(start=1024, seq=1, valid_tokens=384))

    def test_grant_before_prefill_finishes(self):
        job = dict(req=SimpleNamespace(prompt_len=1024), reservation=False, pending_sends=0,
                   ready_chunks=deque(), next_token=0, seq=0)
        trim_ungranted(job, 1024, 256)
        self.assertEqual(job["seq"], 0)
        self.assertEqual(job["next_token"], 1024)
        with self.assertRaises(ValueError):
            trim_ungranted(job, 14, 256)
