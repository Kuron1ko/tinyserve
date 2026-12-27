"""The recency cap affects only weighted host victim selection and scoring."""
import math
from types import SimpleNamespace
import unittest

import torch

from pd.v2_cache import RadixKV, _Node, _Session


def make(events, *, role="D", weighted=True, high=1., **kwargs):
    return RadixKV([torch.zeros(2, 9, 2, 1, 4)], role=role, namespace="recency",
                   weighted=weighted, cpu_pages=4, cpu_low=.5, cpu_high=high,
                   emit=lambda kind, **data: events.append((kind, data)),
                   clock=lambda: 100., **kwargs)


def fill(cache):
    for i, (name, used, mean) in enumerate((("recent", 99., 30.), ("warm", 96., 8.),
                                             ("cold", 97., None))):
        req = SimpleNamespace(request_id=name, prompt_len=2, token_ids=[i, i], block_ids=[])
        cache.acquire(req, name)
        if not cache.ensure(req, 1):
            raise AssertionError("Failed to allocate the fixture page")
        cache.publish(req, 2)
        cache._owner[req.block_ids[0]].used = used
        cache.free_request(req)
        if mean is not None:
            cache._sessions[name] = _Session(last=used, mean=mean, intervals=1, computed=1, reused=1)
    cache.reclaim(cache.total)
    cache.poll()


class L2RecencyTests(unittest.TestCase):
    def test_capacity_and_watermark_rank_only_host_leaves_differently(self):
        for role in ("P", "D"):
            for trigger, count in (("capacity", 1), ("capacity", 2), ("watermark", 1)):
                with self.subTest(role=role, trigger=trigger, count=count):
                    gpu = []
                    for enabled in (False, True):
                        events = []
                        cache = make(events, role=role, high=.75 if trigger == "watermark" else 1.,
                                     l2_recency=enabled)
                        fill(cache)
                        if trigger == "capacity":
                            self.assertTrue(cache.claim_host(count + 1))
                        evictions = [e for k, e in events if k == "cache_evict"]
                        gpu.append([e for e in evictions if e["level"] == 1])
                        host = [e for e in evictions if e["level"] == 2]
                        order = ["warm", "cold"] if enabled else ["recent", "warm"]
                        self.assertEqual([e["session"][0] for e in host], order[:count])
                        self.assertTrue(all(e["reason"] == trigger for e in host))
                    self.assertEqual(gpu[0], gpu[1])
                    self.assertEqual(gpu[1][0]["session"], ["recent"])

    def test_clock_fallback_and_logged_score(self):
        events = []
        cache = make(events, l2_recency=True)
        fill(cache)
        self.assertTrue(cache.claim_host(4))
        records = [e for kind, e in events if kind == "cache_evict" and e["session"] == ["recent"]]
        self.assertEqual([e["level"] for e in records], [1, 2])
        self.assertGreater(records[0]["score"], 2.)
        self.assertEqual(records[1]["score"], 2.)
        node = _Node("a", used=101., sessions={"recent"})
        self.assertEqual(cache._score(node, 100., level=2), cache.epsilon)

    def test_single_and_shared_sessions_cold_and_zero_reuse(self):
        cache = make([], l2_recency=True)
        cache._sessions.update(
            zero=_Session(computed=4), cold=_Session(),
            high=_Session(last=99., mean=30., intervals=1, computed=4, reused=1),
            low=_Session(last=90., mean=10., intervals=1, computed=4, reused=4))
        node = _Node("a", used=99.)
        for sessions, expected in ((set(), 2.), ({"unknown"}, 2.), ({"cold"}, 2.),
                                   ({"zero"}, math.inf), ({"zero", "cold"}, 2.),
                                   ({"zero", "high"}, 2.), ({"high"}, 2.)):
            node.sessions = sessions
            self.assertEqual(cache._score(node, 100., level=2), expected)
        node.sessions = {"high", "zero", "low"}
        best = cache._sessions["low"].score(100., 1., 2.)
        self.assertLess(best, 2.)
        self.assertEqual(cache._score(node, 100., level=2), best)
        cache.weighted = False
        self.assertEqual(cache._score(node, 100., level=2), 2.)

    def test_default_and_tie_breakers(self):
        cache = make([])
        self.assertFalse(cache.l2_recency)
        cache._sessions["s"] = _Session(last=99., mean=30., intervals=1, computed=1, reused=1)
        leaves = [_Node(k, sessions={"s"}, used=99.) for k in ("z", "a")]
        self.assertGreater(cache._score(leaves[0], 100., level=2), 2.)
        cache.l2_recency = True
        self.assertIs(cache._victim(leaves, level=2), leaves[1])


if __name__ == "__main__":
    unittest.main()
