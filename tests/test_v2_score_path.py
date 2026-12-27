"""Check revisit ranking against the original uncached scoring equations."""
import math
import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from pd.v2_cache import RadixKV, _Node, _Session


def reference(history, now, epsilon, fallback):
    if not history.computed:
        return fallback
    if not history.reused:
        return math.inf
    age = max(0., now - history.last)
    variance = max(0., history.m2 / history.intervals)
    k = history.mean**2 / (history.mean**2 + variance + epsilon**2)
    return (epsilon + k * abs(history.mean - age) + (1 - k) * age) * history.computed / history.reused


def node_reference(cache, node, now):
    fallback = cache.epsilon + max(0., now - node.used)
    if not cache.weighted:
        return fallback
    return min((reference(cache._sessions[s], now, cache.epsilon, fallback)
                for s in node.sessions if s in cache._sessions), default=fallback)


class RevisitScoreTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.cache = RadixKV([torch.zeros(2, 9, 2, 1, 4)], role="D", namespace="score",
                             weighted=True, clock=lambda: 10.,
                             emit=lambda kind, **fields: self.events.append((kind, fields)))

    def test_updates_and_age_boundaries(self):
        h = _Session()
        h.observe(5., ())
        self.assertEqual(h.score(6., 1., 9.), 9.)
        h.previous = ("a", "b")
        h.observe(7., ("x",))
        self.assertEqual(h.score(9., 1., 2.), math.inf)
        for t in (9., 13.25, 31., 31.000001):
            h.previous = ("a", "b", "c")
            h.observe(t, ("a", "b", "d"))
            for epsilon in (1., 1e-8, 3.75, 1.):
                for now in (t - 1, t, t + h.mean, math.nextafter(t + h.mean, math.inf), t + 200):
                    self.assertEqual(h.score(now, epsilon, 12.).hex(),
                                     reference(h, now, epsilon, 12.).hex())

    def test_random_fixed_inputs_and_multisession_ranking(self):
        rng = random.Random(927)
        cache = self.cache
        cache._sessions = {"cold": _Session(), "zero": _Session(computed=2)}
        for i in range(64):
            computed = rng.randint(1, 2000)
            cache._sessions[str(i)] = _Session(
                last=rng.uniform(0, 100), intervals=rng.randint(1, 80),
                mean=rng.uniform(0, 60), m2=rng.uniform(0, 500),
                computed=computed, reused=rng.randint(1, computed))
        names = [*cache._sessions, "unknown"]
        nodes = [_Node(str(i), sessions=set(rng.sample(names, i % 6)), used=rng.uniform(0, 100))
                 for i in range(96)]
        nodes += [_Node("missing", sessions={"unknown"}),
                  _Node("mixed", sessions={"cold", "zero", "1", "unknown"})]
        for weighted in (True, False):
            cache.weighted = weighted
            for now in (0., 40.375, 101., 156.5):
                cache._clock = Mock(return_value=now)
                for epsilon in (.1, .1, 2.25, 1e-7):
                    cache.epsilon = epsilon
                    for h in cache._sessions.values():
                        self.assertEqual(h.score(now, cache.epsilon, 3.).hex(),
                                         reference(h, now, cache.epsilon, 3.).hex())
                    for node in nodes:
                        self.assertEqual(cache._score(node, now).hex(), node_reference(cache, node, now).hex())
                    for count in (1, 2, 8, 32):
                        candidates = set(rng.sample(nodes, count))
                        expected = min(candidates, key=lambda n: (
                            -node_reference(cache, n, now) if weighted else 0, n.used, n.key))
                        self.assertIs(cache._victim(candidates), expected)
                self.assertEqual(cache._clock.call_count, 16)

    def test_ties_and_independent_log_clock(self):
        cache = self.cache
        cache._sessions["s"] = _Session(computed=1)
        tied = [_Node(key, sessions={"s"}, used=t) for key, t in (("a", 2.), ("d", 1.), ("c", 1.))]
        self.assertIs(cache._victim(tied), tied[2])
        request = SimpleNamespace(request_id="r", token_ids=[1, 2], prompt_len=2, block_ids=[])
        cache.acquire(request, "w")
        self.assertTrue(cache.ensure(request, 1))
        cache.publish(request, 2)
        cache.free_request(request)
        h = cache._sessions["w"]
        h.observe(12., h.previous)
        self.assertEqual(h.reused, 1)
        cache._clock = Mock(side_effect=[13., 17.])
        self.assertTrue(cache.reclaim(cache.total))
        self.assertEqual(cache._clock.call_count, 2)
        event, = [e for kind, e in self.events if kind == "cache_evict"]
        self.assertEqual(event["session"], ["w"])
        self.assertFalse(event["zero_reuse"])
        self.assertEqual(event["score"].hex(), reference(h, 17., cache.epsilon, 8.).hex())


if __name__ == "__main__":
    unittest.main()
