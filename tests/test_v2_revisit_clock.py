"""Session intervals use submission times. LRU keeps using local hit times."""
import time
from types import SimpleNamespace
import unittest

from serve import Request, SamplingParams

if __package__:
    from .test_v2_deadlock import BLOCK, V2Prefill, controller, prompt
else:
    from test_v2_deadlock import BLOCK, V2Prefill, controller, prompt


class RevisitClockTests(unittest.TestCase):
    def test_both_workers_observe_one_arrival_even_with_different_queues(self):
        p, d = controller("D", V2Prefill), controller("D")
        p.scheduler = SimpleNamespace(add=lambda job: None)
        start = time.monotonic() - 60
        for i, arrival in enumerate((start, start + 10)):
            p.kv._clock = lambda: start + (1 if i == 0 else 15)
            d.kv._clock = lambda: start + (2 if i == 0 else 18)
            rid = f"req{i}"
            p.waiting.append(dict(kind="add", rid=rid, session="s", ids=prompt(1, 1) + [0],
                                  params={}, deadline=arrival + p.cfg.request_timeout_s))
            p.admit()
            d.message(p.outgoing.get_nowait())
            d.admit(time.monotonic())
            for w in (p, d):
                w.kv.weighted = True
                req = w.jobs[rid]["req"]
                self.assertTrue(w.kv.ensure(req, 2))
                w.kv.publish(req, req.prompt_len)
                node = w.kv._owner[req.block_ids[0]]
                self.assertEqual(node.used, w.kv._clock())
                w.release(rid)
                history = w.kv._sessions["s"]
                self.assertAlmostEqual(history.last, arrival)
                if i:
                    self.assertAlmostEqual(history.mean, 10)
                    self.assertEqual((history.intervals, history.reused, history.computed), (1, 1, 1))
                    self.assertAlmostEqual(w.kv._score(node, start + 20), 1 + 10/101)
        p.waiting.append(dict(kind="rebuild", rid="rebuild:req1:1", session="s", ids=prompt(1, 1),
                              params={}, deadline=start + 15 + p.cfg.request_timeout_s))
        p.admit()
        self.assertEqual(p.kv._sessions["s"].intervals, 1)

    def test_retries_late_deliveries_and_old_completions_do_not_rewrite_history(self):
        w = controller("D")
        kv = w.kv
        kv.weighted = True

        def acquire(rid, arrival, first, retry=False):
            req = Request(rid, prompt(first, 1), SamplingParams())
            msg = dict(session="s", deadline=arrival + w.cfg.request_timeout_s)
            w.acquire_history(req, msg, provisional=True)
            if retry:
                kv.abort_lookup(req)
                w.acquire_history(req, msg, provisional=True)
            kv.confirm(req)
            self.assertTrue(kv.ensure(req, 1))
            kv.publish(req, BLOCK)
            return req

        pending = acquire("pending", 10, 1)
        kv.free_request(acquire("latest", 20, 100))
        history = kv._sessions["s"]
        expected = history.previous
        kv.free_request(pending)
        kv.free_request(acquire("late", 15, 1))
        kv.free_request(acquire("latest", 20, 1))
        self.assertEqual((history.last, history.intervals, history.previous), (20, 1, expected))
        kv.free_request(acquire("next", 30, 100, retry=True))
        self.assertEqual((history.intervals, history.mean, history.reused, history.computed), (2, 10, 1, 1))

    def test_unweighted_worker_preserves_local_time(self):
        w = controller("C")
        w.kv._clock = lambda: 36.
        req = Request("id", prompt(1, 1), SamplingParams())
        w.acquire_history(req, dict(session="s", deadline=10 + w.cfg.request_timeout_s))
        self.assertEqual(w.kv._sessions["s"].last, 36.)
