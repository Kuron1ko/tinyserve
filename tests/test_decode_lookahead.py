"""Exercise the V2 controller against delayed launch callbacks and real CPU KV leases."""
from dataclasses import replace
import queue
import threading
from types import SimpleNamespace
import unittest

import torch

from serve import resolve_future_ids
if __package__:
    from .test_v2_cache import Fence
    from .test_v2_deadlock import BLOCK, controller, enqueue
else:
    from test_v2_cache import Fence
    from test_v2_deadlock import BLOCK, controller, enqueue


def worker():
    d = controller("C")
    d.cfg = replace(d.cfg, decode_execution="graph", overlap_schedule=1)
    d.new_policy()
    d.wakeup = threading.Event()
    d.decode_result = None
    d.sent = []
    d.executor = SimpleNamespace(error=None, results=queue.Queue(maxsize=1),
        submit=lambda batch, stats, waits, **kw: d.sent.append((batch, waits, kw)))
    return d


def active(d, rid, length=8, max_tokens=5):
    job = enqueue(d, rid, list(range(length)), max_tokens=max_tokens)
    d.waiting.remove(rid)
    d.decoding.append(rid)
    job.update(phase="active", committed=True, needs_import_wait=True, ready_event=Fence())
    req = job["req"]
    assert d.kv.ensure(req, 1)
    req.num_computed_tokens = req.prompt_len
    req.token_ids.append(42)
    return req


def launch(d, tokens, serial=False):
    event = Fence()
    device = None if serial else torch.tensor(tokens)
    d.executor.results.put_nowait(dict(done=event, device_tokens=device,
        tokens=tokens if serial else device.clone(), timing={"runner_start": 1}))
    d.poll_decode()
    return event


class DecodeLookaheadTests(unittest.TestCase):
    def test_no_host_commit_until_event_and_one_successor_limit(self):
        d = worker()
        a = active(d, "a")
        d.submit()
        d.submit()  # no executor callback yet
        self.assertEqual(len(d.sent), 1)
        self.assertEqual(d.sent[0][2]["overlap_ids"], (42,))
        first = launch(d, [73])
        b = active(d, "b")
        d.submit()
        d.submit()
        self.assertEqual(len(d.sent), 2)
        self.assertEqual([s.num_computed for s in d.sent[1][0]], [9, 8])
        self.assertEqual(d.sent[1][1], [d.jobs["b"]["ready_event"]])
        self.assertEqual(d.sent[1][2]["overlap_ids"], (-1, 42))
        self.assertIs(d.sent[1][2]["previous_tokens"], d.decode_result["device_tokens"])
        second = launch(d, [74, 99])
        self.assertEqual(a.output_ids, [42])
        self.assertEqual(a.num_computed_tokens, 8)
        first.ready = True
        d.poll_decode()
        self.assertTrue(d.wakeup.is_set())
        self.assertEqual(a.output_ids, [42, 73])
        self.assertEqual(b.output_ids, [42])
        second.ready = True
        d.poll_decode()
        self.assertEqual(a.output_ids, [42, 73, 74])
        self.assertEqual(b.output_ids, [42, 99])
        self.assertFalse(d.inflight or d.overlap.pending)
        steps = [e for e in d.results.queue if e["kind"] == "decode_step"]
        self.assertEqual([(s["rid"], s["batch_id"], "runner_start" in s) for s in steps],
                         [("a", 1, True), ("a", 2, True), ("b", 2, False)])
        self.assertEqual(d.overlap.metrics()["overlap_future_rows"], 1)

    def test_cancel_and_eos_hold_lease_until_last_consumer(self):
        for cancel in (True, False):
            with self.subTest(cancel=cancel):
                d = worker()
                a = active(d, "a")
                a.params.ignore_eos = False
                d.engine.stop_ids.add(3)
                d.submit()
                first = launch(d, [3])
                d.submit()
                if cancel:
                    d.remove("a")
                first.ready = True
                d.poll_decode()
                self.assertTrue(d.jobs["a"]["retiring"])
                self.assertEqual(d.kv.num_free, 9)
                d.submit()
                self.assertEqual(len(d.sent), 2)
                last = launch(d, [9])
                self.assertEqual(d.kv.num_free, 9)
                last.ready = True
                d.poll_decode()
                self.assertNotIn("a", d.jobs)
                self.assertEqual(d.kv.num_free, 10)
                self.assertEqual(a.output_ids, [42] if cancel else [42, 3])
                self.assertEqual(d.overlap.discarded, 2 if cancel else 1)

    def test_final_row_leaves_and_surviving_row_keeps_previous_index(self):
        d = worker()
        a = active(d, "a", max_tokens=2)
        b = active(d, "b")
        d.submit()
        first = launch(d, [3, 4])
        d.submit()
        self.assertEqual(d.sent[-1][2]["overlap_ids"], (-2,))
        first.ready = True
        d.poll_decode()
        self.assertNotIn("a", d.jobs)
        self.assertEqual(a.output_ids, [42, 3])
        self.assertEqual(b.output_ids, [42, 4])

    def test_expand_and_retraction_drain(self):
        d = worker()
        a = active(d, "a", BLOCK-1)
        d.submit()
        first = launch(d, [3])
        d.submit()
        self.assertEqual(len(d.sent), 1)
        first.ready = True
        d.poll_decode()
        self.assertFalse(d.inflight)
        self.assertTrue(d.expand())
        self.assertEqual(len(a.block_ids), 2)
        d.submit()
        self.assertEqual(d.sent[-1][2]["overlap_ids"], (3,))
        launch(d, [5])
        d.retracted.append("paused")
        d.submit()
        self.assertEqual(len(d.sent), 2)

    def test_sampling_and_length_fences(self):
        for case in ("sampling", "context", "output"):
            with self.subTest(case=case):
                d = worker()
                a = active(d, "a")
                if case == "sampling":
                    a.params.temperature = .8
                elif case == "context":
                    d.cfg = SimpleNamespace(**{**vars(d.cfg), "max_model_len": a.num_tokens + 1})
                else:
                    a.params.max_tokens = 2
                d.submit()
                first = launch(d, [11], serial=case == "sampling")
                d.submit()
                self.assertEqual(len(d.sent), 1)
                self.assertEqual(d.sent[0][2]["overlap_ids"] is None, case == "sampling")
                first.ready = True
                d.poll_decode()
                self.assertEqual(a.output_ids, [42, 11])
                self.assertEqual("a" in d.jobs, case == "sampling")

    def test_future_gather_joins_and_padding(self):
        for ids, expected in [([-1, -2], [71, 72]), ([-2, 12, -1], [72, 12, 71])]:
            packet = torch.tensor(ids + [0])
            resolve_future_ids(packet[:-1], ids, torch.tensor([71, 72]))
            self.assertEqual(packet.tolist(), expected + [0])
