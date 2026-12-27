"""V2 Prefill emits the two independent gates before periodic metrics sampling."""
from collections import deque
from queue import Queue
import time
import unittest
from unittest.mock import Mock, patch

from pd.config import PDConfig
from pd.event_batch import CacheEventBatch
from pd.policy import Backpressure
from pd.v2_workers import CacheWorker, V2Prefill


class PrefillPressureTraceTests(unittest.TestCase):
    def setUp(self):
        w = self.worker = V2Prefill.__new__(V2Prefill)
        w.scheduler = {}
        with patch.object(CacheWorker, "__init__", return_value=None):
            V2Prefill.__init__(w)
        w.cfg = PDConfig(model="test", variant="D")
        w.role, w.rank, w.device = "P", 0, "cpu"
        w.jobs, w.waiting = {}, deque()
        w.pressure = Backpressure(100, 40)
        w.kv = Mock()
        self.q = Queue()
        w.results = CacheEventBatch(self.q, 32)
        w.last_metrics = float("inf")

    def tick(self, pending):
        w = self.worker
        paused = w.maintenance(w.pressure.update(pending))
        w.metrics(paused=paused, pending_kv_bytes=pending, waiting_admission=len(w.waiting))
        return w.paused, paused

    def test_thresholds_hysteresis_and_unchanged_state(self):
        start = time.monotonic()
        self.assertEqual(self.tick(100), (False, False))
        self.assertTrue(self.q.empty())
        self.worker.waiting.append({"kind": "request"})
        self.assertEqual(self.tick(101), (True, True))
        self.tick(200)
        self.worker.waiting.clear()
        self.assertEqual(self.tick(41), (True, True))
        self.assertEqual(self.tick(40), (False, False))
        self.tick(0)
        self.assertEqual(self.q.qsize(), 2)
        for expected, pending, waiting in [(True, 101, 1), (False, 40, 0)]:
            event = self.q.get_nowait()
            self.assertLessEqual(start, event["time"])
            self.assertLessEqual(event["time"], time.monotonic())
            self.assertEqual(event, dict(kind="p_backpressure", role="P", rid=None,
                                         time=event["time"], admission_paused=expected,
                                         forward_paused=expected, pending_kv_bytes=pending,
                                         waiting_admission=waiting, resume_kv_bytes=40,
                                         pending_limit_bytes=100))

    def test_granted_and_rebuild_work_can_drain(self):
        w = self.worker
        w.jobs["r"] = dict(reservation=True, final=None)
        self.assertEqual(self.tick(120), (True, False))
        w.jobs["r"]["final"] = 0
        self.assertEqual(self.tick(90), (True, True))
        w.waiting.appendleft({"kind": "rebuild"})
        self.assertEqual(self.tick(90), (True, False))
        self.tick(70)
        self.assertEqual(self.tick(0), (False, False))
        self.assertEqual([(e["admission_paused"], e["forward_paused"]) for e in self.q.queue],
                         [(True, False), (True, True), (True, False), (False, False)])

    def test_idle_reset_starts_a_fresh_unpaused_trace(self):
        w = self.worker
        self.tick(101)
        self.q.get_nowait()
        with patch("pd.v2_workers.torch.cuda.synchronize"), patch.object(w, "new_cache"), \
                patch.object(w, "configure_inputs"):
            w.reset(dict(changes={}, generation=2))
        self.assertEqual(self.q.get_nowait()["kind"], "reset")
        w.last_metrics = float("inf")
        self.assertEqual(self.tick(70), (False, False))
        self.assertTrue(self.q.empty())
        self.tick(101)
        self.assertEqual(self.q.get_nowait()["kind"], "p_backpressure")


if __name__ == "__main__":
    unittest.main()
