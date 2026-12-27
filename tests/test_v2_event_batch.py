import asyncio
import json
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import patch

from pd.config import PDConfig
from pd.event_batch import CacheEventBatch, unpack_events
from pd.runtime import PDRuntime
from pd.v2_workers import V2Decode
from pd.worker import worker_main


class LocalRuntime(PDRuntime):
    """Exercise the real multiprocessing result queue and reader without GPUs."""
    def _configure_workers(self):
        for role in ("P", "D"):
            self.results.put(dict(kind="ready", role=role))


def event(kind, i, **fields):
    return dict(kind=kind, role="D", time=float(i), **fields)


class CacheEventBatchTests(unittest.TestCase):
    def test_opt_in_v2_only(self):
        self.assertEqual(PDConfig("a").cache_event_batch, 1)
        self.assertEqual(PDConfig("a", variant="B0").cache_event_batch, 1)
        with self.assertRaises(ValueError):
            PDConfig("a", cache_event_batch=32)
        for value in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                PDConfig("a", variant="D", cache_event_batch=value)

    def test_bounded_packets_keep_timestamps_and_do_not_cross_barriers(self):
        q = queue.Queue()
        sink = CacheEventBatch(q, 3)
        items = [event(k, i) for i, k in enumerate((
            "cache_ref", "cache_idle", "cache_move", "cache_blocked", "cache_evict",
            "send_done_put", "cache_idle", "reset", "cache_ref", "token", "metrics"))]
        for item in items:
            sink.put(item)
        frames = [unpack_events(packet, 3) for packet in q.queue]
        self.assertEqual([len(f) for f in frames], [3, 2, 1, 1, 1, 1, 1, 1])
        self.assertEqual([e for frame in frames for e in frame], items)
        with self.assertRaises(ValueError):
            unpack_events(q.queue[0], 2)
        with self.assertRaises(ValueError):
            unpack_events(dict(q.queue[0], events=items[-2:]), 3)

    def test_partial_round_flush_does_not_depend_on_metric_sampling(self):
        q = queue.Queue()
        worker = V2Decode.__new__(V2Decode)
        worker.results = CacheEventBatch(q, 32)
        worker.role, worker.last_metrics = "D", float("inf")
        worker.event("cache_ref")
        worker.event("cache_idle")
        self.assertTrue(q.empty())
        worker.metrics()
        worker.metrics()
        self.assertEqual(q.qsize(), 1)
        self.assertEqual([e["kind"] for e in unpack_events(q.get_nowait(), 32)],
                         ["cache_ref", "cache_idle"])

    def test_failure_and_close_flush_even_without_another_iteration(self):
        q = queue.Queue()

        class FailingWorker:
            role = "D"

            def __init__(self, *args):
                self.out = args[-1]

            def run(self):
                self.out.put(event("cache_ref", 0))
                self.out.put(event("cache_idle", 1))
                raise RuntimeError("injected failure")

            def close(self):
                self.out.put(event("cache_ref", 3))

        with (patch("pd.worker.torch"), patch("pd.worker.dist"),
              patch("pd.v2_workers.V2Decode", FailingWorker)):
            worker_main(PDConfig("a", variant="B0", cache_event_batch=32), 1, "", None, None, None, q)
        rows = [e for frame in q.queue for e in unpack_events(frame, 32)]
        self.assertEqual([e["kind"] for e in rows], ["cache_ref", "cache_idle", "fatal", "cache_ref"])
        self.assertIn("injected failure", rows[2]["error"])

    def test_trace_diagnostics_directory_and_token_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace, diag = Path(tmp) / "trace.jsonl", Path(tmp) / "events.jsonl"
            cfg = PDConfig("a", variant="B0", profile_dir=tmp, experiment_reset=1, cache_event_batch=32)
            key = dict(key="abcd", parent="base", level=1)
            rows = [event("location", 1, version=1, present=True, **key),
                    event("cache_ref", 2), event("location", 3, version=2, present=False, **key),
                    event("reset", 4, generation=0), event("token", 5, rid="sample"),
                    event("cache_ref", 6), event("cache_idle", 7)]
            with LocalRuntime(cfg, trace) as runtime:
                with self.assertRaises(ValueError):
                    asyncio.run(runtime.reset_experiment({"cache_event_batch": 1}))
                sink = CacheEventBatch(runtime.results, 32)
                loop = unittest.mock.Mock()
                delivered = threading.Event()
                loop.call_soon_threadsafe.side_effect = lambda fn, value: delivered.set()
                runtime.streams["sample"] = (loop, asyncio.Queue())
                for row in rows:
                    sink.put(row)
                self.assertTrue(delivered.wait(3))
                self.assertEqual(loop.call_soon_threadsafe.call_args.args[1], rows[4])
                self.assertEqual(runtime.confirmed, {"D"})
                self.assertEqual(runtime.directory.latest["D"], 2)
                self.assertEqual(runtime.directory.stats()["entries"], 0)
                self.assertEqual(json.loads(trace.read_text().splitlines()[-1]), rows[4])
                sink.flush()  # Closing the service must still consume this final packet.
            for output in (trace, diag):
                actual = list(map(json.loads, output.read_text().splitlines()))
                self.assertEqual(actual[3:], rows)  # config + two ready events
