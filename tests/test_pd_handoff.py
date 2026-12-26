from collections import deque
from contextlib import nullcontext
import queue
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pd.config import PDConfig
from pd.decode import DecodeExecutor, IncomingRelay, WakeQueue
from pd.policy import DecodeMemoryPolicy
from pd.worker import DecodeWorker
from serve import Request, SamplingParams, ScheduledRequest


class Event:
    def __init__(self):
        self.ready = False

    def record(self, *_):
        pass

    def query(self):
        return self.ready


class Stream:
    def __init__(self, **_):
        self.waits = []

    def wait_event(self, event):
        self.waits.append(event)

    def synchronize(self):
        pass


def controller():
    w = DecodeWorker.__new__(DecodeWorker)
    w.cfg = PDConfig(model="test")
    w.role, w.profile = "D", None
    w.jobs, w.decoding, w.inflight, w.imports = {}, [], [], deque()
    w.decode_result = None
    w.memory = DecodeMemoryPolicy(32)
    freed = []
    w.engine = SimpleNamespace(kv=SimpleNamespace(free_request=lambda req: freed.append(req.request_id)), stop_ids=set())
    w.freed = freed
    w.results, w.outgoing = queue.Queue(), queue.Queue()
    w.executor = SimpleNamespace(error=None, results=queue.Queue())
    w.import_stream, w.caches = Stream(), []
    return w


def add(w, rid, prompt=512):
    req = Request(rid, list(range(prompt)), SamplingParams(max_tokens=8))
    w.memory.reserve(rid, prompt, 0, 0)
    w.memory.service(0)
    base = 1 + sum(len(j["req"].block_ids) for j in w.jobs.values())
    req.block_ids = list(range(base, base+(prompt+255)//256))
    job = dict(req=req, received_tokens=0, received_chunks=0, scheduled_tokens=0, scheduled_chunks=0,
               pending_imports=0, ready_event=None, needs_import_wait=True, retiring=False,
               committed=False, final=None, cached_tokens=0)
    w.jobs[rid] = job
    return job


def message(rid, seq=0, start=0, length=256):
    return dict(meta=dict(rid=rid, seq=seq, start=start, valid_tokens=length),
                payload=SimpleNamespace(shape=(28,2,(length+255)//256,256,2,128)))


class HandoffTests(unittest.TestCase):
    def test_local_completions_wake_controller_and_ipc_order_is_preserved(self):
        wakeup = threading.Event()
        local = WakeQueue(wakeup)
        local.put_nowait("completed")
        self.assertTrue(wakeup.is_set())
        self.assertEqual(local.get_nowait(), "completed")
        wakeup.clear()
        source = queue.Queue()
        relay = IncomingRelay(source, wakeup)
        try:
            for n in range(3):
                source.put(n)
            self.assertTrue(wakeup.wait(2))
            self.assertEqual([relay.messages.get(timeout=2) for _ in range(3)], [0, 1, 2])
        finally:
            relay.close()
        self.assertFalse(relay.thread.is_alive())

    def test_cancel_keeps_pages_until_forward_event_ready_and_discards_output(self):
        w = controller()
        job = add(w, "old")
        req = job["req"]
        req.num_computed_tokens = req.prompt_len
        req.token_ids.append(19)
        w.decoding = ["old"]
        w.inflight = [ScheduledRequest(req, req.prompt_len, 1)]
        done = Event()
        w.executor.results.put(dict(tokens=[20], done=done))
        w.remove("old")
        w.poll_decode()
        self.assertIn("old", w.jobs)
        self.assertEqual(w.memory.free, 30)
        self.assertEqual(w.freed, [])
        done.ready = True
        w.poll_decode()
        self.assertNotIn("old", w.jobs)
        self.assertEqual(w.memory.free, 32)
        self.assertEqual(w.freed, ["old"])
        self.assertEqual(req.output_ids, [19])
        self.assertTrue(w.results.empty())

    @patch("pd.worker.unpack_pages")
    @patch("pd.worker.torch.cuda.stream", side_effect=lambda _: nullcontext())
    @patch("pd.worker.torch.cuda.Event", side_effect=Event)
    def test_cancel_keeps_import_destination_and_staging_until_event(self, *_):
        w = controller()
        add(w, "r", 256)
        w.receive_chunk(message("r"))
        pending = w.imports[0]
        self.assertIsNotNone(pending["payload"])
        w.remove("r")
        w.poll_imports()
        self.assertIn("r", w.jobs)
        self.assertEqual(w.freed, [])
        pending["ready"].ready = True
        w.poll_imports()
        self.assertNotIn("r", w.jobs)
        self.assertEqual(w.freed, ["r"])
        self.assertTrue(w.outgoing.empty())  # no commit/ACK for retired import
        # Late announced traffic is drained without writing into recycled pages.
        w.receive_chunk(message("r"))
        self.assertFalse(w.imports)

    @patch("pd.worker.unpack_pages")
    @patch("pd.worker.torch.cuda.stream", side_effect=lambda _: nullcontext())
    @patch("pd.worker.torch.cuda.Event", side_effect=Event)
    def test_pending_chunk_order_and_commit_wait_for_all_cuda_events(self, *_):
        w = controller()
        job = add(w, "r")
        job["final"] = dict(chunks=2, first_token=23)
        w.receive_chunk(message("r"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            w.receive_chunk(message("r"))
        w.receive_chunk(message("r", 1, 256))
        self.assertEqual(job["scheduled_tokens"], 512)
        self.assertEqual(job["received_tokens"], 0)
        w.maybe_commit(job)
        self.assertFalse(job["committed"])
        w.imports[0]["ready"].ready = True
        w.poll_imports()
        self.assertEqual(job["received_tokens"], 256)
        self.assertFalse(job["committed"])
        w.imports[0]["ready"].ready = True
        w.poll_imports()
        w.maybe_commit(job)
        self.assertTrue(job["committed"])
        self.assertEqual(job["req"].output_ids, [23])
        self.assertEqual(w.decoding, ["r"])
        kinds = [w.outgoing.get_nowait()["kind"] for _ in range(w.outgoing.qsize())]
        self.assertEqual(kinds, ["chunk_ack", "chunk_ack", "commit_ack"])

    @patch("pd.worker.unpack_pages")
    @patch("pd.decode.torch.cuda.stream", side_effect=lambda _: nullcontext())
    @patch("pd.decode.torch.cuda.Event", side_effect=Event)
    @patch("pd.decode.torch.cuda.Stream", side_effect=Stream)
    @patch("pd.decode.torch.cuda.set_device")
    def test_live_forward_does_not_block_new_import_and_commit(self, *_):
        entered, release = threading.Event(), threading.Event()
        def run(batch):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test forward was not released")
            return [7], None
        executor = DecodeExecutor(SimpleNamespace(run=run), PDConfig(model="m"), "cuda:0")
        w = controller()
        old = add(w, "old")
        new = add(w, "new", 256)
        new["final"] = dict(chunks=1, first_token=31)
        w.inflight = [ScheduledRequest(old["req"], 0, 1)]
        try:
            executor.submit(w.inflight, {})
            self.assertTrue(entered.wait(2))
            w.receive_chunk(message("new"))
            w.imports[0]["ready"].ready = True
            w.poll_imports()
            self.assertTrue(new["committed"])
            self.assertEqual(new["req"].output_ids, [31])
            self.assertFalse(release.is_set())
            self.assertTrue(executor.results.empty())
        finally:
            release.set()
            executor.close()

    def test_executor_failure_is_propagated_before_reusing_pages(self):
        w = controller()
        w.executor.error = "CUDA forward failed"
        with self.assertRaisesRegex(RuntimeError, "CUDA forward failed"):
            w.poll_decode()


if __name__ == "__main__":
    unittest.main()
