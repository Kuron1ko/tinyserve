"""Decode on a separate CUDA stream, with optional one-step V2 lookahead.

The controller retains ownership of requests, page allocation, imports and token
emission. It pins every submitted request until the returned CUDA event is ready.
Only the execution thread touches ModelRunner buffers and the forward profiler.
Production D uses the process main thread for Kineto compatibility, with the
controller on a separate thread. Tests may start a background executor instead.
"""
import queue
import threading
import time
import traceback

import torch

from .profiling import ForwardProfiler


class WakeQueue(queue.Queue):
    """Local metadata/completion queue that wakes the controller after a put."""
    def __init__(self, wakeup, maxsize=0):
        super().__init__(maxsize=maxsize)
        self.wakeup = wakeup

    def put(self, item, block=True, timeout=None):
        super().put(item, block, timeout)
        self.wakeup.set()


class IncomingRelay:
    """Block on IPC on one reader, without polling or moving request state."""
    def __init__(self, source, wakeup):
        self.source, self.wakeup = source, wakeup
        self.messages = WakeQueue(wakeup)
        self.stopping = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="tinyserve-decode-inbox", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stopping.is_set():
                try:
                    message = self.source.get(timeout=.1)
                except queue.Empty:
                    continue
                self.messages.put(message)
        except BaseException:
            self.error = traceback.format_exc()
            self.wakeup.set()

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("Decode IPC reader failed to stop")


class DecodeExecutor:
    def __init__(self, runner, cfg, device, *, background=True, wakeup=None):
        self.runner, self.cfg, self.device = runner, cfg, device
        self.tasks = queue.Queue(maxsize=1)
        self.results = WakeQueue(wakeup, maxsize=1) if wakeup is not None else queue.Queue(maxsize=1)
        self.wakeup = wakeup
        self.ready = threading.Event()
        self.stopping = threading.Event()
        self.profile = self.error = None
        self.thread = None
        self.stream = None
        if background:
            self.thread = threading.Thread(target=self.run, name="tinyserve-decode-forward", daemon=True)
            self.thread.start()
            if not self.ready.wait(cfg.startup_timeout_s):
                raise TimeoutError("Decode executor startup timed out")
            if self.error:
                raise RuntimeError(self.error)
        else:
            self._initialize()

    def _initialize(self):
        torch.cuda.set_device(self.device)
        self.stream = torch.cuda.Stream(device=self.device)
        if self.cfg.profile_dir:
            self.profile = ForwardProfiler(self.cfg, "D", self.device)
        self.ready.set()

    def submit(self, batch, queues, ready_events=(), *, overlap_ids=None, previous_tokens=None):
        if self.error or self.stopping.is_set() or (self.thread is not None and not self.thread.is_alive()):
            raise RuntimeError(self.error or "Decode executor exited")
        self.tasks.put_nowait((batch, queues, tuple(ready_events), overlap_ids, previous_tokens))

    @torch.inference_mode()
    def run(self):
        try:
            if self.stream is None:
                self._initialize()
            stream = self.stream
            with torch.cuda.stream(stream):
                while not self.stopping.is_set():
                    try:
                        task = self.tasks.get(timeout=.001)
                    except queue.Empty:
                        if self.profile:
                            self.profile.mark_idle()
                            self.profile.poll()
                        continue
                    if task is None:
                        break
                    batch, queues, ready_events, overlap_ids, previous_tokens = task
                    for ready in ready_events:
                        stream.wait_event(ready)
                    start, cpu = time.monotonic(), time.thread_time()
                    device_tokens = None
                    if overlap_ids is not None:
                        device_tokens, _ = self.runner.run(
                            batch, overlap_ids=overlap_ids, previous_tokens=previous_tokens)
                        # Fresh pinned storage belongs to this result until its
                        # event completes. Do not synchronize the launch thread.
                        tokens = torch.empty_like(device_tokens, device="cpu", pin_memory=True)
                        tokens.copy_(device_tokens, non_blocking=True)
                    elif self.profile:
                        tokens, _ = self.profile.run(self.runner, batch, queues)
                    else:
                        tokens, _ = self.runner.run(batch)
                    done = torch.cuda.Event()
                    done.record(stream)
                    self.results.put(dict(tokens=tokens, done=done, device_tokens=device_tokens,
                                          timing=dict(runner_start=start, runner_end=time.monotonic(),
                                                      runner_cpu_ms=(time.thread_time()-cpu)*1000)))
                # Shutdown only. The controller must not tear down KV or CUDA
                # while this thread still has outstanding writes/reads.
                stream.synchronize()
        except BaseException:
            self.error = traceback.format_exc()
        finally:
            self.stopping.set()
            self.ready.set()
            if self.profile:
                try:
                    self.profile.close()
                except BaseException:
                    self.error = traceback.format_exc()

    def stop(self):
        self.stopping.set()
        if self.wakeup is not None:
            self.wakeup.set()
        try:
            self.tasks.put_nowait(None)
        except queue.Full:
            pass
    def close(self):
        self.stop()
        if self.thread is not None:
            self.thread.join(timeout=30)
            if self.thread.is_alive():
                raise RuntimeError("Decode executor failed to stop")
        if self.error:
            raise RuntimeError(self.error)
