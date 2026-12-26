"""Optional worker diagnostics; CUDA event spans are NOT summed kernel time.

No synchronization is added to individual forwards. Event results are read only
after query() succeeds; shutdown drains remaining events. A short selected-worker Kineto
window can separately expose kernels, CPU launch gaps and copies.
"""
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import time
import threading

import torch


class ForwardProfiler:
    def __init__(self, cfg, role, device):
        self.cfg, self.role, self.device = cfg, role, device
        self.directory = Path(cfg.profile_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Refuse to silently mix two server runs or overwrite an earlier result.
        self.file = (self.directory / f"{role}.steps.jsonl").open("x", encoding="utf-8", buffering=131072)
        self.pending = deque()
        self.step = 0
        self.epoch = self.previous_end = None
        self.previous_profiled = False
        self.idle_since_previous = False
        self.commits = {}
        self.commit_lock = threading.Lock()
        self.trace = self.window = None
        self.trace_done = False
        self.trace_count = 0
        self.trace_started = None
        self.last_flush = time.monotonic()
        self.write(dict(kind="profile_config", version=1, role=role,
                        device=str(device), config=asdict(cfg)))
        self.file.flush()

    def write(self, row):
        self.file.write(json.dumps(row) + "\n")

    def mark_idle(self):
        self.idle_since_previous = True

    def mark_commit(self, rid):
        with self.commit_lock:
            self.commits[rid] = time.monotonic()

    def forget(self, rid):
        with self.commit_lock:
            self.commits.pop(rid, None)

    def _start_trace(self, now):
        if (self.cfg.profile_trace_role not in (self.role, "both") or not self.cfg.profile_trace_steps or self.trace_done
                or self.trace is not None or now - self.epoch < self.cfg.profile_trace_after_s):
            return
        self.trace_started = time.monotonic()
        self.trace = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, profile_memory=False, with_stack=False)
        self.trace.start()
        self.window = torch.profiler.record_function("tinyserve.profile_window")
        self.window.__enter__()

    def _stop_trace(self):
        if self.trace is None:
            return
        self.window.__exit__(None, None, None)
        self.trace.stop()
        filename = f"{self.role}.timeline.json"
        self.trace.export_chrome_trace(str(self.directory / filename))
        self.trace = self.window = None
        self.trace_done = True
        self.write(dict(kind="trace_saved", role=self.role, steps=self.trace_count,
                        path=filename, time_s=time.monotonic(), start_s=self.trace_started))

    def poll(self):
        # Avoid recording minutes of idle time if the workload finishes early.
        if self.trace is not None and time.monotonic() - self.trace_started > 10:
            self._stop_trace()
        while self.pending and self.pending[0][2].query():
            row, start, end = self.pending.popleft()
            row["cuda_span_ms"] = start.elapsed_time(end)
            self.write(row)
        now = time.monotonic()
        if now - self.last_flush >= 1:
            self.file.flush()
            self.last_flush = now

    def run(self, runner, batch, queues):
        self.poll()
        now = time.monotonic()
        if self.epoch is None:
            self.epoch = now
        self._start_trace(now)
        profiled = self.trace is not None
        self.step += 1
        sampled = self.role == "P" or (self.step - 1) % self.cfg.profile_sample_every == 0
        start = end = None
        if sampled:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
        begin = time.monotonic()
        for item in batch:
            with self.commit_lock:
                committed = self.commits.pop(item.req.request_id, None)
            if committed is not None:
                self.write(dict(kind="first_decode_selected", role=self.role,
                                rid=item.req.request_id, elapsed_s=begin-self.epoch,
                                commit_to_decode_start_ms=(begin-committed)*1000,
                                profiled=profiled, previous_profiled=self.previous_profiled))
        context = torch.profiler.record_function(f"{self.role}.runner") if profiled else nullcontext()
        with context:
            if start is not None:
                start.record()
            wall_start = time.monotonic()
            cpu_start = time.thread_time()
            result = runner.run(batch)
            cpu_end = time.thread_time()
            wall_end = time.monotonic()
            if end is not None:
                end.record()
        if sampled:
            contexts = [s.num_computed + s.num_new for s in batch]
            gap = None if self.previous_end is None else (wall_start-self.previous_end)*1000
            row = dict(kind="forward", role=self.role, step=self.step, time_s=wall_start, end_s=wall_end,
                       elapsed_s=wall_start-self.epoch, batch_size=len(batch),
                       new_tokens=sum(s.num_new for s in batch),
                       context_tokens_mean=sum(contexts)/len(contexts), context_tokens_max=max(contexts),
                       runner_wall_ms=(wall_end-wall_start)*1000,
                       runner_thread_cpu_ms=(cpu_end-cpu_start)*1000,
                       since_previous_forward_ms=gap,
                       busy_gap_ms=gap if not self.idle_since_previous else None,
                       idle_since_previous=self.idle_since_previous,
                       profiled=profiled, previous_profiled=self.previous_profiled,
                       queues=queues,
                       requests=[dict(rid=s.req.request_id, start=s.num_computed, tokens=s.num_new)
                                 for s in batch])
            self.pending.append((row, start, end))
        self.previous_end = wall_end
        self.previous_profiled = profiled
        self.idle_since_previous = False
        if profiled:
            self.trace_count += 1
            self.trace.step()
            if self.trace_count >= self.cfg.profile_trace_steps:
                self._stop_trace()
        return result

    def close(self):
        try:
            self._stop_trace()
            # Shutdown only: never synchronize each step for measurement.
            for _, _, end in self.pending:
                end.synchronize()
            self.poll()
            if self.cfg.profile_trace_role in (self.role, "both") and self.cfg.profile_trace_steps and not self.trace_done:
                self.write(dict(kind="trace_not_started", role=self.role,
                                reason="Workload ended before profile_trace_after_s"))
        finally:
            self.file.close()
