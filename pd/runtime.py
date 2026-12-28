"""Parent process: IPC lifecycle, asynchronous token routing, trace collection."""
import asyncio
import json
import multiprocessing as mp
import queue
import socket
import threading
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from .event_batch import unpack_events


class PDRuntime:
    def __init__(self, config, trace_path=None):
        self.config, self.trace_path = config, trace_path
        self.base_config = config
        self.context = mp.get_context("spawn")
        self.commands = [self.context.Queue(), self.context.Queue()]
        self.p_to_d, self.d_to_p = self.context.Queue(), self.context.Queue()
        self.results = self.context.Queue()
        self.streams = {}
        self.metrics = {}
        self.generation = 0
        self.resetting = False
        self.confirmed = set()
        self.directory = None
        if config.variant not in ("A", "V1"):
            from .v2_global import Directory
            self.directory = Directory()
        self.fatal = None
        self.closed = False
        self.ready = threading.Event()
        self.ready_roles = set()
        self.lock = threading.Lock()
        self.processes = []
        self.reader = None
        self.trace = open(trace_path, "a", encoding="utf-8") if trace_path else None
        self.diagnostics = None
        if config.profile_dir:
            directory = Path(config.profile_dir)
            directory.mkdir(parents=True, exist_ok=True)
            self.diagnostics = (directory / "events.jsonl").open("x", encoding="utf-8", buffering=131072)
            self.diagnostics.write(json.dumps({"kind": "config", "version": 1, "config": asdict(config)}) + "\n")
            self.diagnostics.flush()
        self.last_diagnostic_flush = time.monotonic()
        if self.trace:
            self.trace.write(json.dumps({"kind": "config", "config": asdict(config)}) + "\n")
            self.trace.flush()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.init_method = f"tcp://127.0.0.1:{port}"
        try:
            self._configure_workers()
            for process in self.processes:
                process.start()
            self.reader = threading.Thread(target=self._read, daemon=True)
            self.reader.start()
            if not self.ready.wait(config.startup_timeout_s):
                raise TimeoutError("PD workers did not become ready")
            if self.fatal:
                raise RuntimeError(self.fatal)
        except BaseException:
            self.close()
            raise

    def _configure_workers(self):
        from .worker import worker_main
        c, init = self.config, self.init_method
        self.processes = [
            self.context.Process(target=worker_main, args=(c, 0, init, self.commands[0], self.p_to_d, self.d_to_p, self.results), name="tinyserve-prefill"),
            self.context.Process(target=worker_main, args=(c, 1, init, self.commands[1], self.d_to_p, self.p_to_d, self.results), name="tinyserve-decode"),
        ]

    def _close_channels(self):
        """Hook for independently launched workers, before closing local queues."""

    def _fail_all(self, reason):
        self.fatal = reason
        self.ready.set()
        with self.lock:
            targets = list(self.streams.values())
        for loop, q in targets:
            try:
                loop.call_soon_threadsafe(q.put_nowait, {"kind": "error", "error": reason})
            except RuntimeError:
                pass

    def _read(self):
        # During batched shutdown keep draining until the producers have flushed.
        drain = self.config.cache_event_batch > 1
        while not self.closed or drain:
            try:
                message = self.results.get(timeout=.2)
            except queue.Empty:
                dead = [p for p in self.processes if p.exitcode is not None]
                if dead and not self.closed:
                    self._fail_all("worker_exited: " + ", ".join(p.name for p in dead))
                    return
                continue
            if message is None and self.closed:
                return
            try:
                self._consume(message)
            except Exception as exc:
                self._fail_all(f"Worker result handling failed: {exc}")
                return

    def _consume(self, message):
        events = unpack_events(message, self.config.cache_event_batch)
        if self.trace or self.diagnostics:
            # Keep the original JSONL schema and flush before exposing a reset
            # or metrics barrier. The matrix runner slices the file by byte offset.
            lines = "".join(json.dumps(event) + "\n" for event in events)
            if self.trace:
                self.trace.write(lines)
                self.trace.flush()
            if self.diagnostics:
                self.diagnostics.write(lines)
                now = time.monotonic()
                if now - self.last_diagnostic_flush >= 1:
                    self.diagnostics.flush()
                    self.last_diagnostic_flush = now
        for event in events:
            kind, role = event["kind"], event.get("role")
            if kind == "location" and self.directory:
                self.directory.update(event)
            if kind == "reset" and event["generation"] == self.generation:
                self.confirmed.add(role)
            if kind == "ready":
                self.ready_roles.add(role)
                if len(self.ready_roles) == 2:
                    self.ready.set()
            elif kind == "fatal":
                self._fail_all(event["error"])
            elif kind == "metrics":
                self.metrics[role] = event
            elif kind in ("token", "error"):
                with self.lock:
                    target = self.streams.get(event.get("rid"))
                if target:
                    loop, q = target
                    try:
                        loop.call_soon_threadsafe(q.put_nowait, event)
                    except RuntimeError:
                        pass

    def record_phase(self, rid, name, at=None, **fields):
        if self.diagnostics:
            self.results.put(dict(kind="phase", role="HTTP", rid=rid, name=name,
                                  time=time.monotonic() if at is None else at, **fields))

    async def reset_experiment(self, changes):
        """Loopback experiments only. Keep weights and compiled kernels warm."""
        from .v2_global import Directory
        allowed = {"variant", "gpu_pages_p", "gpu_pages_d", "cpu_pages", "headroom_tokens",
                   "efloor_blocks", "prefetch_k", "prefetch_guard", "gpu_high", "gpu_low", "cpu_high", "cpu_low",
                   "cost_weight", "cost_reference", "pressure_factor", "recovery_slots",
                   "decision_budget_ms", "revisit_epsilon", "recovery_wait_weight",
                   "history_warmup_pages", "reuse_staging_refusal", "async_history", "retain_warm_pages",
                   "reuse_evicted_pages", "overlap_schedule", "history_batch_pages", "input_staging", "cap_headroom",
                   "l2_recency", "l2_lru", "prefill_history_progress", "prefill_chunk_recheck",
                   "reuse_staged_prefix"}
        if (not self.config.experiment_reset or self.config.variant == "V1"
                or not isinstance(changes, dict) or set(changes)-allowed or changes.get("variant") == "V1"):
            raise ValueError("Reset only supports V2 policy changes")
        for k, v in changes.items():
            t = type(getattr(self.config, k))
            if type(v) is not t and not (t is float and type(v) is int):
                raise ValueError(f"Wrong parameter type for {k}")
            changes[k] = t(v)
        if changes.get("variant") == "A":
            # A has no layered P history, even on a server launched with rechecks.
            changes.setdefault("prefill_chunk_recheck", 0)
        cfg = replace(self.base_config, **changes)
        if self.resetting or self.streams or self.fatal:
            raise RuntimeError("Server busy or unhealthy")
        self.resetting = True
        try:
            # Wait for two fresh idle reports, including P's outstanding sends.
            start = time.monotonic()
            while any(self.metrics.get(r, {}).get("time", 0) < start or self.metrics[r]["requests"]
                      or self.metrics[r].get("waiting_admission", 0) for r in ("P", "D")):
                if time.monotonic() - start > 10:
                    raise RuntimeError("Workers are not quiescent")
                await asyncio.sleep(.02)
            for role, pages in (("P", cfg.gpu_pages_p), ("D", cfg.gpu_pages_d)):
                if pages > self.metrics[role]["physical_capacity"]:
                    raise ValueError(f"Cannot exceed {role} physical KV capacity")
            self.generation += 1
            self.confirmed.clear()
            changes = {k: getattr(cfg, k) for k in allowed}
            for q in self.commands:
                q.put(dict(kind="reset", changes=changes, generation=self.generation))
            while len(self.confirmed) != 2:
                if self.fatal or time.monotonic() - start > 25:
                    self._fail_all("Worker reset failed")
                    raise RuntimeError(self.fatal)
                await asyncio.sleep(.01)
            self.config = cfg
            self.directory = None if cfg.variant == "A" else Directory()
            return dict(status="ok", config=asdict(cfg), generation=self.generation)
        finally:
            self.resetting = False

    async def generate(self, ids, params, request_id=None, **metadata):
        if self.resetting:
            raise RuntimeError("Experiment reset in progress")
        if self.closed or self.fatal:
            raise RuntimeError(self.fatal or "Runtime is closed")
        rid = request_id or uuid.uuid4().hex
        q, loop = asyncio.Queue(), asyncio.get_running_loop()
        with self.lock:
            if rid in self.streams:
                raise ValueError("Duplicate request ID")
            self.streams[rid] = (loop, q)
        deadline = time.monotonic() + self.config.request_timeout_s
        self.record_phase(rid, "submitted", prompt_tokens=len(ids))
        if self.config.variant != "V1":
            metadata["session"] = metadata.get("session") or rid
            self.results.put(dict(kind="request", role="global", rid=rid, time=time.monotonic(),
                                  prompt_tokens=len(ids), block_size=self.config.block_size, **metadata))
        self.commands[0].put({"kind": "add", "rid": rid, "ids": list(ids),
                              "params": params, "deadline": deadline, **metadata})
        finished = False
        try:
            while not finished:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("request_timeout")
                try:
                    event = await asyncio.wait_for(q.get(), remaining)
                except asyncio.TimeoutError:
                    raise TimeoutError("request_timeout") from None
                if event["kind"] == "error":
                    raise RuntimeError(event["error"])
                finished = event["finished"]
                yield event
        finally:
            with self.lock:
                self.streams.pop(rid, None)
            if not finished and not self.closed:
                self.commands[0].put({"kind": "cancel", "rid": rid})

    def close(self):
        if self.closed:
            return
        self.closed = True
        for q in self.commands:
            q.put({"kind": "stop"})
        for process in self.processes:
            if process.pid is None:
                continue
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
            if process.is_alive():
                process.kill()
                process.join()
        self._close_channels()
        if self.reader:
            if self.config.cache_event_batch > 1:
                self.results.put(None)
            self.reader.join(timeout=1)
        if self.trace:
            self.trace.close()
        if self.diagnostics:
            self.diagnostics.close()
        for q in [*self.commands, self.p_to_d, self.d_to_p, self.results]:
            q.cancel_join_thread()
            q.close()
        # Uvicorn can re-raise SIGTERM after lifespan shutdown, before Python's
        # normal exit finalizers. Drop queue/SemLock owners while still alive.
        self.commands.clear()
        self.p_to_d = self.d_to_p = self.results = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
