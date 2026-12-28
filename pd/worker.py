"""Separate P/D processes; controllers own request/page state, D forwards run separately."""
import os
import queue
import threading
import time
import traceback
from collections import deque
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from serve import Config, Engine, Request, SamplingParams, ScheduledRequest
from .policy import Backpressure, DecodeMemoryPolicy, PrefillJob, PrefillPolicy
from .prefill_cost import PrefillCostModel
from .config import COST_POLICIES
from .transport import TensorChannel, unpack_pages
from .profiling import ForwardProfiler
from .decode import DecodeExecutor, IncomingRelay, WakeQueue
from .event_batch import CacheEventBatch


def drain(q, limit=256):
    for _ in range(limit):
        try:
            yield q.get_nowait()
        except queue.Empty:
            return


def make_engine(cfg, role):
    return Engine(Config(model=cfg.model, attention_backend=cfg.attention_backend,
                         block_size=cfg.block_size, max_model_len=cfg.max_model_len,
                         max_num_seqs=cfg.max_num_seqs, fused_rope=bool(cfg.fused_rope),
                         fused_rms=bool(cfg.fused_rms),
                         prefill_tiles=role == "P" and bool(cfg.prefill_tiles),
                         prefill_history_mask=role == "P" and bool(cfg.prefill_history_mask),
                         decode_tiles=role == "D" and bool(cfg.decode_tiles),
                         decode_qkv=role == "D" and bool(cfg.decode_qkv),
                         max_num_batched_tokens=cfg.max_batched_tokens,
                         gpu_memory_utilization=cfg.gpu_memory_utilization,
                         enable_prefix_caching=role == "P", use_cuda_graphs=role == "D" and cfg.decode_execution == "graph"))


def make_page_copier(cfg, rank, caches):
    if cfg.kv_page_copy == "layer":
        return None
    from .page_copy import LayerPageCopier
    cached = cfg.kv_page_copy == "triton_cached"
    copier = LayerPageCopier(caches, cache_launcher=cached)
    if cached and not copier.cache_launcher:
        raise RuntimeError("kv_page_copy=triton_cached requires NVIDIA CUDA and Triton 3.2.0")
    # Compile on still-empty pages before the IPC worker declares readiness.
    for pages in ([0], [0, 1]):
        payload = copier.pack(pages)
        if rank == 1 or (cfg.variant != "V1" and len(pages) == 1):
            copier.unpack(pages, payload)
        if cached and len(pages) == 1:
            # Exercise the actual single-page path in both directions. The
            # second pass must use the warmed launchers on a different page.
            buffer = payload.squeeze(2)
            for page in (0, 1):
                copier.copy_page(page, buffer, gather=True)
                copier.copy_page(page, buffer, gather=False)
            if copier.launcher_hits != 2:
                raise RuntimeError("triton_cached failed single-page launcher warmup")
            copier.launcher_hits = 0  # Count only actual traffic over the worker lifetime.
    if rank == 1 and getattr(cfg, "history_scatter4", 0) and copier.pool >= 5:
        # Compile before warmup, while there are no live KV mappings.
        slab = caches[0].new_zeros((4, len(caches), 2, *copier.page_shape))
        copier.scatter4((1, 2, 3, 4), slab)
    torch.cuda.synchronize(caches[0].device)
    return copier


class Worker:
    def __init__(self, cfg, rank, commands, outgoing, incoming, results):
        self.cfg, self.rank = cfg, rank
        self.role = "P" if rank == 0 else "D"
        self.device = torch.device("cuda", cfg.devices[rank])
        torch.cuda.set_device(self.device)
        self.engine = make_engine(cfg, self.role)
        self.caches = [layer.self_attn.kv_cache for layer in self.engine.runner.model.layers]
        self.page_copier = make_page_copier(cfg, rank, self.caches)
        self.geometry = [len(self.caches), 2, cfg.block_size,
                         self.engine.runner.Hkv, self.engine.runner.D]
        self.page_bytes = self.caches[0][:, 0].numel() * 2 * len(self.caches)
        self.commands, self.outgoing, self.incoming, self.results = commands, outgoing, incoming, results
        # Bound received GPU staging tensors even if decoding is slower than
        # communication; queued metadata does not own an additional KV tensor.
        self.wakeup = threading.Event() if rank == 1 else None
        self.completed = WakeQueue(self.wakeup, maxsize=2) if rank == 1 else queue.Queue(maxsize=cfg.p_send_done_queue_size)
        self.channel = TensorChannel(rank, self.device, cfg.transport, outgoing, self.completed,
                                     page_copier=self.page_copier,
                                     diagnostics=bool(cfg.profile_dir),
                                     trace_send_done=self.event if rank == 0 and cfg.profile_dir else None)
        self.jobs = {}
        self.last_metrics = 0
        self.profile = ForwardProfiler(cfg, self.role, self.device) if cfg.profile_dir and rank == 0 else None

    def event(self, kind, rid=None, **fields):
        self.results.put({"kind": kind, "role": self.role, "rid": rid,
                          "time": time.monotonic(), **fields})

    def flush_cache_events(self):
        if isinstance(self.results, CacheEventBatch):
            self.results.flush()

    def state(self, rid, name, **fields):
        self.event("state", rid, state=name, **fields)

    def release(self, rid):
        job = self.jobs.pop(rid, None)
        if job:
            self.engine.kv.free_request(job["req"])

    def metrics(self, **fields):
        now = time.monotonic()
        if now - self.last_metrics >= .25:
            self.last_metrics = now
            if self.cfg.kv_page_copy == "triton_cached":
                fields["launcher_hits"] = self.page_copier.launcher_hits
            if Path("/proc/self/statm").exists():
                fields.update(process_cpu_s=time.process_time(), pid=os.getpid(),
                              rss_bytes=int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE"))
            self.event("metrics", free_kv_blocks=self.engine.kv.num_free,
                       total_kv_blocks=len(self.engine.kv.ref_cnt) - 1,
                       requests=len(self.jobs), attention_backend=self.engine.cfg.attention_backend,
                       kv_page_copy=self.cfg.kv_page_copy, **self.engine.runner.decode_metrics(), **fields)

    def close(self):
        try:
            if self.profile:
                self.profile.close()
        finally:
            self.channel.close()


class PrefillWorker(Worker):
    def __init__(self, *args):
        super().__init__(*args)
        c = self.cfg
        cost_model = None
        if c.prefill_policy in COST_POLICIES:
            cost_model = PrefillCostModel.load(c.prefill_cost_model)
            scope = {"model_name": Path(c.model).name, "gpu_name": torch.cuda.get_device_name(self.device),
                     "attention_backend": c.attention_backend, "max_batched_tokens": c.max_batched_tokens,
                     "block_size": c.block_size, "prefill_chunk_tokens": c.prefill_chunk_tokens}
            for key, actual in scope.items():
                if actual != cost_model.scope.get(key):
                    raise ValueError(f"Prefill calibration mismatch for {key}: expected "
                                     f"{cost_model.scope.get(key)!r}, running {actual!r}")
        self.scheduler = PrefillPolicy(c.prefill_chunk_tokens, c.max_batched_tokens,
                                      c.block_size, c.long_active_limit, c.max_num_seqs,
                                      long_compute_chunk_tokens=c.long_compute_chunk_tokens,
                                      policy=c.prefill_policy, cost_model=cost_model,
                                      cost_max_extra_ms=c.prefill_cost_max_extra_ms)
        self.pressure = Backpressure(c.pending_kv_bytes, c.resume_kv_bytes)
        self.waiting = deque()

    def cancel(self, rid, reason, publish=False):
        # Remove queued admissions as well as computing/transferring requests.
        self.waiting = deque(m for m in self.waiting if m["rid"] != rid)
        # A client may cancel AFTER P has released its local request on commit.
        # D still owns the decode request, so cancellation must always be forwarded.
        self.outgoing.put({"kind": "cancel", "rid": rid})
        job = self.jobs.get(rid)
        if job and not job["cancelled"].is_set():
            job["cancelled"].set()
            job["ready_chunks"].clear()
            self.scheduler.remove(rid)
            self.state(rid, "cancelled", reason=reason)
        if publish:
            self.event("error", rid, error=reason)

    def admit(self):
        while self.waiting and len(self.jobs) < self.cfg.max_num_seqs:
            m = self.waiting[0]
            if time.monotonic() >= m["deadline"]:
                self.waiting.popleft()
                self.event("error", m["rid"], error="request_timeout")
                continue
            req = Request(m["rid"], m["ids"], SamplingParams(**m["params"]))
            cached = self.engine.kv.find_cached_prefix(req)
            if not self.engine.kv.allocate(req, 0, cached):
                break
            self.waiting.popleft()
            req.num_computed_tokens = req.num_cached_tokens = len(cached) * self.cfg.block_size
            self.jobs[m["rid"]] = dict(req=req, message=m, cancelled=threading.Event(),
                reservation=False, reserve_sent=False, ready_chunks=deque(), unacked={},
                pending_sends=0, next_token=0, seq=0, final=None, final_sent=False,
                committed=False)
            self.scheduler.add(PrefillJob(req.request_id, req.prompt_len, req.num_computed_tokens))
            self.state(req.request_id, "prefilling", cached_tokens=req.num_cached_tokens)
            if self.cfg.reserve_timing == "admission":
                self.request_reservation(self.jobs[req.request_id])

    def request_reservation(self, job):
        req = job["req"]
        self.outgoing.put({**job["message"], "kind": "reserve",
                           "cached_tokens": req.num_cached_tokens})
        job["reserve_sent"] = True
        self.state(req.request_id, "wait_reserve")

    def enqueue_ready(self, job, ready_event):
        req, c = job["req"], self.cfg
        end = req.num_computed_tokens
        while job["next_token"] < end:
            start = job["next_token"]
            stop = min(start + c.prefill_chunk_tokens, end)
            if stop < req.prompt_len:
                stop = stop // c.block_size * c.block_size
            if stop == start:
                break
            pages = req.block_ids[start // c.block_size:(stop + c.block_size - 1) // c.block_size]
            seq = job["seq"]
            meta = dict(rid=req.request_id, seq=seq, start=start, valid_tokens=stop-start,
                        geometry=self.geometry, model=c.model)
            task = dict(meta=meta, page_ids=list(pages), caches=self.caches,
                        ready_event=ready_event, cancelled=job["cancelled"])
            job["ready_chunks"].append(task)
            if self.profile:
                self.event("kv_ready", req.request_id, chunk_seq=seq, start=start,
                           valid_tokens=stop-start)
            job["unacked"][seq] = list(pages)
            job["seq"] += 1
            job["next_token"] = stop
        if not job["reserve_sent"]:
            self.request_reservation(job)
        self.flush(job)

    def flush(self, job):
        if not job["reservation"] or job["cancelled"].is_set():
            return
        while job["ready_chunks"]:
            task = job["ready_chunks"].popleft()
            job["pending_sends"] += 1
            self.channel.submit(task)
            self.state(job["req"].request_id, "transferring", chunk_seq=task["meta"]["seq"])
        if job["final"] is not None and not job["final_sent"]:
            self.outgoing.put({"kind": "final", "rid": job["req"].request_id,
                               "first_token": job["final"], "chunks": job["seq"]})
            job["final_sent"] = True
            self.state(job["req"].request_id, "wait_commit")

    def grant(self, job, message):
        job["reservation"] = True
        self.state(message["rid"], "reserved", blocks=message["blocks"])
        self.flush(job)

    def maintenance(self, paused):
        return paused

    def poll_pending_bytes(self):
        # ACKed prefix pages still needed for the next forward cannot
        # prevent that forward from making progress.
        pages = {p for job in self.jobs.values() if not job["cancelled"].is_set()
                 for chunk in job["unacked"].values() for p in chunk}
        return len(pages) * self.page_bytes

    def plan_prefill(self):
        return self.scheduler.schedule(lambda rid, n: self.engine.kv.allocate(self.jobs[rid]["req"], n))

    def run(self):
        self.event("ready", transport=self.cfg.transport, geometry=self.geometry)
        running = True
        while running:
            if self.profile:
                self.profile.poll()
            for m in drain(self.commands):
                if m["kind"] == "stop":
                    running = False
                elif m["kind"] == "reset":
                    self.reset(m)
                elif m["kind"] == "cancel":
                    self.cancel(m["rid"], "client_cancelled")
                elif len(self.waiting) >= self.cfg.max_queued_requests:
                    self.event("error", m["rid"], error="prefill_queue_full")
                else:
                    self.waiting.append(m)
                    if self.profile:
                        self.state(m["rid"], "queued_prefill")
            for m in drain(self.incoming):
                if m["kind"] == "rebuild":
                    self.waiting.appendleft(m)
                    continue
                if m["kind"] == "failed" and m["rid"] not in self.jobs:
                    self.cancel(m["rid"], m["error"])
                    continue
                job = self.jobs.get(m.get("rid"))
                if not job:
                    continue
                if m["kind"] == "grant":
                    self.grant(job, m)
                elif m["kind"] == "chunk_ack":
                    job["unacked"].pop(m["seq"], None)
                elif m["kind"] == "commit_ack":
                    job["committed"] = True
                elif m["kind"] == "failed":
                    self.cancel(m["rid"], m["error"])
            # Each notification follows the transport stream fence. Consume
            # only ready metadata; never wait here for another send or treat
            # local send completion as a remote chunk/commit acknowledgement.
            for m in drain(self.completed, limit=self.cfg.p_send_done_batch):
                if m["kind"] == "transport_error":
                    raise RuntimeError(m["error"])
                job = self.jobs.get(m["rid"])
                if job:
                    job["pending_sends"] -= 1
                    self.event("transfer", m["rid"], chunk_seq=m["seq"],
                               seconds=m.get("seconds", 0), bytes=m.get("bytes", 0),
                               timing=m.get("timing"))
            now = time.monotonic()
            for rid, job in list(self.jobs.items()):
                if now >= job["message"]["deadline"] and not job["cancelled"].is_set():
                    self.cancel(rid, "request_timeout", publish=True)
                if (job["cancelled"].is_set() or job["committed"]) and job["pending_sends"] == 0:
                    self.release(rid)
                    self.state(rid, "done")
            pending_bytes = self.poll_pending_bytes()
            paused = self.maintenance(self.pressure.update(pending_bytes))
            self.metrics(short=len(self.scheduler.short), active_long=len(self.scheduler.active),
                         waiting_long=len(self.scheduler.waiting), waiting_admission=len(self.waiting),
                         prefill_policy=self.cfg.prefill_policy, fifo_queued=len(self.scheduler.fifo),
                         pending_kv_bytes=pending_bytes, paused=paused,
                         **self.scheduler.policy_metrics())
            if not running:
                break
            if paused:
                if self.profile:
                    self.profile.mark_idle()
                time.sleep(.001)
                continue
            self.admit()
            plan = self.plan_prefill()
            if not plan:
                if self.profile:
                    self.profile.mark_idle()
                time.sleep(.001)
                continue
            batch = []
            for item in plan:
                req = self.jobs[item.request_id]["req"]
                batch.append(ScheduledRequest(req, item.start, item.count))
                req.num_computed_tokens = item.start + item.count
            start_s = time.monotonic()
            if self.profile:
                tokens, _ = self.profile.run(self.engine.runner, batch, {
                    "short": len(self.scheduler.short), "active_long": len(self.scheduler.active),
                    "waiting_long": len(self.scheduler.waiting), "waiting_admission": len(self.waiting),
                    "prefill_policy": self.cfg.prefill_policy, "fifo_queued": len(self.scheduler.fifo),
                    "pending_kv_bytes": pending_bytes, "free_kv_blocks": self.engine.kv.num_free,
                    **self.scheduler.policy_metrics()})
            else:
                tokens, _ = self.engine.runner.run(batch)
            ready = torch.cuda.Event()
            ready.record()
            samples = iter(tokens)
            for item in plan:
                job = self.jobs[item.request_id]
                self.event("prefill_step", item.request_id, start=item.start, tokens=item.count, start_s=start_s)
                if job["req"].num_computed_tokens == job["req"].prompt_len:
                    job["final"] = next(samples)
                self.enqueue_ready(job, ready)


class DecodeWorker(Worker):
    def __init__(self, *args):
        super().__init__(*args)
        c = self.cfg
        self.memory = DecodeMemoryPolicy(self.engine.kv.num_free, c.efloor_blocks, c.block_size,
                                        c.expand_priority_ms / 1000, c.expand_timeout_ms / 1000)
        self.decoding = []
        self.inflight = []
        self.decode_result = None
        self.imports = deque()
        # Engine warmup initializes model/KV on the original stream. Publish
        # these allocations once before either independent stream uses them.
        torch.cuda.current_stream().synchronize()
        self.import_stream = torch.cuda.Stream(device=self.device)
        # Kineto's CUDA client is registered on the process main thread. Keep
        # forward/profiler there and put the responsive controller on its own
        # thread; it remains the sole owner of request/page state.
        self.executor = DecodeExecutor(self.engine.runner, c, self.device, background=False, wakeup=self.wakeup)
        self.profile = self.executor.profile
        self.inbox = IncomingRelay(self.incoming, self.wakeup)
        self.incoming = self.inbox.messages

    def remove(self, rid):
        if self.profile:
            self.profile.forget(rid)
        if rid in self.decoding:
            self.decoding.remove(rid)
        job = self.jobs.get(rid)
        if job:
            job["retiring"] = True
        self.reap(rid)

    def reap(self, rid):
        job = self.jobs.get(rid)
        if not job or not job["retiring"]:
            return
        # Neither logical nor physical pages can be reused while a CUDA
        # import/forward still references them, even after timeout/cancel.
        if job["pending_imports"] or any(s.req.request_id == rid for s in self.inflight):
            return
        self.memory.release(rid)
        self.release(rid)

    def fail(self, rid, reason):
        self.remove(rid)
        self.event("error", rid, error=reason)
        self.outgoing.put({"kind": "failed", "rid": rid, "error": reason})
        self.state(rid, "failed", reason=reason)

    def emit(self, job, token):
        req = job["req"]
        req.token_ids.append(token)
        n = req.num_tokens - req.prompt_len
        reason = None
        if token in self.engine.stop_ids and not req.params.ignore_eos:
            reason = "stop"
        elif n >= req.params.max_tokens or req.num_tokens >= self.cfg.max_model_len:
            reason = "length"
        self.event("token", req.request_id, token_id=token, index=n-1,
                   finished=reason is not None, finish_reason=reason,
                   prompt_tokens=req.prompt_len, cached_tokens=job["cached_tokens"])
        if reason:
            self.remove(req.request_id)
            self.state(req.request_id, "done")

    def maybe_commit(self, job):
        if job["retiring"] or job["committed"] or job["final"] is None:
            return
        req = job["req"]
        if job["received_tokens"] != req.prompt_len or job["received_chunks"] != job["final"]["chunks"]:
            return
        # received_tokens advances only after the import's CUDA event queries
        # complete. The executor additionally waits on that event before decode.
        if job["pending_imports"] or job["ready_event"] is None or not job["ready_event"].query():
            return
        job["committed"] = True
        if self.profile:
            self.profile.mark_commit(req.request_id)
        req.num_computed_tokens = req.prompt_len
        self.state(req.request_id, "commit")
        self.outgoing.put({"kind": "commit_ack", "rid": req.request_id})
        self.decoding.append(req.request_id)
        # The FIRST client token is emitted only AFTER commit. It has no KV yet.
        self.emit(job, job["final"]["first_token"])

    def receive_chunk(self, message):
        meta, payload = message["meta"], message.pop("payload")
        rid = meta["rid"]
        job = self.jobs.get(rid)
        if not job or job["retiring"]:
            return  # TensorChannel has already drained this announced payload.
        req = job["req"]
        if (job["committed"] or meta["seq"] != job["scheduled_chunks"]
                or meta["start"] != job["scheduled_tokens"] or meta["valid_tokens"] <= 0
                or meta["start"] + meta["valid_tokens"] > req.prompt_len
                or meta["start"] % self.cfg.block_size):
            raise ValueError("Noncontiguous or duplicate KV chunk")
        start = meta["start"] // self.cfg.block_size
        pages = req.block_ids[start:start + payload.shape[2]]
        with torch.cuda.stream(self.import_stream):
            import_start = time.monotonic()
            if self.cfg.kv_page_copy == "triton":
                self.page_copier.unpack(pages, payload)
            else:
                unpack_pages(self.caches, pages, payload)
            ready = torch.cuda.Event()
            ready.record(self.import_stream)
        job["scheduled_tokens"] += meta["valid_tokens"]
        job["scheduled_chunks"] += 1
        job["pending_imports"] += 1
        # Keep the staging tensor alive until its last GPU read completes;
        # do not reuse destination pages or ACK before this event is ready.
        self.imports.append(dict(meta=meta, payload=payload, ready=ready,
                                 timing=message.get("timing"), import_start=import_start))

    def poll_imports(self):
        while self.imports and self.imports[0]["ready"].query():
            item = self.imports.popleft()
            meta, rid = item["meta"], item["meta"]["rid"]
            job = self.jobs[rid]  # The pending-import lease prevents removal.
            job["pending_imports"] -= 1
            if job["retiring"]:
                self.reap(rid)
                continue
            job["received_tokens"] += meta["valid_tokens"]
            job["received_chunks"] += 1
            job["ready_event"] = item["ready"]
            self.state(rid, "received_chunk", chunk_seq=meta["seq"],
                       received_tokens=job["received_tokens"], timing=item["timing"],
                       import_start_s=item["import_start"] if self.profile else None,
                       import_completion="cuda_event_query")
            self.outgoing.put({"kind": "chunk_ack", "rid": rid, "seq": meta["seq"]})
            self.maybe_commit(job)

    def poll_decode(self):
        if self.executor.error:
            raise RuntimeError(self.executor.error)
        if not self.inflight:
            return
        if self.decode_result is None:
            try:
                self.decode_result = self.executor.results.get_nowait()
            except queue.Empty:
                return
        if not self.decode_result["done"].query():
            return
        result, self.decode_result = self.decode_result, None
        batch, labels = self.take_decode_batch(result)
        if len(result["tokens"]) != len(batch):
            raise RuntimeError("Decode output count differs from in-flight batch")
        timing = result.get("timing", {})
        for item, token in zip(batch, result["tokens"]):
            rid = item.req.request_id
            job = self.jobs[rid]
            if job["retiring"]:
                self.reap(rid)
                continue
            item.req.num_computed_tokens += 1
            self.event("decode_step", rid, tokens=1, **labels, **timing)
            timing = {}  # batch timing belongs to the first surviving row
            self.emit(job, token)

    def take_decode_batch(self, result):
        batch, self.inflight = self.inflight, []
        return batch, {}

    def close(self):
        try:
            self.executor.close()  # owns ForwardProfiler on its creating thread
        finally:
            try:
                self.inbox.close()
            finally:
                try:
                    self.import_stream.synchronize()
                    self.imports.clear()
                finally:
                    self.channel.close()

    def run(self):
        errors = []
        def control():
            torch.cuda.set_device(self.device)
            try:
                self.control_loop()
            except BaseException:
                errors.append(traceback.format_exc())
            finally:
                self.executor.stop()
        controller = threading.Thread(target=control, name="tinyserve-decode-control", daemon=True)
        controller.start()
        try:
            self.executor.run()
        finally:
            self.executor.stop()
            controller.join(timeout=30)
        if controller.is_alive():
            raise RuntimeError("Decode controller failed to stop")
        if errors or self.executor.error:
            raise RuntimeError("\n".join([*errors, *([self.executor.error] if self.executor.error else [])]))

    def control_loop(self):
        self.event("ready", transport=self.cfg.transport, geometry=self.geometry)
        running = True
        while running and not self.executor.stopping.is_set():
            # Clear before draining: a later producer notification cannot be
            # lost between checking queues and waiting. Existing items are
            # drained this iteration even if their old notification is cleared.
            self.wakeup.clear()
            if self.inbox.error:
                raise RuntimeError(self.inbox.error)
            for m in drain(self.commands):
                if m["kind"] == "stop":
                    running = False
            for m in drain(self.incoming):
                rid = m.get("rid")
                if m["kind"] == "reserve":
                    if rid in self.jobs:
                        continue
                    req = Request(rid, m["ids"], SamplingParams(**m["params"]))
                    self.jobs[rid] = dict(req=req, deadline=m["deadline"], cached_tokens=m["cached_tokens"],
                        received_tokens=0, received_chunks=0, committed=False, final=None,
                        scheduled_tokens=0, scheduled_chunks=0, pending_imports=0,
                        ready_event=None, needs_import_wait=True, retiring=False)
                    headroom = min(self.cfg.headroom_tokens, self.cfg.max_model_len - req.prompt_len)
                    self.memory.reserve(rid, req.prompt_len, headroom, time.monotonic())
                    self.state(rid, "wait_reserve")
                elif m["kind"] == "chunk":
                    expected = [self.geometry[0], 2, m["shape"][2], *self.geometry[2:]]
                    if (m["geometry"] != self.geometry or m["model"] != self.cfg.model
                            or m["shape"] != expected or m["shape"][2] > (self.cfg.max_model_len + 255)//256):
                        raise ValueError("Incompatible KV layout/model")
                    # Always drain announced tensor messages, including cancelled
                    # requests, so the ordered NCCL channel cannot get out of sync.
                    self.channel.submit({"meta": m})
                elif m["kind"] == "final" and rid in self.jobs:
                    self.jobs[rid]["final"] = m
                    self.maybe_commit(self.jobs[rid])
                elif m["kind"] == "cancel":
                    self.remove(rid)
                    self.state(rid, "cancelled")
            self.poll_imports()
            # At most two import staging tensors, in addition to the bounded
            # receive-completion queue. Control/metadata never waits for a forward.
            for m in drain(self.completed, limit=max(0, 2-len(self.imports))):
                if m["kind"] == "transport_error":
                    raise RuntimeError(m["error"])
                self.receive_chunk(m)
            self.poll_imports()
            now = time.monotonic()
            for rid, job in list(self.jobs.items()):
                if not job["retiring"] and now >= job["deadline"]:
                    self.fail(rid, "request_timeout")
            self.poll_decode()
            for e in self.memory.service(now):
                if e.kind in ("expand_timeout", "reservation_too_large"):
                    self.fail(e.request_id, e.kind)
                    continue
                job = self.jobs[e.request_id]
                req = job["req"]
                # allocate() accepts new token count beyond computed progress;
                # capacity may already exceed progress because of headroom.
                target = self.memory.requests[e.request_id].allocated * self.cfg.block_size
                if not self.engine.kv.allocate(req, target - req.num_computed_tokens):
                    raise RuntimeError("Physical/virtual KV accounting diverged")
                if e.kind == "reserved":
                    self.outgoing.put({"kind": "grant", "rid": e.request_id, "blocks": e.blocks})
                    self.state(e.request_id, "reserved", blocks=e.blocks)
                else:
                    self.state(e.request_id, "expanded", blocks=e.blocks)
            assert self.memory.free == self.engine.kv.num_free
            batch = []
            for rid in ([] if self.inflight else list(self.decoding)):
                job = self.jobs[rid]
                if rid in self.memory.wait_expand:
                    continue
                req = job["req"]
                if req.num_computed_tokens >= len(req.block_ids) * self.cfg.block_size:
                    self.memory.expand(rid, now)
                    self.state(rid, "wait_expand")
                    self.wakeup.set()  # service the new expansion next iteration
                    continue
                batch.append(ScheduledRequest(req, req.num_computed_tokens, 1))
                if len(batch) >= min(self.cfg.max_num_seqs, self.cfg.max_batched_tokens):
                    break
            self.metrics(wait_reserve=len(self.memory.wait_reserve), wait_expand=len(self.memory.wait_expand),
                         decoding=len(self.decoding), forward_inflight=len(self.inflight),
                         pending_imports=len(self.imports), retiring=sum(j["retiring"] for j in self.jobs.values()))
            if not running:
                break
            if batch:
                ready_events = []
                for item in batch:
                    job = self.jobs[item.req.request_id]
                    if job["needs_import_wait"]:
                        ready_events.append(job["ready_event"])
                        job["needs_import_wait"] = False
                self.inflight = batch
                self.executor.submit(batch, {
                    "decoding": len(self.decoding), "not_selected": len(self.decoding)-len(batch),
                    "wait_reserve": len(self.memory.wait_reserve), "wait_expand": len(self.memory.wait_expand),
                    "free_kv_blocks": self.engine.kv.num_free}, ready_events)
            # Decode completion, incoming control messages and received tensors
            # wake us directly. Poll only unfinished CUDA imports/results; a
            # bounded idle timeout still services deadlines and stop commands.
            self.wakeup.wait(.001 if self.imports or self.decode_result is not None else .01)


def worker_main(cfg, rank, init_method, commands, outgoing, incoming, results):
    worker = None
    try:
        torch.set_num_threads(1)
        torch.cuda.set_device(cfg.devices[rank])
        dist.init_process_group(cfg.transport, init_method=init_method, rank=rank, world_size=2,
                                timeout=timedelta(seconds=cfg.communication_timeout_s))
        workers = (PrefillWorker, DecodeWorker)
        if cfg.variant != "V1":
            from .v2_workers import V2Prefill, V2Decode
            workers = (V2Prefill, V2Decode)
            if cfg.cache_event_batch > 1:
                results = CacheEventBatch(results, cfg.cache_event_batch)
        worker = workers[rank](cfg, rank, commands, outgoing, incoming, results)
        worker.run()
    except BaseException:
        results.put({"kind": "fatal", "role": "P" if rank == 0 else "D",
                     "error": traceback.format_exc(), "time": time.monotonic()})
    finally:
        if worker:
            try:
                worker.close()
            except Exception:
                print(f"[{worker.role}] Worker shutdown failed:\n{traceback.format_exc()}", flush=True)
        try:
            if isinstance(results, CacheEventBatch):
                results.flush()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
