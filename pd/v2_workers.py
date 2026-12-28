"""V2 1P1D. Single-owner controllers, FIFO tensor wire, event-fenced leases."""
import threading
import time
from dataclasses import replace
from copy import deepcopy
from collections import deque
from itertools import islice
from math import ceil

import torch

from serve import Request, SamplingParams, ScheduledRequest
from .overlap import OverlapSchedule
from .policy import PrefillJob
from .transport import unpack_pages
from .worker import PrefillWorker, DecodeWorker, drain
from .v2_cache import RadixKV
from .v2_global import placement, trim_ungranted
from .v2_preemption import Active, PageState, StallTracker, choose_victims
from .v2_storage import PageTransfers


class CacheWorker:
    def __init__(self, *args):
        super().__init__(*args)
        self.configure_inputs()
        self.new_cache()

    def configure_inputs(self):
        mode = self.cfg.input_staging
        self.engine.runner.packed_prefill = self.rank == 0 and mode in ("prefill", "both")
        self.engine.runner.persistent_decode = self.rank == 1 and mode in ("decode", "both")

    def new_cache(self):
        c = self.cfg
        for hook in getattr(self, "_progress_hooks", ()):
            hook.remove()
        self._progress_hooks = []
        self.block = c.block_size
        self.kv = self.engine.kv = RadixKV(
            self.caches, role=self.role, namespace=f"{c.model}/{self.geometry}/{self.caches[0].dtype}",
            gpu_pages=(c.gpu_pages_p if self.rank == 0 else c.gpu_pages_d) or None,
            cpu_pages=c.cpu_pages, gpu_low=c.gpu_low, gpu_high=c.gpu_high,
            cpu_low=c.cpu_low, cpu_high=c.cpu_high, history=c.variant != "A",
            weighted=c.variant == "D", epsilon=c.revisit_epsilon, emit=self.event,
            l2_recency=bool(c.l2_recency), l2_lru=bool(c.l2_lru),
            page_copier=getattr(self, "page_copier", None),
            retain_warm_pages=bool(c.retain_warm_pages),
            history_batch_pages=c.history_batch_pages if self.rank and c.variant != "A" else 1,
            history_scatter4=bool(self.rank and c.variant != "A" and c.history_scatter4),
            prefill_history_progress=bool(not self.rank and c.variant != "A" and c.prefill_history_progress),
            prefill_chunk_recheck=bool(not self.rank and c.variant != "A" and c.prefill_chunk_recheck),
            reuse_evicted_pages=bool(self.rank and c.reuse_evicted_pages and c.variant != "A"),
            reuse_lookup_keys=bool(self.rank and c.reuse_staging_refusal))
        if self.kv.prefill_history_progress:
            # Only the eager P model runs these hooks. Keep ownership on the
            # same thread as admit(), and detach before every experiment reset.
            cache = self.kv

            def progress(module, inputs, output):
                cache.progress_writeback()

            for layer in self.engine.runner.model.layers[3::4]:
                self._progress_hooks.append(layer.register_forward_hook(progress))
        if self.rank and c.async_history and c.variant != "A":
            self.kv.transfers.start_dispatch()
        if c.history_warmup_pages:
            start = time.monotonic()
            pages = self.kv.warm_host(c.history_warmup_pages)
            self.event("history_warmup", pages=pages, elapsed_ms=1000 * (time.monotonic() - start))

    def reset(self, m):
        if self.jobs or self.waiting or (self.rank and (self.inflight or self.imports)):
            raise RuntimeError("An experiment reset raced with active work")
        self.kv.transfers.close_dispatch()
        torch.cuda.synchronize(self.device)
        self.cfg = replace(self.cfg, **m["changes"])
        self.kv.retire_after_sync()
        self.configure_inputs()
        self.new_cache()
        if self.rank:
            self.new_policy()
        else:
            self.pending.clear()
            self.scheduler = deepcopy(self.empty_scheduler)
            self.pressure.update(0)
            self.paused = False
            self._last_pressure = (False, False)
        self.last_metrics = 0
        self.event("reset", generation=m["generation"])

    def close(self):
        try:
            for hook in getattr(self, "_progress_hooks", ()):
                hook.remove()
            self.kv.transfers.close_dispatch()
        finally:
            super().close()

    def metrics(self, **fields):
        # Prefill calls this every iteration with its unique unacknowledged
        # bytes and effective forward gate. Record edges before metrics sampling.
        if self.role == "P":
            gates = (self.paused, fields["paused"])
            if gates != self._last_pressure:
                self._last_pressure = gates
                self.event("p_backpressure", admission_paused=gates[0], forward_paused=gates[1],
                           pending_kv_bytes=fields["pending_kv_bytes"],
                           waiting_admission=fields["waiting_admission"],
                           resume_kv_bytes=self.pressure.low, pending_limit_bytes=self.pressure.high)
        self.flush_cache_events()
        if time.monotonic() - self.last_metrics >= .25:
            super().metrics(**fields, cache=self.kv.stats(), variant=self.cfg.variant,
                            input_staging=self.cfg.input_staging,
                            physical_capacity=self.caches[0].shape[1]-1)

    def elapsed(self, rid, start, operation):
        self.event("management", rid, operation=operation, elapsed_ms=1000*(time.monotonic()-start[0]),
                   cpu_ms=1000*(time.thread_time()-start[1]))

    def acquire_history(self, req, message, *, provisional=False):
        # PDRuntime fixes the deadline at submission. P forwards it unchanged
        # to D, and request_timeout_s cannot change during an experiment reset.
        arrival = (message["deadline"] - self.cfg.request_timeout_s
                   if self.cfg.variant == "D" else None)
        return self.kv.acquire(req, session=message["session"], arrived_at=arrival,
                               provisional=provisional)


class V2Prefill(CacheWorker, PrefillWorker):
    def __init__(self, *args):
        super().__init__(*args)
        self.pending = {}
        self.empty_scheduler = deepcopy(self.scheduler)
        self.paused = False
        self._last_pressure = (False, False)
        self.prefetch_due = False
        self.rechecks = {}

    def cancel(self, rid, reason, publish=False):
        self.rechecks.pop(rid, None)
        if rid in self.pending:
            self.kv.free_request(self.pending.pop(rid))
        if publish and rid.startswith("rebuild:"):
            self.outgoing.put(dict(kind="rebuild_failed", rid=rid, error=reason))
            publish = False
        super().cancel(rid, reason, publish)

    def grant(self, job, message):
        if not job["cancelled"].is_set():
            trim_ungranted(job, message["matched"], self.block)
            super().grant(job, message)

    def enqueue_ready(self, job, ready_event):
        req = job["req"]
        self.kv.publish(req, req.num_computed_tokens, ready_event)
        super().enqueue_ready(job, ready_event)
        self.prefetch_due = True

    def plan_prefill(self):
        if not self.kv.prefill_chunk_recheck:
            return super().plan_prefill()
        # The scheduler has already charged the previous slices. Do not
        # schedule their successors while their page tables are incomplete.
        if self.rechecks:
            return []

        def allocate(rid, count):
            req = self.jobs[rid]["req"]
            start = req.num_computed_tokens
            if self.kv.try_recheck(req, start, count):
                self.rechecks[rid] = (start, count, time.monotonic())
                return True
            return self.kv.allocate(req, count)

        plan = self.scheduler.schedule(allocate)
        # Keep the original queue rotation and budget. Unrelated rows in
        # this same batch can compute while history is being uploaded.
        return [item for item in plan if item.request_id not in self.rechecks]

    def poll_pending_bytes(self):
        # Complete DMA once per tick before counting the new unacknowledged pages.
        self.kv.poll()
        if self.rechecks:
            for rid, (start, count, submitted) in list(self.rechecks.items()):
                job = self.jobs[rid]
                req = job["req"]
                if not self.kv.finish_recheck(req):
                    continue
                del self.rechecks[rid]
                req.num_computed_tokens = start + count
                self.event("prefill_reuse", rid, start=start, tokens=count, submitted_s=submitted)
                # These pages already have Radix owners. Reuse the normal
                # transfer/ACK path without publishing another forward.
                ready = torch.cuda.Event()
                ready.record()
                super().enqueue_ready(job, ready)
        return super().poll_pending_bytes()

    def request(self, m):
        if m["rid"] not in self.pending:
            self.pending[m["rid"]] = Request(m["rid"], m["ids"], SamplingParams(**m["params"]))
        return self.pending[m["rid"]]

    def maintenance(self, paused):
        if self.prefetch_due:
            self.prefetch_due = False
            self.kv.prefetch([self.request(m) for m in islice(self.waiting, self.cfg.prefetch_k)],
                             self.cfg.prefetch_k)
        self.paused = paused
        # Backpressure blocks new work. Always let a recovery or already-granted
        # request drain if ungranted pages are themselves blocking the queue.
        return paused and not (self.waiting and self.waiting[0]["kind"] == "rebuild"
                               or any(j["reservation"] and j["final"] is None for j in self.jobs.values()))

    def admit(self):
        while self.waiting:
            m = self.waiting[0]
            rid = m["rid"]
            recovery = m["kind"] == "rebuild"
            if time.monotonic() >= m["deadline"]:
                self.cancel(rid, "request_timeout", publish=True)
                continue
            if not recovery and (self.paused or len(self.jobs) >= self.cfg.max_num_seqs):
                break
            req = self.request(m)
            pages = ceil(req.prompt_len / self.block)
            if pages > self.kv.total:
                self.cancel(rid, "prompt_too_large", publish=True)
                continue
            # Do not start more partial prompts than can reach a final chunk.
            # Leave one context for an urgent rebuild where the pool permits it.
            emergency = ceil(self.cfg.max_model_len / self.block)
            limit = self.kv.total
            if not recovery and limit >= 2 * emergency:
                limit -= emergency
            committed = sum(ceil(j["req"].prompt_len / self.block) for j in self.jobs.values())
            if committed + pages > limit:
                # A tiny test pool may not have an emergency context. The D
                # recovery barrier cannot wait for its own admissions to drain.
                if recovery and not any(j["committed"] or j["pending_sends"] or
                                        (j["reservation"] and not j["final_sent"])
                                        for j in self.jobs.values()):
                    self.cancel(rid, "insufficient_prefill_rebuild_capacity", publish=True)
                    continue
                break
            start = time.monotonic(), time.thread_time()
            if recovery:
                cached = self.kv.relock(req, req.prompt_len - 1)
            else:
                hit = self.acquire_history(req, m)
                if hit is None:
                    break
                cached = sum(hit)
            req.num_computed_tokens = req.num_cached_tokens = cached * self.block
            self.pending.pop(rid)
            self.waiting.popleft()
            job = self.jobs[rid] = dict(req=req, message=m, cancelled=threading.Event(),
                reservation=recovery, reserve_sent=recovery, ready_chunks=deque(), unacked={},
                pending_sends=0, next_token=m.get("matched", 0), seq=0, final=None,
                final_sent=False, committed=False)
            self.scheduler.add(PrefillJob(rid, req.prompt_len, req.num_computed_tokens))
            self.state(rid, "prefilling", cached_tokens=req.num_cached_tokens)
            if not recovery:
                self.request_reservation(job)
            self.elapsed(rid, start, "admission")


class V2Decode(CacheWorker, DecodeWorker):
    def __init__(self, *args):
        super().__init__(*args)
        self.waiting = deque()
        self.staged = deque()
        self.retracted = []
        self.rebuilding = {}
        self.transfers = PageTransfers(self.caches, copier=self.page_copier)
        self.new_policy()

    def new_policy(self):
        self.stalls = StallTracker(self.cfg.recovery_slots if self.cfg.variant in ("C1", "C", "D") else 0)
        self.overlap = OverlapSchedule() if self.cfg.overlap_schedule else None
        self.decision_id = 0
        self.t_step, self.t_out = 1., 1.
        self.decision = None
        self.forward_start = None
        self.recovery_id = 0
        self.deferred_restore = None

    def request(self, m):
        rid = m["rid"]
        if rid in self.jobs:
            return
        req = Request(rid, m["ids"], SamplingParams(**m["params"]))
        headroom = min(self.cfg.headroom_tokens, self.cfg.max_model_len - req.prompt_len)
        if self.cfg.cap_headroom:
            # P produces token 1. The last sampled token is never fed back
            # into the model, so at most max_tokens - 1 need decode KV.
            headroom = min(headroom, max(0, req.params.max_tokens - 1))
        self.jobs[rid] = dict(req=req, deadline=m["deadline"], session=m["session"],
            cached_tokens=m["cached_tokens"], committed=False, pending_imports=0, retiring=False,
            occupancy=0, cpu_pages=0, staging=[], pending_copy=None, headroom=headroom,
            target=ceil((req.prompt_len + headroom)/self.block), hit=None, snapshot=[],
            wire=rid, entered=False, phase="waiting", expanding=False)
        self.waiting.append(rid)
        self.state(rid, "wait_reserve")

    def occupancy(self, job, count, reason):
        if job["occupancy"] != count:
            self.event("occupancy", job["req"].request_id, delta=count-job["occupancy"], reason=reason)
            job["occupancy"] = count

    def init_wire(self, job, matched, target, layer):
        job.update(scheduled_tokens=matched, received_tokens=matched, scheduled_chunks=0,
                   received_chunks=0, ready_event=None, final=None, layer=layer,
                   wire_target=target, phase="receiving", needs_import_wait=True)

    def reserve(self, job):
        req, kv = job["req"], self.kv
        rid = req.request_id
        if job["target"] + self.cfg.efloor_blocks >= kv.total:
            self.fail(rid, "reservation_too_large")
            return True
        if "refused_at" in job:
            if job["refused_at"] == kv.admission_epoch:
                return False
            del job["refused_at"]
        if "guard_refusal" in job:
            # The guard alone rules out CPU placement even if every other
            # staging pin disappears. Recheck competition independently:
            # cancellation need not change residency or page references.
            if (any(j is not job and j["phase"] != "waiting" for j in self.jobs.values())
                    and kv.touch_refused_prefix(*job["guard_refusal"])):
                return False
            del job["guard_refusal"]
        start = time.monotonic(), time.thread_time()
        # A zero-hit lease owns no pages. Pressure may have prevented a
        # promotion, or another request may have published a matching prefix.
        # Recheck placement even on an unchanged miss: host slots can free
        # without changing the radix tree or GPU leases.
        if "miss_epoch" in job and job.pop("miss_epoch") != kv.admission_epoch:
            kv.abort_lookup(req)
            job["hit"] = None
        if job["hit"] is None:
            hit = self.acquire_history(req, job, provisional=True)
            if hit is None:
                return False
            job["hit"] = hit
        locked, restored = job["hit"]
        matched = (locked + restored) * self.block
        missing = ceil((req.prompt_len - matched) / self.block)
        x = job["target"] - locked
        # Restored pages already consumed physical slots in acquire().
        free = kv.available + restored - self.cfg.efloor_blocks
        layer = placement(self.cfg.variant, free, x, self.cfg.pressure_factor)
        if layer == "cpu" and missing:
            # A staged suffix cannot drop its granted prefix. Keep room for
            # one maximum context even if several such prefixes are pinned.
            pins = locked + restored + sum(len(j["req"].block_ids) for j in self.jobs.values()
                if j["cpu_pages"] and j["phase"] != "promoting")
            max_context = ceil(self.cfg.max_model_len/self.block)
            guard = min(kv.total, max_context + self.cfg.efloor_blocks + 1)
            contested = any(j is not job and j["phase"] != "waiting" for j in self.jobs.values())
            # Waiting cannot help an idle pool whose entire L2 is too small
            # and whose maximum F will never satisfy the configured threshold.
            max_free = kv.total - locked - self.cfg.efloor_blocks
            if (missing > kv.cpu.capacity and max_free <= self.cfg.pressure_factor*x
                    and not contested and not kv.pending):
                self.fail(rid, "staging_too_large")
                return True
            if pins + guard > kv.total and contested:
                if self.cfg.reuse_staging_refusal and not restored and locked + guard > kv.total:
                    pages = tuple(req.block_ids)
                    self.defer(job)
                    job["guard_refusal"] = kv.admission_epoch, pages
                    return False
                return self.defer(job)
            if not self.claim_staging(job, missing):
                return self.defer(job)
        elif layer is None or free <= x or not kv.ensure(req, job["target"]):
            self.defer(job)
            if layer is None and locked and not restored and self.cfg.variant in ("A", "B0"):
                # A pure L1 hit failed the strict free-page test. Retrying on
                # every control-loop wakeup just pins and unpins the same
                # pages. Remember the refusal only AFTER dropping all pins.
                # Never skip promotion, reclamation, or CPU staging retries.
                job["refused_at"] = kv.admission_epoch
            return False
        else:
            self.occupancy(job, x - restored, "reserve")
        reused = len(job.get("stage_prefix", ()))
        if reused:
            kv.confirm(req, staged=reused)
            matched += reused * self.block
        else:
            kv.confirm(req)
        self.init_wire(job, matched, req.prompt_len, layer)
        self.event("reserve_decision", rid, layer=layer, free_pages=free, x=x, locked_pages=locked,
                   restored_pages=restored, matched=matched, cpu_pages=job["cpu_pages"]-reused,
                   staged_l2_pages=reused,
                   headroom_tokens=job["headroom"], pressure_factor=self.cfg.pressure_factor,
                   page_bytes=self.page_bytes)
        self.outgoing.put(dict(kind="grant", rid=rid, blocks=x, matched=matched, layer=layer))
        self.state(rid, "reserved", blocks=x, matched=matched)
        self.elapsed(rid, start, "reserve")
        return True

    def claim_staging(self, job, missing):
        """Keep CPU placement and the GPU guard independent of wire savings."""
        req, kv = job["req"], self.kv
        enabled = self.cfg.reuse_staged_prefix and self.cfg.variant in ("B", "C", "D")
        prefix = kv.pin_stage_prefix(req) if enabled else ()
        try:
            count = missing - len(prefix)
            if count:
                if self.cfg.retain_warm_pages:
                    buffers = kv.claim_stage(count)
                    if buffers is None:
                        return False
                    job.update(stage_buffers=buffers, stage_base=len(req.block_ids)+len(prefix))
                elif not kv.claim_host(count):
                    return False
            # cpu_pages is the entire pending promotion. Only the wire
            # suffix borrows new host buffers. A full hit still waits for
            # final and promotion, including when no chunks cross the wire.
            job["cpu_pages"] = missing
            if prefix:
                job["stage_prefix"] = prefix
            if count:
                self.event("stage_pages", req.request_id, delta=count)
            return True
        finally:
            if prefix and "stage_prefix" not in job:
                kv.release_stage_prefix(prefix)

    def defer(self, job):
        if job["req"].block_ids:
            self.kv.abort_lookup(job["req"])
            job["hit"] = None
        elif job["hit"] == (0, 0):
            job["miss_epoch"] = self.kv.admission_epoch
        return False

    def release_provisional(self):
        # An in-progress L2 hit has internal pins before req.block_ids is
        # visible. Foreground growth/resume must never wait for those pins.
        if self.waiting:
            head = self.jobs[self.waiting[0]]
            self.kv.abort_lookup(head["req"])
            head["hit"] = None
            head.pop("refused_at", None)
            head.pop("guard_refusal", None)
            head.pop("miss_epoch", None)

    def message(self, m):
        kind, wire = m["kind"], m.get("rid")
        rid = self.rebuilding.get(wire, wire)
        if kind == "reserve":
            self.request(m)
        elif kind == "rebuild_failed" and wire in self.rebuilding:
            self.fail(rid, m["error"])
        elif kind == "chunk":
            n = m["shape"][2]
            if (m["geometry"] != self.geometry or m["model"] != self.cfg.model
                    or m["shape"] != [self.geometry[0], 2, n, *self.geometry[2:]]
                    or not 0 < n <= ceil(self.cfg.max_model_len/self.block)):
                raise ValueError("Incompatible KV layout/model")
            # Drain even cancelled transfers to keep the ordered NCCL wire in sync.
            self.channel.submit({"meta": m})
        elif kind == "final" and rid in self.jobs:
            job = self.jobs[rid]
            if job["wire"] == wire and not job["retiring"]:
                job["final"] = m
                self.maybe_commit(job)
        elif kind == "cancel" and rid in self.jobs:
            self.remove(rid)
            self.state(rid, "cancelled")

    @staticmethod
    def stage_out(job, pos, payload):
        buffers = job.get("stage_buffers")
        if buffers is None:
            host = torch.empty_like(payload, device="cpu", pin_memory=True)
            host.copy_(payload, non_blocking=True)
            return host
        # Divide the contiguous wire bytes, not the logical page dimension.
        # That dimension is strided across layers. No transposition or per-layer
        # copies are needed if promotion reconstructs the exact same wire order.
        n = payload.shape[2]
        begin = pos - job["stage_base"]
        if not 0 <= begin <= len(buffers) - n:
            raise ValueError("Staging chunk outside reserved suffix")
        pages = buffers[begin:begin+n]
        slices = payload.reshape(n, *pages[0].shape).unbind()
        for host, segment in zip(pages, slices):
            host.copy_(segment, non_blocking=True)
        return pages

    def stage_in(self, host):
        if torch.is_tensor(host):
            return host.to(self.device, non_blocking=True)
        wire = torch.empty((len(host), *host[0].shape), dtype=host[0].dtype, device=self.device)
        for segment, page in zip(wire.unbind(), host):
            segment.copy_(page, non_blocking=True)
        layers, kv, *shape = host[0].shape
        return wire.view(layers, kv, len(host), *shape)

    @torch.inference_mode()
    def receive_chunk(self, message):
        meta, payload = message["meta"], message.pop("payload")
        wire = meta["rid"]
        rid = self.rebuilding.get(wire, wire)
        job = self.jobs.get(rid)
        if not job or job["retiring"] or job["wire"] != wire:
            return
        start, length = meta["start"], meta["valid_tokens"]
        if (job["phase"] != "receiving" or meta["seq"] != job["scheduled_chunks"]
                or start != job["scheduled_tokens"] or start % self.block or length <= 0
                or start + length > job["wire_target"] or payload.shape[2] != ceil(length/self.block)):
            raise ValueError("Invalid chunk boundary or duplicate KV")
        pos = start // self.block
        begin = time.monotonic()
        with torch.cuda.stream(self.import_stream):
            if job["cpu_pages"]:
                job["staging"].append((pos, self.stage_out(job, pos, payload)))
            else:
                self.unpack(job["req"], pos, payload)
            ready = self.import_stream.record_event()
        job["scheduled_tokens"] += length
        job["scheduled_chunks"] += 1
        job["pending_imports"] += 1
        self.imports.append((ready, job, meta, payload, begin, time.monotonic()))

    def unpack(self, req, pos, payload):
        pages = req.block_ids[pos:pos+payload.shape[2]]
        if self.page_copier:
            self.page_copier.unpack(pages, payload)
        else:
            unpack_pages(self.caches, pages, payload)

    def poll_imports(self):
        while self.imports and self.imports[0][0].query():
            ready, job, meta, payload, begin, submitted = self.imports.popleft()
            rid = job["req"].request_id
            job["pending_imports"] -= 1
            if job["retiring"]:
                self.reap(rid)
                continue
            if not job["received_chunks"] and job["wire"] == rid:
                self.state(rid, "first_kv")
            job["received_tokens"] += meta["valid_tokens"]
            job["received_chunks"] += 1
            job["ready_event"] = ready
            if job["cpu_pages"]:
                self.event("stage_copy", rid, direction="L1->L2", bytes=payload.numel()*payload.element_size(),
                           submit_ms=1000*(submitted-begin),
                           elapsed_ms=1000*(time.monotonic()-begin))
            self.state(rid, "received_chunk", chunk_seq=meta["seq"], received_tokens=job["received_tokens"])
            self.outgoing.put(dict(kind="chunk_ack", rid=meta["rid"], seq=meta["seq"]))
            self.maybe_commit(job)

    def maybe_commit(self, job):
        if (job["phase"] != "receiving" or job["retiring"] or job["final"] is None
                or job["received_tokens"] != job["wire_target"] or job["pending_imports"]
                or job["received_chunks"] != job["final"]["chunks"]):
            return
        req = job["req"]
        rid = req.request_id
        if job["cpu_pages"]:
            job["phase"] = "staged"
            self.staged.append(rid)
            self.state(rid, "wait_promote")
            return
        if job["ready_event"] is None:
            job["ready_event"] = self.import_stream.record_event()
        job["phase"] = "active"
        self.outgoing.put(dict(kind="commit_ack", rid=job["wire"]))
        if job["wire"] != rid:
            self.rebuilding.pop(job["wire"])
            job["wire"] = rid
            self.restored(job, "prefill")
            return
        req.num_computed_tokens = req.prompt_len
        job["committed"] = True
        if self.profile:
            self.profile.mark_commit(rid)
        self.state(rid, "commit")
        self.decoding.append(rid)
        self.emit(job, job["final"]["first_token"])

    @torch.inference_mode()
    def promote(self, job):
        req, kv = job["req"], self.kv
        rid = req.request_id
        count = job["target"] - len(req.block_ids)
        if kv.available - self.cfg.efloor_blocks <= count or not kv.ensure(req, job["target"]):
            return False
        self.occupancy(job, count, "promotion")
        job["phase"] = "promoting"
        job["copy_start"] = time.monotonic()
        with torch.cuda.stream(self.import_stream):
            prefix = job.get("stage_prefix")
            if prefix:
                # These are whole history pages, not slices of a wire
                # tensor. Put them after the original resident prefix.
                # target can include headroom beyond the prompt.
                start = ceil(req.prompt_len / self.block) - job["cpu_pages"]
                self.transfers.restore_prefix(req.block_ids[start:start+len(prefix)], prefix,
                                              stream=self.import_stream)
            for pos, host in job["staging"]:
                self.unpack(req, pos, self.stage_in(host))
            job["pending_copy"] = self.import_stream.record_event()
        job["stage_submit_ms"] = 1000*(time.monotonic()-job["copy_start"])
        return True

    def free_stage(self, job):
        if job["cpu_pages"]:
            prefix = job.pop("stage_prefix", ())
            count = job["cpu_pages"] - len(prefix)
            if prefix:
                self.kv.release_stage_prefix(prefix)
            if count:
                self.event("stage_pages", job["req"].request_id, delta=-count)
            job["staging"].clear()
            if "stage_buffers" in job:
                self.kv.release_stage(job.pop("stage_buffers"))
            elif count:
                self.kv.release_host(count)
            job["cpu_pages"] = 0

    def stall(self, action, rid):
        event = getattr(self.stalls, action)(rid, time.monotonic())
        if event:
            self.event("stall", rid, **event)

    def emit(self, job, token):
        req = job["req"]
        first = req.num_tokens == req.prompt_len
        if first or not req.num_computed_tokens % self.block:
            self.kv.publish(req, req.num_computed_tokens)
        if not first:
            self.stall("progress", req.request_id)
        super().emit(job, token)

    def reap(self, rid):
        job = self.jobs.get(rid)
        if (not job or not job["retiring"] or job["pending_imports"] or job["pending_copy"]
                or job["phase"] == "saving" or any(s.req.request_id == rid for s in self.inflight)):
            return
        for q in (self.waiting, self.staged, self.retracted):
            if rid in q:
                q.remove(rid)
        if job["wire"] != rid:
            self.rebuilding.pop(job["wire"], None)
            self.outgoing.put(dict(kind="failed", rid=job["wire"], error="cancelled"))
        self.stall("finish", rid)
        self.free_stage(job)
        self.drop_snapshot(job)
        self.occupancy(job, 0, "retire")
        self.release(rid)


    def preempt(self, deficit, needs):
        kv, cfg = self.kv, self.cfg
        protected = self.stalls.protected(time.monotonic())
        active, state = [], {}
        for rid in self.decoding:
            req = self.jobs[rid]["req"]
            for i, page in enumerate(req.block_ids):
                state[page] = PageState(kv.ref_cnt[page], kv.backed(page)
                                        or i*self.block >= req.num_computed_tokens, kv.busy(page))
            generated = req.num_tokens - req.prompt_len
            remaining = max(0, req.params.max_tokens - generated) if cfg.recovery_wait_weight else None
            active.append(Active(rid, generated, req.prompt_len, req.block_ids,
                                 needs.get(rid, 0), rid in protected, remaining=remaining))
        plan = choose_victims(active, state, deficit, joint=cfg.variant in ("C", "D"),
                              G=cfg.cost_reference, lam=cfg.cost_weight, t_step=self.t_step,
                              t_out=self.t_out, budget_ms=cfg.decision_budget_ms,
                              wait_weight=cfg.recovery_wait_weight)
        if not plan.victims:
            return False
        self.decision_id += 1
        self.event("preempt_plan", decision_id=self.decision_id, **plan.metrics())
        t0 = time.monotonic()
        # Snapshot only pages with valid KV whose last live owner is going
        # away. An outside owner can keep a prefix resident. Relock or rebuild
        # it from actual tokens on resume, never trust an old physical ID.
        copies = {}
        for rid in plan.victims:
            job = self.jobs[rid]
            req = job["req"]
            self.decoding.remove(rid)
            self.stall("pause", rid)
            job["phase"] = "saving"
            for page in req.block_ids[:ceil(req.num_computed_tokens / self.block)]:
                if page not in copies:
                    handle = kv.retain_host(page)
                    owned = False
                    if handle is None and page in plan.release and kv.claim_host(1):
                        handle = self.transfers.host_page()
                        self.transfers.copy(page, handle, to_host=True)
                        owned = True
                    copies[page] = dict(handle=handle, owned=owned, refs=0)
                entry = copies[page]
                entry["refs"] += 1
                job["snapshot"].append(entry)
        written = sum(int(c["owned"]) for c in copies.values())
        self.decision = (plan, self.transfers.stream.record_event(), written, t0)
        return True

    def finish_preempt(self):
        plan, fence, written, start = self.decision
        if not fence.query():
            return
        before = self.kv.num_free
        rebuild = []
        for rid in plan.victims:
            job = self.jobs[rid]
            req = job["req"]
            self.kv.free_request(req, discard=True)
            job["phase"] = "paused"
            self.retracted.append(rid)
            if any(p["handle"] is None for p in job["snapshot"]):
                rebuild.append(rid)
        elapsed = 1000*(time.monotonic()-start)
        if written:
            self.t_out = .9*self.t_out + .1*elapsed/written
        self.event("preempt_done", decision_id=self.decision_id, victims=list(plan.victims),
                   release_pages=self.kv.num_free-before, writeback_pages=written,
                   bytes=written*self.page_bytes, elapsed_ms=elapsed, recompute=rebuild)
        self.decision = None
        for rid in plan.victims:
            self.reap(rid)

    def drop_snapshot(self, job):
        for p in job["snapshot"]:
            p["refs"] -= 1
            if not p["refs"]:
                if p["owned"]:
                    self.kv.release_host(1)
                elif p["handle"] is not None:
                    self.kv.drop_host(p["handle"])
        job["snapshot"].clear()

    def recover(self, rid):
        kv, job = self.kv, self.jobs[rid]
        req = job["req"]
        target = ceil((req.num_computed_tokens + 1) / self.block)
        if target > kv.total:
            self.fail(rid, "context_too_large")
            return

        def still_short(need):
            return (kv.available == kv.num_free < need and not kv.pending
                    and not self.inflight and not self.imports and not self.decision
                    and not any(j["pending_copy"] is not None or j["phase"] == "receiving"
                                for j in self.jobs.values()))

        # admit() still chooses the recovery head on every step. A failed
        # relock touched no LRU timestamps. Reuse only its page count, never
        # the old physical IDs, while the shared prefix is still pinned.
        refused = job.get("restore_refusal")
        if refused is not None:
            epoch, cursor, need = refused
            if epoch == kv.admission_epoch and cursor == req.num_computed_tokens and still_short(need):
                self.deferred_restore = (rid, need)
                job["restore_retries_skipped"] = job.get("restore_retries_skipped", 0) + 1
                return
            del job["restore_refusal"]
        locked = kv.relock(req, req.num_computed_tokens)
        if not kv.ensure(req, target):
            need = target - locked
            self.deferred_restore = (rid, need)
            kv.free_request(req, discard=False)
            # Releasing the provisional pins changes the epoch and may expose
            # idle pages. Capture the proof only after those releases.
            if locked and self.cfg.variant in ("B", "C1", "C", "D") and still_short(need):
                job["restore_refusal"] = (kv.admission_epoch, req.num_computed_tokens, need)
            return
        job["copy_start"] = time.monotonic()
        missing = job["snapshot"][locked:]
        job["recovery_tokens"] = req.num_computed_tokens - locked*self.block
        if any(p["handle"] is None for p in missing):
            # Recompute ONLY this request's real, already-consumed history. The
            # last sampled token remains the pending input to its next step.
            self.drop_snapshot(job)
            self.recovery_id += 1
            wire = f"rebuild:{rid}:{self.recovery_id}"
            self.rebuilding[wire] = rid
            job["wire"] = wire
            self.init_wire(job, locked*self.block, req.num_computed_tokens, "gpu")
            self.outgoing.put(dict(kind="rebuild", rid=wire, matched=locked*self.block,
                                   ids=req.token_ids[:req.num_computed_tokens], deadline=job["deadline"],
                                   params=dict(max_tokens=1, temperature=0, ignore_eos=True)))
            return
        for i, p in enumerate(missing, start=locked):
            page = req.block_ids[i]
            if p["owned"]:
                self.transfers.copy(page, p["handle"], to_host=False, stream=self.import_stream)
            else:
                kv.read_host(p["handle"], page, self.import_stream)
        job["phase"] = "restoring"
        job["pending_copy"] = self.import_stream.record_event()

    def restored(self, job, source):
        req = job["req"]
        rid = req.request_id
        self.drop_snapshot(job)
        self.kv.publish(req, req.num_computed_tokens)
        self.retracted.remove(rid)
        if job["expanding"]:
            job["expanding"] = False
            self.state(rid, "expanded", blocks=1, recovery=True)
        job.update(phase="active", needs_import_wait=True)
        self.event("recover", rid, source=source, tokens=job["recovery_tokens"],
                   bytes=ceil(job["recovery_tokens"]/self.block)*self.page_bytes,
                   restore_retries_skipped=job.get("restore_retries_skipped", 0),
                   elapsed_ms=1000*(time.monotonic()-job["copy_start"]))
        self.stall("resume", rid)
        self.decoding.insert(0, rid)

    def copies(self, now):
        for rid, job in list(self.jobs.items()):
            if now >= job["deadline"] and not job["retiring"]:
                self.fail(rid, "request_timeout")
            fence = job["pending_copy"]
            if fence is None or not fence.query():
                continue
            job.update(pending_copy=None, ready_event=fence)
            if job["retiring"]:
                self.reap(rid)
            elif job["phase"] == "restoring":
                self.restored(job, "host")
            else:
                self.event("stage_copy", rid, direction="L2->L1", bytes=job["cpu_pages"]*self.page_bytes,
                           submit_ms=job.pop("stage_submit_ms"),
                           elapsed_ms=1000*(time.monotonic()-job["copy_start"]))
                self.free_stage(job)
                self.state(rid, "promoted")
                job["phase"] = "receiving"
                self.maybe_commit(job)

    def expand(self):
        kv = self.kv
        needs = {}
        for rid in list(self.decoding)[:self.cfg.max_num_seqs]:
            job = self.jobs[rid]
            req = job["req"]
            if req.num_computed_tokens == len(req.block_ids)*self.block:
                if len(req.block_ids) == kv.total:
                    self.fail(rid, "context_too_large")
                    continue
                needs[rid] = 1
                if not job["expanding"]:
                    self.state(rid, "wait_expand")
                    job["expanding"] = True
        if not needs:
            return True
        if kv.num_free < len(needs):
            self.release_provisional()
        if not kv.reclaim(len(needs)):
            if kv.evicting:
                return False
            if self.preempt(len(needs)-kv.num_free, needs):
                return False
        for rid in needs:
            req = self.jobs[rid]["req"]
            if not kv.ensure(req, len(req.block_ids)+1):
                return False
            self.jobs[rid]["expanding"] = False
            self.state(rid, "expanded", blocks=1)
        return True

    def admit(self, now):
        self.deferred_restore = None
        if self.retracted or self.staged:
            self.release_provisional()
        if self.retracted:
            rid = min(self.retracted, key=lambda r: self.stalls.priority(r, now))
            if self.jobs[rid]["phase"] == "paused":
                self.recover(rid)
            return
        while self.staged:
            rid = self.staged[0]
            if not self.promote(self.jobs[rid]):
                return
            self.staged.popleft()
        while self.waiting:
            if any(j["cpu_pages"] and j["req"].block_ids and
                   j["phase"] == "receiving" for j in self.jobs.values()):
                break
            rid = self.waiting[0]
            if not self.reserve(self.jobs[rid]):
                break
            if self.waiting and self.waiting[0] == rid:
                self.waiting.popleft()

    def prefetch_reserved(self):
        """Budget for speculative reads only. Never pin or change admission."""
        floor = self.cfg.efloor_blocks
        if not self.cfg.prefetch_guard:
            return floor
        if self.retracted:
            # A copy/rebuild already in progress owns its full destination.
            if self.deferred_restore:
                rid, need = self.deferred_restore
                if rid in self.retracted and self.jobs[rid]["phase"] == "paused":
                    return floor + need
            return floor
        if self.staged:
            job = self.jobs[self.staged[0]]
            return floor + max(0, job["target"] - len(job["req"].block_ids))
        return floor

    def take_decode_batch(self, result):
        if self.overlap is not None:
            return self.overlap.complete(self, result)
        return super().take_decode_batch(result)

    def enter_decode(self, rid, events):
        job = self.jobs[rid]
        if job["needs_import_wait"]:
            events.append(job["ready_event"])
            job["needs_import_wait"] = False
        if not job["entered"]:
            self.state(rid, "first_decode")
            self.occupancy(job, 0, "first_decode")
            job["entered"] = True

    def prefetch_waiting(self):
        if self.waiting:
            self.kv.prefetch([self.jobs[r]["req"] for r in islice(self.waiting, self.cfg.prefetch_k)],
                             self.cfg.prefetch_k, reserved=self.prefetch_reserved())

    def submit(self):
        if self.overlap is not None:
            return self.overlap.submit(self)
        batch, events = [], []
        for rid in self.decoding:
            job = self.jobs[rid]
            req = job["req"]
            if req.num_computed_tokens >= len(req.block_ids)*self.block:
                continue
            self.enter_decode(rid, events)
            batch.append(ScheduledRequest(req, req.num_computed_tokens, 1))
            if len(batch) == min(self.cfg.max_num_seqs, self.cfg.max_batched_tokens):
                break
        if batch:
            self.inflight = batch
            self.event("decode_batch", batch=len(batch), rids=[item.req.request_id for item in batch])
            self.forward_start = time.monotonic()
            self.executor.submit(batch, dict(decoding=len(self.decoding), not_selected=len(self.decoding)-len(batch),
                wait_reserve=len(self.waiting), wait_expand=0, free_kv_blocks=self.kv.num_free), events)
            self.prefetch_waiting()

    def control_loop(self):
        self.event("ready", transport=self.cfg.transport, geometry=self.geometry)
        while not self.executor.stopping.is_set():
            self.wakeup.clear()
            if self.inbox.error:
                raise RuntimeError(self.inbox.error)
            for m in drain(self.commands):
                if m["kind"] == "stop":
                    return
                if m["kind"] == "reset":
                    self.reset(m)
            self.kv.poll()
            for m in drain(self.incoming):
                self.message(m)
            self.poll_imports()
            for m in drain(self.completed, limit=max(0, 2-len(self.imports))):
                if m["kind"] == "transport_error":
                    raise RuntimeError(m["error"])
                self.receive_chunk(m)
            self.poll_imports()
            self.poll_decode()
            now = time.monotonic()
            if not self.inflight and self.forward_start is not None:
                self.t_step = .9*self.t_step + .1*1000*(now-self.forward_start)
                self.forward_start = None
            self.copies(now)
            if self.decision:
                self.finish_preempt()
            if not self.decision:
                if self.inflight:
                    if not self.retracted:
                        self.admit(now)
                        if self.overlap is not None:
                            self.submit()
                else:
                    if self.expand():
                        self.admit(now)
                    if not self.decision:
                        self.submit()
            self.metrics(wait_reserve=len(self.waiting), wait_promote=len(self.staged),
                         wait_expand=sum(j["expanding"] for j in self.jobs.values()),
                         retracted=len(self.retracted), decoding=len(self.decoding),
                         forward_inflight=len(self.inflight), pending_imports=len(self.imports),
                         **(self.overlap.metrics() if self.overlap is not None else {}))
            poll = (self.imports or self.decode_result is not None or self.kv.pending or self.decision
                    or any(j["pending_copy"] for j in self.jobs.values()))
            self.wakeup.wait(.0005 if poll else .01)

