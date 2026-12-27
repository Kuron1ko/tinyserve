"""One-step lookahead for V2 greedy decode, owned by the D controller."""
from collections import deque
import time

from serve import ScheduledRequest


class OverlapSchedule:
    def __init__(self):
        self.pending = deque()
        self.batches = self.lookahead = self.future_rows = 0
        self.discarded = self.serial_fallbacks = 0
        self.step_start = None

    def metrics(self):
        return dict(overlap_batches=self.batches, overlap_lookahead_batches=self.lookahead,
                    overlap_future_rows=self.future_rows, overlap_discarded_rows=self.discarded,
                    overlap_serial_batches=self.serial_fallbacks, overlap_depth=len(self.pending))

    def submit(self, worker):
        # Only after the executor publishes the preceding launch can we refer
        # to its result tensor. It has also vacated both single-slot queues.
        previous = None
        if self.pending:
            if len(self.pending) == 2 or worker.decode_result is None or worker.retracted:
                return
            previous = worker.decode_result["device_tokens"]
            if previous is None:  # stochastic sampling uses the serial runner
                return
        cfg = worker.cfg
        slots = {s.req.request_id: i for i, s in enumerate(worker.inflight)}
        batch, sources = [], []
        greedy = True
        for rid in worker.decoding:
            req = worker.jobs[rid]["req"]
            row = slots.get(rid)
            start = req.num_computed_tokens
            if row is not None:
                # The preceding result counts towards both length limits but
                # must not advance the public cursor until its event is ready.
                if (req.num_tokens + 1 >= cfg.max_model_len or
                        req.num_tokens - req.prompt_len + 1 >= req.params.max_tokens):
                    continue
                start += 1
            if start >= len(req.block_ids) * worker.block:
                if self.pending:
                    return  # drain before expand/preempt can change mappings
                continue
            greedy &= req.params.temperature == 0
            if self.pending and not greedy:
                return
            sources.append(-row - 1 if row is not None else req.token_ids[start])
            batch.append(ScheduledRequest(req, start, 1))
            if len(batch) == min(cfg.max_num_seqs, cfg.max_batched_tokens):
                break
        if not batch:
            return

        events = []
        for s in batch:
            worker.enter_decode(s.req.request_id, events)
        self.batches += 1
        self.serial_fallbacks += int(not greedy)
        futures = sum(src < 0 for src in sources)
        self.future_rows += futures
        self.lookahead += int(bool(self.pending))
        worker.event("decode_batch", batch=len(batch), rids=[s.req.request_id for s in batch],
                     batch_id=self.batches, lookahead=bool(self.pending), future_rows=futures)
        if not self.pending:
            self.step_start = time.monotonic()
        self.pending.append((self.batches, batch))
        # Keep both batches visible to reap(), even on timeout/cancel/EOS.
        worker.inflight = worker.inflight + batch
        worker.executor.submit(batch, {}, events, overlap_ids=tuple(sources) if greedy else None,
                               previous_tokens=previous if futures else None)
        worker.prefetch_waiting()

    def complete(self, worker, result):
        batch_id, batch = self.pending.popleft()
        if result["device_tokens"] is not None:
            # The event recorded after async D2H was just observed complete.
            result["tokens"] = result["tokens"].tolist()
        worker.inflight = worker.inflight[len(batch):]
        self.discarded += sum(worker.jobs[s.req.request_id]["retiring"] for s in batch)
        now = time.monotonic()
        # Estimate the completion cadence, not the sum of overlapping latencies.
        worker.t_step = .9 * worker.t_step + .1 * 1000 * (now - self.step_start)
        self.step_start = now if self.pending else None
        if self.pending:
            # Its launch callback may already have fired while polling batch N.
            worker.wakeup.set()
        return batch, {"batch_id": batch_id}
