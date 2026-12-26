"""CPU-only scheduling policies. No model or transport dependencies.

The default policy alternates between short and long requests. FIFO keeps
arrival order across forwards. Adaptive uses the mixed order with a smaller
long slice when both queues have work. FIFO slack admits one short request
beside the head when its nominal number of remaining forwards stays the same.
Each request contributes at most one
slice per forward, and a sole pending request may use the full token budget.
"""
from collections import deque
from dataclasses import dataclass
from typing import Callable

from .adaptive import AdaptivePrefillStats, slice_tokens
from .config import COST_POLICIES, PREFILL_POLICIES
from .fifo_cost import PrefillCostGate, PrefillWaitCostGate


SLACK_POLICIES = ("fifo_slack", *COST_POLICIES)
FIFO_POLICIES = ("fifo", *SLACK_POLICIES)


@dataclass
class PrefillJob:
    request_id: str
    prompt_tokens: int
    computed_tokens: int = 0

    @property
    def remaining(self):
        return self.prompt_tokens - self.computed_tokens


@dataclass(frozen=True)
class Slice:
    request_id: str
    start: int
    count: int


class PrefillPolicy:
    def __init__(self, chunk_tokens, max_tokens, block_size=256,
                 active_limit=4, max_seqs=16, long_compute_chunk_tokens=0, policy="mixed",
                 cost_model=None, cost_max_extra_ms=0.0):
        if chunk_tokens % block_size or max_tokens % block_size or not 0 < chunk_tokens <= max_tokens:
            raise ValueError("Chunk and batch budgets must be whole pages")
        self.chunk, self.budget, self.block = chunk_tokens, max_tokens, block_size
        if not 0 <= long_compute_chunk_tokens <= max_tokens or long_compute_chunk_tokens % block_size:
            raise ValueError("Long compute chunks must fit the batch budget in whole pages")
        self.long_compute_chunk = long_compute_chunk_tokens or chunk_tokens
        if policy not in PREFILL_POLICIES:
            raise ValueError("Unknown prefill policy")
        self.policy = policy
        self.adaptive_stats = AdaptivePrefillStats() if policy == "adaptive" else None
        self.cost_gate = PrefillCostGate(cost_model, cost_max_extra_ms) if policy == "fifo_cost" else None
        if policy == "fifo_wait_cost":
            self.cost_gate = PrefillWaitCostGate(cost_model)
        self.slack_bypasses = 0
        self.slack_short_tokens = 0
        self.active_limit, self.max_seqs = active_limit, max_seqs
        self.jobs: dict[str, PrefillJob] = {}
        self.short = deque()
        self.active = deque()
        self.waiting = deque()
        self.fifo = deque()
        self.prefer = "short"

    def add(self, job):
        if job.request_id in self.jobs or not 0 <= job.computed_tokens < job.prompt_tokens:
            raise ValueError("Duplicate request or invalid prefill progress")
        self.jobs[job.request_id] = job
        if self.policy in FIFO_POLICIES:
            self.fifo.append(job.request_id)
            return
        (self.short if job.prompt_tokens <= self.chunk else self.waiting).append(job.request_id)
        self._promote()

    def remove(self, rid):
        self.jobs.pop(rid, None)
        for q in (self.short, self.active, self.waiting, self.fifo):
            if rid in q:
                q.remove(rid)
        self._promote()

    def _promote(self):
        while self.waiting and len(self.active) < self.active_limit:
            rid = self.waiting.popleft()
            # Preserve original long-request FIFO admission even for cache hits.
            # Once promoted, an already-short remainder joins the short tail.
            (self.short if self.jobs[rid].remaining <= self.chunk else self.active).append(rid)

    def _take_slice(self, job, budget, limit, allocate):
        count = slice_tokens(job.remaining, limit, budget, self.block)
        if count == 0:
            return None
        if not allocate(job.request_id, count):
            # An enlarged slice can need more pages than are currently free.
            if count <= self.chunk or not allocate(job.request_id, self.chunk):
                return None
            count = self.chunk
        piece = Slice(job.request_id, job.computed_tokens, count)
        job.computed_tokens += count
        return piece

    def _schedule_fifo(self, budget, long_limit, allocate):
        plan = []
        while self.fifo and budget > 0 and len(plan) < self.max_seqs:
            job = self.jobs[self.fifo[0]]
            limit = long_limit if job.remaining > self.chunk else job.remaining
            piece = self._take_slice(job, budget, limit, allocate)
            if piece is None:
                break
            plan.append(piece)
            budget -= piece.count
            if job.remaining:
                # An unfinished head keeps its place for the next forward.
                break
            del self.jobs[self.fifo.popleft()]
        return plan

    def _try_fifo_slack(self, allocate):
        full = self.budget
        if self.max_seqs < 2 or self.long_compute_chunk != full or len(self.fifo) < 2:
            return None
        head = self.jobs[self.fifo[0]]
        if head.remaining <= full:
            return None
        short = next((self.jobs[rid] for rid in self.fifo
                      if self.jobs[rid].prompt_tokens <= self.chunk), None)
        if short is None:
            return None
        short_count = short.remaining
        head_count = (full - short_count) // self.block * self.block
        # With full-size future slices, strict FIFO would need this many
        # further forwards after using a whole budget in the current one.
        future_steps = (head.remaining - 1) // full
        if head_count == 0 or head.remaining - head_count > future_steps * full:
            return None
        if self.cost_gate and not self.cost_gate.allows(head, short, head_count, self):
            return None
        if not allocate(head.request_id, head_count):
            return None  # let the ordinary FIFO allocation/fallback rules run

        head_start = head.computed_tokens
        if not allocate(short.request_id, short_count):
            # allocate(rid, n) ensures room for n tokens from the original
            # position. It reuses the head pages already reserved above.
            if allocate(head.request_id, full):
                head_count = full
            head.computed_tokens += head_count
            return [Slice(head.request_id, head_start, head_count)]

        head.computed_tokens += head_count
        short_piece = Slice(short.request_id, short.computed_tokens, short_count)
        short.computed_tokens += short_count
        self.fifo.remove(short.request_id)
        del self.jobs[short.request_id]
        self.slack_bypasses += 1
        self.slack_short_tokens += short_count
        return [Slice(head.request_id, head_start, head_count), short_piece]

    def policy_metrics(self):
        if self.policy in SLACK_POLICIES:
            metrics = {"fifo_slack_bypasses": self.slack_bypasses,
                       "fifo_slack_short_tokens": self.slack_short_tokens}
            if self.cost_gate:
                metrics.update(self.cost_gate.metrics())
                metrics[f"{self.policy}_allocation_fallbacks"] = self.cost_gate.allowed - self.slack_bypasses
                if self.policy == "fifo_wait_cost":
                    metrics["fifo_wait_cost_bypasses"] = self.slack_bypasses
            return metrics
        return self.adaptive_stats.metrics() if self.adaptive_stats else {}

    def schedule(self, allocate: Callable[[str, int], bool] = lambda rid, n: True):
        budget, plan, visited = self.budget, [], set()
        # Decide once at entry, counting short, active, and waiting jobs. Finishing
        # another request while packing this batch must not enlarge a competing
        # request's slice. Requests already computing/awaiting KV commit elsewhere
        # are not unfinished prefill jobs in this scheduler.
        long_limit = self.budget if len(self.jobs) == 1 else self.long_compute_chunk
        if self.policy in SLACK_POLICIES:
            slack_plan = self._try_fifo_slack(allocate)
            if slack_plan is not None:
                return slack_plan
        if self.policy in FIFO_POLICIES:
            return self._schedule_fifo(budget, long_limit, allocate)
        regular_long_limit = long_limit
        contended = bool(self.short and self.active)
        if self.adaptive_stats and contended:
            long_limit = min(long_limit, self.chunk)
        limited_slices = withheld_tokens = 0
        while budget > 0 and len(plan) < self.max_seqs:
            picked = False
            for name in (self.prefer, "long" if self.prefer == "short" else "short"):
                q = self.short if name == "short" else self.active
                if not q:
                    continue
                rid = q[0]
                if rid in visited:
                    # An active queue is round-robin, but never compute a request
                    # twice in one forward. Short requests preserve strict FCFS.
                    if name == "long":
                        candidates = [r for r in q if r not in visited]
                        if not candidates:
                            continue
                        while q[0] in visited:
                            q.rotate(-1)
                        rid = q[0]
                    else:
                        continue
                job = self.jobs[rid]
                limit = long_limit if name == "long" else job.remaining
                piece = self._take_slice(job, budget, limit, allocate)
                if piece is None:
                    continue
                if name == "long" and long_limit < regular_long_limit:
                    # At or below the base chunk there is no smaller allocation
                    # retry. The difference measures only the adaptive cap.
                    before = job.remaining + piece.count
                    delta = slice_tokens(before, regular_long_limit, budget, self.block) - piece.count
                    if delta > 0:
                        limited_slices += 1
                        withheld_tokens += delta
                plan.append(piece)
                budget -= piece.count
                visited.add(rid)
                self.prefer = "long" if name == "short" else "short"
                if job.remaining == 0:
                    q.popleft()
                    del self.jobs[rid]
                elif name == "long":
                    q.popleft()
                    if job.remaining <= self.chunk:
                        self.short.append(rid)
                    else:
                        q.append(rid)
                self._promote()
                picked = True
                break
            if not picked:
                break
        if self.adaptive_stats and plan:
            self.adaptive_stats.record(contended, limited_slices, withheld_tokens)
        return plan


@dataclass
class Reservation:
    request_id: str
    needed: int
    arrived: float
    allocated: int = 0


@dataclass
class Expansion:
    request_id: str
    arrived: float
    blocks: int = 1


@dataclass(frozen=True)
class MemoryEvent:
    kind: str
    request_id: str
    blocks: int = 0


class DecodeMemoryPolicy:
    """Atomic page accounting; the worker applies emitted events in order.

New reservations use strict F > R + efloor, measured BEFORE reservation.
Expansion can consume efloor. Equal-size expansions use arrival order.
The failure deadline is independent of the priority/aging threshold.
"""
    def __init__(self, total_blocks, efloor_blocks=2, block_size=256,
                 priority_after_s=.1, timeout_s=5):
        self.total = self.free = total_blocks
        self.floor, self.block = efloor_blocks, block_size
        self.priority_after, self.timeout = priority_after_s, timeout_s
        self.requests: dict[str, Reservation] = {}
        self.wait_reserve = deque()
        self.wait_expand: dict[str, Expansion] = {}

    def reserve(self, rid, prompt_tokens, headroom_tokens, now):
        if rid in self.requests:
            return  # duplicate IPC requests must not reserve memory twice
        pages = (prompt_tokens + headroom_tokens + self.block - 1) // self.block
        self.requests[rid] = Reservation(rid, pages, now)
        self.wait_reserve.append(rid)

    def expand(self, rid, now):
        if rid not in self.requests or not self.requests[rid].allocated:
            raise ValueError("Cannot expand an unreserved request")
        self.wait_expand.setdefault(rid, Expansion(rid, now))

    def release(self, rid):
        req = self.requests.pop(rid, None)
        if req:
            self.free += req.allocated
        self.wait_expand.pop(rid, None)
        if rid in self.wait_reserve:
            self.wait_reserve.remove(rid)

    def service(self, now):
        events = []
        for rid, item in list(self.wait_expand.items()):
            if now - item.arrived >= self.timeout:
                self.release(rid)
                events.append(MemoryEvent("expand_timeout", rid))
        # Priority aging and shortest allocation both reduce to FIFO for this
        # version's single-page expansions. Keep the full rule for extension.
        while self.wait_expand:
            fit = [e for e in self.wait_expand.values() if e.blocks <= self.free]
            if not fit:
                break
            overdue = [e for e in fit if now - e.arrived >= self.priority_after]
            item = min(overdue, key=lambda e: e.arrived) if overdue else min(fit, key=lambda e: (e.blocks, e.arrived))
            self.free -= item.blocks
            self.requests[item.request_id].allocated += item.blocks
            del self.wait_expand[item.request_id]
            events.append(MemoryEvent("expanded", item.request_id, item.blocks))
        while self.wait_reserve:
            rid = self.wait_reserve[0]
            req = self.requests[rid]
            if req.needed + self.floor >= self.total:
                self.release(rid)
                events.append(MemoryEvent("reservation_too_large", rid))
                continue
            if self.free <= req.needed + self.floor:
                break
            self.wait_reserve.popleft()
            self.free -= req.needed
            req.allocated = req.needed
            events.append(MemoryEvent("reserved", rid, req.needed))
        assert 0 <= self.free <= self.total
        return events


class Backpressure:
    def __init__(self, high_bytes, resume_bytes):
        self.high, self.low, self.paused = high_bytes, resume_bytes, False

    def update(self, pending_bytes):
        if pending_bytes > self.high:
            self.paused = True
        elif pending_bytes <= self.low:
            self.paused = False
        return self.paused
