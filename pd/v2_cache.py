"""Worker-local, page-granularity Radix tree for V2 Prefill and Decode.

Like SGLang's HiCache, a lookup takes references before admitting work and
a copy's destination becomes visible only on completion. Every branch is
addressed by the actual token tuple. Chained digests identify replicas to the
directory, never authorize a hit. A request's partial tail stays private.

All metadata is owned by the worker loop. Call poll() between scheduling
iterations. Never wait on a transfer in the scheduler.
"""
from __future__ import annotations

import hashlib
import math
import struct
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import islice

from .v2_storage import Done, HostBudget, PageTransfers, SubmittedCopy, Watermarks


@dataclass(eq=False)
class _Node:
    key: str
    parent: _Node | None = None
    tokens: tuple = ()
    children: dict = field(default_factory=dict)
    sessions: set = field(default_factory=set)
    used: float = 0.
    gpu: int = 0                 # 0 is the runner's reserved null block
    host: object | None = None
    moving: str = ""             # "in": GPU invalid, "out": CPU invalid
    pins: int = 0                # retained D snapshots and read-only staging prefixes
    replicas: dict = field(default_factory=dict)
    # Last proven identical L1/L2 pair: physical page, allocation generation,
    # and the host replica version. This is neither a lease nor a directory hit.
    copy_stamp: tuple[int, int, int] | None = None


@dataclass
class _Session:
    last: float | None = None
    intervals: int = 0
    mean: float = 0.
    m2: float = 0.
    previous: tuple = ()
    reused: int = 0
    computed: int = 0
    _k_inputs: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _k: float = field(default=0., init=False, repr=False, compare=False)

    def observe(self, now, keys):
        if self.last is not None:
            delta = max(0., now - self.last)
            self.intervals += 1
            diff = delta - self.mean
            self.mean += diff / self.intervals
            self.m2 += diff * (delta - self.mean)
            self.computed += len(self.previous)
            for current, old in zip(keys, self.previous):
                if current != old:
                    break
                self.reused += 1
        self.previous = ()
        self.last = now

    def score(self, now, epsilon, fallback):
        if not self.computed:
            return fallback
        if not self.reused:
            return math.inf
        age = max(0., now - self.last)
        # Only k is independent of the scoring clock and the current node.
        inputs = (self.mean, self.m2, self.intervals, epsilon)
        if self._k_inputs != inputs:
            variance = max(0., self.m2 / self.intervals)
            mean_sq = self.mean**2
            self._k = mean_sq / (mean_sq + variance + epsilon**2)
            self._k_inputs = inputs
        k = self._k
        return (epsilon + k * abs(self.mean - age) + (1 - k) * age) * self.computed / self.reused


@dataclass
class _ChunkRecheck:
    # No extra pins at lookup. The original node identity and publication
    # generation must both survive until the request actually needs the page.
    sources: dict[int, tuple[_Node, int]]
    prefix: list[tuple[int, int]]   # retained physical pages and generations
    active: bool = False           # lease.waiting holds the in-flight suffix


@dataclass
class _Lease:
    session: str = ""
    keys: list = field(default_factory=list)
    waiting: list | None = None
    levels: list = field(default_factory=list)
    published: int = 0
    scheduled: int = 0
    last_forward: object | None = None  # P only, also covers reads of a reused prefix
    lookup_limit: int | None = None    # whole pages allowed by an explicit lookup bound
    # An independently computed duplicate can outlive both published replicas.
    # Preserve the time of its own completed publication, not its later adoption.
    private_used: dict[int, float] | None = None
    recheck: _ChunkRecheck | None = None


@dataclass(eq=False)
class _HostPin:
    owner: object
    node: _Node
    reads: list = field(default_factory=list)


@dataclass(eq=False)
class _StagePin:
    node: _Node | None
    version: int

    @property
    def host(self):
        n = self.node
        if n is None or n.host is None or n.replicas.get(2) != self.version or n.moving == "out":
            raise ValueError("Inactive staging prefix pin")
        return n.host


class RadixKV:
    def __init__(self, caches, *, role, namespace, cpu_pages=0, gpu_pages=None,
                 gpu_high=.95, gpu_low=.8, cpu_high=.95, cpu_low=.8,
                 weighted=False, epsilon=1., emit=None, history=True,
                 ssd_high=.95, ssd_low=.8, clock=time.monotonic, page_copier=None,
                 reuse_lookup_keys=False, retain_warm_pages=False, reuse_evicted_pages=False,
                 history_batch_pages=1, l2_recency=False, l2_lru=False, prefill_history_progress=False,
                 history_scatter4=False, prefill_chunk_recheck=False):
        self.transfers = PageTransfers(caches, copier=page_copier, scatter4=history_scatter4)
        if history_scatter4 and (role != "D" or not history or history_batch_pages != 4
                                 or not self.transfers.scatter4):
            raise ValueError("history_scatter4 requires a D history pool with four-page Triton transfers")
        self.page_bytes = self.transfers.page_bytes
        first = self.transfers.caches[0]
        self.block_size = first.shape[2]
        self.total = first.shape[1] - 1 if gpu_pages is None else gpu_pages
        if not 0 < self.total < first.shape[1]:
            raise ValueError("GPU pages exclude page zero and must fit the physical cache")
        if role not in ("P", "D") or not namespace or epsilon <= 0:
            raise ValueError("Expected a P/D role, namespace and positive epsilon")
        if type(history_batch_pages) is not int or history_batch_pages < 1:
            raise ValueError("history_batch_pages must be a positive integer")
        self.history_batch_pages = history_batch_pages if role == "D" else 1
        self.role, self.history, self.weighted = role, history, weighted
        if prefill_history_progress and (role != "P" or not history):
            raise ValueError("Prefill history progress requires a layered P cache")
        self.prefill_history_progress = prefill_history_progress
        if type(prefill_chunk_recheck) is not bool or prefill_chunk_recheck and (role != "P" or not history):
            raise ValueError("Prefill chunk recheck requires a layered P cache and a boolean flag")
        self.prefill_chunk_recheck = prefill_chunk_recheck
        if type(l2_lru) is not bool:
            raise ValueError("l2_lru must be a boolean")
        if l2_lru and l2_recency:
            raise ValueError("l2_lru and l2_recency are mutually exclusive")
        self.l2_lru = l2_lru
        self.l2_recency = l2_recency
        self.reuse_lookup_keys = reuse_lookup_keys
        self.reuse_evicted_pages = reuse_evicted_pages
        self._clock, self._emit, self.epsilon = clock, emit, epsilon
        self.gpu = Watermarks(self.total, gpu_high, gpu_low)
        self.cpu = Watermarks(cpu_pages, cpu_high, cpu_low)
        self.ssd = Watermarks(0, ssd_high, ssd_low)
        self._host = HostBudget(self.cpu)
        # Idle storage has no Radix identity or lease. These tensors occupy
        # only otherwise free slots in the shared host budget.
        self._host_pool = [] if retain_warm_pages else None
        self._stage_leases = {}
        self._stage_prefix_pins = set()
        self._stage_pages = 0
        self._free = deque(range(1, self.total + 1))
        self.ref_cnt = [0] * (self.total + 1)
        self.versions = self.ref_cnt.copy()
        self._io = self.ref_cnt.copy()
        self._owner = [None] * (self.total + 1)
        identity = f"{namespace}|{self.transfers.shape}|{first.dtype}".encode()
        self._root = _Node(hashlib.blake2b(identity, digest_size=16).hexdigest())
        self._pack = struct.Struct(f"<{self.block_size}i").pack
        self._leaves = {1: set(), 2: set()}
        self._idle = {1: set(), 2: set()}
        self._sessions = {}
        self._epoch = 0
        self._lease_epoch = 0
        self._jobs = []
        self._outgoing = set()
        self._drain = {1: False, 2: False}
        self._blocked = {}
        self._totals = Counter()

    def retire_after_sync(self):
        """Discard a quiescent experimental cache after the device was synchronized.

        Parent/child cycles otherwise retain pinned tensors across resets. No
        callbacks on this retired tree may run or emit locations for the next run.
        """
        self._jobs.clear()
        if self._host_pool is not None:
            self._host_pool.clear()
        for pages, _ in self._stage_leases.values():
            pages.clear()
        self._stage_leases.clear()
        for pin in self._stage_prefix_pins:
            pin.node.pins -= 1
            pin.node = None
        self._stage_prefix_pins.clear()
        self._host.release(self._stage_pages, external=True)
        self._stage_pages = 0
        nodes = [self._root]
        while nodes:
            node = nodes.pop()
            nodes.extend(node.children.values())
            node.children.clear()
            node.host = None
            node.copy_stamp = None
            node.parent = None

    def warm_host(self, count):
        """Warm distinct host slots without creating cache entries or reservations."""
        if count < 0 or count > self.host_free:
            raise ValueError("Warmup exceeds available host budget")
        if not self.history or not count:
            return 0
        # Keep all allocations live together even in allocator-only mode.
        existing = len(self._host_pool) if self._host_pool is not None else 0
        buffers = [self.transfers.host_page() for _ in range(existing, count)]
        if self._host_pool is not None:
            self._host_pool.extend(buffers)
        return count

    @property
    def num_free(self):
        return len(self._free)

    @property
    def available(self):
        return self.num_free + len(self._idle[1])

    @property
    def admission_epoch(self):
        """Invalidate a refused L1 lookup on residency, pins, DMA or drain changes.

        Equal free counts alone are not sufficient. An active request may
        publish a matching prefix without freeing a single page.
        """
        return self._epoch, self._lease_epoch, self._drain[1]

    def touch_refused_prefix(self, epoch, pages):
        """Replay LRU touches only for a known, unchanged all-L1 lookup.

        The first provisional lookup already observed the session and added
        its membership. No references are retained between attempts.
        """
        if epoch != self.admission_epoch:
            return False
        now = self._clock()
        for page in pages:
            self._owner[page].used = now
        return True

    @property
    def host_free(self):
        return self._host.free

    @property
    def pending(self):
        return len(self._jobs)

    @property
    def evicting(self):
        return sum(not self.ref_cnt[node.gpu] for node in self._outgoing)

    def key(self, page):
        node = self._owner[page]
        return node.key if node else None

    def backed(self, page):
        node = self._owner[page]
        return node is not None and node.host is not None and node.moving != "out"

    def busy(self, page):
        return bool(self._io[page])

    def _log(self, kind, **fields):
        if self._emit is not None:
            self._emit(kind, **fields)

    def _location(self, node, level, present):
        self._epoch += 1
        if present:
            node.replicas[level] = version = self._epoch
        else:
            version = node.replicas.pop(level)
        # version orders FIFO updates across the worker. replica_version
        # pairs the matching add/remove records for this individual copy.
        self._log("location", key=node.key, parent=node.parent.key,
                  level=level, present=present, version=self._epoch, replica_version=version)

    def _refresh(self, node):
        """Refresh just the affected leaf and its parent, never the whole tree."""
        if node is None or node is self._root:
            return
        idle = not node.moving and not self.ref_cnt[node.gpu] and not self._io[node.gpu]
        for level, resident in ((1, node.gpu), (2, node.host is not None and not node.pins)):
            eligible = bool(idle and resident)
            pages = self._idle[level]
            if eligible != (node in pages):
                (pages.add if eligible else pages.discard)(node)
                self._log("cache_idle", level=level, pages=len(pages), page_bytes=self.page_bytes)
            leaves = self._leaves[level]
            if eligible and not any(
                c.gpu if level == 1 else c.host is not None for c in node.children.values()
            ):
                leaves.add(node)
            else:
                leaves.discard(node)

    def _changed(self, node):
        initial = node
        self._refresh(node)
        while node is not self._root and not node.gpu and node.host is None and not node.children:
            del node.parent.children[node.tokens]
            node = node.parent
        if node is not initial:
            self._refresh(node)
        self._refresh(node.parent)

    def _pin(self, req, page, action, *, recheck=False):
        if action == "release":
            if not self.ref_cnt[page]:
                raise RuntimeError("Releasing an unowned page")
            self.ref_cnt[page] -= 1
        else:
            self.ref_cnt[page] += 1
        self._lease_epoch += 1
        self._log("cache_ref", rid=req.request_id, page=page, version=self.versions[page],
                  refs=self.ref_cnt[page], action=action, **({"recheck": True} if recheck else {}))
        self._refresh(self._owner[page])

    def _take(self):
        page = self._free.popleft()
        self.versions[page] += 1
        return page

    def _prefer_evicted_page(self, node):
        """Swap an untouched copy to the front of the free list for a promotion.

        The owning controller grants every writer a new generation via _take.
        Enable this only on an exclusive pool: writes outside the allocator
        would be invisible. A matching digest alone never authorizes reuse.
        """
        if node.copy_stamp is None or node.gpu or node.moving or node.host is None:
            return False
        page, generation, replica = node.copy_stamp
        if (node.replicas.get(2) != replica or self.versions[page] != generation
                or self._owner[page] is not None or self.ref_cnt[page] or self._io[page]):
            return False
        try:
            index = self._free.index(page)
        except ValueError:
            return False
        if index:
            self._free[index], self._free[0] = self._free[0], page
        return True

    def _unused(self, page):
        if not self.ref_cnt[page] and not self._io[page] and self._owner[page] is None:
            self._free.append(page)

    def _watch(self, fence, pages, callback):
        self._lease_epoch += 1
        for page in pages:
            self._io[page] += 1
            self._refresh(self._owner[page])
        self._jobs.append((fence, pages, callback))

    def _observe(self, req, session, now, keys):
        if session and not getattr(req, "_v2_observed", False):
            history = self._sessions.setdefault(session, _Session())
            # A delayed or duplicate delivery cannot rewind the session or
            # turn a retry into a zero-length visit. The generation also
            # prevents an older completion from replacing a newer prefix.
            if history.last is not None and now <= history.last:
                req._v2_observed = (session, None)
                return
            history.observe(now, keys)
            req._v2_observed = (session, history.intervals)

    def _score(self, node, now, level=1):
        fallback = self.epsilon + max(0., now - node.used)
        if not self.weighted or (level == 2 and self.l2_lru) or not node.sessions:
            return fallback
        if len(node.sessions) == 1:
            history = self._sessions.get(next(iter(node.sessions)))
            score = fallback if history is None else history.score(now, self.epsilon, fallback)
        else:
            score = min((self._sessions[s].score(now, self.epsilon, fallback)
                         for s in node.sessions if s in self._sessions), default=fallback)
        # Protect recent L2 accesses after selecting the best session. Cold
        # pages already use fallback, and measured zero reuse stays infinite.
        if level == 2 and self.l2_recency and math.isfinite(score):
            return min(score, fallback)
        return score

    def _victim(self, candidates, level=1):
        now = self._clock()
        if self.weighted and not (level == 2 and self.l2_lru):
            if isinstance(candidates, (set, list)) and len(candidates) == 1:
                return next(iter(candidates))
            return min(candidates, key=lambda n: (-self._score(n, now, level), n.used, n.key))
        return min(candidates, key=lambda n: (n.used, n.key))

    def _evict(self, node, level, reason):
        if node not in self._leaves[level]:
            raise RuntimeError("Attempted to evict an ineligible Radix page")
        page = node.gpu
        score = self._score(node, self._clock(), level)
        self._log("cache_evict", level=level, key=node.key, page=page,
                  version=node.replicas[level], reason=reason,
                  score=score if math.isfinite(score) else None, zero_reuse=math.isinf(score),
                  session=sorted(node.sessions))
        self._totals[f"l{level}_evictions"] += 1
        self._location(node, level, False)
        if level == 1:
            self._owner[page] = None
            node.gpu = 0
            self._free.append(page)
        else:
            # Only an idle L2 leaf can reach this path. Moving pages and
            # retained snapshots stay ineligible until their fences finish.
            node.copy_stamp = None
            self._host.release(1)
            if self._host_pool is not None:
                self._host_pool.append(node.host)
            node.host = None
        self._changed(node)

    def _host_victims(self, deficit):
        """Plan the whole claim before evicting. Skip pins, DMA and active replicas."""
        if deficit > len(self._idle[2]):
            return None
        if deficit == 1 and self._leaves[2]:
            return [self._victim(self._leaves[2], level=2)]
        leaves = self._leaves[2].copy()
        removed, plan = set(), []
        while len(plan) < deficit and leaves:
            node = self._victim(leaves, level=2)
            leaves.remove(node)
            removed.add(node)
            plan.append(node)
            parent = node.parent
            if parent in self._idle[2] and all(
                c.host is None or c in removed for c in parent.children.values()
            ):
                leaves.add(parent)
        return plan if len(plan) == deficit else None

    def _room(self, count, reason, *, stage=False):
        deficit = count - self.host_free
        plan = self._host_victims(deficit) if deficit > 0 else ()
        if plan is None:
            return False
        if stage and len(self._host_pool) + len(plan) < count:
            # Each victim returns one whole tensor. Allocate only the shortfall
            # in currently free slots, before touching the tree or the budget.
            try:
                self.warm_host(count - len(plan))
            except (MemoryError, RuntimeError):
                return False
        for node in plan:
            self._evict(node, 2, reason)
        return True

    def claim_host(self, n):
        if not self._room(n, "capacity"):
            return False
        if self._host_pool is not None:
            # Non-pooled callers allocate their own tensors. Return excess
            # storage to PyTorch before handing the caller its reservation.
            del self._host_pool[self.host_free - n:]
        return self._host.reserve(n, external=True)

    def release_host(self, n):
        if n > self._host.external - self._stage_pages:
            raise ValueError("Host page accounting underflow")
        self._host.release(n, external=True)

    def pin_stage_prefix(self, req):
        """Retain D's next contiguous, published L2 pages without promoting.

        The controller calls this after selecting CPU staging, before claiming
        fresh buffers for the remaining suffix. Only the suffix consumes new
        host capacity. No session or LRU updates occur during this probe.
        """
        if self.role != "D":
            raise ValueError("Staging prefixes require a Decode cache")
        lease = getattr(req, "_v2_lease", None)
        if lease is not None and lease.waiting is not None:
            raise ValueError("Prefix lookup is still in progress")
        start = len(req.block_ids)
        count = self._limit(req, None)
        if lease is not None and lease.lookup_limit is not None:
            count = min(count, lease.lookup_limit)
        if not self._host.history or start >= count:
            return ()
        node, pins = self._root, []
        for i, tokens in enumerate(self._pieces(req, 0, count)):
            node = node.children.get(tokens)
            if node is None:
                break
            if i < start:
                page = req.block_ids[i]
                if not page or node.gpu != page or not self.ref_cnt[page] or node.moving == "in":
                    return ()
                continue
            # An H2D promotion reads immutable L2, whereas D2H is still
            # producing that replica. Never bridge a hole with a later hit.
            if node.host is None or node.moving == "out" or 2 not in node.replicas:
                break
            pins.append(_StagePin(node, node.replicas[2]))
        for pin in pins:
            self._stage_prefix_pins.add(pin)
            pin.node.pins += 1
        try:
            for pin in pins:
                self._refresh(pin.node)
        except Exception:
            self.release_stage_prefix(pins)
            raise
        return tuple(pins)

    def release_stage_prefix(self, pins):
        """Called after the final H2D fence, or before any copy on cancellation."""
        pins = tuple(pins)
        if (any(not isinstance(pin, _StagePin) or pin not in self._stage_prefix_pins for pin in pins)
                or len(set(pins)) != len(pins)):
            raise ValueError("Invalid staging prefix pins")
        for pin in pins:
            self._stage_prefix_pins.remove(pin)
            node, pin.node = pin.node, None
            node.pins -= 1
            self._refresh(node)

    def claim_stage(self, n):
        """Borrow n whole CPU pages, or return None without a partial grant.

        The list is the lease. Fill its tensors in place and return the same
        list, in order, after the last upload or cancelled receive completes.
        """
        if self._host_pool is None or not self.history:
            raise RuntimeError("Staging requires history and retained warm pages")
        if type(n) is not int or n < 0:
            raise ValueError("Expected a nonnegative staging page count")
        if not self._room(n, "capacity", stage=True) or not self._host.reserve(n, external=True):
            return None
        start = len(self._host_pool) - n
        pages = self._host_pool[start:]
        del self._host_pool[start:]
        # Keep the original owners alive even if a caller mutates its list.
        self._stage_leases[id(pages)] = pages, tuple(pages)
        self._stage_pages += n
        return pages

    def release_stage(self, pages):
        """Return a completed lease and clear the caller's page references."""
        lease = self._stage_leases.get(id(pages))
        if (lease is None or pages is not lease[0] or len(pages) != len(lease[1])
                or any(a is not b for a, b in zip(pages, lease[1]))):
            raise ValueError("Invalid staging page lease")
        del self._stage_leases[id(pages)]
        self._host.release(len(pages), external=True)
        self._stage_pages -= len(pages)
        self._host_pool.extend(pages)
        pages.clear()

    def retain_host(self, page):
        if not self.backed(page):
            return None
        node = self._owner[page]
        node.pins += 1
        self._refresh(node)
        return _HostPin(self, node)

    def read_host(self, handle, page, stream):
        if handle.owner is not self or not self.ref_cnt[page] or self._owner[page] or self.busy(page):
            raise ValueError("Expected a live host pin and a private allocated destination")
        fence = self.transfers.copy(page, handle.node.host, to_host=False, stream=stream)
        handle.reads.append(fence)
        self._watch(fence, [page], None)
        return fence

    def drop_host(self, handle):
        if handle.owner is not self or any(not f.query() for f in handle.reads):
            raise ValueError("Invalid host pin or unfinished snapshot read")
        handle.owner = None
        handle.node.pins -= 1
        self._refresh(handle.node)

    def _rollback_move(self, node, out):
        node.moving = ""
        if out:
            if self._host_pool is not None and node.host is not None:
                self._host_pool.append(node.host)
            node.host = None
            self._outgoing.remove(node)
            self._host.release(1)
        else:
            page = node.gpu
            self._owner[page] = None
            node.gpu = 0
            # A partial prefix lookup may already hold a provisional hit.
            self._unused(page)
        self._changed(node)

    def _move(self, node, *, out, reason, batch=None):
        """Reserve both ends until completion. A read of the immutable GPU
        source racing a writeback pins it and cancels the eventual L1 eviction.
        """
        start = self._clock()
        elided = not out and self.reuse_evicted_pages and self._prefer_evicted_page(node)
        if elided and batch:
            # Keep the original registration order across a ready, no-copy hit.
            self._flush_moves(batch, out=out, reason=reason)
        if out:
            if not self._room(1, reason) or not self._host.reserve(1):
                self._blocked_once(2, "no_reclaimable_host_leaf")
                return False
            self._outgoing.add(node)
            node.moving = "out"
        else:
            node.copy_stamp = None
            node.moving = "in"
            node.gpu = self._take()
            self._owner[node.gpu] = node
        self._changed(node)
        try:
            host_ms = 0.
            if out:
                alloc_start = self._clock()
                node.host = self._host_pool.pop() if self._host_pool else self.transfers.host_page()
                host_ms = (self._clock() - alloc_start) * 1000
                self._refresh(node.parent)
        except Exception:
            self._rollback_move(node, out)
            if batch:
                for pending, _, _ in batch:
                    self._rollback_move(pending, out)
                batch.clear()
            raise
        if elided:
            # Take the same I/O pin and publish at poll(), even on a hit.
            self._watch_move(node, out, reason, start, host_ms, Done(), self._clock(), 0., elided=True)
        elif batch is None:
            self._flush_moves([(node, start, host_ms)], out=out, reason=reason)
        else:
            batch.append((node, start, host_ms))
            if len(batch) == self.history_batch_pages:
                self._flush_moves(batch, out=out, reason=reason)
        return True

    def _flush_moves(self, batch, *, out, reason):
        """Submit the pages reserved so far without waiting for more work."""
        size = len(batch)
        try:
            copy_start = self._clock()
            if size == 1:
                node = batch[0][0]
                if out and self.prefill_history_progress:
                    # P publishes only after its producer fence. A restored page
                    # becomes eligible only after its scatter fence. This idle
                    # leaf is immutable, so unrelated forward work queued since
                    # publication need not precede its writeback.
                    fence = self.transfers.copy(node.gpu, node.host, to_host=True, producer_ready=True)
                else:
                    fence = self.transfers.submit_history(node.gpu, node.host, to_host=out)
            else:
                pages = tuple(node.gpu for node, _, _ in batch)
                hosts = tuple(node.host for node, _, _ in batch)
                fence = self.transfers.submit_history_batch(pages, hosts, to_host=out)
        except Exception:
            # Partial inline launches may still be writing to the first pages.
            # Drain before rolling back any of the reservations in this batch.
            if self.transfers.stream is not None:
                self.transfers.stream.synchronize()
            for node, _, _ in batch:
                self._rollback_move(node, out)
            batch.clear()
            raise
        submitted = self._clock()
        self._totals["history_copy_tasks"] += 1
        self._totals["history_copy_pages"] += size
        # Attribute host submission cost once across the individual page logs.
        per_page_ms = 1000 * (submitted - copy_start) / size
        for index, (node, start, host_ms) in enumerate(batch):
            self._watch_move(node, out, reason, start, host_ms, fence, submitted, per_page_ms,
                             task=self._totals["history_copy_tasks"], size=size, index=index)
        batch.clear()

    def _watch_move(self, node, out, reason, start, host_ms, fence, submitted, submit_ms, *,
                    task=0, size=1, index=0, elided=False):
        page = node.gpu

        def finish():
            observed = self._clock()
            node.moving = ""
            if out:
                self._outgoing.remove(node)
            self._changed(node)
            self._location(node, 2 if out else 1, True)
            if self.reuse_evicted_pages:
                node.copy_stamp = (page, self.versions[page], node.replicas[2])
            transferred = 0 if elided else self.page_bytes
            self._totals["writeback_bytes" if out else "promotion_bytes"] += transferred
            if elided:
                self._totals["promotion_elided_bytes"] += self.page_bytes
            details = fence.durations() if isinstance(fence, SubmittedCopy) else {}
            if size > 1:
                details.update(history_batch_id=task, history_batch_size=size, history_batch_index=index)
                if "worker_submit_ms" in details:
                    details["worker_submit_ms"] /= size
            self._log("cache_move", direction="L1->L2" if out else "L2->L1",
                      key=node.key, page=page, bytes=transferred, reason=reason,
                      logical_bytes=self.page_bytes, copy_elided=elided,
                      host_alloc_ms=host_ms, copy_submit_ms=submit_ms,
                      # Includes controller scheduling and polling, not just DMA.
                      submit_to_observed_ms=(observed - submitted) * 1000,
                      **details,
                      elapsed_ms=(self._clock() - start) * 1000)
            if out and node in self._leaves[1]:
                self._evict(node, 1, reason)

        self._watch(fence, [page], finish)

    def _blocked_once(self, level, reason):
        if self._blocked.get(level) != reason:
            self._blocked[level] = reason
            self._log("cache_blocked", level=level, reason=reason)

    def reclaim(self, pages, reason="capacity"):
        """Return true only if the requested TOTAL free pages are usable now."""
        if pages > self.total:
            return False
        batch = [] if self.history_batch_pages > 1 else None
        while self.num_free + self.evicting < pages:
            leaves = self._leaves[1]
            if not leaves:
                self._blocked_once(1, "waiting_for_io" if self._outgoing else "no_idle_leaf")
                break
            backed = [n for n in leaves if n.host is not None]
            node = self._victim(backed or leaves)
            if backed or not self.history or not self.cpu.capacity:
                self._evict(node, 1, reason)
            elif not self._move(node, out=True, reason=reason, batch=batch):
                if reason != "capacity" or self._outgoing:
                    break
                # L2 can be completely pinned by snapshots that themselves
                # require L1 to resume. Drop a recomputable idle history leaf
                # only on hard demand, never as a watermark optimization.
                self._blocked_once(1, "host_saturated")
                self._totals["host_saturated"] += 1
                self._evict(node, 1, "host_saturated")
            self._blocked.pop(1, None)
        if batch:
            self._flush_moves(batch, out=True, reason=reason)
        return self.num_free >= pages

    def _complete_io(self):
        completed = 0
        waiting, self._jobs = self._jobs, []
        last, ready = None, False
        for fence, pages, callback in waiting:
            # Consecutive pages in one task observe the same completion state.
            if fence is not last:
                ready = fence.query()
                last = fence
            if not ready:
                self._jobs.append((fence, pages, callback))
                continue
            for page in pages:
                self._io[page] -= 1
                self._refresh(self._owner[page])
                self._unused(page)
            if callback is not None:
                callback()
            completed += 1
        if completed:
            self._lease_epoch += 1
        return completed

    def progress_writeback(self):
        """Advance an existing GPU drain on the P controller, without waiting.

        Only the outer scheduling loop starts a drain. During a forward all
        current batch pages remain pinned, including partial prompt pages.
        """
        if not (self.prefill_history_progress and self._drain[1] and self._outgoing):
            return
        self._totals["prefill_progress_polls"] += 1
        before = self._totals["writeback_bytes"]
        self._complete_io()
        written = (self._totals["writeback_bytes"] - before) // self.page_bytes
        if written:
            self._totals["prefill_progress_pages"] += written
            self._drain_gpu()

    def _drain_gpu(self):
        if self._drain[1] and self.reclaim(self.total - self.gpu.stop, "watermark"):
            self._drain[1] = False

    def poll(self):
        completed = self._complete_io()
        if self.history:
            if self.total - self.num_free >= self.gpu.start:
                self._drain[1] = True
            self._drain_gpu()
            if self.cpu.capacity and self._host.used >= self.cpu.start:
                self._drain[2] = True
            while self._drain[2] and self._host.used > self.cpu.stop:
                if not self._leaves[2]:
                    self._blocked_once(2, "no_reclaimable_host_leaf")
                    break
                self._evict(self._victim(self._leaves[2], level=2), 2, "watermark")
                self._blocked.pop(2, None)
            if self._host.used <= self.cpu.stop:
                self._drain[2] = False
        return completed

    def _pieces(self, req, start, end):
        b = self.block_size
        for i in range(start, end):
            yield tuple(req.token_ids[i*b:(i+1)*b])

    def _extend(self, req, lease, count):
        parent = lease.keys[-1] if lease.keys else self._root.key
        for tokens in self._pieces(req, len(lease.keys), count):
            parent = hashlib.blake2b(bytes.fromhex(parent) + self._pack(*tokens),
                                     digest_size=16).hexdigest()
            lease.keys.append(parent)

    def _limit(self, req, limit):
        count = req.prompt_len if limit is None else min(len(req.token_ids), limit)
        if self.role == "P":
            count = min(count, len(req.token_ids) - 1)
        return max(0, count // self.block_size)

    def _can_promote(self, reserved):
        return not self._drain[1] and self.total - self.num_free + reserved + 1 < self.gpu.start

    def _prefix(self, req, count, reason, reserved=0):
        node = self._root
        batch = [] if self.history_batch_pages > 1 else None
        for tokens in self._pieces(req, 0, count):
            node = node.children.get(tokens)
            if node is None:
                break
            if node.gpu and node.moving != "in":
                yield node, 1
                continue
            if reason == "restore" or node.host is None:
                break
            if not node.gpu:
                # Crossing the high watermark would immediately start eviction.
                # Outstanding promotions already hold physical destination pages.
                if not self._can_promote(reserved):
                    if self.prefill_chunk_recheck and reason == "demand":
                        self._remember_recheck(req, node, count)
                    break
                self._move(node, out=False, reason=reason, batch=batch)
            yield node, 2
        if batch:
            self._flush_moves(batch, out=False, reason=reason)

    def _remember_recheck(self, req, node, count):
        lease = req._v2_lease
        start, sources = len(lease.waiting), {}
        parent = node.parent
        for i, tokens in enumerate(self._pieces(req, start, count), start):
            parent = parent.children.get(tokens)
            if (parent is None or parent.gpu or parent.moving or parent.host is None
                    or parent.pins or 2 not in parent.replicas):
                break
            sources[i] = (parent, parent.replicas[2])
        if sources:
            lease.recheck = _ChunkRecheck(sources, [(p, self.versions[p]) for p in lease.waiting])

    def _same_prefix_page(self, node, page, expected):
        # Equal tokens alone cannot prove equal KV after recomputation with
        # different batch shapes. Only accept the original retained allocation.
        return (expected == (page, self.versions[page]) and node.gpu == page
                and self._owner[page] is node and self.ref_cnt[page] and node.moving != "in")

    def try_recheck(self, req, start, tokens):
        """Submit the entire non-final chunk or leave the normal forward untouched.

        True reserves hidden references. The caller polls normally, then calls
        finish_recheck before advancing the scheduler or exporting these pages.
        """
        lease = getattr(req, "_v2_lease", None)
        b = self.block_size
        if (not self.prefill_chunk_recheck or lease is None or lease.recheck is None
                or lease.waiting is not None or start != req.num_computed_tokens
                or start < 0 or start % b or tokens <= 0 or tokens % b
                or start + tokens >= req.prompt_len):
            return False
        check = lease.recheck
        begin, size = start // b, tokens // b
        if (not (begin == len(req.block_ids) == len(check.prefix) == lease.scheduled == lease.published)
                or begin + size - 1 not in check.sources or not self._can_promote(size - 1)):
            return False
        node, pages = self._root, []
        for i, piece in enumerate(self._pieces(req, 0, begin + size)):
            node = node.children.get(piece)
            if node is None:
                return False
            if i < begin:
                if not self._same_prefix_page(node, req.block_ids[i], check.prefix[i]):
                    return False
            elif (check.sources.get(i) != (node, node.replicas.get(2)) or node.host is None
                  or node.gpu or node.moving or node.pins):
                return False
            else:
                pages.append(node)

        # The worker owns all metadata. No poll or eviction occurs between
        # the all-page preflight above and reserving these destinations.
        lease.waiting = []
        try:
            for node in pages:
                self._move(node, out=False, reason="chunk_recheck")
                lease.waiting.append(node.gpu)
                self._pin(req, node.gpu, "hit", recheck=True)
        except Exception:
            # Published or submitted copies remain independently I/O fenced.
            for page in lease.waiting:
                self._pin(req, page, "release")
            lease.waiting = None
            raise
        check.active = True
        return True

    def finish_recheck(self, req):
        """Commit a ready chunk once, preserving the original lookup counters."""
        lease = getattr(req, "_v2_lease", None)
        if lease is None or lease.recheck is None or not lease.recheck.active:
            return False
        check = lease.recheck
        if any(self._owner[p].moving == "in" for p in lease.waiting):
            return False
        now = self._clock()
        for page in lease.waiting:
            node = self._owner[page]
            node.used = now
            if lease.session:
                node.sessions.add(lease.session)
            check.prefix.append((page, self.versions[page]))
        req.block_ids.extend(lease.waiting)
        lease.waiting = None
        check.active = False
        lease.scheduled = lease.published = len(req.block_ids)
        if len(req.block_ids) not in check.sources:
            lease.recheck = None
        return True

    def acquire(self, req, session="", now=None, limit=None, *, provisional=False, arrived_at=None):
        """Lock a continuous immutable prefix. None means poll and retry.

        Hidden references protect both the existing hit and the pending L2
        pages. Cancellation via free_request is valid even during this wait.
        arrived_at dates session visits only. LRU always uses local access time.
        """
        if req.block_ids:
            raise ValueError("acquire requires an empty page table")
        count = self._limit(req, limit)
        lease = getattr(req, "_v2_lease", None)
        if lease is not None and lease.recheck is not None and lease.recheck.active:
            raise ValueError("Chunk recheck already in progress")
        if lease is None or lease.waiting is None:
            lease = req._v2_lease = _Lease(session=session, waiting=[], lookup_limit=count)
            end = max(count, req.prompt_len // self.block_size)
            # Only the chained metadata is invariant across a deferred grant.
            # Rewalk the actual radix tree and check the full token values on
            # every retry. Never reuse a physical page based on a digest.
            reuse = provisional and self.reuse_lookup_keys
            cached = getattr(req, "_v2_lookup_keys", None) if reuse else None
            if (cached is not None and cached[0] == self._root.key and len(cached[2]) == end
                    and cached[1] == req.token_ids[:end * self.block_size]):
                lease.keys = cached[2].copy()
            else:
                self._extend(req, lease, end)
                if reuse and end:
                    req._v2_lookup_keys = (self._root.key, req.token_ids[:end * self.block_size],
                                           lease.keys.copy())
            now = self._clock() if now is None else now
            self._observe(req, session, now if arrived_at is None else arrived_at, lease.keys)
            try:
                for node, level in self._prefix(req, count, "demand"):
                    lease.waiting.append(node.gpu)
                    lease.levels.append(level)
                    node.used = now
                    if session:
                        node.sessions.add(session)
                    self._pin(req, node.gpu, "hit")
            except Exception:
                self.abort_lookup(req)
                raise
        if any(self._owner[p].moving == "in" for p in lease.waiting):
            return None
        req.block_ids.extend(lease.waiting)
        lease.waiting = None
        lease.scheduled = lease.published = len(req.block_ids)
        if provisional:
            return lease.levels.count(1), lease.levels.count(2)
        return self.confirm(req, count)

    def confirm(self, req, count=None, *, staged=0):
        """Account a provisional prefix only when it becomes a usable grant."""
        lease = req._v2_lease
        if count is None:
            count = self._limit(req, None)
        if type(staged) is not int or staged < 0:
            raise ValueError("Expected a nonnegative number of staged pages")
        levels, extra = lease.levels, {}
        if staged:
            limit = min(count, self._limit(req, None))
            if lease.lookup_limit is not None:
                limit = min(limit, lease.lookup_limit)
            if self.role != "D" or lease.waiting is not None or len(levels) + staged > limit:
                raise ValueError("Staged prefix exceeds the Decode lookup limit")
            levels = levels + [2] * staged
            extra = dict(staged_l2_pages=staged)
        req._v2_lookup_keys = None
        l1, l2 = levels.count(1), levels.count(2)
        self._totals["l1_hits"] += l1
        self._totals["l2_hits"] += l2
        self._log("cache_lookup", rid=req.request_id, session=lease.session,
                  l1_pages=l1, l2_pages=l2, keys=lease.keys.copy(), levels=levels,
                  matched_tokens=(l1+l2) * self.block_size, limit=count, reason="demand", **extra)
        return l1, l2

    def abort_lookup(self, req):
        """Drop ungranted pins without counting an early end of this turn."""
        lease = getattr(req, "_v2_lease", None)
        if lease is not None:
            lease.session = ""
            self.free_request(req)

    def relock(self, req, valid_tokens):
        """Reacquire only resident L1 pages, including real Decode history."""
        if req.block_ids or getattr(getattr(req, "_v2_lease", None), "waiting", None) is not None:
            raise ValueError("relock requires an empty page table")
        count = min(valid_tokens, len(req.token_ids)) // self.block_size
        lease = req._v2_lease = _Lease(session=getattr(req, "_v2_session", ""))
        for node, _ in self._prefix(req, count, "restore"):
            req.block_ids.append(node.gpu)
            lease.keys.append(node.key)
            self._pin(req, node.gpu, "hit")
        lease.published = lease.scheduled = len(req.block_ids)
        return len(req.block_ids)

    def prefetch(self, requests, k, reserved=0):
        """Promote only prefixes of the first k queued requests. A prefetch
        holds I/O pins, never a request lease and never advances a session.
        """
        if reserved < 0 or k < 0:
            raise ValueError("Negative prefetch budget")
        # Unlike acquire(), speculative traversal makes no LRU touches and
        # takes no leases. Skip even hashing a prefix that cannot start I/O.
        if not self._host.history or not self._can_promote(reserved):
            return 0
        before = self.num_free
        for req in islice(requests, k):
            for _ in self._prefix(req, self._limit(req, None), "prefetch", reserved):
                pass
        return before - self.num_free

    def ensure(self, req, total_pages):
        if getattr(getattr(req, "_v2_lease", None), "waiting", None) is not None:
            raise ValueError("Cannot allocate while the prefix is still being acquired")
        need = total_pages - len(req.block_ids)
        if need <= 0:
            return True
        if not self.reclaim(need):
            return False
        for _ in range(need):
            page = self._take()
            req.block_ids.append(page)
            self._pin(req, page, "allocate")
        return True

    def allocate(self, req, n):
        if n < 0:
            raise ValueError("Negative token count")
        b = self.block_size
        start = req.num_computed_tokens
        target = (start + n + b - 1) // b
        # Partial pages are always private. A completed page is immutable,
        # even if a single reader currently owns it.
        if n and any(self._owner[p] for p in req.block_ids[start // b:target]):
            raise ValueError("Writing a cached prefix would corrupt immutable KV")
        return self.ensure(req, target)

    def publish(self, req, valid_tokens, event=None):
        """Publish completed whole pages only, after an optional producer fence.

        A simultaneous writer of an already cached prefix keeps its private
        allocation until release. Never retarget a running kernel's page table.
        """
        if self.prefill_history_progress and event is None:
            raise ValueError("Prefill history progress requires a producer fence")
        if not 0 <= valid_tokens <= min(len(req.token_ids), len(req.block_ids) * self.block_size):
            raise ValueError("Publication exceeds tokens or allocated pages")
        count = valid_tokens // self.block_size
        lease = getattr(req, "_v2_lease", None)
        if lease is None:
            lease = req._v2_lease = _Lease(session=getattr(req, "_v2_session", ""))
        if self.prefill_history_progress:
            # P forwards use one ordered compute stream. The latest event
            # covers older reads even when this chunk completed no new page.
            lease.last_forward = event
        start = lease.scheduled
        if count <= start:
            return
        # A real forward breaks the proven contiguous cached prefix. Never
        # overwrite pages already handed off to D to try to recover it.
        lease.recheck = None
        self._extend(req, lease, count)
        lease.scheduled = count

        def cancelled():
            return req._v2_lease is not lease

        def complete():
            if cancelled():
                return
            # Even a duplicate publication can refresh the LRU order.
            self._lease_epoch += 1
            parent = self._root
            now = self._clock()
            for i, tokens in enumerate(self._pieces(req, 0, count)):
                node = parent.children.get(tokens)
                page = req.block_ids[i]
                if node is None:
                    node = parent.children[tokens] = _Node(lease.keys[i], parent, tokens)
                if not node.gpu:
                    # A previously computed duplicate may have lost its old
                    # canonical entry while waiting. The local copy is valid.
                    if self._owner[page] is not None:
                        raise RuntimeError("Physical KV page has two Radix owners")
                    if i < start:
                        # Earlier canonical pages are pinned for this lease.
                        # Only a private duplicate can become canonical here.
                        if not lease.private_used or i not in lease.private_used:
                            raise RuntimeError("Missing history for a newly canonical private page")
                        node.used = max(node.used, lease.private_used.pop(i))
                        if lease.session:
                            node.sessions.add(lease.session)
                    # A recomputed prefix need not be byte-identical to L2.
                    node.copy_stamp = None
                    self._owner[page] = node
                    node.gpu = page
                    self._location(node, 1, True)
                    self._changed(node)
                if i >= start:
                    node.used = now
                    if lease.session:
                        node.sessions.add(lease.session)
                    if node.gpu != page:
                        if lease.private_used is None:
                            lease.private_used = {}
                        lease.private_used[i] = now
                parent = node
            lease.published = count

        if event is None and start == lease.published:
            complete()
        else:
            class Ordered:
                def query(self):
                    return ((event is None or event.query()) and
                            (cancelled() or start == lease.published))

            self._watch(Ordered(), req.block_ids[start:count], complete)

    def trim(self, req, keep_pages=0, discard=False):
        """Release a request suffix. In-flight pages stay fenced even on cancel."""
        if not 0 <= keep_pages <= len(req.block_ids):
            raise ValueError("Invalid retained prefix length")
        lease = getattr(req, "_v2_lease", None)
        if lease is not None and lease.scheduled > lease.published:
            # ACK and completion may arrive together before the next poll.
            self._complete_io()
        pages = req.block_ids[keep_pages:]
        del req.block_ids[keep_pages:]
        if lease is not None:
            if lease.last_forward is not None and pages and not lease.last_forward.query():
                # Cancellation can release existing hits and partial pages
                # before their last reader finishes. Fence these like new KV.
                self._watch(lease.last_forward, pages.copy(), None)
            if lease.waiting is not None:
                pages.extend(lease.waiting)
            req._v2_session = lease.session
            # Invalidate any deferred publication before returning references.
            req._v2_lease = None
            if keep_pages:
                count = min(keep_pages, lease.published)
                private = lease.private_used
                if private:
                    private = {i: used for i, used in private.items() if i < count}
                req._v2_lease = _Lease(session=lease.session, keys=lease.keys[:keep_pages],
                                       published=count, scheduled=count, last_forward=lease.last_forward,
                                       private_used=private)
            elif lease.session and not discard and lease.published:
                history = self._sessions[lease.session]
                if getattr(req, "_v2_observed", None) == (lease.session, history.intervals):
                    history.previous = tuple(lease.keys[:lease.published])
        for page in reversed(pages):
            self._pin(req, page, "release")
            node = self._owner[page]
            if discard and node in self._leaves[1]:
                self._evict(node, 1, "preemption")
            else:
                self._unused(page)

    def free_request(self, req, discard=False):
        self.trim(req, discard=discard)

    def stats(self):
        return {
            "kv_history_scatter4_calls": self.transfers.scatter4_calls,
            "kv_gpu_idle": len(self._idle[1]), "kv_cpu_idle": len(self._idle[2]),
            "kv_gpu_available": self.available, "kv_host_free": self.host_free,
            "kv_host_history": self._host.history, "kv_host_claimed": self._host.external,
            "kv_host_peak": self._host.peak, "kv_page_bytes": self.page_bytes,
            "kv_pending": self.pending, "kv_evicting": self.evicting,
            "kv_refs": sum(self.ref_cnt), "kv_io": sum(self._io),
            **{f"kv_{k}": self._totals[k] for k in (
                "l1_hits", "l2_hits", "l1_evictions", "l2_evictions", "writeback_bytes",
                "promotion_bytes", "promotion_elided_bytes", "host_saturated",
                "history_copy_tasks", "history_copy_pages", "prefill_progress_polls", "prefill_progress_pages"
            )},
        }
