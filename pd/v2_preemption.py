"""Decode preemption decisions over a read-only snapshot of a single GPU.

The worker is responsible for version checks, snapshots, cancellation, and
freeing pages after writes complete. Here release/writeback are predictions,
not a change to the allocator. The common case (no expansion deficit) does
not walk the radix tree or update any costs.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import math
import time


@dataclass(frozen=True, slots=True)
class Active:
    """An active endpoint in current batch order, including ineligible rows.

    pages holds physical identities in prefix order. need is the number of
    *new* pages needed for the next step, not the current KV length.
    """

    rid: str
    generated: int
    prompt: int
    pages: Sequence[Hashable]
    need: int = 0
    protected: bool = False
    busy: bool = False
    remaining: int | None = None  # online max_tokens budget, never a future EOS


@dataclass(frozen=True, slots=True)
class PageState:
    """refs includes external users. backed means no new write is needed."""

    refs: int
    backed: bool = False
    busy: bool = False


@dataclass(frozen=True, slots=True)
class Plan:
    victims: tuple[str, ...]
    release: frozenset[Hashable]
    writeback: frozenset[Hashable]
    cancelled_need: int
    residual: int
    path: str
    fallback: str | None
    cost: float
    elapsed_ms: float
    deficit: int
    groups: tuple[tuple[str, ...], ...]
    active_nodes: int
    release_steps: int = 0
    wait_cost: float = 0.0

    def metrics(self) -> dict:
        return dict(deficit=self.deficit, path=self.path, fallback=self.fallback,
                    victims=list(self.victims), groups=[list(g) for g in self.groups],
                    selected=len(self.victims), release_pages=len(self.release),
                    writeback_pages=len(self.writeback), cancelled_need=self.cancelled_need,
                    residual=self.residual, cost=self.cost, decision_ms=self.elapsed_ms,
                    active_nodes=self.active_nodes, release_steps=self.release_steps,
                    wait_cost=self.wait_cost)


@dataclass(slots=True)
class _Stall:
    since: float
    resumed: bool = False


class StallTracker:
    """D-local monotonic times in seconds. One interval ends at a new token.

    Call resume only once the request can execute again. Neither a copy, a
    recomputed token nor another pause counts as progress. slots=0 collects
    the same events without changing the scheduling order.
    """

    def __init__(self, slots: int = 1, threshold_s: float = 5.0):
        if type(slots) is not int or slots < 0 or not math.isfinite(threshold_s) or threshold_s < 0:
            raise ValueError("Invalid protection slots or threshold")
        self.slots = slots
        self.threshold_s = threshold_s
        self._stalls: dict[str, _Stall] = {}
        self._protected: set[str] = set()

    def protected(self, now: float) -> frozenset[str]:
        available = self.slots - len(self._protected)
        if available > 0 and self._stalls:
            # Stable order gives FIFO among stalls with identical start times.
            eligible = [rid for rid, s in self._stalls.items()
                        if rid not in self._protected and now > s.since + self.threshold_s]
            eligible.sort(key=lambda rid: self._stalls[rid].since)
            self._protected.update(eligible[:available])
        return frozenset(self._protected)

    def priority(self, rid: str, now: float) -> tuple[int, float]:
        """Stable sort key. Preserve queue order for all unprotected rows."""
        if rid in self.protected(now):
            return (0, self._stalls[rid].since)
        return (1, 0.0)

    def _event(self, rid: str, now: float, kind: str, result: str | None = None) -> dict:
        start = self._stalls[rid].since
        if now < start:
            raise ValueError("Stall events must share the worker's monotonic clock")
        return dict(stall_event=kind, stall_since=start, stall_ms=(now - start) * 1000,
                    over_threshold=now > start + self.threshold_s, was_protected=rid in self._protected,
                    no_progress=result == "preempted", resume_result=result)

    def pause(self, rid: str, now: float) -> dict:
        state = self._stalls.get(rid)
        if state is None:
            self._stalls[rid] = _Stall(now)
            return self._event(rid, now, "pause")
        if not state.resumed:
            return {}
        event = self._event(rid, now, "pause", "preempted")
        state.resumed = False
        return event

    def resume(self, rid: str, now: float) -> dict:
        state = self._stalls.get(rid)
        if state is None or state.resumed:
            return {}
        event = self._event(rid, now, "resume")
        state.resumed = True
        return event

    def _close(self, rid: str, now: float, kind: str, result: str) -> dict:
        state = self._stalls.get(rid)
        if state is None:
            return {}
        event = self._event(rid, now, kind, result if state.resumed else None)
        self._protected.discard(rid)
        del self._stalls[rid]
        return event

    def progress(self, rid: str, now: float) -> dict:
        return self._close(rid, now, "progress", "progress")

    def finish(self, rid: str, now: float) -> dict:
        return self._close(rid, now, "finish", "unfinished")


def _indices(mask: int):
    """Iterate batch indices of a subtree in batch order."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass(slots=True)
class _Node:
    members: int
    parent: _Node | None
    release: int = 0
    writes: int = 0
    need: int = 0
    penalty: float = 0.0

    def add(self, child: _Node, sign: int) -> None:
        self.release += sign * child.release
        self.writes += sign * child.writes
        self.need += sign * child.need
        self.penalty += sign * child.penalty


def _compact_tree(active, owners, reclaimable, writes, penalties):
    """Compress the active paths, including endpoints on internal nodes.

    A physical prefix page identifies one subtree by its active owners.
    Consecutive pages with the same owners therefore share a node. Inserting
    singleton request endpoints also handles identical paths and paths ending
    at a fork. The number of nodes is at most 2 * batch_size - 1.
    """
    nodes = {}
    for i, req in enumerate(active):
        parent = None
        for page in req.pages:
            mask = owners[page]
            if parent is not None and mask == parent.members:
                continue
            if mask not in nodes:
                nodes[mask] = _Node(mask, parent)
            elif nodes[mask].parent is not parent:
                return None
            parent = nodes[mask]
        bit = 1 << i
        if bit not in nodes:
            nodes[bit] = _Node(bit, parent)
        leaf = nodes[bit]
        leaf.need = req.need
        leaf.penalty = penalties[i]

    # Each releasable page contributes exactly once, at the lowest node that
    # contains all of its users. Dict insertion order is parent before child.
    for page in reclaimable:
        node = nodes[owners[page]]
        node.release += 1
        node.writes += page in writes
    for node in reversed(nodes.values()):
        if node.parent is not None:
            node.parent.add(node, 1)
    return nodes.values()


def choose_victims(
    active: Sequence[Active],
    page_state: Mapping[Hashable, PageState],
    deficit: int,
    *,
    joint: bool = False,
    G: float = 256,
    lam: float = 1.0,
    t_step: float = 1.0,
    t_out: float = 1.0,
    budget_ms: float | None = None,
    wait_weight: float = 0.0,
) -> Plan:
    """Choose whole requests without mutating their references or statuses.

    deficit is the next step's unsatisfied page demand after idle eviction.
    t_step and t_out must use the same units. Missing or inconsistent page
    metadata never earns release credit. If residual > 0 the full remaining
    batch cannot be guaranteed progress: shrink it or wait for a release.
    """
    started = time.perf_counter()
    if type(deficit) is not int or deficit < 0:
        raise ValueError("Expected a non-negative page deficit")
    if not all(math.isfinite(x) and x >= 0 for x in (G, lam, t_step, t_out, wait_weight)) or G == 0:
        raise ValueError("G must be positive and costs non-negative and finite")
    if budget_ms is not None and (not math.isfinite(budget_ms) or budget_ms < 0):
        raise ValueError("Invalid selection budget")
    if not deficit or len(active) < 2:
        return Plan((), frozenset(), frozenset(), 0, deficit, "none", None, 0.0,
                    (time.perf_counter() - started) * 1000, deficit, (), 0)
    deadline = started + budget_ms * .001 if budget_ms is not None else math.inf
    if len({row.rid for row in active}) != len(active):
        raise ValueError("Duplicate active request ID")

    blocked = 0
    available = 0
    penalties = []
    owners = {}
    invalid = set()
    for i, row in enumerate(active):
        if min(row.generated, row.prompt, row.need) < 0:
            raise ValueError("Negative request length or expansion")
        bit = 1 << i
        if row.protected or row.busy:
            blocked |= bit
        if not row.busy:
            available |= bit
        penalties.append(1 + row.generated / (G + row.generated))
        for page in row.pages:
            prior = owners.get(page, 0)
            if prior & bit:
                invalid.add(page)
            owners[page] = prior | bit

    reclaimable = set()
    writes = set()
    for page, mask in owners.items():
        state = page_state.get(page)
        if state is None or state.refs < mask.bit_count():
            invalid.add(page)
        elif not state.busy and state.refs == mask.bit_count() and page not in invalid:
            reclaimable.add(page)
            if not state.backed:
                writes.add(page)
    node_count = 0

    # A paused request often needs at least one other request to finish
    # before it can reacquire its pages. Forecast the first survivor to
    # exhaust its token budget. This is a proxy, not a release guarantee:
    # shared pages, future expansions and early EOS can change the wait.
    # Keep the one-page path linear by caching the two smallest budgets.
    forecast = joint and wait_weight > 0
    earliest = second = None
    if forecast:
        for i in _indices(available):
            steps = active[i].remaining
            if steps is None:
                forecast = False
                break
            if type(steps) is not int or steps < 0:
                raise ValueError("Expected nonnegative remaining token budget")
            item = (steps, 1 << i)
            if earliest is None or item < earliest:
                second, earliest = earliest, item
            elif second is None or item < second:
                second = item

    def until_release(mask):
        if not forecast or not mask:
            return 0
        for item in (earliest, second):
            if item is not None and not mask & item[1]:
                return item[0]
        return min((active[i].remaining for i in _indices(available & ~mask)), default=0)

    def wait_cost(mask):
        return wait_weight * t_step * until_release(mask) * mask.bit_count() if forecast else 0.0

    def plan(groups, path, fallback=None):
        chosen = sum(groups)  # the groups are disjoint bit masks
        released = frozenset(page for page in reclaimable if owners[page] & chosen == owners[page])
        written = released & writes
        by_group = tuple(tuple(active[i].rid for i in _indices(group)) for group in groups)
        ids = tuple(rid for group in by_group for rid in group)
        cancelled = sum(active[i].need for i in _indices(chosen))
        residual = max(0, deficit - len(released) - cancelled)
        cost = len(written) * t_out + lam * t_step * sum(penalties[i] for i in _indices(chosen))
        wait = wait_cost(chosen) if not fallback else 0.0
        return Plan(ids, released, written, cancelled, residual, path, fallback, cost + wait,
                    (time.perf_counter() - started) * 1000, deficit, by_group, node_count,
                    until_release(chosen) if not fallback else 0, wait)

    def order(i):
        req = active[i]
        return req.generated, -req.prompt, -i

    def baseline(reason=None):
        # SGLang's ordinary retraction order. Recompute the gap after every
        # pause. A cancelled expansion and an actually freed page are distinct.
        groups = []
        chosen = 0
        gap = deficit
        for i in sorted(_indices(available & ~blocked), key=order):
            bit = 1 << i
            if not (available & ~(chosen | bit)):
                break
            groups.append(bit)
            chosen |= bit
            gap -= active[i].need
            for page in active[i].pages:
                if page in reclaimable and owners[page] & chosen == owners[page]:
                    gap -= 1
            if gap <= 0:
                break
        # With only externally held pages and no cancelled expansion, pausing
        # this whole sequence would leave exactly the original shortage.
        return plan(groups if gap < deficit else [], "baseline", reason)

    if invalid:
        return baseline("incomplete")
    if not joint:
        return baseline()
    if time.perf_counter() >= deadline:
        return baseline("budget")

    if deficit == 1:
        # No tree construction or sorting. Count only this row's private pages.
        best = None
        for i in _indices(available & ~blocked):
            bit = 1 << i
            if not available & ~bit:
                continue
            release = copies = 0
            for page in active[i].pages:
                if owners[page] == bit and page in reclaimable:
                    release += 1
                    copies += page in writes
            if release + active[i].need:
                choice = (copies * t_out + lam * t_step * penalties[i] + wait_cost(bit), order(i), bit)
                if best is None or choice < best:
                    best = choice
        if time.perf_counter() >= deadline:
            return baseline("budget")
        if best is not None:
            return plan([best[-1]], "single")

    nodes = _compact_tree(active, owners, reclaimable, writes, penalties)
    if nodes is None:
        return baseline("topology")
    node_count = len(nodes)
    groups = []
    gap = deficit
    chosen = 0
    while gap > 0:
        winner = best_key = None
        for node in nodes:
            mask = node.members
            if mask & (blocked | chosen) or not available & ~(chosen | mask):
                continue
            if node.parent is not None and node.parent.members == mask:
                # An earlier selection made this branch unary. Credit its newly
                # exclusive prefix at the highest ancestor with the same mask.
                continue
            gain = node.release + node.need
            if not gain:
                continue
            cost = node.writes * t_out + lam * t_step * node.penalty + wait_cost(chosen | mask)
            # Prefer the least costly sufficient subtree. If none fits, first
            # maximize physical releases, not the cancelled expansion count.
            key = ((0, cost, mask.bit_count(), gain, mask) if gain >= gap else
                   (1, -node.release, cost, mask.bit_count(), mask))
            if best_key is None or key < best_key:
                winner, best_key = node, key
        if time.perf_counter() >= deadline:
            return baseline("budget")
        if winner is None:
            break
        groups.append(winner.members)
        chosen |= winner.members
        gap -= winner.release + winner.need
        parent = winner.parent
        while parent is not None:
            parent.add(winner, -1)
            parent.members &= ~winner.members
            parent = parent.parent
    return plan(groups, "subtree")
