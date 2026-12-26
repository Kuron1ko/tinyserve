"""Predict the change in P forward wall time through completion of the FIFO head."""
from collections import Counter
from math import fsum, isfinite

from .adaptive import slice_tokens


def head_forwards(head, short, head_count, scheduler, *, bypass):
    """One proposed decision followed by strict FIFO with the current ready queue.

    A batch is represented by the ordered (prior context, query count, finishes)
    triples that determine its calibration lookup. No future arrivals, KV
    allocation failures or further bypasses are assumed for this comparison.
    """
    full = scheduler.budget
    count = head_count if bypass else full
    start = head.computed_tokens
    step = [(start, count, False)]
    if bypass:
        step.append((short.computed_tokens, short.remaining, True))
    yield tuple(step)
    start += count
    while head.prompt_tokens - start > full:
        yield ((start, full, False),)
        start += full
    last = head.prompt_tokens - start
    final_step = [(start, last, True)]
    budget = full - last
    for rid in scheduler.fifo:
        if rid == head.request_id or (bypass and rid == short.request_id):
            continue
        if budget == 0 or len(final_step) >= scheduler.max_seqs:
            break
        job = scheduler.jobs[rid]
        count = slice_tokens(job.remaining, full, budget, scheduler.block)
        if not count:
            break
        done = count == job.remaining
        final_step.append((job.computed_tokens, count, done))
        if not done:
            break  # Strict FIFO keeps an unfinished request at the front.
        budget -= count
    yield tuple(final_step)


class PrefillCostGate:
    def __init__(self, model, max_extra_ms):
        if model is None:
            raise ValueError("fifo_cost requires a calibrated prefill cost model")
        if not isfinite(max_extra_ms):
            raise ValueError("prefill_cost_max_extra_ms must be finite")
        self.model = model
        self.max_extra_ms = max_extra_ms
        self.candidates = self.allowed = self.slower = self.uncovered = 0
        self.allowed_delta_ms = self.slower_delta_ms = 0.0

    def allows(self, head, short, head_count, scheduler):
        self.candidates += 1
        changed = Counter(head_forwards(head, short, head_count, scheduler, bypass=True))
        changed.subtract(head_forwards(head, short, head_count, scheduler, bypass=False))
        terms = []
        for batch, copies in changed.items():
            if copies == 0:
                continue  # Identical shape, including context and vocabulary projections.
            estimate = self.model.estimate_ms(list(batch))
            if estimate is None or not isfinite(estimate) or estimate <= 0:
                self.uncovered += 1
                return False
            terms.append(copies * estimate)
        delta = fsum(terms)
        if delta <= self.max_extra_ms:
            self.allowed += 1
            self.allowed_delta_ms += delta
            return True
        self.slower += 1
        self.slower_delta_ms += delta
        return False

    def metrics(self):
        return {"fifo_cost_candidates": self.candidates, "fifo_cost_allowed": self.allowed,
                "fifo_cost_rejected_slower": self.slower, "fifo_cost_rejected_uncovered": self.uncovered,
                "fifo_cost_allowed_delta_ms_sum": self.allowed_delta_ms,
                "fifo_cost_rejected_slower_delta_ms_sum": self.slower_delta_ms}


class PrefillWaitCostGate:
    """Balance one short request's estimated wait reduction against backlog delay."""
    def __init__(self, model):
        if model is None:
            raise ValueError("fifo_wait_cost requires a calibrated prefill cost model")
        self.model = model
        self.candidates = self.allowed = self.uncovered = self.rejected = 0
        self.gain_sum = self.charge_sum = self.allowed_gain_sum = self.allowed_charge_sum = 0.0

    def allows(self, head, short, head_count, scheduler):
        self.candidates += 1
        baseline = list(head_forwards(head, short, head_count, scheduler, bypass=False))
        candidate = list(head_forwards(head, short, head_count, scheduler, bypass=True))
        estimates = {}
        for step in (*baseline, *candidate):
            if step not in estimates:
                ms = self.model.estimate_ms(list(step))
                if ms is None or not isfinite(ms) or ms <= 0:
                    self.uncovered += 1
                    return False
                estimates[step] = ms
        normal_end = fsum(estimates[s] for s in baseline)
        bypass_end = fsum(estimates[s] for s in candidate)
        gain = max(0.0, normal_end - estimates[candidate[0]])
        # Each other already-admitted prefill job is charged the same positive
        # head delay. This is a heuristic in request-ms, not a guarantee.
        charge = (len(scheduler.jobs)-1) * max(0.0, bypass_end - normal_end)
        self.gain_sum += gain
        self.charge_sum += charge
        if gain <= charge:
            self.rejected += 1
            return False
        self.allowed += 1
        self.allowed_gain_sum += gain
        self.allowed_charge_sum += charge
        return True

    def metrics(self):
        return {"fifo_wait_cost_candidates": self.candidates, "fifo_wait_cost_allowed": self.allowed,
                "fifo_wait_cost_rejected_charge": self.rejected, "fifo_wait_cost_rejected_uncovered": self.uncovered,
                "fifo_wait_cost_gain_request_ms_sum": self.gain_sum, "fifo_wait_cost_charge_request_ms_sum": self.charge_sum,
                "fifo_wait_cost_allowed_gain_request_ms_sum": self.allowed_gain_sum,
                "fifo_wait_cost_allowed_charge_request_ms_sum": self.allowed_charge_sum}
