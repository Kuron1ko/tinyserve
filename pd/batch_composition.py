"""Optional host-side counts of real rows in completed inference forwards."""
import os
import threading


def enabled():
    return os.environ.get("TINYSERVE_BATCH_COMPOSITION") == "1"


class BatchComposition:
    def __init__(self):
        self.lock = threading.Lock()
        self.totals = {
            kind: dict(steps=0, prefill_rows=0, prefill_tokens=0, recompute_tokens=0,
                       decode_rows=0, graph_replay_steps=0)
            for kind in ("pure_prefill", "pure_decode", "mixed")
        }

    def record(self, batch, graph_replayed, *, decode_only=False):
        if not batch:
            return
        prefill_rows = prefill_tokens = recompute_tokens = decode_rows = 0
        for row in batch:
            # Use the immutable scheduling start. Upstream may already have
            # advanced req.num_computed_tokens before calling the model.
            prompt = max(0, min(row.num_new, row.req.prompt_len - row.num_computed))
            if decode_only or (not prompt and row.num_new == 1 and row.num_computed + 1 == row.req.num_tokens):
                decode_rows += 1
            else:
                prefill_rows += 1
                prefill_tokens += prompt
                recompute_tokens += row.num_new - prompt
        kind = "mixed" if prefill_rows and decode_rows else ("pure_prefill" if prefill_rows else "pure_decode")
        with self.lock:
            counters = self.totals[kind]
            counters["steps"] += 1
            counters["prefill_rows"] += prefill_rows
            counters["prefill_tokens"] += prefill_tokens
            counters["recompute_tokens"] += recompute_tokens
            counters["decode_rows"] += decode_rows
            counters["graph_replay_steps"] += int(graph_replayed)

    def snapshot(self):
        with self.lock:
            return {kind: counters.copy() for kind, counters in self.totals.items()}


def measurement_delta(before, after):
    if before.keys() != after.keys():
        raise ValueError("Worker set changed during batch composition measurement")
    deltas = {}
    for worker, start in before.items():
        end = after[worker]
        counters = {kind: {key: end[kind][key] - value for key, value in counts.items()}
                    for kind, counts in start.items()}
        if any(v < 0 for group in counters.values() for v in group.values()):
            raise ValueError(f"Batch composition counters reset for {worker}")
        deltas[worker] = counters
    return deltas
