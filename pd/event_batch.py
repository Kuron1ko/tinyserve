"""Lossless V2 cache event framing for the existing worker result queue."""
import threading


_PACKET = "_cache_events"
_KINDS = frozenset(("cache_ref", "cache_idle", "cache_evict", "cache_move",
                    "cache_blocked", "location"))


class CacheEventBatch:
    """Group adjacent metadata only. Every other event is an ordering barrier."""

    def __init__(self, queue, limit):
        self.queue = queue
        self.limit = limit
        self.pending = []
        # With profiling enabled the P transport thread also emits send_done_put.
        self.lock = threading.Lock()

    def put(self, event):
        with self.lock:
            if event["kind"] in _KINDS:
                self.pending.append(event)
                if len(self.pending) >= self.limit:
                    self._flush()
            else:
                self._flush()
                self.queue.put(event)

    def flush(self):
        with self.lock:
            self._flush()

    def _flush(self):
        batch = self.pending
        if batch:
            self.queue.put(batch[0] if len(batch) == 1 else dict(kind=_PACKET, events=batch))
            # multiprocessing.Queue may pickle this packet after put() returns.
            self.pending = []


def unpack_events(message, limit):
    if message["kind"] != _PACKET:
        return (message,)
    events = message.get("events")
    if (not isinstance(events, list) or not 2 <= len(events) <= limit
            or any(not isinstance(e, dict) or e.get("kind") not in _KINDS for e in events)):
        raise ValueError("Invalid cache event batch")
    return events
