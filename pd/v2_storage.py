"""Page reservations and transfers for the worker-local KV hierarchy.

Each worker has one controller. Its history, temporary landing pages and
retraction snapshots draw from a single bounded host budget. CUDA copy
completion, rather than submission, transfers ownership of a page.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil, floor
import threading
import time
from typing import Protocol

import torch


@dataclass(frozen=True)
class Watermarks:
    capacity: int
    high: float
    low: float

    def __post_init__(self):
        if self.capacity < 0 or not 0 <= self.low < self.high <= 1:
            raise ValueError("Require nonnegative capacity and 0 <= low < high <= 1")

    @property
    def start(self) -> int:
        return ceil(self.capacity * self.high)

    @property
    def stop(self) -> int:
        return floor(self.capacity * self.low)


class Fence(Protocol):
    def query(self) -> bool: ...


class StorageWrite(Fence, Protocol):
    """A completed write may have failed. Only success permits freeing L2."""

    def successful(self) -> bool: ...


class SSDStore(Protocol):
    """V2 defines the asynchronous L3 contract. No SSD I/O is enabled.

    A caller owns src/dst until the returned event completes. Keys include
    model/geometry, the prefix chain and a version for fencing stale I/O.
    A future implementation must remove expired idle pages before cold leaves.
    """

    watermarks: Watermarks

    def write(self, key: str, version: int, src: torch.Tensor) -> StorageWrite: ...
    def read(self, key: str, version: int, dst: torch.Tensor) -> StorageWrite: ...
    def delete(self, key: str, version: int) -> StorageWrite: ...
    def expired(self, key: str, version: int, now: float) -> bool: ...


class HostBudget:
    """Internal pages count from the first D2H enqueue through the last read."""

    def __init__(self, watermarks: Watermarks):
        self.watermarks = watermarks
        self.history = self.external = self.peak = 0

    @property
    def used(self):
        return self.history + self.external

    @property
    def free(self):
        return self.watermarks.capacity - self.used

    def reserve(self, count, *, external=False):
        if count < 0:
            raise ValueError("Negative host page count")
        if count > self.free:
            return False
        if external:
            self.external += count
        else:
            self.history += count
        self.peak = max(self.peak, self.used)
        return True

    def release(self, count, *, external=False):
        if not 0 <= count <= (self.external if external else self.history):
            raise ValueError("Host page accounting underflow")
        if external:
            self.external -= count
        else:
            self.history -= count


class Done:
    def query(self):
        return True


class SubmittedCopy:
    """The host task is only the first fence. Its result is the device fence."""
    def __init__(self, future):
        self.future = future

    def query(self):
        return self.future.done() and self.future.result()[0].query()

    def durations(self):
        _, queued, started, submitted = self.future.result()
        return dict(dispatch_wait_ms=1000*(started-queued), worker_submit_ms=1000*(submitted-started))


class PageTransfers:
    """Fence ownership after the last scatter/DMA on the caller's stream.

    With the fused backend, one scratch page per thread and stream replaces 2*layers
    small host transfers. Import and eviction can run concurrently.
    """

    def __init__(self, caches, *, copier=None, scatter4=False):
        if type(scatter4) is not bool:
            raise ValueError("scatter4 must be a boolean")
        self.caches = tuple(caches)
        first = self.caches[0]
        if first.ndim != 5 or first.shape[0] != 2 or any(
            t.shape != first.shape or t.dtype != first.dtype or
            t.device != first.device or not t.is_contiguous() for t in self.caches
        ):
            raise ValueError("Expected contiguous layers of [K/V, pages, tokens, heads, dim]")
        self.shape = (len(self.caches), 2, *first.shape[2:])
        self.dtype = first.dtype
        self.page_bytes = len(self.caches) * first[:, 0].numel() * first.element_size()
        self.stream = torch.cuda.Stream(device=first.device) if first.is_cuda else None
        if copier is not None and (not first.is_cuda or len(copier.caches) != len(self.caches)
                                   or any(a is not b for a, b in zip(copier.caches, self.caches))):
            raise ValueError("Page copier must address this CUDA pool")
        self.copier = copier
        self._scratch = {}
        self.scatter4 = False
        if scatter4 and copier is not None:
            from .page_copy import LayerPageCopier
            self.scatter4 = isinstance(copier, LayerPageCopier)
        self.scatter4_calls = 0
        self._scatter4_scratch = {}
        self._pool = None
        self._failure = None

    def start_dispatch(self):
        if self._pool is not None:
            raise RuntimeError("History dispatcher is already running")
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="history-copy")
        try:
            if self.stream is not None:
                pool.submit(torch.cuda.set_device, self.caches[0].device).result()
        except BaseException:
            pool.shutdown(wait=True)
            raise
        self._pool = pool

    def close_dispatch(self):
        """Drain host submissions before device sync, teardown, or reset."""
        if self._pool is None:
            return
        self._pool.shutdown(wait=True)
        self._pool = None
        if self.stream is not None:
            self.stream.synchronize()
        if self._failure is not None:
            raise RuntimeError("Failed to submit a history transfer") from self._failure

    def submit_history(self, page, host, *, to_host):
        return self._submit(self.copy, page, host, to_host)

    def submit_history_batch(self, pages, hosts, *, to_host):
        """One FIFO entry and one completion fence for a same-direction run.

        The controller may reuse the input lists as soon as this returns.
        Keep each page's layout, host allocation and actual DMA unchanged.
        """
        pages, hosts = tuple(pages), tuple(hosts)
        if not pages or len(pages) != len(hosts):
            raise ValueError("Expected equally many nonempty history pages and host buffers")
        if min(pages) <= 0 or max(pages) >= self.caches[0].shape[1]:
            raise IndexError("History page outside physical pool")
        if len(set(pages)) != len(pages):
            raise ValueError("Duplicate history page")
        if to_host and len({host.data_ptr() for host in hosts}) != len(hosts):
            raise ValueError("Duplicate history destination buffer")
        return self._submit(self._copy_history_batch, pages, hosts, to_host)

    def _submit(self, operation, pages, hosts, to_host):
        if self._pool is None:
            return operation(pages, hosts, to_host=to_host)
        # A controller metadata slot and a GPU page stay leased for every
        # outstanding move. Their counts bound this single FIFO.
        ready = None
        if to_host and self.stream is not None:
            ready = torch.cuda.current_stream(self.caches[0].device).record_event()
        queued = time.monotonic()

        def launch():
            try:
                started = time.monotonic()
                if ready is not None:
                    self.stream.wait_event(ready)
                event = operation(pages, hosts, to_host=to_host, producer_ready=ready is not None)
                return event, queued, started, time.monotonic()
            except BaseException as exc:
                self._failure = exc
                raise

        return SubmittedCopy(self._pool.submit(launch))

    def host_page(self):
        return torch.empty(self.shape, device="cpu", dtype=self.dtype, pin_memory=self.stream is not None)

    @torch.inference_mode()
    def _copy_history_batch(self, pages, hosts, *, to_host, producer_ready=False):
        stream = self.stream
        if to_host and stream is not None and not producer_ready:
            stream.wait_stream(torch.cuda.current_stream(self.caches[0].device))
        with torch.cuda.stream(stream):
            if self.scatter4 and not to_host and len(pages) == 4:
                # Do not alias the ordinary scratch or another submitter.
                # The next use on this thread/stream follows the scatter.
                key = threading.get_ident(), stream.cuda_stream
                if key not in self._scatter4_scratch:
                    slab = self.caches[0].new_empty((4, *self.shape))
                    self._scatter4_scratch[key] = slab, slab.unbind()
                slab, segments = self._scatter4_scratch[key]
                for segment, host in zip(segments, hosts):
                    segment.copy_(host, non_blocking=True)
                self.copier.scatter4(pages, slab)
                self.scatter4_calls += 1
            else:
                for page, host in zip(pages, hosts):
                    self._copy_page(page, host, to_host=to_host, stream=stream)
            # All gathers, scatters and copies use this one ordered stream.
            return stream.record_event() if stream is not None else Done()

    @torch.inference_mode()
    def copy(self, page: int, host: torch.Tensor, *, to_host: bool, stream=None, producer_ready=False):
        stream = self.stream if stream is None else stream
        if to_host and stream is not None and not producer_ready:
            stream.wait_stream(torch.cuda.current_stream(self.caches[0].device))
        with torch.cuda.stream(stream):
            self._copy_page(page, host, to_host=to_host, stream=stream)
            return stream.record_event() if stream is not None else Done()

    @torch.inference_mode()
    def restore_prefix(self, pages, pins, *, stream):
        """Upload retained L2 pages on the caller's active import stream.

        All copies precede the staged suffix and its single completion
        event. The controller keeps the pins and destinations until then.
        """
        if len(pages) != len(pins) or len(set(pages)) != len(pages) or any(
                p <= 0 or p >= self.caches[0].shape[1] for p in pages):
            raise ValueError("Invalid staged history destinations")
        for page, pin in zip(pages, pins):
            self._copy_page(page, pin.host, to_host=False, stream=stream)

    def _copy_page(self, page, host, *, to_host, stream):
        if self.copier is not None:
            # A stream handle may be recycled across workers. Two callers
            # can interleave gather/DMA pairs even on the very same stream.
            key = threading.get_ident(), stream.cuda_stream
            if key not in self._scratch:
                self._scratch[key] = self.caches[0].new_empty(self.shape)
            buffer = self._scratch[key]
            if to_host:
                self.copier.copy_page(page, buffer, gather=True)
                host.copy_(buffer, non_blocking=True)
            else:
                buffer.copy_(host, non_blocking=True)
                self.copier.copy_page(page, buffer, gather=False)
            return
        for layer, pool in enumerate(self.caches):
            for slot in range(2):
                cpu = host[layer, slot]
                gpu = pool[slot, page]
                dst, src = (cpu, gpu) if to_host else (gpu, cpu)
                dst.copy_(src, non_blocking=True)
