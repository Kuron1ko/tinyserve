"""Page reservations and transfers for the worker-local KV hierarchy.

Each worker has one controller. Its history, temporary landing pages and
retraction snapshots draw from a single bounded host budget. CUDA copy
completion, rather than submission, transfers ownership of a page.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor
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


class PageTransfers:
    """Fence ownership after the last scatter/DMA on the caller's stream.

    With the fused backend, one scratch page per stream replaces 2*layers
    small host transfers. Import and eviction can run concurrently.
    """

    def __init__(self, caches, *, copier=None):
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

    def host_page(self):
        return torch.empty(self.shape, device="cpu", dtype=self.dtype, pin_memory=self.stream is not None)

    @torch.inference_mode()
    def copy(self, page: int, host: torch.Tensor, *, to_host: bool, stream=None):
        stream = self.stream if stream is None else stream
        if to_host and stream is not None:
            stream.wait_stream(torch.cuda.current_stream(self.caches[0].device))
        with torch.cuda.stream(stream):
            if self.copier is not None:
                # Allocate on the consuming stream, which also serializes all reuse.
                key = stream.cuda_stream
                if key not in self._scratch:
                    self._scratch[key] = self.caches[0].new_empty(self.shape)
                buffer = self._scratch[key]
                if to_host:
                    self.copier.copy_page(page, buffer, gather=True)
                    host.copy_(buffer, non_blocking=True)
                else:
                    buffer.copy_(host, non_blocking=True)
                    self.copier.copy_page(page, buffer, gather=False)
                return stream.record_event()
            for layer, pool in enumerate(self.caches):
                for slot in range(2):
                    cpu = host[layer, slot]
                    gpu = pool[slot, page]
                    dst, src = (cpu, gpu) if to_host else (gpu, cpu)
                    dst.copy_(src, non_blocking=True)
            if stream is None:
                return Done()
            return stream.record_event()
