"""Gather or scatter one KV transfer across all model layers in one CUDA launch."""
import warnings

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["page0", "page1"])
def _copy_pages(LAYERS, IDS, WIRE, n, page0, page1, INLINE: tl.constexpr,
                POOL: tl.constexpr, WIDTH: tl.constexpr, GATHER: tl.constexpr, TILE: tl.constexpr):
    # Wire layout is [layer, K/V, page in message, elements in page].
    row = tl.program_id(1)
    i = row % n
    layer_kv = row // n
    layer = layer_kv // 2
    kv = layer_kv % 2
    if INLINE:
        physical = tl.where(i == 0, page0, page1)
    else:
        physical = tl.load(IDS + i)
    base = tl.load(LAYERS + layer).to(tl.pointer_type(WIRE.dtype.element_ty))
    offset = tl.program_id(0) * TILE + tl.arange(0, TILE)
    wire = WIRE + row.to(tl.int64) * WIDTH + offset
    cache = base + (kv.to(tl.int64) * POOL + physical) * WIDTH + offset
    if GATHER:
        tl.store(wire, tl.load(cache, offset < WIDTH, 0), offset < WIDTH)
    else:
        tl.store(cache, tl.load(wire, offset < WIDTH, 0), offset < WIDTH)


@triton.jit(do_not_specialize=["p0", "p1", "p2", "p3"])
def _scatter4(LAYERS, SRC, p0, p1, p2, p3, ROWS: tl.constexpr, POOL: tl.constexpr,
              WIDTH: tl.constexpr, TILE: tl.constexpr):
    # Each pinned history page is contiguous across layers. Unlike the wire,
    # the staging buffer is [page, layer, K/V, token, head, dim].
    row = tl.program_id(1)
    i = row // ROWS
    layer_kv = row % ROWS
    layer = layer_kv // 2
    kv = layer_kv % 2
    page = tl.where(i < 2, tl.where(i == 0, p0, p1), tl.where(i == 2, p2, p3))
    base = tl.load(LAYERS + layer).to(tl.pointer_type(SRC.dtype.element_ty))
    d = tl.program_id(0) * TILE + tl.arange(0, TILE)
    src = SRC + row.to(tl.int64) * WIDTH + d
    dst = base + (kv.to(tl.int64) * POOL + page) * WIDTH + d
    tl.store(dst, tl.load(src, d < WIDTH, 0), d < WIDTH)


class LayerPageCopier:
    """The layer allocations stay alive for the lifetime of the pointer table."""

    def __init__(self, caches, *, cache_launcher=False):
        if type(cache_launcher) is not bool:
            raise ValueError("cache_launcher must be a boolean")
        self.caches = tuple(caches)
        first = self.caches[0]
        if first.ndim != 5 or first.shape[0] != 2 or not first.is_cuda:
            raise ValueError("Expected CUDA KV allocations [2,pages,tokens,heads,dim]")
        if any(t.shape != first.shape or t.dtype != first.dtype or
               t.device != first.device or not t.is_contiguous() for t in self.caches):
            raise ValueError("Layer KV allocations must share shape, device, dtype and contiguous layout")
        self.pool = first.shape[1]
        self.page_shape = tuple(first.shape[2:])
        self.width = first[0, 0].numel()
        self.ptrs = torch.tensor([t.data_ptr() for t in self.caches], device=first.device, dtype=torch.int64)
        # CompiledKernel's calling convention changed after Triton 3.2.0.
        self.cache_launcher = (cache_launcher and getattr(triton, "__version__", None) == "3.2.0"
                               and torch.version.cuda is not None and torch.version.hip is None
                               and isinstance(_copy_pages, triton.runtime.JITFunction))
        if cache_launcher and not self.cache_launcher:
            warnings.warn("Cached page launches require Triton 3.2.0 on CUDA. Using normal JIT dispatch.",
                          RuntimeWarning, stacklevel=2)
        self._launchers = {}
        self.launcher_hits = 0

    def _copy(self, page_ids, wire, gather):
        n = len(page_ids)
        if n == 0:
            return
        if min(page_ids) < 0 or max(page_ids) >= self.pool:
            raise IndexError("KV page outside physical pool")
        if not gather and len(set(page_ids)) != n:
            raise ValueError("Duplicate destination KV page")
        # History moves one page at a time, and a 512-token chunk uses two.
        # A blocking host-to-device IDs tensor here would drain the copy stream.
        inline = n <= 2
        ids = self.ptrs if inline else torch.tensor(page_ids, device=self.ptrs.device, dtype=torch.int32)
        grid = (triton.cdiv(self.width, 1024), len(self.caches) * 2 * n)
        return _copy_pages[grid](self.ptrs, ids, wire, n, page_ids[0], page_ids[-1], inline,
                                 self.pool, self.width, gather, 1024)

    def copy_page(self, page, buffer, *, gather):
        """Single page in [layer, K/V, tokens, heads, dim] transfer layout."""
        if (buffer.shape != (len(self.caches), 2, *self.page_shape) or
                not buffer.is_contiguous() or buffer.device != self.ptrs.device or
                buffer.dtype != self.caches[0].dtype):
            raise ValueError("Invalid single-page buffer")
        # Match the warm launch's pointer divisibility and scalar signature.
        # An offset view can be contiguous without being 16-byte aligned.
        if (not self.cache_launcher or buffer.data_ptr() % 16 or type(page) is not int
                or type(gather) is not bool or self.pool >= 2**31 or _copy_pages.pre_run_hooks):
            self._copy((page,), buffer, gather)
            return
        if not 0 <= page < self.pool:
            raise IndexError("KV page outside physical pool")
        if torch.cuda.current_device() != self.ptrs.device.index:
            raise ValueError("Cached page launch requires the pool's CUDA device")
        launch = self._launchers.get(gather)
        if launch is None:
            compiled = self._copy((page,), buffer, gather)
            self._launchers[gather] = compiled[(triton.cdiv(self.width, 1024), len(self.caches) * 2, 1)]
            return
        # Triton 3.2 takes only the six non-constexpr arguments and resolves
        # the current stream at each call. Neither scratch nor stream is bound.
        # n is always 1, and both page arguments use do_not_specialize.
        launch(self.ptrs, self.ptrs, buffer, 1, page, page)
        self.launcher_hits += 1

    def scatter4(self, page_ids, slab):
        """Scatter four independent history pages from dedicated GPU scratch."""
        expected = (4, len(self.caches), 2, *self.page_shape)
        if (slab.shape != expected or not slab.is_contiguous() or
                slab.device != self.ptrs.device or slab.dtype != self.caches[0].dtype):
            raise ValueError("Invalid four-page history buffer")
        if (len(page_ids) != 4 or any(type(p) is not int for p in page_ids)
                or len(set(page_ids)) != 4):
            raise ValueError("Expected four distinct integer page IDs")
        if min(page_ids) <= 0 or max(page_ids) >= self.pool:
            raise IndexError("History page outside physical pool")
        rows = len(self.caches) * 2
        # Pass all IDs inline. Creating a device ID tensor here can stall
        # the transfer stream until all four preceding H2Ds have finished.
        _scatter4[(triton.cdiv(self.width, 1024), 4 * rows)](
            self.ptrs, slab, *page_ids, rows, self.pool, self.width, 1024)

    def pack(self, page_ids):
        wire = self.caches[0].new_empty((len(self.caches), 2, len(page_ids), *self.page_shape))
        self._copy(page_ids, wire, True)
        return wire

    def unpack(self, page_ids, wire):
        expected = (len(self.caches), 2, len(page_ids), *self.page_shape)
        if (wire.shape != expected or not wire.is_contiguous() or
                wire.device != self.ptrs.device or wire.dtype != self.caches[0].dtype):
            raise ValueError("Invalid KV wire layout, device or dtype")
        self._copy(page_ids, wire, False)
