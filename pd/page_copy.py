"""Gather or scatter one KV transfer across all model layers in one CUDA launch."""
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


class LayerPageCopier:
    """The layer allocations stay alive for the lifetime of the pointer table."""

    def __init__(self, caches):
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
        _copy_pages[grid](self.ptrs, ids, wire, n, page_ids[0], page_ids[-1], inline,
                          self.pool, self.width, gather, 1024)

    def copy_page(self, page, buffer, *, gather):
        """Single page in [layer, K/V, tokens, heads, dim] transfer layout."""
        if (buffer.shape != (len(self.caches), 2, *self.page_shape) or
                not buffer.is_contiguous() or buffer.device != self.ptrs.device or
                buffer.dtype != self.caches[0].dtype):
            raise ValueError("Invalid single-page buffer")
        self._copy((page,), buffer, gather)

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
