"""Rotate projected Q/K and scatter KV for a packed step in one CUDA launch."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_store(Q, K, V, COS, SIN, SLOTS, CACHE, H: tl.constexpr, HK: tl.constexpr,
                HALF: tl.constexpr, PLANE: tl.constexpr):
    # One warp owns both halves of one head. Every Q element has exactly
    # one reader and one writer, so the Q projection can be rotated in place.
    idx = tl.program_id(0)
    token = idx // (H + HK)
    head = idx % (H + HK)
    d = tl.arange(0, HALF)
    c = tl.load(COS + token * HALF + d)
    s = tl.load(SIN + token * HALF + d)
    if head < H:
        loc = (token * H + head) * (HALF * 2) + d
        lo = tl.load(Q + loc).to(tl.float32)
        hi = tl.load(Q + loc + HALF).to(tl.float32)
        tl.store(Q + loc, lo * c - hi * s)
        tl.store(Q + loc + HALF, hi * c + lo * s)
    else:
        slot = tl.load(SLOTS + token)
        # Slot 0 is reserved for graph padding. Multiple dummy rows must
        # not race on the same cache address.
        if slot != 0:
            kh = head - H
            loc = (token * HK + kh) * (HALF * 2) + d
            dst = (slot.to(tl.int64) * HK + kh) * (HALF * 2) + d
            lo = tl.load(K + loc).to(tl.float32)
            hi = tl.load(K + loc + HALF).to(tl.float32)
            tl.store(CACHE + dst, lo * c - hi * s)
            tl.store(CACHE + dst + HALF, hi * c + lo * s)
            tl.store(CACHE + dst + PLANE, tl.load(V + loc))
            tl.store(CACHE + dst + PLANE + HALF, tl.load(V + loc + HALF))


def rotate_and_store(q, k, v, cos, sin, slots, cache):
    """Q, K and V are fresh dense projections. Cache is [2, pages, block, Hkv, D]."""
    n, heads, dim = q.shape
    hk = k.shape[1]
    if (not q.is_cuda or dim not in (32, 64, 128, 256) or slots.shape != (n,)
            or k.shape != (n, hk, dim) or v.shape != k.shape
            or cache.ndim != 5 or cache.shape[0] != 2 or cache.shape[3:] != (hk, dim)
            or cos.shape != (n, dim // 2) or sin.shape != cos.shape
            or not (q.dtype == k.dtype == v.dtype == cache.dtype)
            or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or cos.dtype != torch.float32 or sin.dtype != torch.float32
            or slots.dtype not in (torch.int32, torch.int64)
            or any(not t.is_contiguous() or t.device != q.device for t in (q, k, v, slots, cos, sin, cache))):
        raise ValueError("Expected dense CUDA Q/K/V, FP32 RoPE tables, integer slots and a matching page pool")
    if n:
        # Keep PyTorch's two FP32 products rounded separately before the sum.
        _rope_store[(n * (heads + hk),)](q, k, v, cos, sin, slots, cache, heads, hk, dim // 2,
                                         cache.stride(0), num_warps=1, enable_fp_fusion=False)
    return q


@triton.jit
def _packed_rope_store(Q, K, V, COS, SIN, SLOTS, CACHE, OUT,
                       SQ: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr,
                       H: tl.constexpr, HK: tl.constexpr, HALF: tl.constexpr, PLANE: tl.constexpr):
    idx = tl.program_id(0)
    token = idx // (H + HK)
    head = idx % (H + HK)
    d = tl.arange(0, HALF)
    c = tl.load(COS + token * HALF + d)
    s = tl.load(SIN + token * HALF + d)
    if head < H:
        src = token.to(tl.int64) * SQ + head * (HALF * 2) + d
        dst = (token * H + head) * (HALF * 2) + d
        lo = tl.load(Q + src).to(tl.float32)
        hi = tl.load(Q + src + HALF).to(tl.float32)
        tl.store(OUT + dst, lo * c - hi * s)
        tl.store(OUT + dst + HALF, hi * c + lo * s)
    else:
        slot = tl.load(SLOTS + token)
        if (slot > 0) & (slot < PLANE // (HK * HALF * 2)):
            kh = head - H
            offset = kh * (HALF * 2) + d
            src_k = token.to(tl.int64) * SK + offset
            src_v = token.to(tl.int64) * SV + offset
            dst = (slot.to(tl.int64) * HK + kh) * (HALF * 2) + d
            lo = tl.load(K + src_k).to(tl.float32)
            hi = tl.load(K + src_k + HALF).to(tl.float32)
            tl.store(CACHE + dst, lo * c - hi * s)
            tl.store(CACHE + dst + HALF, hi * c + lo * s)
            tl.store(CACHE + dst + PLANE, tl.load(V + src_v))
            tl.store(CACHE + dst + PLANE + HALF, tl.load(V + src_v + HALF))


def _check_packed_storage(projections, tables, cache):
    # Only CPU-side metadata is inspected, including during graph capture.
    # Split views interleave across rows, so testing storage identity alone
    # would reject the intended layout. Each row must fit within its pitch.
    start = cache.data_ptr()
    stop = start + cache.numel() * cache.element_size()
    rows = []
    for x in projections:
        n, h, d = x.shape
        stride = x.stride(0)
        if x.stride(2) != 1 or (h > 1 and x.stride(1) != d) or stride < h * d:
            raise ValueError("Expected contiguous heads and non-overlapping projection rows")
        pitch, width = stride * x.element_size(), h * d * x.element_size()
        lo = x.data_ptr()
        hi = lo + (n - 1) * pitch + width
        if lo < stop and start < hi:
            raise ValueError("Projection overlaps cache")
        for first, end, step, size in rows:
            if lo < end and first < hi:
                # Interleaved projections must share a pitch, and their
                # intervals within that pitch must never intersect.
                if pitch != step or not size <= (lo - first) % pitch <= pitch - width:
                    raise ValueError("Overlapping Q/K/V projections")
        rows.append((lo, hi, pitch, width))
    for x in tables:
        if x.data_ptr() < stop and start < x.data_ptr() + x.numel() * x.element_size():
            raise ValueError("RoPE table or slot mapping overlaps cache")


def rotate_packed_and_store(q, k, v, cos, sin, slots, cache):
    """Read split [T,H,D] projections and return fresh, dense rotated Q.

    Q/K normalization may have made either view dense. The scheduler owns
    unique nonzero slots for live rows, with slot zero reserved for padding.
    """
    if any(x.ndim != 3 for x in (q, k, v)):
        raise ValueError("Expected three-dimensional Q/K/V")
    n, heads, dim = q.shape
    hk = k.shape[1]
    if (not q.is_cuda or not heads or not hk or dim not in (32, 64, 128, 256)
            or k.shape != (n, hk, dim) or v.shape != k.shape or slots.shape != (n,)
            or cache.ndim != 5 or cache.shape[0] != 2 or cache.shape[3:] != (hk, dim) or not cache.numel()
            or cos.shape != (n, dim // 2) or sin.shape != cos.shape
            or not (q.dtype == k.dtype == v.dtype == cache.dtype)
            or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or cos.dtype != torch.float32 or sin.dtype != torch.float32
            or slots.dtype not in (torch.int32, torch.int64)
            or any(t.device != q.device for t in (k, v, slots, cos, sin, cache))
            or any(not t.is_contiguous() for t in (slots, cos, sin, cache))):
        raise ValueError("Expected CUDA Q/K/V, dense FP32 RoPE tables, integer slots and a matching page pool")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if n:
        _check_packed_storage((q, k, v), (cos, sin, slots), cache)
        _packed_rope_store[(n * (heads + hk),)](
            q, k, v, cos, sin, slots, cache, out, q.stride(0), k.stride(0), v.stride(0),
            heads, hk, dim // 2, cache.stride(0), num_warps=1, enable_fp_fusion=False)
    return out
