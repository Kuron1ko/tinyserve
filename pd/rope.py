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
