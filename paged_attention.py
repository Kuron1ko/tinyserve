"""Batched, forward-only paged attention for CUDA FP16/BF16 inference.

Queries stay packed; the GPU grid spans requests and query heads. Kernels read
K/V through the page table, map GQA heads without repeating K/V, and use online
softmax without materializing a context-length attention matrix. Prefill uses
bottom-right causal positions, including when a prefix is already cached.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode(Q, K, V, O, QSL, CUK, BT,
                  QS0: tl.constexpr, QS1: tl.constexpr,
                  KP: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
                  VP: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
                  BTS: tl.constexpr, H: tl.constexpr, GROUP: tl.constexpr,
                  D: tl.constexpr, PAGE: tl.constexpr, SCALE: tl.constexpr,
                  BD: tl.constexpr, BN: tl.constexpr,
                  PART_TOKENS: tl.constexpr = 0, PAGE_ALIGNED: tl.constexpr = False):
    req, head = tl.program_id(0), tl.program_id(1)
    length = tl.load(CUK + req + 1) - tl.load(CUK + req)
    if PAGE_ALIGNED:
        tl.static_assert(PART_TOKENS > 0)
        tl.static_assert(PART_TOKENS % BN == 0)
        tl.static_assert(PAGE % BN == 0)
        # The merge masks empty partitions, including stale graph scratch.
        if tl.program_id(2) * PART_TOKENS >= length:
            return
    row = tl.load(QSL + req)
    kv_head = head // GROUP
    dim = tl.arange(0, BD)
    q = tl.load(Q + row * QS0 + head * QS1 + dim, dim < D, 0).to(tl.float32)
    acc = tl.full((BD,), 0, tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    denom = tl.full((), 0, tl.float32)
    if PART_TOKENS:
        part = tl.program_id(2)
        begin = part * PART_TOKENS
        end = tl.minimum(length, begin + PART_TOKENS)
    else:
        begin, end = 0, length
    for start in range(begin, end, BN):
        pos = start + tl.arange(0, BN)
        valid = pos < length
        if PAGE_ALIGNED:
            # start < length and both partition and page boundaries align
            # with BN. A partial final tile still has a valid scalar page ID.
            block = tl.load(BT + req * BTS + start // PAGE)
            k_base = K + block * KP
            v_base = V + block * VP
        else:
            page = tl.load(BT + req * BTS + pos // PAGE, valid, 0)
            k_base = K + page[:, None] * KP
            v_base = V + page[:, None] * VP
        k = tl.load(k_base + (pos % PAGE)[:, None] * KT
                    + kv_head * KH + dim[None, :], valid[:, None] & (dim[None, :] < D), 0)
        score = tl.sum(k.to(tl.float32) * q[None, :], 1) * (SCALE * 1.4426950408889634)
        score = tl.where(valid, score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, 0))
        alpha = tl.exp2(maximum - new_max)
        weight = tl.exp2(score - new_max)
        v = tl.load(v_base + (pos % PAGE)[:, None] * VT
                    + kv_head * VH + dim[None, :], valid[:, None] & (dim[None, :] < D), 0)
        acc = acc * alpha + tl.sum(weight[:, None] * v.to(tl.float32), 0)
        denom = denom * alpha + tl.sum(weight, 0)
        maximum = new_max
    if PART_TOKENS:
        # One aligned FP32 numerator vector per partition; max and denominator
        # arrays follow the vectors. Empty partitions are masked by the merger.
        parts = tl.num_programs(2)
        total = tl.num_programs(0) * H * parts
        i = (req * H + head) * parts + part
        tl.store(O + i * D + dim, acc, (begin < length) & (dim < D))
        tl.store(O + total * D + i, maximum, begin < length)
        tl.store(O + total * (D + 1) + i, denom, begin < length)
    else:
        tl.store(O + row * H * D + head * D + dim, acc / denom, dim < D)


@triton.jit
def _merge_decode_parts(P, OUT, QSL, CUK, H: tl.constexpr, D: tl.constexpr,
                        parts, PART_TOKENS: tl.constexpr,
                        BD: tl.constexpr, BP: tl.constexpr):
    req, head = tl.program_id(0), tl.program_id(1)
    row = tl.load(QSL + req)
    length = tl.load(CUK + req + 1) - tl.load(CUK + req)
    part, dim = tl.arange(0, BP), tl.arange(0, BD)
    valid = (part < parts) & (part * PART_TOKENS < length)
    total = tl.num_programs(0) * H * parts
    i = (req * H + head) * parts + part
    maximum = tl.load(P + total * D + i, valid, -float("inf"))
    denom = tl.load(P + total * (D + 1) + i, valid, 0.)
    acc = tl.load(P + i[:, None] * D + dim[None, :], valid[:, None] & (dim[None, :] < D), 0.)
    weight = tl.exp2(maximum - tl.max(maximum, 0))
    out = tl.sum(acc * weight[:, None], 0) / tl.sum(denom * weight, 0)
    tl.store(OUT + (row * H + head) * D + dim, out, dim < D)


@triton.jit
def _paged_prefill(Q, K, V, O, QSL, CUK, BT,
                   QS0: tl.constexpr, QS1: tl.constexpr,
                   KP: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
                   VP: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
                   BTS: tl.constexpr, H: tl.constexpr, GROUP: tl.constexpr,
                   D: tl.constexpr, PAGE: tl.constexpr, SCALE: tl.constexpr,
                   BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   PAGE_ALIGNED: tl.constexpr = False, HISTORY_MASK: tl.constexpr = False):
    tile, req, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin = tl.load(QSL + req)
    q_len = tl.load(QSL + req + 1) - begin
    if HISTORY_MASK:
        # Visit adjacent GQA heads of a query tile together. Reindex each
        # request separately so ragged batches need no new launch metadata.
        pid = tile + tl.num_programs(0) * head
        tile, head = pid // H, pid % H
    kv_len = tl.load(CUK + req + 1) - tl.load(CUK + req)
    if tile * BM < q_len:
        rows = tile * BM + tl.arange(0, BM)
        dim = tl.arange(0, BD)
        q = tl.load(Q + (begin + rows[:, None]) * QS0 + head * QS1 + dim[None, :],
                    (rows[:, None] < q_len) & (dim[None, :] < D), 0)
        kv_head = head // GROUP
        # Query row zero is the first token of the suffix, not context position 0.
        q_pos = kv_len - q_len + rows
        end = tl.minimum(kv_len, kv_len - q_len + (tile + 1) * BM)
        acc = tl.full((BM, BD), 0, tl.float32)
        maximum = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.full((BM,), 0, tl.float32)
        if HISTORY_MASK:
            tl.static_assert(PAGE_ALIGNED)
            tl.static_assert(PAGE % BN == 0)
            tl.static_assert(BD == D)
            # All keys before this boundary precede even the first query in
            # the tile. Keep the original BN order and carry the same online
            # softmax state into the causal tail, including unaligned suffixes.
            split = ((kv_len - q_len + tile * BM) // BN) * BN
            next_page = tl.load(BT + req * BTS)
            for start in range(0, split, BN):
                block = next_page
                # The last lookahead is at split, before kv_len for any
                # active tile, including a one-row suffix.
                next_page = tl.load(BT + req * BTS + (start + BN) // PAGE)
                offset = start % PAGE + tl.arange(0, BN)
                k = tl.load(K + block * KP + offset[None, :] * KT + kv_head * KH + dim[:, None])
                # Removing tl.where lets the compiler fuse scale and max
                # subtraction. Round the product as in the masked path.
                scale = tl.full((1, 1), SCALE * 1.4426950408889634, tl.float32)
                score = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
                                                  args=[tl.dot(q, k), scale], dtype=tl.float32,
                                                  is_pure=True, pack=1)
                new_max = tl.maximum(maximum, tl.max(score, 1))
                alpha = tl.exp2(maximum - new_max)
                weight = tl.exp2(score - new_max[:, None])
                v = tl.load(V + block * VP + offset[:, None] * VT + kv_head * VH + dim[None, :])
                acc = acc * alpha[:, None] + tl.dot(weight.to(q.dtype), v)
                denom = denom * alpha + tl.sum(weight, 1)
                maximum = new_max
        else:
            split = 0
        # The causal tail has only one or two blocks on the fast path.
        for start in tl.range(split, end, BN, num_stages=1 if HISTORY_MASK else (2 if PAGE_ALIGNED else 3)):
            pos = start + tl.arange(0, BN)
            valid = pos < kv_len
            if PAGE_ALIGNED:
                # start < end <= kv_len and PAGE is a multiple of BN. Even a
                # partial final tile has exactly one valid physical page ID.
                block = tl.load(BT + req * BTS + start // PAGE)
                k_base = K + block * KP
                v_base = V + block * VP
            else:
                page = tl.load(BT + req * BTS + pos // PAGE, valid, 0)
                k_base = K + page[None, :] * KP
                v_base = V + page[:, None] * VP
            k = tl.load(k_base + (pos % PAGE)[None, :] * KT
                        + kv_head * KH + dim[:, None], (dim[:, None] < D) & valid[None, :], 0)
            score = tl.dot(q, k) * (SCALE * 1.4426950408889634)
            score = tl.where(valid[None, :] & (pos[None, :] <= q_pos[:, None]),
                             score, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            alpha = tl.exp2(maximum - new_max)
            weight = tl.exp2(score - new_max[:, None])
            v = tl.load(v_base + (pos % PAGE)[:, None] * VT
                        + kv_head * VH + dim[None, :], valid[:, None] & (dim[None, :] < D), 0)
            acc = acc * alpha[:, None] + tl.dot(weight.to(q.dtype), v)
            denom = denom * alpha + tl.sum(weight, 1)
            maximum = new_max
        result = acc / denom[:, None]
        tl.store(O + (begin + rows[:, None]) * H * D + head * D + dim[None, :], result,
                 (rows[:, None] < q_len) & (dim[None, :] < D))


def paged_attention(q, k_cache, v_cache, meta, scale, *, split_decode=False, split_min_context=None):
    """One kernel launch for the entire batch; metadata lengths are device inputs.

    Metadata is produced/validated by Runner._prepare. No request loop, host
    length reads, CPU synchronization, dense KV gather or explicit head repeat.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("Expected Q[T,H,D] and K/V[pages,page_size,kv_heads,D]")
    if q.dtype not in (torch.float16, torch.bfloat16) or k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise ValueError("Triton paged attention requires matching FP16 or BF16 Q/K/V")
    if not q.is_cuda or any(t.device != q.device for t in
                           (k_cache, v_cache, meta.query_start_loc, meta.cu_seqlens_k, meta.block_table)):
        raise ValueError("Attention tensors and metadata must be on the same CUDA device")
    h, d = q.shape[1:]
    hkv = k_cache.shape[2]
    if hkv < 1 or h % hkv or d != k_cache.shape[3] or not 16 <= d <= 256:
        raise ValueError("Require Hq divisible by Hkv and matching head dimensions in [16,256]")
    if any(t.stride(-1) != 1 for t in (q, k_cache, v_cache, meta.block_table)):
        raise ValueError("Attention tensors require contiguous last dimensions")
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if meta.num_seqs == 0 or q.shape[0] == 0:
        return out
    # With a single request/head CTA the context scan is entirely serial in
    # 64-token tiles. A graph uses the configured length bound at capture.
    # At 16K a fixed 256-token split creates 64 parts and silently falls
    # back to serial decode. Keep the same 32-part scratch/merge bound.
    partition_tokens = 512 if meta.max_seq_len > 8192 else 256
    parts = 1
    if split_decode and meta.max_query_len == 1:
        # A second eager launch costs more than it saves for short contexts.
        # Larger batches already expose parallelism across requests/heads.
        threshold = split_min_context if split_min_context is not None else (1024 if meta.num_seqs <= 8 else 1536)
        if meta.max_seq_len >= threshold:
            parts = triton.cdiv(meta.max_seq_len, partition_tokens)
    use_parts = 1 < parts <= 32
    if use_parts:
        total = meta.num_seqs * h * parts
        partial = torch.empty(total * (d + 2), dtype=torch.float32, device=q.device)
    args = (q, k_cache, v_cache, partial if use_parts else out, meta.query_start_loc, meta.cu_seqlens_k, meta.block_table,
            q.stride(0), q.stride(1), *k_cache.stride()[:3], *v_cache.stride()[:3],
            meta.block_table.stride(0), h, h // hkv, d, k_cache.shape[1], scale,
            triton.next_power_of_2(d))
    if use_parts:
        aligned = bool(getattr(meta, "decode_tiles", False) and k_cache.shape[1] % 64 == 0)
        _paged_decode[(meta.num_seqs, h, parts)](
            *args, BN=64, PART_TOKENS=partition_tokens, PAGE_ALIGNED=aligned, num_warps=4)
        _merge_decode_parts[(meta.num_seqs, h)](
            partial, out, meta.query_start_loc, meta.cu_seqlens_k, h, d, parts,
            partition_tokens, triton.next_power_of_2(d), triton.next_power_of_2(parts), num_warps=4)
    elif meta.max_query_len == 1:
        _paged_decode[(meta.num_seqs, h)](*args, BN=64, num_warps=4)
    elif (getattr(meta, "prefill_tiles", False) and meta.max_query_len >= 256
          and d == 128 and q.dtype == torch.bfloat16 and k_cache.shape[1] % 64 == 0):
        _paged_prefill[(triton.cdiv(meta.max_query_len, 32), meta.num_seqs, h)](
            *args, BM=32, BN=64, PAGE_ALIGNED=True,
            HISTORY_MASK=bool(getattr(meta, "prefill_history_mask", False)), num_warps=4, num_stages=2)
    else:
        _paged_prefill[(triton.cdiv(meta.max_query_len, 16), meta.num_seqs, h)](
            *args, BM=16, BN=64, num_warps=4)
    return out


def warmup(k_cache, v_cache, query_heads, table_width, *, split_decode=False, prefill_tiles=False,
           decode_tiles=False, prefill_history_mask=False):
    """Compile both paths before accepting requests, using the read-only null page."""
    from types import SimpleNamespace
    q = torch.zeros((2, query_heads, k_cache.shape[-1]), dtype=k_cache.dtype, device=k_cache.device)
    lengths = torch.tensor([0, 2], dtype=torch.int32, device=q.device)
    meta = SimpleNamespace(query_start_loc=lengths, cu_seqlens_k=lengths,
        block_table=torch.zeros((1, table_width), dtype=torch.int32, device=q.device),
        num_seqs=1, max_query_len=2, max_seq_len=2, decode_tiles=decode_tiles)
    paged_attention(q, k_cache, v_cache, meta, q.shape[-1] ** -0.5)
    if prefill_tiles:
        # A larger grid is sufficient to specialize the same kernel while
        # the device-side query length still limits writes to two rows.
        meta.max_query_len = 256
        meta.prefill_tiles = True
        meta.prefill_history_mask = prefill_history_mask
        paged_attention(q, k_cache, v_cache, meta, q.shape[-1] ** -0.5)
    meta.query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=q.device)
    meta.max_query_len = 1
    paged_attention(q[:1], k_cache, v_cache, meta, q.shape[-1] ** -0.5)
    if split_decode:
        # Cover reduction widths 4..32 and the Triton runtime scalar
        # specializations at 16/32 partitions before measuring user requests.
        for parts in (4, 8, 9, 16, 17, 32):
            if (parts - 1) * 256 < table_width * k_cache.shape[1]:
                meta.max_seq_len = parts * 256
                paged_attention(q[:1], k_cache, v_cache, meta, q.shape[-1] ** -0.5, split_decode=True)
        if table_width * k_cache.shape[1] > 8192:
            for parts in (17, 32):
                meta.max_seq_len = parts * 512
                paged_attention(q[:1], k_cache, v_cache, meta, q.shape[-1] ** -0.5, split_decode=True)
    torch.cuda.synchronize(q.device)
