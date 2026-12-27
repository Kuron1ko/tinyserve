"""Numerical/structural GPU tests; skip only when CUDA/Triton are unavailable."""
import importlib.util
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

GPU = torch.cuda.is_available() and importlib.util.find_spec("triton") is not None


class BackendSelectionTests(unittest.TestCase):
    def test_missing_requested_backend_does_not_fall_back(self):
        from serve import Config
        with patch("serve.FLASH_ATTN_AVAILABLE", False), patch("serve.FLASH_ATTN_IMPORT_ERROR", "test missing"):
            with self.assertRaisesRegex(RuntimeError, "flash_attn is unavailable"):
                Config(model="unused", attention_backend="flash_attn")
        with patch.dict("sys.modules", {"paged_attention": None}):
            with self.assertRaisesRegex(RuntimeError, "No reference fallback"):
                Config(model="unused", attention_backend="triton")

    def test_pd_default_and_explicit_reference(self):
        from pd.config import PDConfig
        from pd_server import build_parser
        from serve import Config
        self.assertEqual(PDConfig(model="unused").attention_backend, "triton")
        self.assertEqual(build_parser().get_default("attention_backend"), "triton")
        self.assertEqual(Config(model="unused", attention_backend="torch").attention_backend, "torch")


def make_case(spec, heads=12, kv_heads=2, dim=128, dtype=torch.bfloat16, page_size=256):
    """spec contains (query length, total context); scatter pages and poison tails."""
    torch.manual_seed(17)
    counts = [(length + page_size - 1) // page_size for _, length in spec]
    pages = torch.randperm(sum(counts)) + 1
    k = torch.full((len(pages) + 1, page_size, kv_heads, dim), float("nan"), dtype=dtype, device="cuda")
    v = torch.full_like(k, float("nan"))
    # Unused block-table entries deliberately point out of range. Validity must
    # be determined before dereferencing either the table or the K/V page.
    bt = torch.full((len(spec), max(counts) + 1), len(pages) + 100, dtype=torch.int32)
    qsl, cuk, cursor, dense = [0], [0], 0, []
    for i, ((ql, length), count) in enumerate(zip(spec, counts)):
        ids = pages[cursor:cursor + count]
        cursor += count
        bt[i, :count] = ids
        kd = torch.randn((length, kv_heads, dim), device="cuda", dtype=dtype)
        vd = torch.randn_like(kd)
        positions = torch.arange(length, device="cuda")
        slots = ids.to("cuda")[positions // page_size] * page_size + positions % page_size
        k.view(-1, kv_heads, dim)[slots] = kd
        v.view(-1, kv_heads, dim)[slots] = vd
        qsl.append(qsl[-1] + ql)
        cuk.append(cuk[-1] + length)
        dense.append((kd, vd))
    # Noncontiguous token stride matches tensors sliced from packed projections.
    q = torch.randn((qsl[-1], heads * 2, dim), device="cuda", dtype=dtype)[:, :heads]
    meta = SimpleNamespace(query_start_loc=torch.tensor(qsl, device="cuda", dtype=torch.int32),
        cu_seqlens_k=torch.tensor(cuk, device="cuda", dtype=torch.int32), block_table=bt.to("cuda"),
        num_seqs=len(spec), max_query_len=max(s[0] for s in spec), max_seq_len=max(s[1] for s in spec),
        query_start_loc_cpu=qsl, seq_lens_cpu=[s[1] for s in spec])
    return q, k, v, meta, dense


def dense_oracle(q, meta, dense):
    """Independent FP32 matmul + softmax oracle (not another fused backend)."""
    parts = []
    for i, (k, v) in enumerate(dense):
        start, end = meta.query_start_loc_cpu[i:i+2]
        qi = q[start:end].transpose(0, 1).float()
        length, hkv = k.shape[:2]
        k = k.transpose(0, 1).float().repeat_interleave(q.shape[1] // hkv, 0)
        v = v.transpose(0, 1).float().repeat_interleave(q.shape[1] // hkv, 0)
        score = qi @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
        mask = torch.arange(length, device=q.device)[None, :] <= torch.arange(
            length - (end - start), length, device=q.device)[:, None]
        parts.append((score.masked_fill(~mask, -float("inf")).softmax(-1) @ v).transpose(0, 1))
    return torch.cat(parts)


@unittest.skipUnless(GPU, "CUDA and Triton required")
class PagedAttentionTests(unittest.TestCase):
    def test_decode_tiles_replay_long_and_short_at_same_graph_addresses(self):
        from paged_attention import paged_attention
        lengths = (1, 63, 64, 65, 255, 256, 257, 511, 512, 513, 8193, 16384)
        q, k, v, meta, dense = make_case([(1, n) for n in lengths])
        args = (q, k, v, meta, q.shape[-1] ** -.5)
        graph = torch.cuda.CUDAGraph()
        meta.decode_tiles = True
        paged_attention(*args, split_decode=True)
        with torch.cuda.graph(graph):
            out = paged_attention(*args, split_decode=True)
        # Swap rows twice so previously nonempty output partitions become
        # empty and then live again, without recapturing the 16K bound.
        for _ in range(3):
            graph.replay()
            meta.decode_tiles = False
            ref = paged_attention(*args, split_decode=True)
            self.assertTrue(torch.equal(out.view(torch.uint8), ref.view(torch.uint8)))
            torch.testing.assert_close(out.float(), dense_oracle(q, meta, dense), atol=8e-3, rtol=2e-2)
            dense.reverse()
            meta.block_table.copy_(meta.block_table.flip(0))
            cu = meta.cu_seqlens_k
            cu.copy_(cu[-1] - cu.flip(0))

    def test_decode_tiles_dispatch_and_fallback(self):
        import paged_attention as pa
        for page, bound, expected in ((64, 4096, True), (256, 16384, True),
                                      (96, 16384, False), (16, 4096, False), (256, 768, False)):
            with self.subTest(page=page, bound=bound):
                q, k, v, meta, dense = make_case([(1, 257), (1, 513)], page_size=page,
                                                heads=6, kv_heads=1, dim=96, dtype=torch.float16)
                meta.max_seq_len = bound
                args = (q, k, v, meta, q.shape[-1] ** -.5)
                default = pa.paged_attention(*args, split_decode=True)
                meta.decode_tiles = True
                with patch.object(pa, "_paged_decode") as kernel, patch.object(pa, "_merge_decode_parts"):
                    pa.paged_attention(*args, split_decode=True)
                    kwargs = kernel.__getitem__.return_value.call_args.kwargs
                    self.assertEqual(kwargs.get("PAGE_ALIGNED", False), expected)
                actual = pa.paged_attention(*args, split_decode=True)
                self.assertTrue(torch.equal(actual.view(torch.uint8), default.view(torch.uint8)))
                torch.testing.assert_close(actual.float(), dense_oracle(q, meta, dense), atol=8e-3, rtol=2e-2)

    def test_split_16k_graph_bound_with_short_rows_and_incomplete_last_part(self):
        from paged_attention import paged_attention
        q, k, v, meta, dense = make_case([(1, n) for n in (1, 511, 512, 513, 8193, 16059, 16384)])
        reference = dense_oracle(q, meta, dense)
        for _ in range(2):
            out = paged_attention(q, k, v, meta, q.shape[-1] ** -.5, split_decode=True)
        torch.testing.assert_close(out.float(), reference, atol=8e-3, rtol=2e-2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = paged_attention(q, k, v, meta, q.shape[-1] ** -.5, split_decode=True)
        graph.replay()
        torch.testing.assert_close(captured.float(), reference, atol=8e-3, rtol=2e-2)

    def test_split_decode_matches_dense_for_uneven_contexts_and_head_dims(self):
        from serve import ATTENTION_BACKENDS
        split = ATTENTION_BACKENDS["triton_split_decode"]
        for heads, kv_heads, dim, dtype in [(12, 2, 128, torch.bfloat16),
                                             (6, 1, 96, torch.float16), (4, 4, 64, torch.float16)]:
            with self.subTest(dim=dim, dtype=dtype):
                q, k, v, meta, dense = make_case(
                    [(1, n) for n in (1, 255, 256, 257, 512, 513, 1100, 4097, 8192)],
                    heads=heads, kv_heads=kv_heads, dim=dim, dtype=dtype)
                out = split(q, k, v, meta, dim ** -.5)
                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(out.float(), dense_oracle(q, meta, dense), atol=8e-3, rtol=2e-2)

    def test_split_backend_prefill_and_one_partition_keep_baseline(self):
        from paged_attention import paged_attention
        for spec in [[(1, 253)], [(1, 768)], [(1, 1100)] * 16, [(1, 500), (17, 1100)]]:
            q, k, v, meta, _ = make_case(spec)
            args = (q, k, v, meta, q.shape[-1] ** -.5)
            self.assertTrue(torch.equal(paged_attention(*args, split_decode=True), paged_attention(*args)))

    def check_case(self, spec, **kwargs):
        from paged_attention import paged_attention
        q, k, v, meta, dense = make_case(spec, **kwargs)
        actual = paged_attention(q, k, v, meta, q.shape[-1] ** -0.5)
        expected = dense_oracle(q, meta, dense)
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual.float(), expected, atol=8e-3, rtol=2e-2)
        return q, k, v, meta

    def test_decode_scattered_pages_and_partial_tails(self):
        self.check_case([(1, n) for n in (1, 255, 256, 257, 1100, 8192)])

    def test_mixed_prefill_chunk_and_decode_bottom_right(self):
        self.check_case([(1, 257), (17, 273), (31, 31), (65, 1100), (256, 512)])

    def test_mha_mqa_gqa_and_head_padding(self):
        for heads, kv_heads, dim, dtype in [(4, 4, 64, torch.float16),
                                           (6, 1, 96, torch.bfloat16),
                                           (4, 2, 256, torch.float16)]:
            with self.subTest(heads=heads, kv_heads=kv_heads, dim=dim):
                self.check_case([(1, 9), (5, 255), (33, 300)], heads=heads,
                                kv_heads=kv_heads, dim=dim, dtype=dtype)

    def test_shared_prefix_pages(self):
        from paged_attention import paged_attention
        q, k, v, meta, dense = make_case([(1, 257), (7, 263)])
        meta.block_table[1, 0] = meta.block_table[0, 0]
        dense[1][0][:256] = dense[0][0][:256]
        dense[1][1][:256] = dense[0][1][:256]
        out = paged_attention(q, k, v, meta, q.shape[-1] ** -0.5)
        torch.testing.assert_close(out.float(), dense_oracle(q, meta, dense), atol=8e-3, rtol=2e-2)

    def test_cuda_graph_replay_reads_changed_lengths_and_tables(self):
        from paged_attention import paged_attention
        q, k, v, meta, dense = make_case([(1, 257), (1, 511)])
        scale = q.shape[-1] ** -0.5
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        for split in (False, True):
            with self.subTest(split=split):
                # The host bound in a captured decode graph is the maximum
                # serving context, while the actual device lengths can vary.
                meta.max_seq_len = 2048
                with torch.cuda.stream(stream):
                    paged_attention(q, k, v, meta, scale, split_decode=split)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = paged_attention(q, k, v, meta, scale, split_decode=split)
                # Swap request contexts without recapturing or changing the host bound.
                meta.block_table.copy_(meta.block_table.flip(0))
                meta.cu_seqlens_k.copy_(torch.tensor([0, 511, 768], device="cuda", dtype=torch.int32))
                graph.replay()
                torch.testing.assert_close(out.float(), dense_oracle(q, meta, list(reversed(dense))),
                                           atol=8e-3, rtol=2e-2)
                meta.block_table.copy_(meta.block_table.flip(0))
                meta.cu_seqlens_k.copy_(torch.tensor([0, 257, 768], device="cuda", dtype=torch.int32))
                stream.wait_stream(torch.cuda.current_stream())

    def test_one_attention_kernel_for_whole_batch(self):
        from paged_attention import paged_attention
        for spec in ([(1, 256)] * 6, [(7, 257), (16, 512), (1, 900)]):
            q, k, v, meta, _ = make_case(spec)
            paged_attention(q, k, v, meta, .125)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profile:
                paged_attention(q, k, v, meta, .125)
                torch.cuda.synchronize()
            kernels = [e for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            self.assertEqual(len(kernels), 1, [e.name for e in kernels])
            self.assertIn("_paged_", kernels[0].name)


if __name__ == "__main__":
    unittest.main()
