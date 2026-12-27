import unittest

import torch


def split(projected, h=12, hk=2, dim=128):
    sizes = [h * dim, hk * dim, hk * dim]
    return tuple(t.view(projected.shape[0], n // dim, dim)
                 for t, n in zip(projected.split(sizes, dim=1), sizes))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PackedRopeTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator(device="cuda").manual_seed(73)

    def rand(self, *shape, dtype=torch.float32):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=self.gen)

    def assertBytes(self, a, b):
        self.assertTrue(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

    def check(self, qkv, tables, slots, pool, output):
        from pd.rope import rotate_and_store

        # Force separate storage even at T=1, where .contiguous() can alias.
        q, k, v = [x.clone(memory_format=torch.contiguous_format) for x in qkv]
        expected = self.seed_pool.clone()
        rotate_and_store(q, k, v, *tables, slots, expected)
        self.assertTrue(output.is_contiguous())
        self.assertNotEqual(output.data_ptr(), qkv[0].data_ptr())
        self.assertBytes(output, q)
        self.assertBytes(pool, expected)  # includes unused slots and all padding

    @torch.inference_mode()
    def test_capture_and_replay_with_padding(self):
        from pd.rope import rotate_packed_and_store

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for n in (1, 2, 4, 8):
                with self.subTest(rows=n):
                    packed = self.rand(n, 16*128, dtype=torch.bfloat16)
                    qkv = split(packed)
                    angles = self.rand(n, 64)
                    tables = angles.cos(), angles.sin()
                    slots = torch.tensor([721, 257, 612, 403, 701, 350, 509, 630][:n], device="cuda")
                    self.seed_pool = self.rand(2, 3, 256, 2, 128, dtype=packed.dtype)
                    cache = self.seed_pool.clone()
                    rotate_packed_and_store(*qkv, *tables, slots, cache)  # compile before capture
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        output = rotate_packed_and_store(*qkv, *tables, slots, cache)
                    for valid in (n, max(1, n//2), 0):
                        cache.copy_(self.seed_pool)
                        packed.normal_(generator=self.gen)
                        original = packed.clone()
                        slots[valid:] = 0
                        graph.replay()
                        self.check(qkv, tables, slots, cache, output)
                        self.assertBytes(packed, original)

    @torch.inference_mode()
    def test_mixed_strides_and_types(self):
        from pd.rope import rotate_packed_and_store

        n, h, hk = 5, 4, 1
        for dim, dtype in ((32, torch.float16), (64, torch.float32), (128, torch.bfloat16)):
            packed = self.rand(n, (h+2*hk)*dim, dtype=dtype)
            angles = self.rand(n, dim//2)
            tables = angles.cos(), angles.sin()
            slots = torch.tensor([0, 347, 571, 400, 0], device="cuda", dtype=torch.int32)
            self.seed_pool = self.rand(2, 3, 256, hk, dim, dtype=dtype)
            original = packed.clone()
            for dense in ((), (0, 1), (0,), (1,)):
                with self.subTest(dtype=dtype, dense=dense):
                    views = split(packed, h, hk, dim)
                    qkv = [x.contiguous() if i in dense else x for i, x in enumerate(views)]
                    source = [x.clone() for x in qkv]
                    cache = self.seed_pool.clone()
                    out = rotate_packed_and_store(*qkv, *tables, slots, cache)
                    self.check(qkv, tables, slots, cache, out)
                    self.assertBytes(packed, original)
                    for x, y in zip(qkv, source):
                        self.assertBytes(x, y)

    @torch.inference_mode()
    def test_reject_aliases_and_invalid_layouts(self):
        from pd.rope import rotate_packed_and_store

        q, k, v = split(self.rand(4, 16*128))
        table = self.rand(4, 64)
        slots = torch.arange(256, 260, device="cuda")
        cache = self.rand(2, 3, 256, 2, 128)
        original = cache.clone()
        for args in ((q[:1].expand_as(q), k, v), (q, k, k), (q, k, q[:, :2]),
                     (q, cache[0, 1, :4], v), (q, k, v.transpose(0, 1)),
                     (q.as_strided(q.shape, (2048, 64, 1)), k, v),
                     (q.as_strided(q.shape, (2048, 128, 2)), k, v)):
            with self.assertRaises(ValueError):
                rotate_packed_and_store(*args, table, table, slots, cache)
        with self.assertRaises(ValueError):
            rotate_packed_and_store(q, k, v, cache.flatten()[:256].view_as(table), table, slots, cache)
        self.assertBytes(cache, original)
