import unittest

import torch

from pd.transport import pack_pages


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class FusedPageCopyTests(unittest.TestCase):
    def test_wire_bits_and_untouched_neighbors(self):
        from pd.page_copy import LayerPageCopier

        generator = torch.Generator(device="cuda").manual_seed(47)
        shape = (2, 9, 19, 2, 16)  # Includes a non-tile-aligned page.
        def layers():
            return [torch.randint(-32768, 32768, shape, dtype=torch.int16,
                                  device="cuda", generator=generator).view(torch.bfloat16)
                    for _ in range(3)]
        src, dst = layers(), layers()
        reader, writer = LayerPageCopier(src), LayerPageCopier(dst)
        for src_ids, dst_ids in (([8, 1, 4], [0, 7, 2]), ([2], [6]), ([], [])):
            expected = pack_pages(src, src_ids)
            actual = reader.pack(src_ids)
            self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
            oracle = [t.clone() for t in dst]
            for i, layer in enumerate(oracle):
                layer[:, dst_ids] = expected[i]
            writer.unpack(dst_ids, actual)
            for ref, produced in zip(oracle, dst):
                self.assertTrue(torch.equal(ref.view(torch.int16), produced.view(torch.int16)))
        with self.assertRaises(IndexError):
            reader.pack([9])
        with self.assertRaises(ValueError):
            writer.unpack([1, 1], reader.pack([3, 8]))
