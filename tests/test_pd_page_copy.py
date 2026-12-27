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
        for src_ids, dst_ids in (([8, 1, 4], [0, 7, 2]), ([2], [6]), ([3, 1], [4, 0]), ([], [])):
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

    @torch.inference_mode()
    def test_host_transfer_reuses_scratch_only_within_stream(self):
        from pd.page_copy import LayerPageCopier
        from pd.v2_storage import PageTransfers

        caches = [torch.randint(-32768, 32768, (2, 17, 19, 2, 16), device="cuda",
                                dtype=torch.int16).view(torch.bfloat16) for _ in range(3)]
        copier = LayerPageCopier(caches)
        transfer = PageTransfers(caches, copier=copier)
        streams = (transfer.stream, torch.cuda.Stream())
        pages = (0, 1, 16, 7, 4, 2)
        hosts = [transfer.host_page() for _ in pages]
        before = torch.stack(caches).view(torch.int16).cpu()
        for out in (True, False):
            if not out:
                for cache in caches:
                    cache[:, list(pages)] = 0
                for stream in streams:
                    stream.wait_stream(torch.cuda.current_stream())
            events = [transfer.copy(page, host, to_host=out, stream=streams[i % 2])
                      for i, (page, host) in enumerate(zip(pages, hosts))]
            for event in events:
                event.synchronize()
            for page, host in zip(pages, hosts):
                self.assertTrue(torch.equal(before[:, :, page], host.view(torch.int16)))
        self.assertTrue(torch.equal(before, torch.stack(caches).view(torch.int16).cpu()))
        self.assertEqual(len(transfer._scratch), 2)
        with self.assertRaises(ValueError):
            PageTransfers(caches[::-1], copier=copier)
        with self.assertRaises(IndexError):
            transfer.copy(17, hosts[0], to_host=True)
