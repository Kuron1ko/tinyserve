"""CUDA checks for single-page history launch reuse, independent of PD policy."""
import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
class PageLauncherTests(unittest.TestCase):
    def setUp(self):
        from pd.page_copy import LayerPageCopier
        self.copier = LayerPageCopier
        # Non-tile-aligned width and arbitrary BF16 bit patterns, including NaNs.
        self.pool = [torch.randint(-32768, 32768, (2, 19, 17, 2, 48), dtype=torch.int16,
                                   device="cuda").view(torch.bfloat16) for _ in range(3)]
        self.shape = (len(self.pool), 2, *self.pool[0].shape[2:])

    def enabled(self):
        import triton
        if triton.__version__ != "3.2.0":
            self.skipTest("Triton 3.2.0 launcher ABI required")
        copier = self.copier(self.pool, cache_launcher=True)
        self.assertTrue(copier.cache_launcher)
        return copier

    def test_default_and_unsupported_version_use_normal_jit(self):
        with self.assertRaisesRegex(ValueError, "cache_launcher"):
            self.copier(self.pool, cache_launcher=1)
        with patch("pd.page_copy.triton.__version__", "unrecognized"), patch("pd.page_copy.warnings.warn") as warn:
            fallback = self.copier(self.pool, cache_launcher=True)
        self.assertIs(warn.call_args.args[1], RuntimeWarning)
        for copier in (self.copier(self.pool), fallback):
            self.assertFalse(copier.cache_launcher)
            buf = self.pool[0].new_empty(self.shape)
            for page in (1, 16):
                copier.copy_page(page, buf, gather=True)
                self.assertTrue(torch.equal(buf.view(torch.int16), torch.stack(self.pool)[:, :, page].view(torch.int16)))
            self.assertEqual(copier.launcher_hits, 0)

    def test_dynamic_pages_pointer_direction_and_stream(self):
        copier = self.enabled()
        expected = torch.stack(self.pool).view(torch.int16)
        buffers = [self.pool[0].new_empty(self.shape) for _ in range(4)]
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        # Cross-stream dependencies, distinct scratch addresses, and integers
        # that would normally be specialized (1 and multiples of 16).
        pairs = [(1, 0), (16, 1), (0, 16), (18, 5)]
        for i, (src, dst) in enumerate(pairs):
            stream = streams[i % 2]
            stream.wait_stream(torch.cuda.current_stream() if i == 0 else streams[(i-1) % 2])
            with torch.cuda.stream(stream):
                copier.copy_page(src, buffers[i], gather=True)
                copier.copy_page(dst, buffers[i], gather=False)
        torch.cuda.current_stream().wait_stream(streams[-1])
        for buf, (src, dst) in zip(buffers, pairs):
            self.assertTrue(torch.equal(buf.view(torch.int16), expected[:, :, src]))
            expected[:, :, dst].copy_(expected[:, :, src])
        self.assertTrue(torch.equal(torch.stack(self.pool).view(torch.int16), expected))
        self.assertEqual(copier.launcher_hits, 6)

    def test_unaligned_and_wire_calls_bypass_cache_and_validation_stays_live(self):
        copier = self.enabled()
        buf = self.pool[0].new_empty(self.shape)
        odd = buf.new_empty(buf.numel() + 1)[1:].view_as(buf)
        self.assertNotEqual(odd.data_ptr() % 16, 0)
        copier.copy_page(1, buf, gather=True)
        copier.copy_page(2, odd, gather=True)
        copier.copy_page(9, odd, gather=False)
        self.assertTrue(torch.equal(odd.view(torch.int16), torch.stack(self.pool)[:, :, 2].view(torch.int16)))
        for pages in ([3], [3, 4], [3, 4, 5]):
            copier.unpack(pages, copier.pack(pages))
        self.assertEqual(copier.launcher_hits, 0)
        self.assertEqual(set(copier._launchers), {True})
        for bad in (-1, copier.pool):
            with self.assertRaises(IndexError):
                copier.copy_page(bad, buf, gather=True)
        for bad in (buf[1:], buf.float(), buf.cpu(), buf.transpose(1, 3)):
            with self.assertRaisesRegex(ValueError, "Invalid single-page buffer"):
                copier.copy_page(1, bad, gather=True)
        with patch("torch.cuda.current_device", return_value=buf.device.index + 1):
            with self.assertRaisesRegex(ValueError, "CUDA device"):
                copier.copy_page(1, buf, gather=True)
        copier.copy_page(4, buf, gather=True)
        self.assertEqual(copier.launcher_hits, 1)
