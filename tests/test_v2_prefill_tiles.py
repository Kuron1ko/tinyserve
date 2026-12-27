"""CUDA oracles for the V2 optional 32-row, page-aligned Prefill tile."""
import unittest
from unittest.mock import patch

import torch

from scripts.bench_v2_prefill_tiles import check_dispatch, compare_outputs, summary
from tests.test_paged_attention import GPU, dense_oracle, make_case


class TileMetricsTests(unittest.TestCase):
    def test_bitwise_and_paired_metrics(self):
        zero = torch.zeros(1, dtype=torch.bfloat16)
        diff = compare_outputs(zero, -zero, zero.float())
        self.assertFalse(diff["bitwise_equal"])
        self.assertEqual(diff["changed_elements"], 1)
        self.assertEqual(diff["max_abs_diff"], 0)
        stats = summary([dict(off=5., on=4.), dict(off=10., on=8.)])
        self.assertAlmostEqual(stats["paired_pct"], -20.)
        self.assertEqual(stats["speedup"], 1.25)


@unittest.skipUnless(GPU, "CUDA and Triton required")
class PrefillTileTests(unittest.TestCase):
    @torch.inference_mode()
    def check(self, spec, enabled=True, **kwargs):
        from paged_attention import paged_attention
        q, k, v, meta, dense = make_case(spec, **kwargs)
        # Unused entries alternate negative and oversized physical page IDs.
        for row, (_, context) in enumerate(spec):
            first_invalid = (context + k.shape[1] - 1) // k.shape[1]
            self.assertGreater(int(meta.block_table[row, first_invalid]), len(k))
            if row % 2 == 0:
                meta.block_table[row, first_invalid:] = -1
        def call():
            return paged_attention(q, k, v, meta, q.shape[-1] ** -.5, split_decode=True)
        check_dispatch(call, False)
        baseline = call()
        meta.prefill_tiles = True
        check_dispatch(call, enabled)
        actual = call()
        self.assertTrue(torch.isfinite(actual).all())
        report = compare_outputs(baseline, actual, dense_oracle(q, meta, dense))
        if not enabled:
            self.assertTrue(report["bitwise_equal"])
        elif not report["bitwise_equal"]:
            print("BF16 tile error", spec, report)

    def test_mixed_noncontiguous_kv_page_and_tile_boundaries(self):
        self.check([(1, 65), (31, 127), (32, 256), (33, 257), (63, 511),
                    (64, 512), (65, 513), (256, 1024), (257, 1025)])
        self.check([(256, 256), (17, 386)], page_size=64)
        self.check([(256, 577), (191, 192)], page_size=192)

    def test_ineligible_shapes_use_original_prefill(self):
        self.check([(255, 1101)], enabled=False)
        self.check([(256, 512)], enabled=False, dtype=torch.float16)
        self.check([(256, 513)], enabled=False, dim=96)
        self.check([(257, 777)], enabled=False, page_size=96)

    @torch.inference_mode()
    def test_decode_path_unchanged(self):
        from paged_attention import paged_attention
        q, k, v, meta, dense = make_case([(1, 17), (1, 2049)])
        args = q, k, v, meta, q.shape[-1] ** -.5
        expected = paged_attention(*args, split_decode=True)
        meta.prefill_tiles = True
        with patch("paged_attention._paged_prefill") as prefill:
            actual = paged_attention(*args, split_decode=True)
            prefill.__getitem__.assert_not_called()
        report = compare_outputs(expected, actual, dense_oracle(q, meta, dense))
        self.assertTrue(report["bitwise_equal"])


if __name__ == "__main__":
    unittest.main()
