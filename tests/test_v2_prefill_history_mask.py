"""The fast path must preserve the masked suffix and every BN reduction step."""
import unittest
from unittest.mock import patch

import torch

from scripts.check_v2_prefill_history_mask import CASES, measure, model_plan
from tests.test_paged_attention import GPU, make_case


class HistoryBoundaryTests(unittest.TestCase):
    def test_model_batches_reach_the_measured_context_in_order(self):
        lengths, steps, final = model_plan()
        positions = [0] * len(lengths)
        self.assertEqual(len(lengths), 6)
        completed = []
        for rows in steps:
            self.assertLessEqual(sum(n for _, n in rows), 1024)
            for i, n in rows:
                self.assertGreater(n, 0)
                positions[i] += n
            if any(positions[i] == lengths[i] for i, _ in rows):
                completed.append(rows)
        self.assertEqual(positions, lengths)
        self.assertEqual(completed, list(final.values()))
        for name, batch in final.items():
            self.assertEqual([(n, lengths[i]) for i, n in batch], CASES[name])

    def test_complete_blocks_before_first_query(self):
        # A sequence can begin near the end of a page. A 32-row query tile
        # may then straddle two BN blocks, even if all other rows are short.
        for first in range(0, 513):
            for count in (1, 2, 31, 32):
                split = (first // 64) * 64
                end = first + count
                full, tail = list(range(0, split, 64)), list(range(split, end, 64))
                self.assertEqual(full + tail, list(range(0, end, 64)))
                self.assertTrue(all(start+63 < first for start in full))
                self.assertIn(len(tail), (1, 2))


@unittest.skipUnless(GPU, "CUDA and Triton required")
class HistoryMaskTests(unittest.TestCase):
    def test_scattered_gqa_crossings_and_strided_queries(self):
        for page in (64, 192, 256):
            with self.subTest(page=page):
                measure(CASES["ragged"], page_size=page, strided=True)
        # One-row tails after 32 and 64, out-of-range table entries and
        # boundary crossings inside the masked region in the same batch.
        measure([(257, 257), (33, 288), (65, 576), (1, 16384), (2, 16321)])

    def test_long_history_and_no_history(self):
        for name in ("first", "long_pair", "long_mixed", "unaligned_long"):
            with self.subTest(name=name):
                measure(CASES[name])

    def test_fallback_paths_are_unchanged(self):
        measure(CASES["short_fallback"], wide=False)
        for opts in (dict(tiles=False), dict(page_size=96), dict(dtype=torch.float16), dict(dim=96)):
            with self.subTest(opts=opts):
                measure([(256, 512), (33, 672)], wide=False, **opts)

    def test_decode_ignores_history_flag(self):
        import paged_attention as pa
        q, k, v, meta, _ = make_case([(1, 1024), (1, 1025)])
        meta.prefill_tiles = True
        args = q, k, v, meta, q.shape[-1] ** -.5
        baseline = pa.paged_attention(*args, split_decode=True)
        meta.prefill_history_mask = True
        with patch.object(pa, "_paged_prefill") as prefill:
            actual = pa.paged_attention(*args, split_decode=True)
            prefill.__getitem__.assert_not_called()
        self.assertTrue(torch.equal(actual.view(torch.int16), baseline.view(torch.int16)))

    def test_warmup_compiles_requested_wide_variant_only(self):
        import paged_attention as pa
        k, v = torch.zeros((2, 1, 256, 2, 128), device="cuda", dtype=torch.bfloat16)
        for enabled in (False, True):
            with patch.object(pa, "_paged_prefill") as op, patch.object(pa, "_paged_decode"):
                pa.warmup(k, v, 12, 64, prefill_tiles=True, prefill_history_mask=enabled)
                narrow, wide = op.__getitem__.return_value.call_args_list
                self.assertFalse(narrow.kwargs.get("HISTORY_MASK", False))
                self.assertIs(wide.kwargs["HISTORY_MASK"], enabled)


if __name__ == "__main__":
    unittest.main()
