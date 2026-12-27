import unittest
from types import SimpleNamespace

import torch

from scripts.check_v2_prefix_numerics import INPUTS, PAGE, PREFIX, diagnose


class ToyRunner:
    """Exercise page ownership and byte comparisons without a model or CUDA."""

    packed_prefill = False

    def __init__(self, corrupt=False):
        self.cache = torch.zeros(2, 193, PAGE, 1, 1, dtype=torch.uint8)
        self.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(kv_cache=self.cache))])
        self.corrupt = corrupt

    def run(self, batch):
        self.assert_disjoint(batch)
        for row in batch:
            start, count = row.num_computed, row.num_new
            if row.req.request_id == "history" and start == 6144:
                self.cache[0, 27, 0] = sum(s.num_new for s in batch) == 1024
            if row.req.request_id == "target":
                if row.req.block_ids[:27] != list(range(1, 28)) or 28 in row.req.block_ids:
                    raise AssertionError("Replayed a private tail as a shared page")
                if start == PREFIX:
                    self.cache[0, 29, 0] = self.packed_prefill and self.corrupt
                elif start == 7936 and count == 82:
                    self.cache[0, 33, 82] = self.packed_prefill  # invalid suffix, exclude it
                    scores = torch.zeros(1, 256)
                    scores[0, 220] = 1
                    scores[0, 82] = self.cache[0, 27, 0].item()
                    return scores.argmax(-1).tolist(), scores
        return [], None

    def assert_disjoint(self, batch):
        pages = [p for s in batch for p in s.req.block_ids]
        if len(set(pages)) != len(pages) or max(pages) >= self.cache.shape[1]:
            raise AssertionError("Overlapping or invalid physical page tables")


class PrefixNumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def run_check(self, corrupt=False):
        return diagnose(ToyRunner(corrupt), {k: [1] * n for k, (_, n) in INPUTS.items()},
                        legacy_only=False, swap_batch14=not corrupt)

    def test_shapes_and_first_index_on_tied_logits(self):
        report = self.run_check()
        self.assertTrue(report["implementations_match"])
        for swap in report["legacy_swap_batch14"].values():
            self.assertTrue(swap["matches_donor"])
        for mode in report["modes"].values():
            self.assertTrue(mode["reproduced"])
            self.assertEqual(mode["runs"]["budget1on"]["margin"], 0)
            self.assertEqual(mode["cross_shape"]["changed_prefix_bytes_by_page"], [0]*26 + [1])

    def test_same_token_does_not_hide_byte_mismatch(self):
        report = self.run_check(True)
        self.assertFalse(report["implementations_match"])
        for diff in report["same_shape"].values():
            self.assertTrue(diff["same_token"])
            self.assertEqual(diff["changed_suffix_bytes"], 1)
