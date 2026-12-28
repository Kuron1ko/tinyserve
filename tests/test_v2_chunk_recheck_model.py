"""CPU coverage of the numerical experiment. Run the script itself with Qwen on CUDA."""
import unittest

import torch

from scripts.check_v2_chunk_recheck import (
    BLOCK, CASES, DECODE_STEPS, TAIL, bounds, check_case, compare, strict_case,
)


class FakeRunner:
    """Write deterministic logical KV. Optionally let batch shape affect it."""

    def __init__(self, shape_sensitive=False):
        self.caches = [torch.zeros((2, 64, BLOCK, 1, 1), dtype=torch.bfloat16)]
        self.shape_sensitive = shape_sensitive
        self.target_steps = []

    def run(self, batch):
        cache = self.caches[0]
        for s in batch:
            start = s.num_computed
            if s.req.request_id in ("0", "revisit"):
                self.target_steps.append((start, s.num_new))
            slots = torch.tensor(s.req.block_ids)
            prev = cache[0].index_select(0, slots).flatten()[:start]
            if not torch.isfinite(prev).all():
                raise AssertionError("Reading uninitialized prefix")
            shifted = self.shape_sensitive and (len(batch) > 1 or bool((prev[-1:] > 31).any()))
            rows = torch.arange(start, start + s.num_new)
            values = (rows % 31 + 32 * shifted).to(cache.dtype)
            cache[:, slots[rows // BLOCK], rows % BLOCK, 0, 0] = values
        if not any(row.completes_prompt for row in batch):
            return [], None
        return [int(shifted)], torch.tensor([[float(not shifted), float(shifted)]])


class RecheckNumerics(unittest.TestCase):
    def test_radix_history_under_admission_pressure(self):
        for hits in (0, 2):
            with self.subTest(initial_pages=hits):
                runner = FakeRunner()
                row = strict_case(runner, runner.caches, hits)
                self.assertTrue(row["exact"])
                self.assertEqual(row["off"]["recomputed_pages"], 4 - hits)
                self.assertEqual(row["on"]["rechecked_pages"], 4 - hits)
                self.assertEqual(row["on"]["recomputed_pages"], 0)
                self.assertEqual(row["on"]["writeback_bytes"], row["on"]["promotion_bytes"])
                self.assertEqual(row["valid_kv"]["bytes"], 4 * (4 * BLOCK + TAIL + DECODE_STEPS))
                # Both arms run the same suffix. Only the control computes history.
                prefix = [(start, n) for start, n in runner.target_steps if start < 4 * BLOCK]
                self.assertEqual(prefix, [(i * BLOCK, 2 * BLOCK) for i in range(hits, 4, 2)])
                self.assertEqual(runner.target_steps.count((4 * BLOCK, TAIL)), 2)

    def test_restore_skips_exactly_one_whole_chunk(self):
        for name, (donor, revisit) in CASES.items():
            with self.subTest(name=name):
                runner = FakeRunner()
                start, end = bounds(donor, revisit)
                row = check_case(runner, runner.caches, donor, revisit)
                self.assertTrue(row["exact"])
                self.assertEqual(row["valid_kv"]["bytes"], 4 * (end + TAIL + DECODE_STEPS))
                self.assertEqual(len(row["reuse_tokens"]), DECODE_STEPS + 1)
                # Check the target really skipped work, even with a peer still running.
                second = runner.target_steps[len(donor)+1:]
                split = len(revisit) + 1 + DECODE_STEPS
                control, restored = second[:split], second[split:]
                self.assertEqual(control.pop(len(revisit)-1), (start, end-start))
                self.assertEqual(restored, control)

    def test_different_batch_reports_numerical_risk(self):
        runner = FakeRunner(shape_sensitive=True)
        row = check_case(runner, runner.caches, *CASES["batch_only"])
        self.assertFalse(row["exact"])
        self.assertFalse(row["donor_vs_recomputed_chunk"]["equal"])
        self.assertFalse(row["suffix_kv"]["equal"])
        self.assertFalse(row["logits"]["equal"])
        self.assertFalse(row["tokens_equal"])
        self.assertEqual(row["valid_kv"]["first_change"], {"tensor": 0, "row": 512})

    def test_rejects_incomplete_pages_and_disjoint_histories(self):
        donor = ((512, 0),)
        for bad in (((256, 0), (255, 0)), ((256, 0), (512, 0)), ((256, 0), (256, 800))):
            with self.assertRaises(RuntimeError):
                bounds(donor, bad)

    def test_byte_comparison_includes_signed_zero_and_ignores_tail(self):
        x = torch.zeros((2, 3, 1), dtype=torch.bfloat16)
        y = x.clone()
        y[0, 2, 0] = -0.0
        self.assertTrue(compare([x], [y], stop=2)["equal"])
        self.assertEqual(compare([x], [y])["changed_bytes"], 1)
