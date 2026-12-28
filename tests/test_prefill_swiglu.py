"""Numerical and storage contract for the opt-in prefill SwiGLU kernel."""
from importlib.util import find_spec
import unittest

import torch
from torch.nn import functional as F


@unittest.skipUnless(find_spec("triton"), "Triton required")
class HostChecks(unittest.TestCase):
    @torch.inference_mode()
    def test_cpu_is_not_a_fallback(self):
        from prefill_swiglu import prefill_swiglu

        gate = torch.ones((2, 16), dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            prefill_swiglu(gate, gate.clone())


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
class PrefillSwiGLU(unittest.TestCase):
    def check_result(self, gate, up):
        from prefill_swiglu import prefill_swiglu

        expected = F.silu(gate) * up
        up_before = up.clone()
        result = prefill_swiglu(gate, up)
        self.assertIs(result, gate)
        self.assertTrue(torch.equal(up.view(torch.uint8), up_before.view(torch.uint8)))
        actual_bits, expected_bits = result.view(torch.int16), expected.view(torch.int16)
        if not torch.equal(actual_bits, expected_bits):
            different = actual_bits != expected_bits
            first = tuple(different.nonzero()[0].tolist())
            self.fail(f"{different.sum().item()} BF16 mismatches, first at {first}: "
                      f"{actual_bits[first].item()} vs {expected_bits[first].item()}")

    @torch.inference_mode()
    def test_every_bfloat16_pattern(self):
        # Include signed zeros, subnormals, infinities and NaN payloads.
        values = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).cuda()
        multipliers = torch.tensor([1., -1., 0.3, -2.75], dtype=torch.bfloat16, device="cuda")
        gate = values.repeat(len(multipliers), 1)
        up = multipliers[:, None].expand_as(gate).contiguous()
        # Ensure this corpus detects omitting the intermediate BF16 rounding.
        once = (F.silu(gate.float()) * up.float()).bfloat16()
        ref = F.silu(gate) * up
        self.assertTrue(((once != ref) & torch.isfinite(ref)).any().item())
        self.check_result(gate.clone(), up)
        self.check_result(up, gate)

    @torch.inference_mode()
    def test_packed_rows_and_masked_tail(self):
        gen = torch.Generator(device="cuda").manual_seed(71)
        for rows, width in ((1, 1), (3, 511), (41, 8960), (257, 8960), (1024, 8960)):
            with self.subTest(rows=rows, width=width):
                shape = (rows, width)
                gate = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
                up = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)
                self.check_result(gate, up)

    @torch.no_grad()
    def test_invalid_operands(self):
        from prefill_swiglu import prefill_swiglu

        gate = torch.ones((4, 8), device="cuda", dtype=torch.bfloat16)
        up = gate.clone()
        for bad in (up.float(), up.cpu(), up[:1], up.T.contiguous().T, up.clone().requires_grad_()):
            with self.assertRaises(ValueError):
                prefill_swiglu(gate, bad)
        for bad in (gate[0], gate[:0], gate.float(), gate.T):
            with self.assertRaises(ValueError):
                prefill_swiglu(bad, bad.clone())
        with self.assertRaisesRegex(ValueError, "overlap"):
            prefill_swiglu(gate, gate)
        with self.assertRaisesRegex(ValueError, "overlap"):
            prefill_swiglu(gate[1:], gate[:-1])
        with torch.enable_grad(), self.assertRaises(ValueError):
            prefill_swiglu(gate, up)
        if torch.cuda.device_count() > 1:
            with self.assertRaises(ValueError):
                prefill_swiglu(gate, up.to((gate.device.index + 1) % torch.cuda.device_count()))
