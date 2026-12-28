import unittest
from unittest.mock import patch

from scripts.check_v2_prefill_swiglu import candidate, offsets, plan


class SwiGLUPlan(unittest.TestCase):
    def test_measured_chunks_keep_original_positions_and_sampling_boundaries(self):
        lengths, steps, cases = plan()
        timed = offsets(lengths, steps, cases)
        self.assertEqual(timed["mixed_990"], [(1, 7680, 478), (4, 0, 512)])
        self.assertEqual(timed["recompute"], [(0, 6656, 1024)])
        self.assertLess(6656 + 1024, lengths[0])
        with self.assertRaises(ValueError):
            offsets(lengths, steps[:-1], cases)
        with self.assertRaises(ValueError):
            offsets(lengths, [((0, 512), (0, 512))], {})
        with self.assertRaises(ValueError):
            offsets(lengths, [((0, 111),)], {})

    def test_instance_override_is_restored_on_failure(self):
        class FakeMLP:
            def forward(self, value):
                return value

            def gate_proj(self, value):
                return value * 10

            def up_proj(self, value):
                return value

            def down_proj(self, value):
                return value + 1

        mlp, peer = FakeMLP(), FakeMLP()
        module = type("Stub", (), {"prefill_swiglu": lambda gate, up: gate * up})
        with patch.dict("sys.modules", {"prefill_swiglu": module}):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with candidate([mlp]):
                    self.assertEqual(mlp.forward(3), 91)
                    self.assertEqual(peer.forward(3), 3)
                    raise RuntimeError("stop")
        self.assertEqual(mlp.forward(3), 3)
        self.assertNotIn("forward", vars(mlp))
