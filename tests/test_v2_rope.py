import unittest
from unittest.mock import patch

import torch
from pd.config import PDConfig
from pd.worker import make_engine
from pd_server import build_parser
from scripts.v2_series import decode_mode
from scripts.v2_plans import optimization_plans
from scripts.run_v2_matrix import jobs, check_fused_rope
from serve import rotary


class FusedOptions(unittest.TestCase):
    def test_matching_plan_and_kernel(self):
        plans = optimization_plans({}, {"settings": {}})
        for suffix in ("01", "23"):
            for value, tag in enumerate(("Off", "On")):
                plan = plans[f"rope{tag}{suffix}"]
                self.assertEqual(decode_mode(plan), "graph")
                self.assertEqual(plan["fused_rope"], value)
                self.assertEqual(list(jobs(plan)), list(jobs(plans[f"stageChain{suffix}"])))
                check_fused_rope(plan, {"fused_rope": value})
                with self.assertRaisesRegex(ValueError, "fused_rope"):
                    check_fused_rope(plan, {"fused_rope": 1 - value})
            diagnostic = plans[f"ropeCapacity{suffix}"]
            self.assertEqual(diagnostic["fused_rope"], 1)
            self.assertEqual(diagnostic["settings"], dict(plan["settings"], gpu_pages_d=128))
            self.assertEqual({j["variant"] for j in jobs(diagnostic)}, {"A", "B0"})
        check_fused_rope({}, {})
        with self.assertRaisesRegex(ValueError, "fused_rope"):
            check_fused_rope({"fused_rope": 1}, {})

    def test_launch_only(self):
        cfg = PDConfig("model", variant="B0", fused_rope=1)
        with patch("pd.worker.Engine") as constructor:
            for role in ("P", "D"):
                make_engine(cfg, role)
                self.assertIs(constructor.call_args.args[0].fused_rope, True)
        self.assertEqual(build_parser().parse_args(["--model", "model"]).fused_rope, 0)
        for n in (-1, True, 2, "1"):
            with self.assertRaisesRegex(ValueError, "fused_rope"):
                PDConfig("model", variant="D", fused_rope=n)
        with self.assertRaises(ValueError):
            PDConfig("model", fused_rope=1)
        for bad in ({"settings": {"fused_rope": 1}}, {"suites": [{"fused_rope": 1}]},
                    {"fused_rope": 1, "suites": [{"variants": ["V1"]}]}):
            with self.assertRaisesRegex(ValueError, "fused_rope"):
                decode_mode(bad)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FusedStore(unittest.TestCase):
    @torch.inference_mode()
    def test_rotate_and_scatter(self):
        from pd.rope import rotate_and_store

        gen = torch.Generator(device="cuda").manual_seed(42)
        def rand(*shape, dtype=torch.float32):
            return torch.randn(shape, device="cuda", dtype=dtype, generator=gen)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for n, h, hk, dim in [(1, 12, 2, 128), (7, 8, 4, 64), (5, 4, 4, 32),
                                  (8, 6, 2, 256), (1024, 12, 2, 128)]:
                with self.subTest(dtype=dtype, n=n, h=h, hk=hk, dim=dim):
                    q = rand(n, h, dim, dtype=dtype)
                    k = rand(n, hk, dim, dtype=dtype)
                    v = rand(n, hk, dim, dtype=dtype)
                    angle = rand(n, dim // 2)
                    cos, sin = angle.cos(), angle.sin()
                    slots = torch.randperm(1536, device="cuda", generator=gen)[:n] + 256
                    if 2 < n < 16:
                        slots[-2:] = 0  # dummy rows share slot zero
                    active = slots != 0
                    got = rand(7, 256, hk, dim, dtype=dtype).repeat(2, 1, 1, 1, 1)
                    expected = got.clone()
                    ref_q = rotary(q, cos, sin)
                    ref_k = rotary(k, cos, sin)
                    expected[0].flatten(0, 1)[slots[active]] = ref_k[active]
                    expected[1].flatten(0, 1)[slots[active]] = v[active]
                    out = rotate_and_store(q, k, v, cos, sin, slots, got)
                    self.assertEqual(out.data_ptr(), q.data_ptr())
                    self.assertTrue(torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8)))
                    self.assertTrue(torch.equal(got.view(torch.uint8), expected.view(torch.uint8)))
                    with self.assertRaises(ValueError):
                        rotate_and_store(q, k, v, cos, sin, slots[:-1], got)
