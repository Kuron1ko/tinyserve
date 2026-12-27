import unittest
from pathlib import Path

import torch

from scripts.run_v2_matrix import jobs
from scripts.v2_plans import optimization_plans, plans
from serve import RMSNorm


class NormMatrix(unittest.TestCase):
    def test_same_settings_and_order_across_arms(self):
        designs = optimization_plans({}, plans("model", Path("frozen"), "slo")["limited"])
        seeds, first = [], {}
        for pair in ("01", "23"):
            revisit = designs[f"rmsReturn{pair}"]
            self.assertEqual((revisit["fused_rope"], revisit["fused_rms"]), (1, 1))
            self.assertEqual(revisit["roots_file"], "artifacts/plans/revisit_holdout.roots")
            self.assertEqual(revisit["settings"], designs[f"rmsOn{pair}"]["settings"])
            seeds.extend(revisit["suites"][0]["seeds"])
            for job in jobs(revisit):
                first.setdefault(job["seed"], job["variant"])
            for value, arm in enumerate(("Off", "On")):
                plan = designs[f"rms{arm}{pair}"]
                self.assertEqual(plan, dict(designs["ropeOn" + pair], url=plan["url"], fused_rms=value))
        self.assertEqual(seeds, list(range(5)))
        self.assertEqual(list(first.values()), ['A', 'B0', 'B', 'C', 'D'])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FusedNorm(unittest.TestCase):
    @torch.inference_mode()
    def test_bitwise_equal_for_bfloat16_graph_and_prefill(self):
        gen = torch.Generator(device="cuda").manual_seed(7)
        for width in (256, 1536, 3584):
            for eps in (1e-6, 1e-5):
                layer = RMSNorm(width, eps).cuda().bfloat16()
                layer.weight.normal_(generator=gen)
                for rows in (1, 2, 3, 8, 16, 511, 1024):
                    with self.subTest(width=width, eps=eps, rows=rows):
                        x = torch.randn(rows, width, dtype=torch.bfloat16, generator=gen, device="cuda")
                        if rows > 1:
                            x[0].zero_()
                            x[-1].mul_(1e-4)
                        copy = x.clone()
                        layer.fused_rms = False
                        ref = layer(x)
                        layer.fused_rms = True
                        got = layer(x)
                        self.assertTrue(torch.equal(got.view(torch.uint8), ref.view(torch.uint8)))
                        self.assertTrue(torch.equal(x, copy))

    def test_reject_unsupported_rows(self):
        from pd.rms import rms_norm

        x = torch.empty((2, 256), device="cuda", dtype=torch.bfloat16)
        for wrong in (x.float(), x[0], x[:, :128], x[:, :, None], x[:0], x.cpu()):
            with self.assertRaises(ValueError):
                rms_norm(wrong, x[0], 1e-5)
        with self.assertRaises(ValueError):
            rms_norm(x, x[0, :-1], 1e-5)
