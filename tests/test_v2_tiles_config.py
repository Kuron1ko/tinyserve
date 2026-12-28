import unittest
from pathlib import Path
from unittest.mock import patch

from pd.config import PDConfig
from pd.worker import make_engine
from pd_server import build_parser, config_from_args
from scripts.run_v2_matrix import check_fused_kernels, jobs, matrix_fused_kernels
from scripts.v2_growth import plans as growth_plans
from scripts.v2_plans import optimization_plans, plans


class PrefillTileOptions(unittest.TestCase):
    @patch("pd.worker.Engine")
    @patch("pd_server.torch.cuda.device_count", return_value=2)
    def test_history_mask_only_for_p_wide_tiles(self, count, engine):
        parser = build_parser()
        args = ["--model", "q", "--variant", "D", "--prefill-tiles", "1"]
        self.assertEqual(parser.parse_args(args).prefill_history_mask, 0)
        cfg = config_from_args(parser, parser.parse_args(args + ["--prefill-history-mask", "1"]))
        for role in ("P", "D"):
            make_engine(cfg, role)
            self.assertIs(engine.call_args.args[0].prefill_history_mask, role == "P")
        for invalid in (dict(prefill_tiles=0), dict(prefill_history_mask=2),
                        dict(prefill_history_mask=True), dict(block_size=32)):
            with self.assertRaisesRegex(ValueError, "prefill_history_mask"):
                PDConfig("q", **dict(dict(variant="D", prefill_tiles=1, prefill_history_mask=1), **invalid))
        for config in (dict(prefill_history_mask=1), dict(settings=dict(prefill_history_mask=1))):
            with self.assertRaisesRegex(ValueError, "prefill_history_mask"):
                matrix_fused_kernels(config)
        with self.assertRaisesRegex(ValueError, "prefill_history_mask"):
            check_fused_kernels(dict(prefill_tiles=1, prefill_history_mask=1), dict(prefill_tiles=1))

    @patch("pd.worker.Engine")
    @patch("pd_server.torch.cuda.device_count", return_value=2)
    def test_qkv_d_only_with_or_without_tiles(self, count, engine):
        parser = build_parser()
        base = ["--model", "q", "--variant", "B0", "--attention-backend", "triton_split_decode",
                "--decode-execution", "graph", "--fused-rope", "1"]
        self.assertEqual(parser.parse_args(base).decode_qkv, 0)
        for tiles in ("0", "1"):
            args = parser.parse_args(base + ["--decode-qkv", "1", "--decode-tiles", tiles])
            cfg = config_from_args(parser, args)
            for role in ("P", "D"):
                make_engine(cfg, role)
                actual = engine.call_args.args[0]
                self.assertIs(actual.decode_qkv, role == "D")
                self.assertIs(actual.decode_tiles, role == "D" and tiles == "1")
        cfg = dict(variant="B0", attention_backend="triton_split_decode", fused_rope=1,
                   decode_execution="graph", decode_qkv=1)
        for change in (dict(decode_qkv=True), dict(decode_qkv=2), dict(fused_rope=0),
                       dict(decode_execution="eager"), dict(attention_backend="triton")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "decode_qkv"):
                PDConfig("q", **dict(cfg, **change))
        with self.assertRaises(ValueError):
            PDConfig("q", **dict(cfg, variant="V1"))

    @patch("pd.worker.Engine")
    @patch("pd_server.torch.cuda.device_count", return_value=2)
    def test_split_decode_only(self, count, engine):
        parser = build_parser()
        base = ["--model", "q", "--variant", "B0", "--attention-backend", "triton_split_decode"]
        self.assertEqual(parser.parse_args(base).decode_tiles, 0)
        cfg = config_from_args(parser, parser.parse_args(base + ["--decode-tiles", "1"]))
        for role in ("P", "D"):
            make_engine(cfg, role)
            self.assertIs(engine.call_args.args[0].decode_tiles, role == "D")
        for change in [dict(variant="V1"), dict(decode_tiles=True), dict(attention_backend="triton")]:
            with self.assertRaisesRegex(ValueError, "decode_tiles"):
                PDConfig("q", **dict({"variant":"B0", "attention_backend":"triton_split_decode",
                                     "decode_tiles":1}, **change))
        for setting in [dict(decode_tiles=1), dict(settings=dict(decode_tiles=1)),
                        dict(suites=[dict(variants=["B0"], decode_tiles=1)])]:
            with self.assertRaisesRegex(ValueError, "decode_tiles"):
                matrix_fused_kernels(setting)
        with self.assertRaisesRegex(ValueError, "decode_tiles"):
            check_fused_kernels(dict(decode_tiles=1, attention_backend="triton_split_decode"), {})

    @patch("pd.worker.Engine")
    @patch("pd_server.torch.cuda.device_count", return_value=2)
    def test_prefill_only(self, count, engine):
        parser = build_parser()
        base = ["--model", "q", "--variant", "B0", "--attention-backend", "triton_split_decode"]
        self.assertEqual(parser.parse_args(base).prefill_tiles, 0)
        cfg = config_from_args(parser, parser.parse_args(base + ["--prefill-tiles", "1"]))
        for role in ("P", "D"):
            make_engine(cfg, role)
            self.assertIs(engine.call_args.args[0].prefill_tiles, role == "P")

    def test_invalid_settings(self):
        for change in [dict(variant="V1"), dict(attention_backend="flash_attn"),
                       dict(attention_backend="torch"), dict(prefill_tiles=2), dict(prefill_tiles=True)]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "prefill_tiles"):
                PDConfig("q", **{"variant": "B0", "prefill_tiles": 1, **change})
        for change in [dict(attention_backend="flash_attn"), dict(settings=dict(prefill_tiles=1)),
                       dict(suites=[dict(variants=["C"], prefill_tiles=0)])]:
            with self.assertRaisesRegex(ValueError, "prefill_tiles"):
                matrix_fused_kernels(dict(prefill_tiles=1, **change))
        check_fused_kernels({}, {})  # pre-switch archives
        with self.assertRaisesRegex(ValueError, "prefill_tiles"):
            check_fused_kernels({"prefill_tiles": 1}, {})

    def test_expansion_uses_frozen_groups(self):
        names = ["shared27_gap1216", "shared1_gap288", "disjoint0", "disjoint1", "disjoint2"]
        turn = dict(root_id="r", input_tokens=512, output_tokens=1024)
        groups = [(name, [turn], 10, dict(rate=30)) for name in names]
        with patch("scripts.v2_growth.select", return_value=groups):
            designs = growth_plans(Path("frozen"))
        included = []
        for pair in ("01", "23"):
            cfg = designs[f"artifacts/plans/tilesGrowth{pair}.json"]
            control = designs[f"artifacts/plans/rmsGrowth{pair}.json"]
            self.assertEqual(cfg, dict(control, url=cfg["url"], prefill_tiles=1))
            included.extend(s["name"] for s in cfg["suites"])
            self.assertEqual(len(list(jobs(cfg))), len(cfg["suites"]) * 10)
        self.assertCountEqual(included, names)

    def test_only_tiles_change_in_each_cohort(self):
        designs = optimization_plans({}, plans("q", Path("frozen"), "slo")["limited"])
        for prefix, control in (("tiles", "rmsOn"), ("tilesReturn", "rmsReturn")):
            for pair in ("01", "23"):
                for value, arm in enumerate(("Off", "On")):
                    trial = designs[prefix + arm + pair]
                    self.assertEqual(trial, dict(designs[control + pair],
                                                 url=trial["url"], prefill_tiles=value))
                    self.assertEqual(len(list(jobs(trial))), 5 * len(trial["suites"][0]["seeds"]))
