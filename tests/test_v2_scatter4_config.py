from unittest.mock import patch
import unittest

from pd.config import PDConfig
from pd_server import build_parser, config_from_args
from scripts.run_v2_matrix import check_fused_kernels, matrix_fused_kernels


class Scatter4Controls(unittest.TestCase):
    @patch("pd_server.torch.cuda.device_count", return_value=2)
    def test_launch_controls(self, _devices):
        parser = build_parser()
        base = ["--model", "q", "--variant", "B0", "--kv-page-copy", "triton",
                "--history-batch-pages", "4"]
        self.assertEqual(config_from_args(parser, parser.parse_args(base)).history_scatter4, 0)
        cfg = config_from_args(parser, parser.parse_args(base + ["--history-scatter4", "1"]))
        self.assertEqual((cfg.history_scatter4, cfg.history_batch_pages), (1, 4))
        args = dict(variant="B0", kv_page_copy="triton", history_batch_pages=4, history_scatter4=1)
        for change in (dict(history_scatter4=True), dict(history_scatter4=2), dict(kv_page_copy="layer"),
                       dict(history_batch_pages=1), dict(history_batch_pages=8), dict(variant="V1")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                PDConfig("q", **dict(args, **change))

    def test_four_page_task_required_throughout_series(self):
        matrix = dict(history_scatter4=1, settings=dict(history_batch_pages=4),
                      suites=[dict(variants=["B0"]), dict(variants=["D"])])
        self.assertEqual(matrix_fused_kernels(matrix)["history_scatter4"], 1)
        with self.assertRaisesRegex(ValueError, "history_scatter4"):
            check_fused_kernels(matrix, {})
        matrix["suites"][0]["settings"] = dict(history_batch_pages=1)
        with self.assertRaisesRegex(ValueError, "history_scatter4"):
            matrix_fused_kernels(matrix)


if __name__ == "__main__":
    unittest.main()
