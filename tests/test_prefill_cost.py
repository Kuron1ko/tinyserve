import json
from pathlib import Path
import tempfile
import unittest

from pd.prefill_cost import PrefillCostModel, shape


class CostModelTests(unittest.TestCase):
    def setUp(self):
        support = dict(rows=100, tokens=[256, 1024], end=[256, 4096],
                       attention_million_pairs=[0, 8], intercept_ms=20)
        self.payload = dict(version=1, scope={"block_size": 256}, weights=[1, 2, 3],
                            groups={"1/0": support, "2/1": support})
        self.model = PrefillCostModel(self.payload)

    def test_context_and_completion_known_before_launch(self):
        group, tokens, end, (first_half, second_half, causal) = shape(
            [(512, 256, False), (0, 384, True)])
        self.assertEqual((group, tokens, end, first_half, second_half), ("2/1", 640, 768, 1, 0.25))
        self.assertAlmostEqual(causal, (256 * (512 + 128.5) + 384 * 192.5) / 1e6)

    def test_refuses_sparse_batch_classes_and_unseen_geometry(self):
        self.assertIsNone(self.model.estimate_ms([]))
        self.assertIsNone(self.model.estimate_ms([(0, 512, True)]))
        self.assertIsNone(self.model.estimate_ms([(4096, 1024, False)]))
        self.assertIsNone(self.model.estimate_ms([(0, 128, False)]))
        self.assertIsNone(self.model.estimate_ms([(-256, 1024, False)]))

    def test_load_and_compute_matches_frozen_formula(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            path.write_text(json.dumps(self.payload))
            model = PrefillCostModel.load(path)
        slices = [(512, 768, False), (0, 128, True)]
        features = shape(slices)[3]
        expected = 20 + sum(w * x for w, x in zip((1, 2, 3), features))
        self.assertAlmostEqual(model.estimate_ms(slices), expected)
        self.assertAlmostEqual(model.estimate_ms(list(reversed(slices))), expected)
        self.assertEqual(model.scope["block_size"], 256)

    def test_additive_attention_work_over_head_progress(self):
        # Moving a page into a future step does not remove its attention work.
        def work(pieces):
            return sum(shape([part])[3][2] for part in pieces)
        self.assertAlmostEqual(work([(0, 1024, False), (1024, 512, True)]),
                               work([(0, 512, False), (512, 1024, True)]))


if __name__ == "__main__":
    unittest.main()
