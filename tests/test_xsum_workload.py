from types import SimpleNamespace
import unittest

from prepare_xsum import bucket, render_pair, select_balanced


class XSumWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(min_output=16, max_output=64, min_input_output_ratio=8,
                                    max_model_len=8192, min_short_input=256, chunk_tokens=512,
                                    min_long_input=2048, max_long_input=7168)

    def test_short_long_and_ratio_bounds_apply_to_both_strata(self):
        self.assertEqual(bucket(256, 32, self.args), "short")
        self.assertEqual(bucket(512, 64, self.args), "short")
        self.assertEqual(bucket(2048, 64, self.args), "long")
        self.assertEqual(bucket(7168, 64, self.args), "long")
        for ni,no in ((255,16),(256,33),(513,32),(2047,32),(7169,32),(4096,15),(4096,65)):
            with self.subTest(input=ni, output=no):
                self.assertIsNone(bucket(ni, no, self.args))
        self.args.max_model_len = 2063
        self.assertIsNone(bucket(2048,16,self.args))

    def test_prompt_preserves_full_original_document_and_reference(self):
        document = " First paragraph.\n\nLast paragraph. "
        summary = " Complete original summary. "
        prompt, answer = render_pair({"document":document, "summary":summary})
        self.assertIn("Article:\n" + document + "\n\nSummary:", prompt)
        self.assertEqual(answer, summary)
        self.assertIsNone(render_pair({"document":" ", "summary":summary}))

    def test_every_probe_prefix_is_80_20_and_selection_is_unique_reproducible(self):
        short = [{"source_id":f"short:{i}","input_tokens":400} for i in range(500)]
        long = [{"source_id":f"long:{i}","input_tokens":4096} for i in range(100)]
        rows = select_balanced(short,long,300,.8,0)
        self.assertEqual(rows,select_balanced(short,long,300,.8,0))
        self.assertNotEqual(rows,select_balanced(short,long,300,.8,1))
        self.assertEqual(len({r["source_id"] for r in rows}),300)
        for n in (10,40,100,300):
            self.assertEqual(sum(r["input_tokens"]<=512 for r in rows[:n]),n*8//10)
        for start in range(0,300,10):
            self.assertEqual(sum(r["input_tokens"]>512 for r in rows[start:start+10]),2)

    def test_insufficient_long_data_fails_without_repetition_or_changing_filters(self):
        with self.assertRaisesRegex(ValueError,"available 240/59"):
            select_balanced(list(range(240)),list(range(59)),300,.8,0)
        with self.assertRaisesRegex(ValueError,"exact mixed quota"):
            select_balanced(list(range(240)),list(range(60)),40,.85,0)


if __name__ == "__main__":
    unittest.main()
