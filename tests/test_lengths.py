import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from analyze_lengths import read_report, summarize_lengths


class LengthTests(unittest.TestCase):
    def test_partial_and_zero_outputs_are_included_in_all_request_mean(self):
        rows = [dict(ok=True, prompt_tokens=256, token_times_s=[.1,.2,.3], requested_output_tokens=3),
                dict(ok=False, prompt_tokens=4096, token_times_s=[.1], requested_output_tokens=3),
                dict(ok=False, prompt_tokens=256, token_times_s=[], requested_output_tokens=3)]
        report = summarize_lengths(rows)
        self.assertEqual(report["all"]["mean_input_tokens"], 1536)
        self.assertAlmostEqual(report["all"]["mean_received_output_tokens"], 4/3)
        self.assertEqual(report["all"]["mean_requested_output_tokens"], 3)
        self.assertEqual(report["all"]["total_received_output_tokens"], 4)
        self.assertEqual(report["failed"]["mean_received_output_tokens"], .5)
        self.assertEqual(report["failed"]["mean_input_tokens"], 2176)
        self.assertEqual(report["succeeded"]["mean_received_output_tokens"], 3)
        self.assertEqual(report["input_length_counts"], {256: 2, 4096: 1})

    def test_empty_group_and_unknown_target_are_not_reported_as_zero(self):
        report = summarize_lengths([dict(ok=True, prompt_tokens=256, token_times_s=[.1])])
        self.assertEqual(report["failed"]["requests"], 0)
        self.assertIsNone(report["failed"]["mean_received_output_tokens"])
        self.assertIsNone(report["all"]["mean_requested_output_tokens"])
        self.assertEqual(report["all"]["requests_with_known_output_target"], 0)
        self.assertIsNone(summarize_lengths([])["all"]["mean_input_tokens"])

    def test_legacy_summary_fallback_and_row_target_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            rows = [dict(ok=False, prompt_tokens=256, token_times_s=[]),
                    dict(ok=True, prompt_tokens=256, token_times_s=[.1], requested_output_tokens=1)]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            path.with_suffix(".summary.json").write_text(json.dumps({"config": {"output_tokens": 256}}))
            report = read_report(path)
            self.assertEqual(report["all"]["mean_requested_output_tokens"], 128.5)
            self.assertEqual(report["failed"]["mean_requested_output_tokens"], 256)
            self.assertEqual(read_report(path, 16)["failed"]["mean_requested_output_tokens"], 16)
            result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1]/"analyze_lengths.py"),
                                     str(path), "--json"], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)[0]["all"]["mean_received_output_tokens"], .5)

    def test_worker_trace_is_rejected_instead_of_counted_as_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text('{"kind":"token"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "benchmark JSONL"):
                read_report(path)


if __name__ == "__main__":
    unittest.main()
