import json
from pathlib import Path
import tempfile
import unittest

from analyze_ttft import analyze


def fixture(path, profiled=False):
    events = [dict(kind="config", version=1, config={"prefill_chunk_tokens": 512})]
    for kind, role, time, extra in (
        ("phase", "HTTP", 10, {"name": "http_received"}),
        ("phase", "HTTP", 10.001, {"name": "submitted"}),
        ("state", "P", 10.003, {"state": "prefilling"}),
        ("state", "D", 10.050, {"state": "commit"}),
        ("phase", "HTTP", 10.053, {"name": "first_sse_yield"}),
        ("kv_ready", "P", 10.020, {"chunk_seq": 0}),
        ("transfer", "P", 10.049, {"chunk_seq": 0, "bytes": 100,
            "timing": {"queued_s": 10.021, "start_s": 10.022, "pack_ready_s": 10.023,
                       "send_start_s": 10.024, "end_s": 10.040}}),
        ("state", "D", 10.049, {"state": "received_chunk", "chunk_seq": 0,
            "received_tokens": 769, "import_start_s": 10.045,
            "timing": {"queued_s": 10.025, "start_s": 10.026, "end_s": 10.041}})):
        events.append(dict(kind=kind, role=role, time=time, rid="r", **extra))
    # Deliberately out of order: multiprocessing queues merge unsorted records.
    (path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in reversed(events)))
    forwards = [dict(kind="forward", time_s=begin, end_s=end, runner_wall_ms=(end-begin)*1000,
                     profiled=False, previous_profiled=False, batch_size=2, new_tokens=512,
                     requests=[dict(rid="r", start=i*512, tokens=512)])
                for i, (begin, end) in enumerate(((10.005, 10.020), (10.030, 10.040)))]
    (path / "P.steps.jsonl").write_text("\n".join(json.dumps(f) for f in forwards))
    (path / "D.steps.jsonl").write_text(json.dumps(dict(kind="trace_saved", start_s=10.035, time_s=10.055))
                                       if profiled else "")
    clients = [dict(index=0, request_id="r", ok=True, prompt_tokens=769, token_times_s=[.060, .070]),
               dict(index=1, ok=False, prompt_tokens=256, error="request_timeout", token_times_s=[])]
    (path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in clients))


class TTFTTests(unittest.TestCase):
    def test_partition_adds_up_without_summing_overlapping_kv_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            fixture(path)
            report = analyze(path)
        row = report["requests_detail"][0]
        self.assertEqual(report["failed"], 1)
        self.assertEqual(len(report["missing_requests"]), 1)
        self.assertAlmostEqual(row["server_ttft_ms"], 53)
        self.assertAlmostEqual(row["client_outside_handler_ms"], 7)
        self.assertAlmostEqual(row["partition_error_ms"], 0)
        self.assertAlmostEqual(row["parts_ms"]["prefill_forward_ms"], 25)
        self.assertAlmostEqual(row["parts_ms"]["between_prefill_ms"], 10)
        self.assertAlmostEqual(row["parts_ms"]["post_prefill_handoff_ms"], 10)
        self.assertAlmostEqual(row["chunks"][0]["d_wait_import_ms"], 4)
        self.assertAlmostEqual(row["chunks"][0]["ready_to_import_ms"], 29)
        self.assertEqual(report["groups"]["long"]["unprofiled_successes"], 1)

    def test_other_worker_profiler_window_excludes_affected_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            fixture(path, profiled=True)
            report = analyze(path)
        self.assertTrue(report["requests_detail"][0]["profiler_affected"])
        self.assertEqual(report["groups"]["all"]["unprofiled_successes"], 0)

    def test_missing_request_id_does_not_guess_by_order_or_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            fixture(path)
            (path / "results.jsonl").write_text(json.dumps(dict(index=0, ok=True, prompt_tokens=769,
                                                               token_times_s=[.060])))
            with self.assertRaisesRegex(ValueError, "No requests matched"):
                analyze(path)


if __name__ == "__main__":
    unittest.main()
