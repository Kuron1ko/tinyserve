import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pd.agentic import digest, encode
from scripts import run_v2_matrix as matrix


def plan():
    return {"url": "http://127.0.0.1:8000", "model": "model", "workload_file": "evaluation.jsonl",
            "settings": {"gpu_pages_p": 96, "gpu_pages_d": 72}, "slo_file": "thresholds.json",
            "suites": [{"name": "low", "variants": ["A", "B0", "B"], "seeds": [5, 8, 9],
                        "settings": {"gpu_pages_d": 48}, "wait_scale": 0.1, "sessions": 4}]}


def service_state(variant):
    return {"inflight_requests": 0, "variant": variant,
            "workers": {"P": {"requests": 0}, "D": {"requests": 0}}}


def response(data):
    res = Mock(is_success=True)
    res.raise_for_status.return_value = res
    res.json.return_value = data
    return res


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "server.jsonl"
        self.cfg = plan()
        self.job = next(matrix.jobs(self.cfg))

    def test_dry_run_rotates_and_merges_without_writes(self):
        output = io.StringIO()
        with redirect_stdout(output):
            matrix.run(self.cfg, self.root, dry_run=True)
        orders = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([r["reset"]["variant"] for r in orders],
                         ["A", "B0", "B", "B0", "B", "A", "B", "A", "B0"])
        self.assertEqual(orders[0]["reset"]["gpu_pages_p"], 96)
        self.assertEqual(orders[0]["reset"]["gpu_pages_d"], 48)
        self.assertIn("--no-warmup", orders[0]["client"])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_standalone_v1_does_not_issue_reset(self):
        cfg = {**self.cfg, "settings": {}, "suites": [{"name": "check", "variants": ["V1"]}]}
        job = next(matrix.jobs(cfg))
        args = matrix.client_args(cfg, job, "results.jsonl")
        self.assertIn("--first-turn-only", args)
        self.assertIn("--save-token-ids", args)
        self.trace.write_bytes(encode({"kind": "config", "config": {"variant": "V1"}}) + b"\n")
        client = Mock()
        client.get.side_effect = [response(service_state("V1")), response({"status": "ok"})]
        record = matrix.prepare_service(client, job, self.trace, 30)
        self.assertFalse(record["reset"])
        client.post.assert_not_called()
        cfg["suites"][0]["variants"].append("A")
        with self.assertRaisesRegex(ValueError, "V1 requires"):
            list(matrix.jobs(cfg))

    def test_calibration_suppresses_global_slo_and_accepts_roots(self):
        cfg = {**self.cfg, "suites": [{"name": "fit", "variants": ["B0"], "seeds": [0],
                                      "write_slo": "thresholds.json", "workload_file": "calibration.jsonl",
                                      "roots_file": "roots.txt"}]}
        args = matrix.client_args(cfg, next(matrix.jobs(cfg)), "results.jsonl")
        self.assertIn("--write-slo", args)
        self.assertNotIn("--slo-file", args)
        self.assertIn("--roots-file", args)
        self.assertIn("calibration.jsonl", args)

    def test_archive_range_preserves_adjacent_events(self):
        self.trace.write_bytes(b'{"kind":"old"}\n')
        start = self.trace.stat()
        with self.trace.open("ab") as f:
            f.write(b'{"kind":"measured"}\n')
        stop = self.trace.stat()
        with self.trace.open("ab") as f:
            f.write(b'{"kind":"future"}\n')
        dst = self.root / "events.jsonl"
        matrix.copy_trace(self.trace, start, stop, dst, {"variant": "A"}, 10)
        rows = [json.loads(line) for line in dst.read_bytes().splitlines()]
        self.assertEqual([row["kind"] for row in rows], ["config", "measured"])
        self.assertEqual(rows[0]["config"]["variant"], "A")

    def test_failed_attempt_retained_and_next_path_incremented(self):
        client = Mock()
        client.get.return_value = response(service_state("A"))
        client.post.return_value = response({"status": "ok", "config": self.job["reset"]})
        parent = matrix.location(self.root, self.job)
        folder, done = matrix.next_attempt(parent, False)
        self.assertFalse(done)
        self.trace.write_bytes(b'{"kind":"old"}\n')

        async def fail(*_):
            with self.trace.open("ab") as f:
                f.write(b'{"kind":"attempt"}\n')
            raise RuntimeError("injected")

        with patch("bench_agentic.benchmark", new=fail), patch("scripts.run_v2_matrix.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                matrix.run_one(client, self.cfg, self.job, folder, None, self.trace, {})
        self.assertEqual(matrix.read(folder / "run.json")["status"], "failed")
        self.assertIn("attempt", (folder / "events.jsonl").read_text())
        retry, done = matrix.next_attempt(parent, True)
        self.assertFalse(done)
        self.assertEqual(retry.name, "attempt_002")
        retry.mkdir()
        matrix.save(retry / "run.json", {"status": "ok"})
        self.assertEqual(matrix.next_attempt(parent, True), (retry, True))

    def test_reject_unpaired_or_duplicated_results(self):
        entry = {"client_id": "x", "input_sha256": "prefix", "requested_output_tokens": 30}
        path = self.root / "results.jsonl"
        path.write_bytes(encode(entry) + b"\n")
        (self.root / "events.jsonl").write_bytes(b"{}\n")
        align = {}

        def record(parameter):
            header = {"condition": parameter}
            matrix.save(self.root / "results.plan.json", {"header": header, "entries": [entry]})
            matrix.save(self.root / "results.summary.json",
                        {"requests": 1, "plan_complete": True, "slo": None,
                         "workload": {"data_sha256": "a"}, "plan_sha256": digest(encode([header, [entry]]))})

        record(1)
        matrix.check_run(self.root, self.job, align)
        record(2)
        with self.assertRaisesRegex(ValueError, "plan changed"):
            matrix.check_run(self.root, self.job, align)
        path.write_bytes(path.read_bytes() * 2)
        with self.assertRaisesRegex(ValueError, "Incomplete or changed"):
            matrix.check_run(self.root, self.job, {})


if __name__ == "__main__":
    unittest.main()
