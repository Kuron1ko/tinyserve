import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.v2_resources import aggregate, devices, poll, sample, summarize


class ResourceTests(unittest.TestCase):
    def test_sampling_resumes_after_timeout_without_inventing_values(self):
        with tempfile.TemporaryDirectory() as folder, patch("scripts.v2_resources.signal.signal"), \
                patch("scripts.v2_resources.threading.Event") as stop, \
                patch("scripts.v2_resources.poll") as query:
            stop.return_value.is_set.side_effect = [False, False, True]
            query.side_effect = [subprocess.TimeoutExpired("nvidia-smi", 5), [{"index": 2, "unix_ns": 81}]]
            path = Path(folder) / "samples.jsonl"
            sample(path, .5, [2])
            self.assertEqual(json.loads(path.read_bytes()), {"index": 2, "unix_ns": 81})
            self.assertEqual(stop.return_value.wait.call_count, 2)

    def test_device_order_and_poll_format(self):
        self.assertEqual(devices("1,0"), [1, 0])
        with self.assertRaises(ValueError):
            devices("0,0")
        with patch("scripts.v2_resources.subprocess.run") as run:
            run.return_value.stdout = "0, GPU-a, 20, 1001, 2000\n1, GPU-b, 5, 109, 2000\n"
            values = poll([0, 1], .5)
            self.assertEqual(values[1]["memory_used_mib"], 109)
            self.assertEqual(values[0]["gpu_util_pct"], 20)
            self.assertEqual(values[0]["unix_ns"], values[1]["unix_ns"])
            with self.assertRaises(RuntimeError):
                poll([0], .5)

    def test_weighted_means_and_clipped_cpu_counter(self):
        samples = [{"t": -.25, "rss": 8, "process_cpu_s": 52},
                   {"t": .25, "rss": 16, "process_cpu_s": 53},
                   {"t": .75, "rss": 24, "process_cpu_s": 53},
                   {"t": 1.25, "rss": 999, "process_cpu_s": 55}]
        result = aggregate(samples, 1., ["rss"], worker=True)
        self.assertEqual(result["rss"], {"mean": 16., "peak": 24})
        self.assertEqual(result["cpu_cores"], 1.5)
        self.assertEqual(result["coverage_fraction"], 1.)

    def test_stale_or_missing_samples_not_filled_with_zero(self):
        result = aggregate([{"t": 0., "rss": 8, "process_cpu_s": 5},
                            {"t": 10., "rss": 200, "process_cpu_s": 12}],
                           10., ["rss", "kv"], worker=True)
        self.assertEqual(result["rss"]["mean"], 8)
        self.assertEqual(result["coverage_s"], .75)
        self.assertIsNone(result["cpu_cores"])
        self.assertIsNone(result["kv"]["mean"])

    def test_matrix_alignment_and_host_accounting(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "sample" / "s42" / "B" / "attempt_002"
            folder.mkdir(parents=True)
            (folder / "run.json").write_text(json.dumps(dict(status="ok", seed=42, variant="B")))
            previous = folder.parent / "attempt_001"
            previous.mkdir()
            (previous / "run.json").write_text('{"status":"failed"}')
            (previous / "results.summary.json").write_text("{}")
            (folder / "results.summary.json").write_text(
                json.dumps(dict(epoch_unix_ns=123000000000, epoch_perf_counter_s=9., duration_s=1.)))
            gpu = root / "gpu.jsonl"
            with gpu.open("w") as f:
                for offset, util in ((-.25, 80), (.25, 20), (.75, 0), (1.25, 99)):
                    f.write(json.dumps(dict(index=0, uuid="GPU-a", gpu_util_pct=util, memory_used_mib=1024,
                                            interval_s=.5, unix_ns=123000000000 + round(offset*1e9))) + "\n")
            with (folder / "events.jsonl").open("w") as f:
                f.write(json.dumps(dict(kind="stage_pages", role="D", time=8.75, delta=3)) + "\n")
                for role in ("P", "D"):
                    for offset in (-.25, 0., .25, .5, .75, 1., 1.25):
                        f.write(json.dumps(dict(kind="metrics", role=role, time=9+offset, rss_bytes=222,
                                                process_cpu_s=42+offset, total_kv_blocks=7, free_kv_blocks=2,
                                                cache=dict(kv_gpu_idle=2, kv_host_history=2, kv_host_free=4,
                                                           kv_host_claimed=4 if role == "D" else 0))) + "\n")
            reports = summarize(root, gpu, [0])
            self.assertEqual(len(reports), 1)
            report = json.loads((folder / "resources.json").read_bytes())
            self.assertEqual(report["gpus"]["0"]["gpu_util_pct"]["mean"], 30)
            decode = report["workers"]["D"]
            self.assertEqual(decode["cpu_cores"], 1)
            self.assertEqual(decode["kv_busy_pages"]["mean"], 3)
            self.assertEqual(decode["kv_host_total"]["peak"], 10)
            self.assertEqual(decode["kv_host_snapshots"]["peak"], 1)
            self.assertEqual(decode["kv_host_staged"]["peak"], 3)
            self.assertEqual(report["warnings"], [])
            self.assertEqual(len((root / "resources.csv").read_text().splitlines()), 2)
            self.assertTrue(json.loads((root / "resources.summary.json").read_bytes())["skipped"])


if __name__ == "__main__":
    unittest.main()
