from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode
from scripts.compare_v2_latency import aggregate, build, latency
from scripts.run_v2_matrix import jobs, location


class LatencyTests(unittest.TestCase):
    def test_pooled_gaps_and_one_observation_per_request(self):
        m = latency([[.01], [.02, .12], [.03, .04, .06, .09]])
        self.assertEqual((m["ttft_samples"], m["itl_samples"], m["tpot_samples"]), (3, 4, 2))
        self.assertAlmostEqual(m["ttft_mean_ms"], 20)
        self.assertAlmostEqual(m["ttft_p99_ms"], 29.8)
        self.assertAlmostEqual(m["itl_mean_ms"], 40)
        self.assertAlmostEqual(m["itl_p99_ms"], 97.9)
        self.assertAlmostEqual(m["tpot_mean_ms"], 60)
        self.assertAlmostEqual(m["tpot_p99_ms"], 99.2)
        self.assertIsNone(latency([[.2]])["tpot_mean_ms"])
        self.assertIsNone(latency([])["ttft_p99_ms"])

    def test_pair_before_median_and_zero_denominators(self):
        m = aggregate("ttft_mean_ms", {0: (1, 2), 1: (4, 12), 2: (10, 9), 3: (None, 6)})
        self.assertEqual((m["before"], m["after"], m["n"]), (4, 9, 3))
        self.assertEqual((m["paired_pct"], m["improved"]), (100, 1))
        t = aggregate("output_tokens_per_s", {0: (0, 1), 1: (10, 15)})
        self.assertEqual((t["n_pct"], t["paired_pct"], t["improved"]), (1, 50, 2))


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        config = {"suites": [{"name": "gpu", "variants": ["A", "B0", "B", "C1", "C", "D"]}]}
        (self.root / "matrix.json").write_bytes(encode(config))
        entries = [dict(client_id=k, input_sha256=k, requested_output_tokens=2) for k in ("x", "y")]
        plan = dict(header={"seed": 0}, entries=entries)
        timing = dict(duration_s=2, requests=2, plan_sha256=digest(encode([plan["header"], entries])))
        self.folders = {}
        for job in jobs(config):
            v = job["variant"]
            folder = self.folders[v] = location(self.root, job) / "attempt_001"
            folder.mkdir(parents=True)
            failed = int(v == "B0")
            rows = [dict(entries[0], ok=True, token_times_s=[.01, .02]),
                    dict(entries[1], ok=not failed, token_times_s=[1] if failed else [1, 2])]
            report = dict(timing, failed=failed, succeeded=2 - failed, plan_complete=True,
                          workload={"data_sha256": "fixed"}, config={"seed": 0}, slo=None)
            (folder / "results.summary.json").write_bytes(encode(report))
            (folder / "results.jsonl").write_bytes(b"\n".join(map(encode, rows)))
            (folder / "events.jsonl").touch()
            (folder / "results.plan.json").write_bytes(encode(plan))
            (folder / "run.json").write_bytes(encode(dict(job, **timing, failed=failed, status="ok")))
            (folder / "reset.json").write_bytes(encode(dict(status="ok", config=job["reset"])))

    def test_version_order_partial_failures_and_common_successes(self):
        suite = build([self.root])["gpu"]
        self.assertEqual(list(suite["pairs"]), ["A->B0", "B0->B", "B->C", "C->D"])
        pair = suite["pairs"]["A->B0"]
        self.assertEqual(pair["common_successes"], {0: 1})
        self.assertEqual(pair["metrics"]["output_tokens_per_s"]["paired_pct"], -50)
        self.assertEqual(pair["metrics"]["success_rate"]["after"], .5)
        self.assertEqual(pair["metrics"]["ttft_mean_ms"]["paired_pct"], 0)
        self.assertAlmostEqual(suite["runs"][0]["A"]["ttft_mean_ms"], 505)
        subset = build([self.root], ["B", "C1", "C"], ["gpu"], [0])
        self.assertEqual(list(subset["gpu"]["pairs"]), ["B->C1", "C1->C"])

    def test_disjoint_seed_controls(self):
        import json
        from unittest.mock import patch
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            build([self.root, self.root], merge_seeds=True)
        second = self.root / "other"
        second.mkdir()
        cfg = json.loads((self.root / "matrix.json").read_bytes())
        cfg["suites"][0]["seeds"] = [1]
        (second / "matrix.json").write_bytes(encode(cfg))
        def fake_load(root, job, align):
            return {"success_rate": 1., "output_tokens_per_s": 2., **latency([[.1,.2]])}, {"x": [.1,.2]}
        with patch("scripts.compare_v2_latency.load", side_effect=fake_load):
            data = build([self.root, second], merge_seeds=True)["gpu"]
            self.assertEqual(data["roots_by_seed"], {0: str(self.root), 1: str(second)})
            self.assertEqual(data["pairs"]["B->C"]["metrics"]["itl_mean_ms"]["n"], 2)
            cfg["suites"][0]["rate"] = 8
            (second / "matrix.json").write_bytes(encode(cfg))
            with self.assertRaisesRegex(ValueError, "design"):
                build([self.root, second], merge_seeds=True)

    def test_reject_changed_or_incomplete_runs(self):
        folder = self.folders["D"]
        for name, old, new in (
            ("results.jsonl", b"0.02", b"0.001"),
            ("results.jsonl", b'"input_sha256":"x"', b'"input_sha256":"z"'),
            ("results.plan.json", b'"seed":0', b'"seed":1'),
            ("run.json", b'"ok"', b'"failed"'),
            ("reset.json", b'"variant"', b'"gpu_pages_d":96,"variant"'),
        ):
            path = folder / name
            data = path.read_bytes()
            with self.subTest(name=name, change=old):
                path.write_bytes(data.replace(old, new))
                with self.assertRaises(ValueError):
                    build([self.root])
                path.write_bytes(data)
        with self.assertRaises(ValueError):
            build([self.root, self.root])
