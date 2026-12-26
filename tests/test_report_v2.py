import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode
from pd.agentic_metrics import summarize
from scripts.report_v2 import build, main, markdown


def matrix(root, variants, seeds=(0,), name="test"):
    root.mkdir(exist_ok=True)
    (root / "matrix.json").write_bytes(encode(dict(suites=[
        dict(name=name, variants=variants, seeds=seeds, first_turn_only=True)
    ])))


def attempt(root, variant, seed=0, index=1, ttft=10, failed=(), output="same", status="ok", name="test"):
    attempt_dir = root / name / f"s{seed}" / variant / f"attempt_{index:03d}"
    attempt_dir.mkdir(parents=True)
    (attempt_dir / "run.json").write_bytes(encode({"status": status}))
    if status != "ok":
        return attempt_dir
    entries, rows, events = [], [], []
    for i in range(3):
        key = f"c{i}"
        entry = dict(client_id=key, session_id=key, root_id=key, turn=0,
                     input_sha256=key, requested_output_tokens=2, prompt_tokens=100)
        entries.append(entry)
        ok = i not in failed
        rows.append(dict(entry, ok=ok, actual_send_s=i, duration_s=.2,
                         token_times_s=[ttft/1000, ttft/1000+.03] if ok else [],
                         length_group="short", output_sha256=output, dispatch_lag_s=0,
                         failure_kind=None if ok else "server_timeout", request_id=key))
        events.append(dict(kind="request", role="global", rid=key, client_id=key, time=i))
    header = {"seed": seed}
    report = summarize(rows, 3, None)
    report.update(plan_sha256=digest(encode([header, entries])), config={"first_turn_only": True},
                  plan_complete=True, workload={"data_sha256": "workload"}, slo=None)
    (attempt_dir / "results.jsonl").write_bytes(b"".join(encode(e) + b"\n" for e in rows))
    (attempt_dir / "events.jsonl").write_bytes(b"".join(encode(e) + b"\n" for e in events))
    (attempt_dir / "results.plan.json").write_bytes(encode(dict(header=header, entries=entries)))
    (attempt_dir / "results.summary.json").write_bytes(encode(report))
    return attempt_dir


def metrics(comparison):
    return {m["key"]: m for m in comparison["metrics"]}


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_paired_difference_before_aggregation_and_zero_denominator(self):
        matrix(self.root, ["B0", "B"], [0, 1, 2])
        for seed, (before, after) in enumerate([(1, 2), (4, 12), (10, 11)]):
            attempt(self.root, "B0", seed, ttft=before)
            attempt(self.root, "B", seed, ttft=after)
        group, = build(self.root)["suites"]["test"]["comparisons"]
        m = metrics(group)
        ttft = m["ttft_ms.p99"]
        self.assertEqual(ttft["baseline"]["median"], 4)
        self.assertEqual(ttft["candidate"]["median"], 11)
        self.assertEqual(ttft["delta"], dict(n=3, median=1, min=1, max=8))
        self.assertEqual(ttft["improvement_pct"]["median"], -100)
        self.assertIsNone(m["v2_1.occupancy_gib_s_per_request"]["improvement_pct"]["median"])
        self.assertIsNone(m["goodput_rps"]["delta"]["median"])
        self.assertEqual(m["actual_arrival_rps"]["baseline"]["median"], 1)

    def test_retain_failures_last_complete_attempt_and_overlap(self):
        matrix(self.root, ["C1", "C"])
        attempt(self.root, "C1", failed=(1,))
        attempt(self.root, "C", index=1)
        kept = attempt(self.root, "C", index=2, failed=(0, 2), output="changed")
        broken = attempt(self.root, "C", index=3)
        rows = broken / "results.jsonl"
        rows.write_bytes(rows.read_bytes() + rows.read_bytes().splitlines()[0] + b"\n")
        attempt(self.root, "C", index=4, status="failed")
        report = build(self.root)
        suite = report["suites"]["test"]
        self.assertEqual(len(report["skipped"]), 2)
        self.assertEqual(suite["runs"]["0"]["C"]["directory"], kept.relative_to(self.root).as_posix())
        group, = suite["comparisons"]
        m = metrics(group)
        self.assertEqual(m["failed"]["candidate"]["median"], 2)
        self.assertEqual(m["common.ttft_ms.samples"]["baseline"]["median"], 0)
        self.assertIsNone(m["common.itl_ms.p99"]["delta"]["median"])
        self.assertAlmostEqual(m["success_rate"]["delta"]["median"], -100/3)
        self.assertIn("未触发子树联合抢占", markdown(report))

    def test_grouped_csv_uses_per_seed_changes_and_valid_denominators(self):
        matrix(self.root, ["B0", "B"], [0, 1])
        for seed, before in enumerate((0, 10)):
            attempt(self.root, "B0", seed=seed, ttft=before)
            attempt(self.root, "B", seed=seed, ttft=5, output="changed")
        output = self.root / "report.md"
        main(["--root", str(self.root), "--output", str(output)])
        with output.with_suffix(".groups.csv").open(encoding="utf-8-sig", newline="") as f:
            groups = {row["group"]: row for row in csv.DictReader(f) if row["metric"] == "ttft_ms.p99"}
        self.assertEqual(set(groups), {"all", "short", "long", "first", "continuation"})
        self.assertEqual(groups["short"]["delta_n"], "2")
        self.assertEqual(float(groups["first"]["delta_median"]), 0)
        self.assertEqual(groups["all"]["improvement_pct_n"], "1")
        self.assertEqual(float(groups["all"]["improvement_pct_median"]), 50)
        self.assertEqual(groups["long"]["delta_n"], "0")
        self.assertEqual(groups["continuation"]["candidate_median"], "")
        md = output.read_text(encoding="utf-8")
        self.assertIn("B0 → B 的共同成功请求中有 6 次输出哈希不同（共 6 次配对）", md)
        self.assertIn("| 2/2 | 1/2 |", md)

    def test_single_and_missing_seeds_are_never_paired(self):
        matrix(self.root, ["B", "C1"], [0, 1])
        attempt(self.root, "B", seed=0)
        attempt(self.root, "C1", seed=1)
        suite = build(self.root)["suites"]["test"]
        self.assertEqual(len(suite["comparisons"]), 2)
        self.assertTrue(all(x["baseline"] is None for x in suite["comparisons"]))
        self.assertCountEqual(suite["missing"], ["s0/C1", "s1/B"])

    def test_report_files_and_separate_v1(self):
        matrix(self.root, ["A"])
        item = attempt(self.root, "A", output="changed")
        v1 = self.root / "independent"
        matrix(v1, ["V1"], name="regression")
        attempt(v1, "V1", name="regression")
        output = self.root / "docs" / "report.md"
        main(["--root", str(self.root), "--output", str(output), "--v1-root", str(v1)])
        md = output.read_text(encoding="utf-8")
        self.assertIn("V1 → A", md)
        self.assertIn("3 次输出哈希不同", md)
        self.assertTrue((item / "mechanism.json").is_file())
        content = json.loads(output.with_suffix(".json").read_bytes())
        self.assertEqual(content["suites"]["test"]["comparisons"][0]["paired"]["0"]["common_successes"], 3)
        cache = item / "mechanism.json"
        old = json.loads(cache.read_bytes())
        old["v2_3"].pop("history_eviction_reasons")
        cache.write_bytes(encode(old))
        build(self.root, v1_root=v1)
        self.assertIn("host_saturated", json.loads(cache.read_bytes())["v2_3"]["history_eviction_reasons"])
        with self.assertRaisesRegex(ValueError, "Eviction window"):
            build(self.root, window_s=1)

    def test_all_incremental_pairs_and_mismatched_plan(self):
        variants = ["A", "B0", "B", "C1", "C", "D"]
        matrix(self.root, variants)
        paths = {v: attempt(self.root, v) for v in variants}
        pairs = build(self.root)["suites"]["test"]["comparisons"]
        self.assertEqual([(p["baseline"], p["candidate"]) for p in pairs],
                         [("A", "B0"), ("B0", "B"), ("B", "C1"), ("C1", "C"),
                          ("B", "C"), ("C", "D"), ("B0", "D")])
        path = paths["B"] / "results.summary.json"
        report = json.loads(path.read_bytes())
        report["plan_sha256"] = "changed"
        path.write_bytes(encode(report))
        self.assertIn("s0/B", build(self.root)["suites"]["test"]["missing"])


if __name__ == "__main__":
    unittest.main()
