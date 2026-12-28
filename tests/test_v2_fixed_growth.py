from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import encode
from scripts import analyze_v2_growth_tail, v2_fixed_growth
from scripts.compare_v2_growth import COUNTS
from scripts.run_v2_matrix import check_launch_settings
from scripts.v2_fixed_growth import check_run, design, jobs, summarize


class FixedGrowthTests(unittest.TestCase):
    def test_receipt_capacity_does_not_change_growth_or_poll_limit(self):
        cohorts = [dict(name=str(i), first_turn_only=True, settings={"gpu_pages_d": 20+i}) for i in range(5)]
        base = dict(settings={}, attention_backend="triton_split_decode", decode_execution="graph", fused_rope=1)
        for suffix in ("01", "23"):
            kwargs = dict(decode_tiles=True, decode_qkv=True)
            old = design(base, cohorts, suffix, **kwargs)
            self.assertNotIn("p_send_done_queue_size", old)
            self.assertNotIn("p_send_done_batch", old)
            for capacity in (2, 32):
                matrix = design(base, cohorts, suffix, p_send_done_queue_size=capacity, **kwargs)
                self.assertEqual(matrix, dict(old, p_send_done_queue_size=capacity))
                self.assertEqual(list(jobs(old)), list(jobs(matrix)))
                check_launch_settings(matrix, dict(matrix, p_send_done_batch=2))
                for bad in (old, dict(matrix, p_send_done_queue_size=34-capacity),
                            dict(matrix, p_send_done_batch=32)):
                    with self.assertRaisesRegex(ValueError, "p_send_done"):
                        check_launch_settings(matrix, bad)
        for invalid in (True, 2., "32", 1, 4, 33):
            with self.assertRaisesRegex(ValueError, "p_send_done_queue_size"):
                design(base, cohorts, "01", p_send_done_queue_size=invalid)
        with self.assertRaisesRegex(ValueError, "template"):
            design(dict(base, p_send_done_batch=32), cohorts, "01", p_send_done_queue_size=32)

    def test_growth_cli_capacity_forwarding(self):
        flags = ["--decode-tiles", "--decode-qkv", "--p-send-done-queue-size", "32"]
        options = dict(decode_tiles=True, decode_qkv=True, p_send_done_queue_size=32)
        with patch("scripts.v2_fixed_growth.generate") as generate:
            v2_fixed_growth.main(["plan", "--out", "plans", *flags])
            generate.assert_called_once_with(Path("artifacts/frozen"), Path("plans"), **options)
        for entry, target in ((v2_fixed_growth.main, "scripts.v2_fixed_growth.report"),
                              (analyze_v2_growth_tail.main, "scripts.analyze_v2_growth_tail.report")):
            args = ["report"] if entry is v2_fixed_growth.main else []
            with patch(target, side_effect=ValueError("audit rejected")) as check:
                with self.assertRaisesRegex(ValueError, "audit rejected"):
                    entry([*args, "01", "23", "--output", "unused.json", *flags])
                check.assert_called_once_with([Path("01"), Path("23")], Path("artifacts/frozen"), **options)

    def test_decode_tiles_launch_only(self):
        cohorts = [dict(name=str(i), first_turn_only=True, settings={"gpu_pages_d": 20+i})
                   for i in range(5)]
        base = dict(settings={}, attention_backend="triton_split_decode")
        for suffix in ("01", "23"):
            old = design(base, cohorts, suffix)
            new = design(base, cohorts, suffix, decode_tiles=True)
            self.assertEqual(new, dict(old, decode_tiles=1))
            self.assertEqual(list(jobs(old)), list(jobs(new)))
            check_launch_settings(old, {})
            check_launch_settings(new, dict(decode_tiles=1))
            for matrix, flag in ((old, 1), (new, 0)):
                with self.assertRaisesRegex(ValueError, "decode_tiles"):
                    check_launch_settings(matrix, dict(decode_tiles=flag))
            graph = dict(base, decode_execution="graph", fused_rope=1)
            for tiles in (False, True):
                off = design(graph, cohorts, suffix, decode_tiles=tiles)
                on = design(graph, cohorts, suffix, decode_tiles=tiles, decode_qkv=True)
                self.assertEqual(on, dict(off, decode_qkv=1))
                self.assertEqual(list(jobs(on)), list(jobs(off)))
                with self.assertRaisesRegex(ValueError, "decode_qkv"):
                    check_launch_settings(on, off)

    def test_balanced_orders_and_unchanged_limits(self):
        cohorts = [dict(name=str(i), first_turn_only=True, settings={"gpu_pages_d": 20+i})
                   for i in range(5)]
        first = []
        for suffix in ("01", "23"):
            m = design(dict(settings=dict(headroom_tokens=0)), cohorts, suffix)
            self.assertEqual(len(list(jobs(m))), 50)
            self.assertEqual(m["settings"], dict(prefill_history_progress=1, headroom_tokens=0))
            first.extend(s["variants"][0] for s in m["suites"][::5])
            for i in range(5):
                self.assertEqual({s["settings"]["gpu_pages_d"] for s in m["suites"][i::5]}, set(range(20,25)))
            self.assertTrue(all(s["seeds"] == [0] for s in m["suites"]))
        self.assertEqual(first, ["B", "C"]*5)

    def test_require_exogenous_arrivals_and_complete_trace(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            run = dict(plan_sha256="expected", success_rate=1, duration_s=1.)
            state = dict(start_unix_ns=1, end_unix_ns=2, trace_start=0, trace_stop=3)
            entry = dict(client_id="a", root_arrival_s=.5, depends_on=[])
            row = dict(entry, actual_send_s=.501, planned_arrival_s=.5, dispatch_lag_s=.001,
                       token_times_s=[.1], completion_s=1., duration_s=.499)
            (path/"run.json").write_bytes(encode(state))
            (path/"events.jsonl").write_bytes(b"{}\n{}\n")
            (path/"results.plan.json").write_bytes(encode(dict(entries=[entry])))
            (path/"results.jsonl").write_bytes(encode(row))
            self.assertEqual(check_run(path, run, "expected", 0), (2, [1.]))
            for changes, previous in ((dict(success_rate=.5), 0), (dict(plan_sha256="x"), 0), ({}, 2)):
                with self.assertRaisesRegex(ValueError, "plan"):
                    check_run(path, dict(run, **changes), "expected", previous)
            (path/"results.jsonl").write_bytes(encode(dict(row, planned_arrival_s=.3)))
            with self.assertRaisesRegex(ValueError, "timing"):
                check_run(path, run, "expected", 0)
            (path/"events.jsonl").write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "event log"):
                check_run(path, run, "expected", 0)

    def test_round_pairing_and_stall_counts(self):
        rows = {}
        for i in range(10):
            parts = {}
            for v in ("B", "C"):
                counts = dict.fromkeys(COUNTS, 0)
                counts.update(preemptions=1, writeback_pages=2 if v == "B" else 1)
                parts[v] = dict(times=[[.01, .02]], duration_s=2 if v == "B" else 1,
                                outputs={"id": v}, counts=counts, stalls=[i+1])
            rows[str(i)] = {"shared": parts}
        stats = summarize(rows, ["shared"])
        self.assertEqual(stats["metrics"]["output_tokens_per_s"]["paired_pct"], 100)
        self.assertEqual(stats["metrics"]["writeback_pages"]["improved"], 10)
        self.assertEqual(stats["totals"]["B"]["preemptions"], 10)
        self.assertEqual(stats["totals"]["C"]["pause_to_progress_ms"]["mean"], 5.5)
        self.assertEqual(stats["greedy_matches"], 0)
        self.assertEqual(stats["runs"]["0"]["output_mismatches"], 1)


if __name__ == "__main__":
    unittest.main()
