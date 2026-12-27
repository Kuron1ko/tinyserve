"""Small D timelines. Use integer seconds so all expected ms are exact."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.analyze_v2_intervals import PHASES, analyze, build, summarize


def event(kind, t, rid="a", role="D", **fields):
    return dict(kind=kind, role=role, time=t, rid=rid, **fields)


def token(t, i, rid="a"):
    return event("token", t, rid, index=i)


def batch(t, rids="a"):
    return event("decode_batch", t, None, rids=list(rids), batch=len(rids))


def client(times, rid="a"):
    return dict(request_id=rid, client_id="client-"+rid, token_times_s=times)


def step(t, start, end):
    return event("decode_step", t, runner_start=start, runner_end=end, runner_cpu_ms=800)


class IntervalTests(unittest.TestCase):
    def test_overlap_clips_shared_runner_per_request(self):
        trace = [token(0, 0), token(0, 0, "b"), dict(batch(1, "ab"), batch_id=1),
                 dict(batch(3, "ab"), batch_id=2), dict(step(8, 2, 4), batch_id=1),
                 token(9, 1), event("decode_step", 10, "b", batch_id=1),
                 event("cache_ref", 11), token(12, 1, "b"),
                 dict(step(13, 5, 11), batch_id=2), token(14, 2),
                 event("decode_step", 15, "b", batch_id=2), token(17, 2, "b")]
        clients = {"a": client([0, 9, 14]), "b": client([0, 12, 17], "b")}
        rows = analyze(trace, clients)
        self.assertEqual([r["batch_id"] for r in rows], [1, 1, 2, 2])
        self.assertEqual([[r[k+"_ms"] for k in PHASES] for r in rows],
                         [[1000, 1000, 2000, 5000], [1000, 1000, 2000, 8000],
                          [0, 0, 2000, 3000], [0, 0, 0, 5000]])
        self.assertEqual([r["runner_cpu_ms"] for r in rows], [800, 800, None, 0])
        self.assertEqual(rows[2]["phase_overlap"], {"runner": {"cache_ref": 1}})
        self.assertEqual(rows[3]["phase_overlap"], {})
        for row in rows:
            self.assertEqual(sum(row[k+"_ms"] for k in PHASES), row["d_ms"])

    def test_tagged_steps_queue_per_request_even_if_tokens_are_delayed(self):
        trace = [token(0, 0), dict(batch(1), batch_id=1), dict(batch(2), batch_id=2),
                 dict(step(5, 3, 4), batch_id=1), dict(step(9, 7, 8), batch_id=2),
                 token(10, 1), token(11, 2), dict(batch(12), batch_id=3),
                 dict(batch(13), batch_id=4), dict(step(15, 13, 14), batch_id=3),
                 token(16, 3), dict(step(20, 18, 19), batch_id=4), token(21, 4)]
        rows = analyze(trace, {"a": client([0, 10, 11, 16, 21])})
        self.assertEqual([r["batch_id"] for r in rows], [1, 2, 3, 4])
        self.assertEqual([r["queue_ms"] for r in rows], [2000, 0, 1000, 2000])
        self.assertEqual([r["runner_ms"] for r in rows], [1000, 0, 1000, 1000])

    def test_tagged_batch_never_borrows_another_batch_timing(self):
        trace = [token(0, 0), dict(batch(1), batch_id=1), dict(batch(2), batch_id=2),
                 event("decode_step", 3, batch_id=1), token(4, 1),
                 dict(step(7, 5, 6), batch_id=2), token(8, 2)]
        rows = analyze(trace, {"a": client([0, 4, 8])})
        self.assertEqual([r["unattributed"] for r in rows], ["missing_timing", None])
        self.assertEqual([r["runner_ms"] for r in rows], [None, 1000])
        for bad in (dict(batch(2), batch_id=1), batch(2), step(4, 2, 3),
                    dict(step(4, 2, 3), batch_id=2), event("decode_step", 4, "b", batch_id=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze([token(0, 0), dict(batch(1), batch_id=1), bad], {"a": client([0])})

    def test_shared_timing_and_signed_delivery_change(self):
        trace = [token(1, 0), token(2, 0, "b"), batch(4, "ab"),
                 token(6, 0, "c"), step(9, 5, 8), token(10, 1),
                 event("decode_step", 11, "b"), token(12, 1, "b")]
        clients = {"a": client([2, 10]), "b": client([1, 12], "b"), "c": client([1], "c")}
        a, b = analyze(trace, clients)
        self.assertEqual([a[k+"_ms"] for k in PHASES], [3000, 1000, 3000, 2000])
        self.assertEqual([b[k+"_ms"] for k in PHASES], [2000, 1000, 3000, 4000])
        self.assertEqual((a["client_delta_ms"], b["client_delta_ms"]), (-1000, 1000))
        for r in (a, b):
            self.assertEqual(sum(r[k+"_ms"] for k in PHASES) + r["client_delta_ms"], r["client_ms"])
            self.assertEqual((r["runner_cpu_ms"], r["batch_size"]), (800, 2))
        result = summarize([a, b])
        self.assertEqual(result["all"]["batches"], 1)
        self.assertEqual(result["all"]["first_to_second"], 2)

    def test_missing_timing_does_not_borrow_from_another_batch(self):
        trace = [token(0, 0), batch(1), step(4, 2, 3), token(5, 1),
                 batch(6), event("decode_step", 7, runner_start=6), token(8, 2),
                 batch(9), token(10, 3), token(11, 4)]
        rows = analyze(trace, {"a": client([1, 6, 9, 11, 12])})
        self.assertEqual([r["unattributed"] for r in rows],
                         [None, "missing_timing", "missing_step", "missing_batch"])
        self.assertTrue(all(r[k+"_ms"] is None for r in rows[1:] for k in PHASES))
        table = summarize(rows)["all"]
        self.assertEqual((table["ms"]["client"]["n"], table["ms"]["post"]["n"]), (4, 1))

    def test_preemption_with_no_progress_is_scoped_to_one_interval(self):
        trace = [token(1, 0), event("stall", 2, stall_event="pause", no_progress=False),
                 event("preempt_done", 3, writeback_pages=1, elapsed_ms=1000),
                 event("stall", 4, stall_event="resume"),
                 event("stall", 5, stall_event="pause", no_progress=True),
                 event("recover", 6, source="prefill", bytes=50, elapsed_ms=1000),
                 event("recover", 7, source="host", bytes=50, elapsed_ms=1000),
                 batch(8), step(11, 9, 10), event("stall", 12, stall_event="progress"),
                 token(13, 1), batch(14), step(17, 15, 16), token(18, 2)]
        a, b = analyze(trace, {"a": client([1, 13, 18])})
        self.assertEqual((a["preemptions"], a["no_progress"], a["first_to_second"]), (2, 1, True))
        self.assertEqual(a["phase_overlap"], {"schedule": {"snapshot": 1, "restore": 1}})
        self.assertEqual((b["preemptions"], b["no_progress"], b["first_to_second"]), (0, 0, False))
        self.assertEqual(summarize([a, b])["all"]["preempted"], 1)

    def test_late_copy_completion_and_ref_burst_boundary(self):
        trace = [token(1, 0), event("cache_ref", 1), batch(3),
                 *[event("cache_ref", 4) for _ in range(100)], event("cache_ref", 4, "other"),
                 event("cache_ref", 4, role="P"),
                 event("stage_copy", 5, direction="L1->L2", elapsed_ms=2000),
                 step(7, 4, 6), token(8, 1),
                 event("cache_move", 9, direction="L1->L2", elapsed_ms=1000),
                 event("cache_move", 10, direction="L2->L1", reason="prefetch", elapsed_ms=5000)]
        row, = analyze(trace, {"a": client([1, 8])})
        self.assertEqual(row["overlap"], dict(cache_ref=101, stage_out=1, prefetch=1))
        self.assertEqual(row["phase_overlap"], dict(queue=dict(cache_ref=101, stage_out=1),
                                                    runner=dict(stage_out=1, prefetch=1),
                                                    post=dict(prefetch=1)))
        self.assertEqual(row["burst_owners"], {"client-a": 100, "other": 1})
        table = summarize([row])["all"]
        self.assertEqual(table["phase_overlapping_gaps"]["queue"]["ref_burst"], 1)
        self.assertEqual(table["overlapping_gaps"]["prefetch"], 1)

    def test_elided_promotions_do_not_overlap_host_copies(self):
        elided = event("cache_move", 7, direction="L2->L1", reason="prefetch",
                       copy_elided=True, bytes=0, logical_bytes=64)
        actual = event("cache_move", 7, direction="L2->L1", reason="demand",
                       copy_elided=False, bytes=64, elapsed_ms=1000)
        trace = [token(1, 0), batch(3), step(7, 4, 6), elided,
                 dict(elided, reason="demand", elapsed_ms=6000), actual, token(8, 1)]
        row, = analyze(trace, {"a": client([1, 8])})
        self.assertEqual(row["overlap"], {"demand": 1})
        self.assertEqual(row["phase_overlap"], {"post": {"demand": 1}})
        self.assertEqual(row["d_ms"], 7000)
        for invalid in (dict(elided, bytes=64), dict(elided, logical_bytes=0)):
            with self.assertRaisesRegex(ValueError, "copy-elided"):
                analyze([token(1, 0), invalid, token(8, 1)], {"a": client([1, 8])})

    def test_independent_rankings_and_empty_gap_set(self):
        rows = analyze([token(0, 0), token(4, 1), token(5, 2)], {"a": client([0, 1, 3])})
        result = summarize(rows, top=1)
        self.assertEqual(result["client_worst"][0]["token_index"], 2)
        self.assertEqual(result["d_worst"][0]["token_index"], 1)
        empty = summarize(analyze([token(1, 0)], {"a": client([1])}))
        self.assertEqual(empty["client_worst"], [])
        self.assertIsNone(empty["d_tail"]["ms"]["d"]["p99"])

    def test_invalid_traces(self):
        for middle in ([event("reset", 2)], [token(2, 0)], [token(2, 1, "x")], [batch(2, "aa")],
                       [batch(2), step(5, 1, 3)], [batch(2), step(5, 3, 6)],
                       [batch(2), step(5, 3, 4), step(5, 3, 4)],
                       [event("cache_ref", 7)], [event("cache_ref", float("nan"))],
                       [event("stage_copy", 2, elapsed_ms=-1, direction="L2->L1")]):
            with self.subTest(middle=middle), self.assertRaises(ValueError):
                analyze([token(1, 0), *middle, token(6, 1)], {"a": client([1, 6])})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analyze([token(1, 0)], {"a": client([1, 2])})

    def test_merge_disjoint_seeds_and_stream_all_intervals(self):
        with TemporaryDirectory() as folder:
            roots = [Path(folder)/x for x in ("first", "second")]
            for root in roots:
                root.mkdir()
                trace = [dict(kind="config", config=dict(variant="B0")), token(1, 0),
                         batch(2), step(5, 3, 4), token(6, 1)]
                (root/"events.jsonl").write_text("\n".join(map(json.dumps, trace)), encoding="utf-8")
                (root/"results.jsonl").write_text(json.dumps(client([1, 6])), encoding="utf-8")
            run = dict(directory=".", success_rate=1, requests=1, plan_sha256="fixed")
            matrix = {"gpu": dict(roots_by_seed=dict(enumerate(roots)), versions=["B0"],
                                  runs={s: {"B0": run} for s in range(2)})}
            output = io.StringIO()
            with patch("scripts.analyze_v2_intervals.load_matrix", return_value=matrix):
                result = build(roots, intervals=output)["gpu"]["B0"]
                self.assertEqual(result["pooled"]["all"]["batches"], 2)
                self.assertEqual([json.loads(line)["seed"] for line in output.getvalue().splitlines()], [0, 1])
                run["success_rate"] = .5
                with self.assertRaisesRegex(ValueError, "successful"):
                    build(roots)


if __name__ == "__main__":
    unittest.main()
