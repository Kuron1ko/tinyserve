import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.analyze_v2_overlap import (
    chunk_returns, decode_window, holes, intersect, markers, no_decode_work, overlap, read_events, result_calls, result_wait,
    summarize, union,
)


class OverlapTest(unittest.TestCase):
    def test_reject_overlap_scheduling_before_using_serial_nsight_phases(self):
        with TemporaryDirectory() as folder:
            event = dict(kind="decode_batch", role="D", batch_id=1)
            (Path(folder)/"events.jsonl").write_text(json.dumps(event), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlap scheduling"):
                read_events(Path(folder))

    def test_union_excludes_double_count_and_clips_window(self):
        activity = union([(0, 3), (1, 2), (3, 4), (7, 12)])
        self.assertEqual(activity, [(0, 4), (7, 12)])
        self.assertEqual(list(holes((1, 10), activity)), [(4, 7)])
        self.assertEqual(list(intersect([(2, 8)], activity)), [(2, 4), (7, 8)])
        self.assertEqual(overlap([(2, 8)], activity)["with_decode_pct"], 50)
        self.assertIsNone(overlap([], activity)["with_decode_pct"])

    def test_clock_interpolates_and_rejects_ambiguous_pid(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE NVTX_EVENTS(globalTid,start,text)")
        for tid, h, n in [(1, 100, 120), (5, 200, 240)]:
            db.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?)",
                           [(tid, n+i, "ts-clock:" + str(h+i)) for i in range(3)])
        _, convert = markers(db)
        self.assertEqual(convert(150e-9), 180)
        with self.assertRaisesRegex(ValueError, "extrapolate"):
            convert(99e-9)
        db.execute("UPDATE NVTX_EVENTS SET globalTid=16777216 WHERE globalTid=5")
        with self.assertRaisesRegex(ValueError, "one process"):
            markers(db)

    def test_excludes_transition_to_unrelated_request_and_other_gpu_activity(self):
        meta = [(1, 2, 70), (8, 9, 70), (21, 22, 70)]
        samples = [(3, 4, 8), (10, 11, 8), (24, 25, 8)]
        trace = dict(decode=[(2, 3), (9, 10), (22, 24)], h2d=[(2, 4)],
                     d2h=[(4, 5)], nccl=[(6, 7)])
        batches = [dict(rids=[r], batch=1, time=t) for r, t in zip("aab", (0, 7, 20))]
        steps = [dict(runner_start=t, runner_end=t+3, time=t+4) for t in (1, 8, 21)]
        events = []
        for batch, step, i in zip(batches, steps, (1, 2, 1)):
            rid = batch["rids"][0]
            if i == 1:
                events.append(dict(kind="token", rid=rid, time=batch["time"], index=0, finished=False))
            events.extend([dict(batch, kind="decode_batch"), dict(step, kind="decode_step"),
                           dict(kind="token", rid=rid, time=step["time"], index=i, finished=i == 2 or rid == "b")])
        result = summarize(decode_window(meta, samples, batches), meta, samples, trace,
                           batches, steps, int, events)
        self.assertEqual(result["continuing"]["n"], 1)
        tail = result["slowest_percent"]
        self.assertEqual(tail["gaps"]["n"], 1)
        self.assertAlmostEqual(tail["gaps"]["mean_ms"],
                               sum(phase["mean_ms"] for phase in tail["phases"].values()))
        self.assertEqual(result["continuing"]["total_ms"], 4e-6)
        self.assertEqual(result["other_transitions"]["total_ms"], 10e-6)
        self.assertEqual(result["idle_continuing"]["total_ms"], 2e-6)
        self.assertEqual(result["activity"]["h2d"]["with_decode_pct"], 50)
        with self.assertRaisesRegex(ValueError, "per decode batch"):
            decode_window(meta, samples[:-1], batches)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            decode_window(meta, [(3, 4, 16)] + samples[1:], batches)

    def test_host_call_overlap_does_not_imply_a_gap(self):
        meta = [(0, 1, 88), (4_000_000, 4_000_001, 88), (7_000_000, 7_000_001, 88)]
        samples = [(2_000_000, 2_001_000, 8), (6_000_000, 6_001_000, 8), (8_000_000, 8_001_000, 8)]
        calls = [(5, 2_010_000), (4_000_002, 4_000_010), (7_000_002, 7_000_010)]
        batches = [dict(rids=["a"])] * 3
        d = result_wait(meta, samples, batches, "Pageable", calls,
                        [(1_000_000, 2_030_000), (3_000_000, 3_499_999)])
        self.assertEqual(d["long_destroy_calls"], 1)
        self.assertAlmostEqual(d["gpu_dma_ms"], .003)
        self.assertAlmostEqual(d["with_token_call_ms"], 1.01)
        self.assertAlmostEqual(d["in_continuing_ms"], .029)
        self.assertEqual(d["ended_within_50us"], 1)
        self.assertEqual((d["tail_count"], d["tail_with_overlap"]), (1, 1))
        self.assertEqual(d["gap_without_overlap"]["n"], 1)
        self.assertEqual(result_wait(meta, samples, batches, "Pinned", calls, [])["gap_with_overlap"], {"n": 0})

    def test_runtime_correlation_ids_are_process_scoped(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE NVTX_EVENTS(globalTid,start,text);
            INSERT INTO NVTX_EVENTS VALUES (16777217,1,'ts-clock:100');
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
                start,end,bytes,correlationId,deviceId,globalPid,copyKind,dstKind);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (5,9,8,1,1,16777216,2,1);
            CREATE TABLE ENUM_CUDA_MEM_KIND(id,label);
            INSERT INTO ENUM_CUDA_MEM_KIND VALUES (1,'Pinned');
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (1,2,16777218,1,2), (3,8,33554434,1,2), (4,6,16777217,2,1);
            CREATE TABLE StringIds(id,value);
            INSERT INTO StringIds VALUES (1,'cudaEventDestroy_v3020');
        """)
        args = (db, 1, 16777216, [(5, 9, 8)])
        self.assertEqual(result_calls(*args), ("Pinned", [(1, 2)], [(4, 6)]))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1,2,16777218,1,2)")
        with self.assertRaisesRegex(ValueError, "uniquely"):
            result_calls(*args)

    def test_imports_match_fifo_and_do_not_sum_overlapping_windows(self):
        def chunk(rid, seq, t):
            return dict(kind="state", state="received_chunk", rid=rid, chunk_seq=seq, time=t)

        events = [chunk("x", 0, 100), chunk("x", 1, 900_000), chunk("y", 0, 950_000),
                  dict(kind="state", state="commit", rid="x", time=1_000_000),
                  dict(kind="state", state="commit", rid="y", time=1_200_000)]
        imports = [(0, 50), (150, 250), (300, 400)]
        result = chunk_returns(imports, events, int, [(500, 800_500)])
        self.assertEqual(result["last"]["affected"], 2)
        self.assertEqual(result["first"]["affected"], 1)
        self.assertEqual(result["later"]["affected"], 1)
        self.assertAlmostEqual(result["last"]["destroy_union_ms"], .8)
        self.assertAlmostEqual(result["last_hit_to_commit"]["max_ms"], .25)
        with self.assertRaisesRegex(ValueError, "one D import"):
            chunk_returns(imports[:-1], events, int, [])
        with self.assertRaisesRegex(ValueError, "chunk sequence"):
            chunk_returns(imports, events[1:], int, [])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            chunk_returns([(0, 101)] + imports[1:], events, int, [])

    def test_no_request_after_last_token(self):
        def token(rid, index, t):
            return dict(kind="token", index=index, time=t, rid=rid, finished=bool(index))

        events = [token("x", 0, 1), token("y", 0, 2), token("x", 1, 5), token("y", 1, 8)]
        empty = no_decode_work(events, int, (0, 14), [(0, 3), (5, 11)])
        self.assertEqual(empty["total_ms"], 4e-6)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            no_decode_work(events[:-1], int, (0, 14), [])
