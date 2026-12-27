import sqlite3
import unittest

from scripts.analyze_v2_path import client_tail, cuda_path, output_path
from scripts.v2_plans import optimization_plans


class TestPathAnalysis(unittest.TestCase):
    def test_http_distinguishes_absolute_lag_from_gap(self):
        rows = [["a", i, 0, t, t+.002, t+.003, t+.004, t+.005, t+.006, t+.007]
                for i, t in [(1, 1.), (2, 1.01)]]
        events = [dict(kind="token", rid="a", index=i, time=r[3]) for i, r in enumerate(rows)]
        self.assertAlmostEqual(output_path(rows, events)["worker_to_yield_ms"]["p99"], 6.)
        tail = client_tail(rows, [dict(request_id="a", token_times_s=[.5, .51])])
        self.assertAlmostEqual(tail["delivery_delta_ms"], 0)
        self.assertAlmostEqual(tail["worker_ms"], 10)
        self.assertEqual(tail["first_to_second"], 1)
        for bad in (rows[:1], rows * 2, [rows[0], rows[1][:4] + [0] + rows[1][5:]]):
            with self.assertRaises(ValueError):
                output_path(bad, events)

    def test_cuda_selects_by_pid_and_stream(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES (1,'_paged_prefill'), (2,'other'), (3,'cudaStreamSynchronize');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid, streamId, start, end, shortName, deviceId);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (16777216,4,0,5,1,0), (16777216,4,5,25,2,0), (16777216,6,3,90,2,0);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(globalPid,streamId,copyKind,start,end,bytes,correlationId);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (16777216,4,1,0,1,8,10);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid,correlationId,nameId,start,end);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (16777300,10,2,0,1), (33554433,10,2,0,1), (16777300,11,3,2,12), (16777305,12,3,1,40);
        """)
        stats = cuda_path(db)
        self.assertEqual(stats["attention_pct"], 20)
        self.assertEqual(stats["h2d"]["bytes"], 8)
        self.assertEqual(stats["sync"]["cudaStreamSynchronize"]["count"], 1)

    def test_guard_pairs_rotate_with_overlap(self):
        plan = optimization_plans({}, {"settings": {}})["auditBudget01"]
        self.assertEqual(plan["settings"]["reuse_staging_refusal"], 1)
        self.assertEqual(plan["settings"]["overlap_schedule"], 1)
        self.assertEqual([(s["seeds"], s["variants"], s["settings"]) for s in plan["suites"]],
                         [([i], ["C"], {"prefetch_guard": mode})
                          for i in range(5) for mode in (i % 2, 1 - i % 2)])
