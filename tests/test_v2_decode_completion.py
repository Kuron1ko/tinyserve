import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.analyze_v2_decode_completion import build


class DecodeCompletionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "trace.sqlite"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE NVTX_EVENTS(globalTid,start,text);
            CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start,end,streamId,deviceId,globalPid);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,streamId,deviceId,globalPid,copyKind,bytes);
            INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES
                (1300000,2700000,34,1,16777216), (3400000,4900000,34,1,16777216),
                (100,500,2,1,33554432), (100,500,2,0,16777216);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
                (1200000,1250000,34,1,16777216,1,776),
                (2800000,3000000,34,1,16777216,2,8),
                (3100000,3200000,34,1,16777216,1,1032),
                (5000000,5100000,34,1,16777216,2,16),
                (3000000,3040000,40,1,16777216,2,7340032),
                (3040000,3100000,34,0,16777216,2,8),
                (3040000,3100000,34,1,33554432,2,8);
        """)
        # Controller host clock is 1s ahead of the GPU time shown above.
        for base in (0, 6000000):
            self.db.executemany("INSERT INTO NVTX_EVENTS VALUES (16777218,?,?)",
                                [(base+i, f"ts-clock:{10**9+base+i}") for i in range(3)])
        self.db.commit()
        run = dict(status="ok", variant="B", requests=2, failed=0, plan_sha256="abc", seed=0)
        (self.folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
        self.write("results", [
            dict(index=15, request_id="a", ok=True, output_token_ids=[10, 11, 12],
                 token_times_s=[.1, .1026, .1045], requested_output_tokens=3),
            dict(index=9, request_id="b", ok=True, output_token_ids=[10, 11],
                 token_times_s=[.2, .204], requested_output_tokens=2)])

        def event(kind, ms, **fields):
            return dict(kind=kind, role="D", time=1+ms/1000, **fields)

        def token(ms, rid, n):
            return event("token", ms, rid=rid, index=n, token_id=10+n)

        self.events = [
            dict(kind="config", config=dict(variant="B", decode_execution="graph", overlap_schedule=1)),
            token(1, "a", 0),
            event("decode_batch", 1.1, batch_id=1, batch=1, rids=["a"], lookahead=False),
            token(1.7, "b", 0),
            event("decode_batch", 2, batch_id=2, batch=2, rids=["a", "b"], lookahead=True),
            event("decode_step", 3.4, batch_id=1, rid="a", tokens=1,
                  runner_start=1.00115, runner_end=1.0013),
            token(3.5, "a", 1),
            event("decode_step", 5.25, batch_id=2, rid="a", tokens=1,
                  runner_start=1.0021, runner_end=1.0022),
            token(5.3, "a", 2),
            event("decode_step", 5.4, batch_id=2, rid="b", tokens=1),
            token(5.5, "b", 1),
        ]

    def write(self, name, rows):
        (self.folder / (name + ".jsonl")).write_text(
            "".join(json.dumps(x)+"\n" for x in rows), encoding="utf-8")

    def report(self, **kwargs):
        self.write("events", self.events)
        return build(self.path, self.folder, **kwargs)

    def test_shared_batch_and_signed_decomposition(self):
        result = self.report()
        self.assertEqual((result["device"], result["stream"]), (1, 34))
        self.assertEqual(result["d2h_to_first_step"]["n"], 2)
        self.assertAlmostEqual(result["d2h_to_first_step"]["mean_ms"], .275)
        self.assertAlmostEqual(result["next_runner_already_returned"]["mean_ms"], .4)
        self.assertAlmostEqual(result["continuing_d2h_to_h2d"]["mean_ms"], .1)
        self.assertAlmostEqual(result["continuing_d_process_idle_ms"], .06)
        self.assertEqual((result["first"]["n"], result["later"]["n"]), (2, 1))
        self.assertEqual(result["selected"]["index"], 15)
        self.assertAlmostEqual(result["selected"]["tpot_ms"], 2.25)
        first, later = result["selected"]["intervals_ms"]
        self.assertEqual((first["gpu_span"], first["to_step"], first["to_token"]), (2, .4, .5))
        self.assertEqual((later["gpu_span"], later["previous_to_token"]), (2.1, .5))
        for row in (first, later):
            d = row["gpu_span"] + row["to_token"] - row["previous_to_token"]
            self.assertAlmostEqual(row["client"], d + row["delivery_delta"])
        tail = result["all"]["slowest_percent"]["means_ms"]
        self.assertEqual((tail["client"], tail["d"], tail["to_step"], tail["to_token"]),
                         (4, 3.8, .15, .4))

    def test_reject_bad_batch_or_client_order(self):
        for i, field, wrong, msg in [(4, "batch_id", 3, "Invalid batch"),
                                     (7, "batch_id", 1, "Step differs"),
                                     (9, "rid", "a", "Step differs"),
                                     (10, "token_id", 22, "Unmatched D token")]:
            with self.subTest(i=i):
                original = self.events[i][field]
                self.events[i][field] = wrong
                with self.assertRaisesRegex(ValueError, msg):
                    self.report()
                self.events[i][field] = original
        self.events.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.report()

    def test_require_logical_device_and_single_stream(self):
        with self.assertRaisesRegex(ValueError, "one stream"):
            self.report(gpu=3)
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_GRAPH_TRACE SET streamId=35 WHERE start=3400000")
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "one stream"):
            self.report()

    def test_reject_wrong_sample_bytes_and_missing_copy(self):
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_MEMCPY SET bytes=32 WHERE start=5000000")
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "Unmatched D"):
            self.report()
        self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start=5000000")
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "pair per decode batch"):
            self.report()

    def test_missing_markers_are_not_extrapolated(self):
        self.db.execute("DELETE FROM NVTX_EVENTS WHERE start>=6000000")
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "clock markers"):
            self.report()


if __name__ == "__main__":
    unittest.main()
