import sqlite3
import unittest

from scripts.analyze_v2_overlap import (
    decode_window, holes, intersect, markers, no_decode_work, overlap, summarize, union,
)


class OverlapTest(unittest.TestCase):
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
        self.assertEqual(result["continuing"]["total_ms"], 4e-6)
        self.assertEqual(result["other_transitions"]["total_ms"], 10e-6)
        self.assertEqual(result["idle_continuing"]["total_ms"], 2e-6)
        self.assertEqual(result["activity"]["h2d"]["with_decode_pct"], 50)
        with self.assertRaisesRegex(ValueError, "per decode batch"):
            decode_window(meta, samples[:-1], batches)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            decode_window(meta, [(3, 4, 16)] + samples[1:], batches)

    def test_no_request_after_last_token(self):
        def token(rid, index, t):
            return dict(kind="token", index=index, time=t, rid=rid, finished=bool(index))

        events = [token("x", 0, 1), token("y", 0, 2), token("x", 1, 5), token("y", 1, 8)]
        empty = no_decode_work(events, int, (0, 14), [(0, 3), (5, 11)])
        self.assertEqual(empty["total_ms"], 4e-6)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            no_decode_work(events[:-1], int, (0, 14), [])
