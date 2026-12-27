from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_fixed_itl import build, combine, intervals, main, measure, segment
from scripts.run_v2_matrix import read
from tests.test_v2_fixed import write_pair
from tests.test_v2_intervals import batch, client, event, step, token


class FixedITLTests(unittest.TestCase):
    def test_threshold_equality_and_shared_activity(self):
        clients = {"a": client([0, 9, 17]), "b": client([0, 10, 24], "b")}
        ids = {"client-a": 8, "client-b": 43}
        trace = [token(0, 0), token(0, 0, "b"), batch(1, "ab"), step(8, 2, 4),
                 token(9, 1), event("decode_step", 10, "b"), token(10, 1, "b"), batch(11, "ab"),
                 event("cache_ref", 12, action="release"), event("cache_ref", 13, action="release"),
                 event("cache_move", 14, direction="L2->L1", reason="demand", bytes=40, elapsed_ms=2000),
                 event("cache_move", 15, direction="L2->L1", reason="prefetch", bytes=0,
                       logical_bytes=40, elapsed_ms=1000, copy_elided=True),
                 step(19, 12, 13), token(20, 2), event("decode_step", 21, "b"), token(22, 2, "b")]
        rows = intervals(trace, clients, ids, "fixed01")
        first, _ = segment(rows[:2], 10000, set())
        self.assertEqual((first["client_over"], first["d_over"]), (0, 0))
        later, tail = segment(rows[2:], 10000, {(8, 2)})
        self.assertEqual((later["added"], later["removed"]), (1, 1))
        self.assertEqual(tail[0]["index"], 43)
        self.assertEqual(tail[0]["members"], (8, 43))
        expected = dict(gaps=2, client_over=1, d_over=2, both_over=1)
        self.assertEqual(later["activities"], dict(demand=expected, history=expected,
                                                  cache_ref=expected, release=expected))

    def test_pooled_thresholds_preserve_round_and_batch_identity(self):
        clients = {"a": client([0, 9]), "b": client([0, 10], "b")}
        trace = [token(0, 0), token(0, 0, "b"), batch(1, "ab"), step(8, 2, 4),
                 token(9, 1), event("decode_step", 10, "b"), token(10, 1, "b")]
        trace[3:3] = [event("cache_ref", 2, "b", action="hit"), event("cache_ref", 3, "b", action="hit")]
        parts = [segment(intervals(trace, clients, {"client-a": 0, "client-b": 1}, name), threshold, set())
                 for name, threshold in (("fixed01", 8000), ("fixed02", 9000))]
        result = combine(parts, 3)
        self.assertEqual((result["gaps"], result["client_over"], result["client_over_batches"]), (4, 3, 2))
        self.assertEqual(result["client_over_by_index"], {0: 1, 1: 2})
        self.assertEqual(result["clustered_batches"],
                         [dict(round="fixed01", batch_id=1, members=(0, 1), client_over=2, hit_indices=[1])])
        self.assertEqual(result["client_tail_median"]["client_delta_ms"], 0)

    def test_fixed_audit_and_device_groups(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            source, output = base/"aa.jsonl", base/"diag/report.json"
            header = dict(data_sha256="data")
            entry = dict(client_id="a", input_sha256="x", prompt_tokens=512, requested_output_tokens=2,
                         depends_on=[], root_arrival_s=0, dependency_wait_s=0)
            sha = digest(encode([header, [entry]]))
            source.write_bytes(encode(dict(entry, planned_arrival_s=0, actual_send_s=.001, completion_s=1, ok=True)))
            source.with_suffix(".summary.json").write_bytes(encode(
                dict(plan_sha256=sha, plan_complete=True, succeeded=1, failed=0)))
            plan = dict(header=dict(header, arrival_mode="fixed", source_plan_sha256=sha),
                        entries=[dict(entry, fixed_arrival_s=0)])
            roots = [base/"first", base/"second"]
            for root, devices in zip(roots, ("2,3", "0,1")):
                write_pair(root, devices, plan)
                for trace in root.glob("fixed*/s0/*/attempt_001/events.jsonl"):
                    # Supply synthetic D timestamps to the shared fixed-plan fixture.
                    events = list(read_rows(trace))
                    events.insert(-2, batch(0, "r"))
                    for i, e in enumerate(events):
                        if e.get("role") == "D":
                            e["time"] = float(i)
                    state = trace.parent / "run.json"
                    payload = b"".join(encode(e)+b"\n" for e in events[1:])
                    trace.write_bytes(encode(events[0])+b"\n"+payload)
                    state.write_bytes(encode(dict(read(state), trace_stop=len(payload))))
            main([*map(str, roots), "--source", str(source), "--output", str(output),
                  "--versions", "B0", "D", "--by-device"])
            out = read(output)
            self.assertEqual(set(out["versions"]), {"A", "B0", "D"})
            self.assertEqual(out["versions"]["A"]["first"]["client_over"], 0)
            self.assertEqual(out["versions"]["D"]["all"]["d_over"], 10)
            self.assertIsNone(out["versions"]["B0"]["later"]["client_tail_median"]["client_ms"])
            self.assertEqual(out["by_device"]["2,3"]["B0"]["first"]["gaps"], 5)
            self.assertEqual(out["rounds"]["fixed10"]["devices"], "2,3")
            with self.assertRaisesRegex(ValueError, "P99"):
                measure(trace.parent, "last", 1)
            trace.write_bytes(trace.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                build(roots, source)


if __name__ == "__main__":
    unittest.main()
