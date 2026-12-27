from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_first_gap import build, main, sensitivity, timeline
from scripts.compare_v2_fixed import build as fixed
from scripts.run_v2_matrix import read
from tests.test_v2_fixed import write_pair


def fixture():
    clients = {"a": dict(index=15, token_times_s=[0, 13, 20]),
               "b": dict(index=9, token_times_s=[1, 15])}
    batches = [dict(rids=list(ids), time=t) for t, ids in ((2, "b"), (9, "b"), (13, "ba"))]
    steps = [dict(runner_start=a, runner_end=b, time=t) for a, b, t in ((3, 4, 12), (9, 11, 16), (14, 15, 21))]
    tokens = {"a": [(None, 10), (3, 22), (4, 31)]}
    return clients, batches, steps, tokens


class FirstGapTests(unittest.TestCase):
    def test_depth_two_and_overlapping_submit(self):
        row, values = timeline(*fixture(), 15)
        self.assertEqual((values[15], row["rank"], row["depth"]), (10000, 2, 2))
        self.assertEqual([x["id"] for x in row["pending"]], [1, 2])
        self.assertEqual(row["first"]["members"], [9, 15])
        self.assertEqual((row["wait_slot"], row["after_slot"], row["to_submit"]), (2000, 1000, 3000))
        self.assertEqual((row["prior_wait"], row["own_step"], row["to_step"]), (6000, 5000, 11000))
        self.assertEqual((row["tail_emit"], row["delivery_delta"], row["later_mean"]), (1000, 1000, 7000))
        self.assertEqual(row["client_first"], sum(row[k] for k in
                         ("prior_wait", "own_step", "tail_emit", "delivery_delta")))

    def test_depth_one_and_absent_later_segment(self):
        clients, batches, steps, tokens = fixture()
        steps[0]["time"] = 9
        clients["a"]["token_times_s"] = [0, 11]
        tokens["a"].pop()
        row, _ = timeline(clients, batches, steps, tokens, 15)
        self.assertEqual((row["depth"], row["wait_slot"], row["delivery_delta"]), (1, 0, -1000))
        self.assertIsNone(row["later_mean"])
        self.assertEqual(row["later_total"], 0)
        steps[0]["time"] = 10
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            timeline(clients, batches, steps, tokens, 15)
        with self.assertRaisesRegex(ValueError, "index"):
            timeline(*fixture(), 22)
        tokens["a"].pop()
        with self.assertRaisesRegex(ValueError, "two output tokens"):
            timeline(clients, batches, steps, tokens, 15)

    def test_sensitivity_reranks_every_request(self):
        after = dict(intervals=2, tpot=10, p99=9.98, client_first=10, later_total=10,
                     prior_wait=7, own_step=3, delivery_delta=0)
        before = dict(after, tpot=7, client_first=4, prior_wait=1)
        values = {8: 8, 1: 9, 15: 10}
        result = sensitivity(before, after, values, 15)
        for key in ("client_first", "prior_wait", "whole"):
            self.assertAlmostEqual(result[key], 8.98)
        self.assertAlmostEqual(result["later_total"], 9.98)
        self.assertEqual(values[15], 10)
        with self.assertRaisesRegex(ValueError, "length"):
            sensitivity(dict(before, intervals=1), after, values, 15)

    def test_report_rechecked_from_fixed_archives(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            roots = [root / "pair23", root / "pair01"]
            source = dict(data_sha256="source")
            entry = dict(index=0, client_id="a", input_sha256="s", prompt_tokens=512, requested_output_tokens=2,
                         depends_on=[], root_arrival_s=0, dependency_wait_s=0)
            sha = digest(encode([source, [entry]]))
            plan = dict(header=dict(source, arrival_mode="fixed", source_plan_sha256=sha),
                        entries=[dict(entry, fixed_arrival_s=0)])
            for folder, card in zip(roots, ("2,3", "0,1")):
                write_pair(folder, card, plan)
                for path in folder.glob("fixed*/s0/*/attempt_001/events.jsonl"):
                    cfg = read(path.parent/"reset.json")
                    cfg["config"].update(decode_execution="graph", overlap_schedule=1)
                    (path.parent/"reset.json").write_bytes(encode(cfg))
                    events = list(read_rows(path))
                    events[0]["config"] = cfg["config"]
                    events.insert(-2, dict(kind="decode_batch", role="D", rids=["r"], batch_id=1, batch=1))
                    for i, e in enumerate(events):
                        if e.get("role") == "D":
                            e["time"] = i
                        if e["kind"] == "decode_step":
                            e.update(batch_id=1, runner_start=i-.8, runner_end=i-.6)
                    trace = b"".join(encode(e)+b"\n" for e in events[1:])
                    path.write_bytes(encode(events[0])+b"\n"+trace)
                    state = path.parent/"run.json"
                    state.write_bytes(encode(dict(read(state), trace_stop=len(trace))))
            report, output = root/"report.json", root/"summary.json"
            audit = fixed(roots)
            report.write_bytes(encode(audit))
            main([*map(str, roots), "--index", "0", "--report", str(report), "--output", str(output)])
            result = read(output)
            self.assertEqual(result["versions"]["B0"]["by_depth"]["0"]["n"], 10)
            self.assertEqual(result["devices"]["fixed06"], "2,3")
            self.assertEqual(result["pairs"]["B0->B"]["metrics"]["client_first"]["n"], 10)
            report.write_bytes(encode(dict(audit, source_plan_sha256="changed")))
            with self.assertRaisesRegex(ValueError, "plan"):
                build(roots, report, 0)
            audit["rounds"]["fixed01"]["devices"] = "2,3"
            report.write_bytes(encode(audit))
            with self.assertRaisesRegex(ValueError, "GPU"):
                build(roots, report, 0)
