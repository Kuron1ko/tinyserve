from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import encode
from scripts.analyze_v2_backpressure import main, prefill_work, request_waits, summarize, transitions
from scripts.run_v2_matrix import read
from tests.test_v2_trials import make_matrix


def edge(t, pending, admit=True, forward=True, waiting=0):
    return dict(kind="p_backpressure", role="P", time=t, admission_paused=admit,
                forward_paused=forward, pending_kv_bytes=pending, waiting_admission=waiting,
                resume_kv_bytes=40, pending_limit_bytes=100)


class BackpressureReportTests(unittest.TestCase):
    def test_separate_gates_and_transition_maxima(self):
        events = [edge(1, 110, forward=False), edge(2, 105, waiting=3),
                  dict(kind="metrics", role="P", time=3, pending_kv_bytes=900, waiting_admission=50),
                  edge(4, 80, forward=False), edge(5, 150), edge(6, 40, False, False)]
        row = summarize([transitions(events, 100, 40)])
        self.assertEqual(row["admission"], dict(count=1, closed=1, unfinished=0, total_ms=5000, max_ms=5000))
        self.assertEqual(row["forward"], dict(count=2, closed=2, unfinished=0, total_ms=3000, max_ms=2000))
        self.assertEqual((row["switches"], row["max_pending_kv_bytes"], row["max_waiting_admission"]),
                         (5, 150, 3))

    def test_no_switch_is_not_a_measured_peak(self):
        row = summarize([transitions([], 100, 40)])
        self.assertEqual(row["switches"], 0)
        self.assertIsNone(row["max_pending_kv_bytes"])
        self.assertIsNone(row["admission"]["max_ms"])

    def test_grant_and_prefill_only_count_once(self):
        clients = [dict(client_id="c", request_id="r", ok=True, token_times_s=[11.3])]
        edges = [edge(1, 110), edge(3, 0, False, False), edge(5, 120), edge(6, 0, False, False)]

        def mark(t, kind, role="D", **kw):
            return dict(time=t, rid="r", kind=kind, role=role, **kw)

        events = [mark(0, "request", "global", client_id="c"),
                  mark(4, "state", "P", state="prefilling"),
                  mark(5, "state", state="wait_reserve"),
                  mark(6, "prefill_step", "P"), mark(7, "reserve_decision", layer="cpu"),
                  mark(8, "prefill_step", "P"), mark(9, "state", state="wait_promote"),
                  mark(10, "state", state="commit"), mark(11, "token", index=0)]
        row = request_waits(events, clients, edges)["c"]
        self.assertEqual((row["admission_ms"], row["admission_paused_ms"], row["forward_paused_ms"]),
                         (4000, 2000, 1000))
        self.assertEqual((row["grant_ms"], row["prefill_after_grant_ms"], row["staging_ms"]),
                         (2000, 1000, 1000))
        self.assertEqual((row["admitted_to_prefill_end_ms"], row["prefill_end_to_first_ms"]),
                         (4000, 3000))
        events[3].update(start_s=5.5, tokens=256)
        events[5].update(start_s=7.5, tokens=2)
        steps = {}
        request_waits(events, clients, edges, steps=steps)
        self.assertEqual(steps, {5.5: [256], 7.5: [2]})
        steps[5.5].append(16)
        steps[7.5].append(255)
        self.assertEqual(prefill_work(steps), dict(batches=2, tokens=529,
                         max_query_ge_256_batches=1, max_query_ge_256_tokens=272))
        events[4].update(layer="gpu", time=8.5)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            request_waits(events, clients, edges)
        del events[6]
        row = request_waits(events, clients, edges)["c"]
        self.assertEqual((row["prefill_after_grant_ms"], row["handoff_ms"], row["staging_ms"]),
                         (0, 1500, 0))
        self.assertEqual((row["admitted_to_prefill_end_ms"], row["prefill_end_to_first_ms"]),
                         (4000, 3000))  # Grant after the last P step
        with self.assertRaisesRegex(ValueError, "repeated"):
            request_waits(events + [mark(13, "recover")], clients, edges)

    def test_invalid_edges(self):
        start = edge(3, 110)
        for events in ([edge(1, 100)], [dict(start, role="D")], [dict(start, resume_kv_bytes=30)],
                       [start, edge(4, 41, False, False)], [start, edge(4, 30, False, True)],
                       [start, edge(2, 40, False, False)], [start, start], [start, dict(kind="reset")]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                transitions(events, 100, 40)

    def test_cli_merged_seeds_do_not_close_each_others_intervals(self):
        with TemporaryDirectory() as tmp:
            roots = [str(Path(tmp) / str(i)) for i in range(2)]
            traces = [[edge(1, 125), edge(2, 75, forward=False)],
                      [edge(9, 150), edge(11, 0, False, False)]]
            for seed, root in enumerate(roots):
                path = make_matrix(Path(root), [("gpu", seed, 0)], variant="A",
                                   service=dict(pending_kv_bytes=100, resume_kv_bytes=40))
                with (path / "events.jsonl").open("ab") as stream:
                    for event in traces[seed]:
                        stream.write(b"\n" + encode(event))
            output = Path(tmp) / "out" / "result.json"
            with redirect_stderr(StringIO()) as warning:
                self.assertEqual(main([*roots, "--versions", "A", "--output", str(output)]), 1)
            self.assertIn("Unfinished", warning.getvalue())
            report = read(output)
            self.assertEqual(report["unfinished_runs"], [dict(seed=0, version="A", gates=["admission"])])
            rows = report["versions"]["A"]
            self.assertEqual(rows["seeds"]["0"]["admission"]["total_ms"], 0)
            self.assertEqual(rows["totals"]["admission"], dict(
                count=2, closed=1, unfinished=1, total_ms=2000, max_ms=2000))
            self.assertEqual(rows["totals"]["forward"]["total_ms"], 3000)


if __name__ == "__main__":
    unittest.main()
