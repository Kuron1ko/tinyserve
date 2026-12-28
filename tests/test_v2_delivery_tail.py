from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_delivery_tail import describe, export, main, measure
from scripts.run_v2_matrix import read
from tests.test_v2_fixed import write_pair
from tests.test_v2_intervals import batch, client, event, token


class DeliveryTailTests(unittest.TestCase):
    def test_record_order_differs_from_worker_time_and_counts_only_same_request_gaps(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            summary = folder / "results.summary.json"
            summary.write_bytes(encode(dict(epoch_perf_counter_s=100)))
            plan = dict(entries=[dict(client_id="client-a"), dict(client_id="client-b")])
            (folder/"results.plan.json").write_bytes(encode(plan))
            customers = [dict(client([1.125, 1.625, 2.625]), actual_send_s=0),
                         dict(client([1.], "b"), actual_send_s=1.75)]
            (folder/"results.jsonl").write_bytes(b"".join(encode(c)+b"\n" for c in customers))
            events = [dict(kind="config"), event("request", 100.25, role="global"),
                      token(101, 0), event("location", 101.1, role="P"), token(101.5, 1),
                      event("request", 101.9, "b", role="global"),
                      # The P event predates token 1 but was recorded after it.
                      event("cache_evict", 100.5, role="P", level=1, reason="watermark"),
                      event("prefill_step", 102.125, "b", role="P", start_s=102.),
                      event("cache_idle", 102.25), token(102.3, 0, "b"), token(102.375, 2)]
            # Include a blank line immediately after the header. Line numbers
            # identify physical file offsets, independent of skipped rows.
            trace = b"\n".join(encode(e) for e in events).replace(b"\n", b"\n\n", 1)
            (folder/"events.jsonl").write_bytes(trace)
            rows = measure(folder, "fixed01", 500, 995)
            first, later = rows
            self.assertFalse(first["client_over"])  # equality is not above threshold
            self.assertEqual((first["p_records"], first["p_locations"]), (1, 1))
            self.assertEqual((later["prev_token_line"], later["token_line"]), (6, 12))
            self.assertEqual((later["p_records"], later["d_records"], later["p_l1_watermark"]), (1, 1, 1))
            self.assertEqual((later["d_ms"], later["client_delta_ms"], later["second"]), (875, 125, 1))
            self.assertEqual(later["p_forward"], {1})
            result = describe(rows, {0, 1})
            self.assertEqual((result["client_over"], result["d_over"]), (1, 1))
            self.assertEqual(result["ingress_focus_p_watermark"]["gaps"], 1)
            self.assertEqual(result["by_request"], {0: 1})
            stream = StringIO()
            export(stream, rows, "B", folder)
            obj = json.loads(stream.getvalue().splitlines()[1])
            self.assertEqual((obj["index"], obj["token_index"], obj["ingress"]), (0, 2, [1]))
            self.assertEqual(json.loads(trace.splitlines()[obj["token_line"]-1])["index"], obj["token_index"])
            with self.assertRaisesRegex(ValueError, "ingress request"):
                measure(folder, "fixed01", 500, 995, [2])
            with self.assertRaisesRegex(ValueError, "audited ITL"):
                measure(folder, "fixed01", 500, 999)
            summary.write_bytes(encode(dict(epoch_perf_counter_s=110)))
            with self.assertRaisesRegex(ValueError, "clocks"):
                measure(folder, "fixed01", 500, 995)

    def test_full_fixed_matrix_cli(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            roots = [base/"a", base/"b"]
            header = dict(data_sha256="data")
            entry = dict(client_id="a", input_sha256="x", prompt_tokens=512, requested_output_tokens=2,
                         depends_on=[], root_arrival_s=0, dependency_wait_s=0)
            sha = digest(encode([header, [entry]]))
            source = base/"closed.jsonl"
            source.write_bytes(encode(dict(entry, planned_arrival_s=0, actual_send_s=0, completion_s=1, ok=True)))
            source.with_suffix(".summary.json").write_bytes(encode(
                dict(plan_sha256=sha, plan_complete=True, succeeded=1, failed=0)))
            plan = dict(header=dict(header, arrival_mode="fixed", source_plan_sha256=sha),
                        entries=[dict(entry, fixed_arrival_s=0)])
            for root, devices in zip(roots, ("0,1", "2,3")):
                write_pair(root, devices, plan)
                for path in root.glob("fixed*/s0/*/attempt_001/events.jsonl"):
                    events = list(read_rows(path))
                    events.insert(-2, batch(0, "r"))
                    for i, e in enumerate(events):
                        e["time"] = 100 + .001*i
                        if e["kind"] == "prefill_step":
                            e["start_s"] = 100
                    payload = b"".join(encode(e)+b"\n" for e in events[1:])
                    path.write_bytes(encode(events[0])+b"\n"+payload)
                    state = path.parent/"run.json"
                    state.write_bytes(encode(dict(read(state), trace_stop=len(payload))))
                    summary = path.parent/"results.summary.json"
                    summary.write_bytes(encode(dict(read(summary), epoch_perf_counter_s=100)))
            output, detail = base/"report.json", base/"detail.jsonl"
            main([*map(str, roots), "--source", str(source), "--output", str(output), "--intervals", str(detail)])
            report = read(output)
            self.assertEqual(report["paired_p99"]["all"]["client_ms"]["n"], 10)
            self.assertEqual(report["versions"]["B0"]["first"]["gaps"], 10)
            self.assertEqual(report["versions"]["B"]["by_second"]["0"]["later"]["gaps"], 0)
            self.assertEqual(len(list(read_rows(detail))), 20)
