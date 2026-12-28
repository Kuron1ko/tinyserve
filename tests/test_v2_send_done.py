import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import run_v2_matrix as matrix, v2_series
from scripts.analyze_v2_send_done import queue_stats


class ReceiptTests(unittest.TestCase):
    def test_capacity_validation_and_resume(self):
        suite = dict(name="gpu", variants=["D"])
        matrix.check_launch_settings({}, {})
        self.assertEqual(matrix.matrix_send_queue({}), 2)
        for invalid in (True, 0, 2.0, -1, "32"):
            with self.assertRaises(ValueError):
                v2_series.decode_mode(dict(p_send_done_queue_size=invalid))
        for cfg in (dict(settings=dict(p_send_done_queue_size=2)),
                    dict(suites=[dict(suite, p_send_done_queue_size=2)]),
                    dict(suites=[dict(suite, settings=dict(p_send_done_queue_size=32))])):
            with self.assertRaises(ValueError):
                list(matrix.jobs(cfg))
        for effective in ({}, dict(p_send_done_queue_size=2), dict(p_send_done_queue_size=32.)):
            with self.assertRaisesRegex(ValueError, "p_send_done"):
                matrix.check_launch_settings(dict(p_send_done_queue_size=32), effective)
        with self.assertRaises(ValueError):
            v2_series.decode_mode(dict(audit_lru_selection=True, audit_send_done=True))

    @patch("socket.socket")
    @patch("scripts.v2_series.subprocess.Popen", side_effect=RuntimeError("intercepted"))
    def test_command_and_diagnostic_isolation(self, child, socket):
        cfg = dict(url="http://127.0.0.1:8000", model="q", p_send_done_queue_size=32,
                   suites=[dict(name="gpu", variants=["D"])])
        for audit in (False, True):
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"trial"
                with self.assertRaisesRegex(RuntimeError, "intercepted"):
                    with v2_series.server(dict(cfg, audit_send_done=audit), "0,1", "B0", path):
                        self.fail("Unexpected service")
                cmd = matrix.read(path/"command.json")["command"]
                self.assertEqual(cmd, child.call_args.args[0])
                self.assertEqual(cmd[2], "scripts/check_v2_send_done.py" if audit else "pd_server.py")
                self.assertEqual(cmd[cmd.index("--p-send-done-queue-size")+1], "32")

    def events(self):
        yield dict(role="P", kind="prefill_step", start_s=1, time=3)
        yield dict(role="P", kind="prefill_step", start_s=1, time=3.1)
        for i in range(2):
            chunk = dict(rid="r", chunk_seq=i)
            yield dict(chunk, kind="state", role="P", state="transferring", time=i*2)
            yield dict(chunk, kind="state", role="D", state="received_chunk", time=2+i*3)
            yield dict(chunk, kind="send_done_put", role="P", start_s=.5+i*4, end_s=4+i, time=4+i, capacity=2)
            yield dict(chunk, kind="transfer", role="P", time=6+i)

    def test_concurrent_work_and_last_notification(self):
        stats = queue_stats(self.events(), 2)
        self.assertEqual(stats["put_ms"], 4000)
        self.assertEqual(stats["during_forward_ms"], 2000)
        self.assertEqual(stats["next_ready_ms"], 2000)
        self.assertEqual(stats["during_forward_next_ready_ms"], 1000)

    def test_bad_trace_never_counts_as_no_wait(self):
        records = list(self.events())
        for trace, capacity in ((records, 32), (records[:-1], 2), (records+records[-1:], 2),
                                ([x for x in records if x["kind"] != "send_done_put"], 2),
                                ([dict(x, end_s=10) for x in records], 2)):
            with self.assertRaises(ValueError):
                queue_stats(trace, capacity)
