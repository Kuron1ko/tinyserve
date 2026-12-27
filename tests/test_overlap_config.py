import asyncio
import io
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

import pd_server
from pd.config import PDConfig
from pd.runtime import PDRuntime
from scripts import run_v2_matrix as matrix, v2_series


V2 = ["A", "B0", "B", "C1", "C", "D"]


class OverlapConfigTests(unittest.TestCase):
    def test_cli_uses_only_graph_decode_and_rejects_bad_flags(self):
        parser = pd_server.build_parser()
        args = ["--model", "q", "--decode-execution", "graph"]
        with patch("pd_server.torch.cuda.device_count", return_value=2):
            self.assertEqual(pd_server.config_from_args(parser, parser.parse_args(args)).overlap_schedule, 0)
            for variant in V2:
                parsed = parser.parse_args([*args, "--variant", variant, "--overlap-schedule", "1"])
                self.assertEqual(pd_server.config_from_args(parser, parsed).overlap_schedule, 1)
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parser.parse_args([*args, "--overlap-schedule", "2"])
        valid = dict(variant="A", decode_execution="graph", overlap_schedule=1)
        for invalid in (dict(variant="V1"), dict(attention_backend="torch"), dict(decode_execution="eager"),
                        dict(profile_dir="trace"), *(dict(overlap_schedule=v) for v in (True, "1", 1.0, -1, 2))):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "overlap_schedule"):
                PDConfig("q", **{**valid, **invalid})

    def test_reset_changes_both_workers_and_reports_active_flag(self):
        cfg = PDConfig("q", variant="B0", experiment_reset=1, decode_execution="graph")
        runtime = PDRuntime.__new__(PDRuntime)
        runtime.config = runtime.base_config = cfg
        runtime.streams, runtime.resetting, runtime.fatal = {}, False, None
        runtime.generation, runtime.confirmed = 0, set()
        runtime.metrics = {role: dict(time=time.monotonic()+30, requests=0, physical_capacity=64) for role in "PD"}
        runtime.commands = [Mock(), Mock()]
        for role, queue in zip("PD", runtime.commands):
            queue.put.side_effect = lambda message, role=role: runtime.confirmed.add(role)
        runtime.close = Mock()

        async def exercise():
            app = pd_server.create_app(cfg, runtime_factory=lambda *_: runtime)
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
                for i, (variant, flag) in enumerate((("A", 1), ("D", 0), ("C", 1), ("B0", None)), 1):
                    changes = dict(variant=variant)
                    if flag is not None:
                        changes["overlap_schedule"] = flag
                    response = await client.post("/v2/reset", json=changes)
                    self.assertEqual(response.raise_for_status().json()["generation"], i)
                    self.assertEqual(response.json()["config"]["overlap_schedule"], flag or 0)
                    self.assertEqual((await client.get("/metrics")).json()["overlap_schedule"], flag or 0)
                    for queue in runtime.commands:
                        self.assertEqual(queue.put.call_args.args[0]["changes"]["overlap_schedule"], flag or 0)
                for changes in (dict(overlap_schedule=True), dict(overlap_schedule=2), dict(decode_execution="eager")):
                    self.assertEqual((await client.post("/v2/reset", json=changes)).status_code, 409)
                self.assertEqual(runtime.generation, 4)

        with patch("pd_server.AutoTokenizer.from_pretrained"):
            asyncio.run(exercise())

    def test_existing_matrix_unchanged_and_invalid_plans_fail_early(self):
        suite = dict(name="all", variants=V2)
        self.assertEqual([j["reset"] for j in matrix.jobs(dict(suites=[suite]))],
                         [dict(variant=v) for v in V2])
        on = dict(overlap_schedule=1)
        for cfg in (dict(settings=on), dict(overlap_schedule=1), dict(suites=[dict(suite, **on)]),
                    dict(decode_execution="graph", settings=dict(overlap_schedule=True))):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "overlap_schedule"):
                v2_series.decode_mode(cfg)
        with self.assertRaisesRegex(ValueError, "V1"):
            list(matrix.jobs(dict(settings=on, decode_execution="graph", suites=[dict(name="v1", variants=["V1"])])))

    @patch("scripts.v2_series.time.sleep")
    @patch("socket.socket")
    @patch("scripts.v2_series.subprocess.Popen")
    @patch("httpx.Client")
    def test_mixed_series_warms_overlap_then_explicitly_disables_it_for_controls(self, http, popen, *_):
        cfg = dict(model="q", url="http://127.0.0.1:8000", decode_execution="graph",
                   suites=[dict(name="ref", variants=V2),
                           dict(name="test", variants=V2, settings=dict(overlap_schedule=1))])
        self.assertEqual([j["reset"]["overlap_schedule"] for j in matrix.jobs(cfg)], [0]*6 + [1]*6)
        popen.return_value.poll.return_value = None
        client = http.return_value.__enter__.return_value
        client.post.return_value.raise_for_status.return_value.json.return_value = {"usage": {"completion_tokens": 8}}
        client.get.return_value.raise_for_status.return_value.json.return_value = {
            "overlap_schedule": 1, "workers": {"P": {"decode_execution": "eager"},
                                              "D": {"decode_execution": "graph", "decode_graph_replays": 14}}}
        with tempfile.TemporaryDirectory() as root, v2_series.server(cfg, "0,1", "B0", Path(root) / "logs"):
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--overlap-schedule")+1], "1")
            self.assertEqual(cmd[cmd.index("--experiment-reset")+1], "1")
            client.get.return_value.raise_for_status.return_value.json.return_value["overlap_schedule"] = 0
            with self.assertRaisesRegex(RuntimeError, "overlap_schedule=1"):
                v2_series.verify_warmup(client, "graph", Path(root), overlap=True)
