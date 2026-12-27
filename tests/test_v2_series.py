import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from scripts import v2_series


class SeriesModeTests(unittest.TestCase):
    def test_backend_is_a_launch_setting(self):
        self.assertEqual(v2_series.decode_mode({"attention_backend": "triton_split_decode"}), "eager")
        for cfg in ({"attention_backend": "unknown"},
                    {"suites": [{"attention_backend": "triton"}]},
                    {"settings": {"attention_backend": "triton"}}):
            with self.assertRaisesRegex(ValueError, "attention_backend"):
                v2_series.decode_mode(cfg)
        for cfg in ({"cache_event_batch": -1}, {"cache_event_batch": True},
                    {"cache_event_batch": 32, "suites": [{"variants": ["V1"]}]},
                    {"settings": {"cache_event_batch": 3}}):
            with self.assertRaisesRegex(ValueError, "cache_event_batch"):
                v2_series.decode_mode(cfg)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @patch("scripts.v2_series.server")
    def test_invalid_or_reset_modes_rejected_before_start(self, server):
        suite = {"name": "tiny", "variants": ["A"]}
        path = self.root / "try.json"
        nested = {"decode_execution": "graph"}
        for changes in ({"decode_execution": "invalid"}, {"decode_execution": None},
                        {"settings": nested}, {"suites": [dict(suite, **nested)]},
                        {"suites": [dict(suite, settings=nested)]}):
            with self.subTest(changes=changes):
                path.write_text(json.dumps({"suites": [suite], **changes}))
                with self.assertRaisesRegex(ValueError, "decode_execution"):
                    v2_series.main(["--config", str(path), "--root", str(self.root)])
        server.assert_not_called()

    @patch("scripts.v2_series.time.sleep")
    @patch("socket.socket")
    @patch("scripts.v2_series.subprocess.Popen")
    def test_launch_command_matches_warmup_and_mode_is_not_reset(self, popen, socket, sleep):
        httpx = MagicMock()
        client = httpx.Client.return_value.__enter__.return_value
        client.get.return_value.status_code = 200
        client.post.return_value.raise_for_status.return_value.json.return_value = {"usage": {"completion_tokens": 8}}
        popen.return_value.poll.return_value = None
        for variant, explicit in (("B0", None), ("B0", "graph"), ("V1", "eager")):
            with self.subTest(variant=variant, mode=explicit), patch.dict("sys.modules", httpx=httpx):
                cfg = {"url": "http://127.0.0.1:8001", "model": "q",
                       "suites": [{"name": "probe", "variants": [variant]}]}
                if explicit:
                    cfg["decode_execution"] = explicit
                if explicit == "graph":
                    cfg["attention_backend"] = "triton_split_decode"
                    cfg["cache_event_batch"] = 32
                mode = explicit or "eager"
                metrics = {"workers": {"P": {"decode_execution": "eager"},
                                       "D": {"decode_execution": mode, "decode_graph_replays": 14 if mode == "graph" else 0}}}
                client.get.return_value.raise_for_status.return_value.json.return_value = metrics
                logdir = self.root / f"{variant}-{explicit}"
                with v2_series.server(cfg, "2,3", variant, logdir):
                    record = v2_series.read(logdir / "command.json")
                    cmd = record["command"]
                    self.assertEqual(cmd, popen.call_args.args[0])
                    self.assertEqual(cmd[cmd.index("--decode-execution") + 1], mode)
                    self.assertEqual(cmd[cmd.index("--attention-backend") + 1],
                                     cfg.get("attention_backend", "triton"))
                    self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
                    self.assertEqual("--experiment-reset" in cmd, variant != "V1")
                    if variant != "V1":
                        self.assertEqual(cmd[cmd.index("--cache-event-batch") + 1],
                                         str(cfg.get("cache_event_batch", 1)))
                    self.assertEqual(record["decode_execution"], mode)
                    self.assertEqual(v2_series.read(logdir / "warmup_metrics.json"), metrics)
                    self.assertNotIn("decode_execution", next(v2_series.jobs(cfg))["reset"])

    @patch("scripts.v2_series.time.sleep")
    def test_graph_fallback_or_no_replay_fails_warmup(self, sleep):
        client = MagicMock()
        for actual in ("eager", "graph"):
            client.get.return_value.raise_for_status.return_value.json.return_value = {
                "workers": {"P": {"decode_execution": "eager"},
                            "D": {"decode_execution": actual, "decode_graph_replays": 0}}}
            with self.assertRaisesRegex(RuntimeError, "D=graph"):
                v2_series.verify_warmup(client, "graph", self.root)
