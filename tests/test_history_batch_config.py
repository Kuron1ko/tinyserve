import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
import torch

import pd_server
from pd.config import PDConfig
from pd.runtime import PDRuntime
from pd.v2_workers import CacheWorker
from scripts import run_v2_matrix as matrix, v2_series


class HistoryBatchConfigTests(unittest.TestCase):
    def test_cli_defaults_and_independent_execution_modes(self):
        parser = pd_server.build_parser()
        args = ["--model", "q", "--variant", "B0"]
        with patch("pd_server.torch.cuda.device_count", return_value=2):
            self.assertEqual(pd_server.config_from_args(parser, parser.parse_args(args)).history_batch_pages, 1)
            parsed = parser.parse_args([*args, "--history-batch-pages", "4"])
            cfg = pd_server.config_from_args(parser, parsed)
            self.assertEqual((cfg.history_batch_pages, cfg.async_history, cfg.overlap_schedule), (4, 0, 0))
        for v in ("A", "B0", "B", "C1", "C", "D"):
            cfg = PDConfig("q", variant=v, history_batch_pages=3, async_history=1,
                           decode_execution="graph", overlap_schedule=1)
            self.assertEqual(cfg.history_batch_pages, 3)
        with self.assertRaisesRegex(ValueError, "requires V2"):
            PDConfig("q", history_batch_pages=2)

    def test_invalid_limits_fail_before_launch(self):
        for n in (True, 1.0, "2", None, 0, -1):
            with self.subTest(pages=n), self.assertRaisesRegex(ValueError, "history_batch_pages"):
                PDConfig("q", variant="B0", history_batch_pages=n)
            with self.subTest(pages=n), self.assertRaisesRegex(ValueError, "history_batch_pages"):
                v2_series.decode_mode(dict(settings=dict(history_batch_pages=n)))
        for cfg in (dict(history_batch_pages=2), dict(suites=[dict(history_batch_pages=2)]),
                    dict(suites=[dict(settings=dict(history_batch_pages=0))]),
                    dict(suites=[dict(variants=["V1"], settings=dict(history_batch_pages=2))])):
            with self.subTest(config=cfg), self.assertRaisesRegex(ValueError, "history_batch_pages"):
                list(matrix.jobs(cfg))

    def test_suites_do_not_inherit_the_other_experiment(self):
        suites = [dict(name=name, variants=["B0"], settings=settings) for name, settings in (
            ("reference", {}), ("history", dict(history_batch_pages=4)),
            ("overlap", dict(overlap_schedule=1)), ("both", dict(history_batch_pages=2, overlap_schedule=1)))]
        jobs = matrix.jobs(dict(decode_execution="graph", suites=suites))
        self.assertEqual([(j["reset"]["history_batch_pages"], j["reset"]["overlap_schedule"]) for j in jobs],
                         [(1, 0), (4, 0), (1, 1), (2, 1)])

    def test_only_decode_with_history_gets_a_multi_page_task(self):
        for rank, variant, expected in ((0, "B0", 1), (1, "A", 1), (1, "B0", 4), (1, "D", 4)):
            pages = torch.zeros((2, 5, 256, 1, 4))
            w = SimpleNamespace(rank=rank, role="PD"[rank], engine=SimpleNamespace(), event=Mock(),
                                geometry=pages.shape, caches=[pages],
                                cfg=PDConfig("q", variant=variant, history_batch_pages=4))
            CacheWorker.new_cache(w)
            self.assertEqual(w.kv.history_batch_pages, expected)

    def test_reset_updates_active_config_and_rejects_invalid_limits_atomically(self):
        cfg = PDConfig("q", variant="B0", experiment_reset=1, history_batch_pages=8)
        r = PDRuntime.__new__(PDRuntime)
        r.config = r.base_config = cfg
        r.streams, r.resetting, r.fatal = {}, False, None
        r.generation, r.confirmed, r.close = 0, set(), Mock()
        r.metrics = {role: dict(time=time.monotonic()+30, requests=0, physical_capacity=64) for role in "PD"}
        r.commands = [Mock(), Mock()]
        for role, queue in zip("PD", r.commands):
            queue.put.side_effect = lambda message, role=role: r.confirmed.add(role)

        async def exercise():
            app = pd_server.create_app(cfg, runtime_factory=lambda *_: r)
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
                for changes, n in ((dict(history_batch_pages=1), 1), (dict(history_batch_pages=4), 4), ({}, 8)):
                    response = await client.post("/v2/reset", json=changes)
                    self.assertEqual(response.raise_for_status().json()["config"]["history_batch_pages"], n)
                    self.assertEqual((await client.get("/metrics")).json()["history_batch_pages"], n)
                    for queue in r.commands:
                        self.assertEqual(queue.put.call_args.args[0]["changes"]["history_batch_pages"], n)
                for n in (True, -1, 0):
                    response = await client.post("/v2/reset", json=dict(history_batch_pages=n))
                    self.assertEqual(response.status_code, 409)
                self.assertEqual((r.generation, r.config.history_batch_pages), (3, 8))

        with patch("pd_server.AutoTokenizer.from_pretrained"):
            asyncio.run(exercise())

    @patch("scripts.v2_series.time.sleep")
    @patch("socket.socket")
    @patch("scripts.v2_series.subprocess.Popen")
    @patch("httpx.Client")
    def test_only_batch_limit_varies_across_paired_suites(self, http, popen, *_):
        suites = [dict(name="single", variants=["B0"]),
                  dict(name="pages", variants=["B0"], settings=dict(history_batch_pages=4))]
        cfg = dict(model="q", url="http://127.0.0.1:8000", suites=suites)
        self.assertEqual([j["reset"] for j in matrix.jobs(cfg)],
                         [dict(variant="B0", history_batch_pages=n) for n in (1, 4)])
        inherited = dict(cfg, settings=dict(history_batch_pages=8))
        self.assertEqual([j["reset"]["history_batch_pages"] for j in matrix.jobs(inherited)], [8, 4])
        popen.return_value.poll.return_value = None
        client = http.return_value.__enter__.return_value
        client.post.return_value.raise_for_status.return_value.json.return_value = {"usage": {"completion_tokens": 8}}
        metrics = {"history_batch_pages": 4, "workers": {k: {"decode_execution": "eager"} for k in "PD"}}
        client.get.return_value.raise_for_status.return_value.json.return_value = metrics
        with TemporaryDirectory() as root, v2_series.server(cfg, "0,1", "B0", Path(root)/"logs"):
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--history-batch-pages")+1], "4")
            self.assertNotIn("--overlap-schedule", cmd)
            metrics["history_batch_pages"] = 1
            with self.assertRaisesRegex(RuntimeError, "history_batch_pages=4"):
                v2_series.verify_warmup(client, "eager", Path(root), history_pages=4)
