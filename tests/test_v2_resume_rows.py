from contextlib import nullcontext, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pd.agentic import encode, token_digest
from scripts.prepare_v2_rope_rows import collect, main, mode, summarize, verify
from scripts.run_v2_matrix import read
from tests.test_v2_trials import make_matrix


class ResumeRowsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def pair(self, seed=0, extra=None, *, launch=False):
        paths = [self.root / f"s{seed}_{arm}" for arm in ("low", "high")]
        for i, path in enumerate(paths):
            flags = dict(fused_rope=1, fused_rms=1)
            if launch:
                flags["kv_page_copy"] = ("triton", "triton_cached")[i]
            else:
                flags["resume_kv_bytes"] = (128, 224)[i] << 20
            cfg = dict(**flags, pending_kv_bytes=256 << 20, input_staging="prefill", block_size=256,
                       attention_backend="triton_split_decode", decode_execution="graph", overlap_schedule=1,
                       max_num_seqs=16, max_model_len=16384, max_batched_tokens=1024)
            if i and extra:
                cfg.update(extra)
            folder = make_matrix(path, [("gpu", seed, 0)], length=257, service=cfg,
                                 devices="2,3" if seed else "0,1")
            matrix = path / "matrix.json"
            matrix.write_bytes(encode(dict(read(matrix), **flags)))
            row = folder / "results.jsonl"
            ids = [1, 2 + i] if seed else [1 + i, 2]
            row.write_bytes(encode(dict(read(row), turn=0, input_tokens=257,
                                        output_token_ids=ids, output_sha256=token_digest(ids))))
            with (folder / "events.jsonl").open("ab") as stream:
                for event in [dict(kind="cache_lookup", rid="r", role="P", l1_pages=0, l2_pages=0),
                              dict(kind="cache_lookup", rid="r", role="D", l1_pages=1, l2_pages=0),
                              dict(kind="prefill_step", rid="r", start_s=1, start=0, tokens=257),
                              dict(kind="decode_batch", rid=None, rids=["r"], lookahead=False)]:
                    stream.write(b"\n" + encode(event))
        return paths

    def test_paired_export_single_fused_pass_and_first_divergence(self):
        self.check_replay("--resume-kv", "resume_kv_bytes", ("128MiB", "224MiB"))

    def test_page_launch_only_replays_generation(self):
        self.check_replay("--page-launch", "kv_page_copy", ("triton", "triton_cached"))

    def check_replay(self, flag, source, arms):
        shapes, tokens = self.root / "plan.json", self.root / "tokens.json"
        launch = flag == "--page-launch"
        first, second = (self.pair(i, launch=launch) for i in (0, 3))
        with patch("builtins.print"):
            main([flag, *map(str, first), "--also-pair", *map(str, second),
                  "--export-plan", str(shapes), "--export-expected", str(tokens)])
        cases, expected = read(shapes), read(tokens)
        self.assertEqual(mode(cases), source)
        self.assertEqual(set(cases), {f"{source}/C/s{s}/client-0/{arm}" for s in (0, 3) for arm in arms})
        self.assertEqual(list(expected.values()), [[1], [2], [1, 2], [1, 3]])
        self.assertFalse(any("expected" in c for c in cases.values()))
        runner, select = Mock(decode_graph_replays=0), Mock()
        samples = iter(expected.values())

        def replay(runner, inputs, case, staging):
            runner.decode_graph_replays += len(case["decode"])
            return dict(tokens=next(samples))

        modules = {"torch": SimpleNamespace(inference_mode=nullcontext, set_num_threads=Mock(), __version__="test",
                                           cuda=SimpleNamespace(get_device_name=lambda: "mock")),
                   "serve": SimpleNamespace(Config=Mock(), ModelRunner=lambda cfg: runner),
                   "scripts.check_v2_rope": SimpleNamespace(select=select)}
        with patch.dict("sys.modules", modules), patch("scripts.check_v2_trace_rows.prompts", return_value={"x": [1]*257}), \
                patch("scripts.check_v2_trace_rows.replay", side_effect=replay) as run:
            result = verify(cases, self.root, self.root)
        select.assert_called_once_with(runner, True, {}, rms=True)
        runner.capture_cuda_graphs.assert_called_once_with()
        self.assertEqual(run.call_count, 4)
        self.assertEqual(runner.decode_graph_replays, 2)
        summary = summarize(result, expected)
        self.assertEqual(summary["unreproduced"], [])
        self.assertIsNone(summary["operator_mismatches"])
        self.assertIn("KV page copies", summary["scope"])
        key = f"{source}/C/s3/client-0/{arms[1]}"
        result["cases"][key]["fused"]["tokens"] = [1, 2]
        self.assertEqual(summarize(result, expected)["unreproduced"], [key])
        with self.assertRaisesRegex(ValueError, "first divergence"):
            summarize(result, {**expected, key: [9, 3]})
        report = self.root / "report.json"
        report.write_bytes(encode(result))
        with patch("builtins.print"), self.assertRaisesRegex(SystemExit, "recorded"):
            main(["--report", str(report), "--expected", str(tokens)])

    def test_reject_page_launch_mixed_with_resume_or_changed_settings(self):
        pair = self.pair(launch=True)
        with self.assertRaisesRegex(ValueError, "kv_page_copy"):
            collect([pair[::-1]], page_launch=True)
        with self.assertRaisesRegex(ValueError, "resume_kv_bytes"):
            collect([pair], resume_kv=True)
        with self.assertRaisesRegex(ValueError, "service setting"):
            collect([self.pair(1, {"prefetch_k": 9}, launch=True)], page_launch=True)
        with self.assertRaisesRegex(ValueError, "fused_rms"):
            collect([self.pair(2, {"fused_rms": 0}, launch=True)], page_launch=True)
        with self.assertRaisesRegex(ValueError, "mixed"):
            mode({**collect([pair], page_launch=True), **collect([self.pair(3)], resume_kv=True)})

    def test_reject_mixed_arms_wrong_threshold_and_hidden_service_changes(self):
        pair = self.pair()
        with self.assertRaisesRegex(ValueError, "resume_kv_bytes"):
            collect([pair[::-1]], resume_kv=True)
        with self.assertRaisesRegex(ValueError, "fused_rms"):
            collect([pair], rms=True)
        with self.assertRaisesRegex(ValueError, "separate"):
            collect([pair], resume_kv=True, rms=True)
        with self.assertRaisesRegex(ValueError, "fused_rms"):
            collect([self.pair(1, {"fused_rms": 0})], resume_kv=True)
        with self.assertRaisesRegex(ValueError, "service setting"):
            collect([self.pair(2, {"prefetch_k": 9})], resume_kv=True)
        with self.assertRaisesRegex(ValueError, "resume_kv_bytes"):
            collect([self.pair(3, {"resume_kv_bytes": 192 << 20})], resume_kv=True)
        path = pair[1] / "matrix.json"
        path.write_bytes(encode(dict(read(path), unrelated_knob=1)))
        with self.assertRaisesRegex(ValueError, "identical"):
            collect([pair], resume_kv=True)

    def test_require_paired_threshold_labels_and_reject_rms_reports(self):
        base = "resume_kv_bytes/B0/s4/cd3940-3/"
        cases = {base + label: dict(fused=dict(tokens=[i]), substituted_d_pages=0)
                 for i, label in enumerate(("128MiB", "224MiB"))}
        for source in (None, "fused_rms"):
            with self.assertRaisesRegex(ValueError, "mode"):
                summarize(dict(cases=cases, mode=source))
        with self.assertRaisesRegex(ValueError, "counterpart"):
            mode({base+"128MiB": {}})
        with self.assertRaisesRegex(ValueError, "mixed"):
            mode({**cases, "fused_rms/B0/s4/cd3940-3/off": {}})
        report = self.root / "report.json"
        report.write_bytes(encode(dict(cases=cases, mode="resume_kv_bytes")))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(["--rms", "--report", str(report)])
        cases[base+"128MiB"]["off"] = {}
        with self.assertRaisesRegex(ValueError, "single fused"):
            summarize(dict(cases=cases, mode="resume_kv_bytes"))


if __name__ == "__main__":
    unittest.main()
