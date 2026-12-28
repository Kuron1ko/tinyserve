import asyncio
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pd.agentic import digest, encode
from pd.config import PDConfig
from pd.runtime import PDRuntime
from scripts.compare_v2_fixed_io import build, inspect
from scripts.run_v2_matrix import CHUNK_RECHECK as FLAG, check_launch_settings, jobs, location, read
from scripts.v2_fixed_plans import main, plans
from scripts.v2_recheck_pairs import design
from tests.test_v2_fixed_io import matrix


class ChunkRecheckConfigTests(unittest.TestCase):
    def test_pairs_alternate_the_first_arm_and_isolate_one_setting(self):
        cfg = dict(fixed_arrivals="closed/results.jsonl", settings={"prefetch_k": 2},
                   suites=[dict(name=f"fixed{i:02d}", seeds=[0], variants=["A", "B0", "B", "C", "D"])
                           for i in range(1, 11)])
        (off, on), pairs = design(cfg)
        self.assertNotIn(FLAG, off["settings"])
        self.assertEqual(on["settings"][FLAG], 1)
        for i in range(5):
            self.assertEqual([pair[0][0] for pair in pairs[i::5]], [0, 1] * 5)
        for pair in pairs:
            (_, left), (_, right) = sorted(pair)
            expected = {**left["reset"], FLAG: int(left["variant"] != "A")}
            self.assertEqual(right, dict(left, reset=expected))
        with self.assertRaises(ValueError):
            design(on)
        with self.assertRaises(ValueError):
            design(dict(cfg, fixed_arrivals=None))

    def test_config_and_policy_limits(self):
        self.assertEqual(PDConfig("m").prefill_chunk_recheck, 0)
        for variant in ("B0", "B", "C1", "C", "D"):
            cfg = PDConfig("m", variant=variant, prefill_chunk_recheck=1)
            self.assertEqual(cfg.prefill_chunk_recheck, 1)
        for variant in ("A", "V1"):
            with self.assertRaisesRegex(ValueError, FLAG):
                replace(cfg, variant=variant)
        for value in (True, 1., -1, 2):
            with self.assertRaisesRegex(ValueError, FLAG):
                replace(cfg, prefill_chunk_recheck=value)
        for policy in ("fifo_slack", "fifo_cost", "fifo_wait_cost"):
            with self.assertRaisesRegex(ValueError, FLAG):
                replace(cfg, prefill_policy=policy)
        for policy in ("mixed", "fifo", "adaptive"):
            self.assertEqual(replace(cfg, prefill_policy=policy).prefill_chunk_recheck, 1)

    def test_parser(self):
        from pd_server import build_parser, config_from_args
        parser = build_parser()
        args = ["--model", "m", "--variant", "B0"]
        self.assertEqual(parser.parse_args(args).prefill_chunk_recheck, 0)
        with patch("pd_server.torch.cuda.device_count", return_value=2):
            cfg = config_from_args(parser, parser.parse_args(args + ["--prefill-chunk-recheck", "1"]))
        self.assertEqual(cfg.prefill_chunk_recheck, 1)

    def test_reset_both_workers_and_return_to_a(self):
        cfg = PDConfig("m", variant="B0", experiment_reset=1, prefill_chunk_recheck=1)
        rt = SimpleNamespace(config=cfg, base_config=cfg, commands=[Mock(), Mock()],
                             confirmed=set(), resetting=False, generation=0, streams={}, fatal=None,
                             metrics={r: dict(time=float("inf"), requests=0, physical_capacity=100)
                                      for r in ("P", "D")})
        for i, queue in enumerate(rt.commands):
            queue.put.side_effect = lambda _, i=i: rt.confirmed.add(i)
        for changes, expected in (({FLAG: 0}, 0), ({"variant": "D", FLAG: 1}, 1), ({"variant": "A"}, 0)):
            result = asyncio.run(PDRuntime.reset_experiment(rt, changes))
            self.assertEqual(result["config"][FLAG], expected)
            for queue in rt.commands:
                self.assertEqual(queue.put.call_args.args[0]["changes"][FLAG], expected)
        with self.assertRaisesRegex(ValueError, FLAG):
            asyncio.run(PDRuntime.reset_experiment(rt, {"variant": "A", FLAG: 1}))

    def test_matrix_placement_and_reset(self):
        suite = dict(name="gpu", variants=["A", "B0", "D"])
        for bad in ({FLAG: 1}, dict(settings={FLAG: True}), dict(settings={FLAG: -1})):
            for config in (dict(bad, suites=[suite]), dict(suites=[dict(suite, **bad)])):
                with self.assertRaisesRegex(ValueError, FLAG):
                    list(jobs(config))
        config = dict(suites=[dict(suite, settings={FLAG: 1}), dict(suite, name="off")])
        resets = [j["reset"] for j in jobs(config)]
        self.assertEqual([j.get(FLAG, 0) for j in resets], [0, 1, 1, 0, 0, 0])
        for actual, index in ((1, 0), (0, 1), (1, 4)):
            with self.assertRaisesRegex(ValueError, FLAG):
                check_launch_settings(config, {FLAG: actual}, resets[index])

    @patch("builtins.print")
    def test_five_versions_preserve_history_progress_and_reject_overrides(self, _):
        suite = dict(name="gpu", variants=["A", "B0", "B", "C", "D"], seeds=[0], rate=30)
        config = dict(url="http://127.0.0.1:21301", suites=[suite])
        with TemporaryDirectory() as tmp:
            source, path = Path(tmp)/"closed.jsonl", Path(tmp)/"matrix.json"
            path.write_bytes(encode(config))
            source.write_bytes(b"{}")
            source.with_suffix(".summary.json").write_bytes(encode(dict(
                config=dict(seed=0, rate=30), plan_complete=True, succeeded=1, failed=0)))
            main(["--matrix", str(path), "--fixed-arrivals", str(source), "--out", tmp,
                  "--io-switch", "prefill_history_progress", "--prefill-chunk-recheck"])
            for name, baseline in plans(config, str(source), "prefill_history_progress").items():
                enabled = read(Path(tmp)/name)
                self.assertEqual([j["reset"][FLAG] for j in jobs(enabled)],
                                 [int(j["variant"] != "A") for j in jobs(baseline)])
                self.assertEqual(enabled["settings"].pop(FLAG), 1)
                self.assertEqual(enabled, baseline)
            for bad in (dict(config, settings={FLAG: 1}), dict(config, suites=[dict(suite, settings={FLAG: 0})])):
                with self.assertRaisesRegex(ValueError, FLAG):
                    plans(bad, source, prefill_chunk_recheck=True)

    def test_fixed_io_report_treats_a_as_disabled_in_both_arms(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/"closed.jsonl"
            entry = dict(client_id="a", input_sha256="x", prompt_tokens=512, requested_output_tokens=2,
                         depends_on=[], root_arrival_s=0, dependency_wait_s=0)
            header = dict(data_sha256="data")
            sha = digest(encode([header, [entry]]))
            source.write_bytes(encode(dict(entry, planned_arrival_s=0, actual_send_s=0, completion_s=1, ok=True)))
            source.with_suffix(".summary.json").write_bytes(encode(
                dict(config=dict(seed=0), plan_sha256=sha, plan_complete=True, succeeded=1, failed=0)))
            plan = dict(header=dict(header, arrival_mode="fixed", source_plan_sha256=sha),
                        entries=[dict(entry, fixed_arrival_s=0)])
            off, on = [[Path(tmp)/arm/card for card in ("0,1", "2,3")] for arm in ("off", "on")]
            for root in off + on:
                matrix(root, root.name, plan, 0)
            for root in on:
                config = dict(read(root/"matrix.json"), settings={FLAG: 1})
                (root/"matrix.json").write_bytes(encode(config))
                for job in jobs(config):
                    folder = location(root, job)/"attempt_001"
                    reset = read(folder/"reset.json")
                    reset["config"].update(job["reset"])
                    (folder/"reset.json").write_bytes(encode(reset))
                    trace = folder/"events.jsonl"
                    trace.write_bytes(encode(dict(kind="config", config=reset["config"])) + b"\n"
                                      + trace.read_bytes().split(b"\n", 1)[1])
                    (folder/"run.json").write_bytes(encode(dict(read(folder/"run.json"), **job)))
            report = build(off, on, source, FLAG)["versions"]
            self.assertEqual(report["A"]["comparison"], "A/A")
            self.assertEqual(report["A"]["effective_switch"], dict(off=0, on=0))
            self.assertEqual(report["D"]["effective_switch"], dict(off=0, on=1))
            folder = on[0]/"fixed01/s0/A/attempt_001"
            (folder/"reset.json").write_bytes(encode(dict(config=dict(variant="A", prefill_chunk_recheck=1))))
            with self.assertRaisesRegex(ValueError, FLAG):
                inspect(folder, 1, 0, FLAG)
