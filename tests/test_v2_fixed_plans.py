from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import digest, encode
from scripts.run_v2_matrix import client_args, jobs, read
from scripts.v2_fixed_plans import DECODE_SWITCHES, main, plans
from scripts.v2_plans import optimization_plans, plans as base_plans


class FixedPlansTests(unittest.TestCase):
    def test_p_completion_capacity_is_launch_only(self):
        default = plans(self.design, self.source)
        for n in (2, 32):
            result = plans(self.design, self.source, p_send_done_queue_size=n)
            for name, matrix in default.items():
                self.assertEqual(result[name], dict(matrix, p_send_done_queue_size=n))
        for invalid in (True, 2.0, 0, 1, 33):
            with self.assertRaises(ValueError):
                plans(self.design, self.source, p_send_done_queue_size=invalid)
        with self.assertRaises(ValueError):
            plans(self.design, self.source, p_send_done_batch=32)
        result = plans(self.design, self.source, p_send_done_queue_size=32, p_send_done_batch=32)
        for name, matrix in default.items():
            self.assertEqual(result[name], dict(matrix, p_send_done_queue_size=32, p_send_done_batch=32))

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "new plans"
        self.matrix = self.root / "tilesOn01.json"
        self.source = self.root / "aaB01" / "aa01" / "s0" / "B" / "attempt_001" / "results.jsonl"
        self.source.parent.mkdir(parents=True)
        limited = base_plans("model", Path("frozen"), "slo")["limited"]
        self.design = optimization_plans({}, limited)["tilesOn01"]
        self.matrix.write_bytes(encode(self.design))
        entry = dict(client_id="x", depends_on=[], root_arrival_s=0.)
        header = dict(seed=0)
        self.source.write_bytes(encode(dict(entry, ok=True, planned_arrival_s=0., actual_send_s=.1,
                                            completion_s=.2)) + b"\n")
        self.source.with_suffix(".plan.json").write_bytes(encode(dict(header=header, entries=[entry])))
        self.summary = self.source.with_suffix(".summary.json")
        self.summary.write_bytes(encode(dict(plan_sha256=digest(encode([header, [entry]])),
                                             plan_complete=True, succeeded=1, failed=0,
                                             config=dict(seed=0, rate=30))))
        self.args = ["--matrix", str(self.matrix), "--fixed-arrivals", self.source.as_posix(),
                     "--out", str(self.out)]

    @patch("builtins.print")
    def test_isolated_io_switch(self, _):
        original = plans(self.design, self.source.as_posix())
        flag = "prefill_history_progress"
        main(self.args + ["--io-switch", flag])
        for key, control in original.items():
            changed = read(self.out / key)
            self.assertEqual(changed["settings"].pop(flag), 1)
            self.assertEqual(changed, control)
        active = dict(self.design, settings={"reuse_evicted_pages": 1})
        with self.assertRaisesRegex(ValueError, "control matrix"):
            plans(active, str(self.source), flag)

    @patch("builtins.print")
    def test_history_group_and_scatter_only_differ_in_launch_flag(self, _):
        for key in ("history_batch_pages", "history_scatter4"):
            self.assertNotIn(key, DECODE_SWITCHES)
        params = dict(io_switch="prefill_history_progress", decode_tiles=True)
        source = self.source.as_posix()
        baseline = plans(self.design, source, **params)
        batched = plans(self.design, source, **params, history_batch_pages=4)
        main(self.args + ["--io-switch", "prefill_history_progress", "--decode-tiles",
                          "--history-batch-pages", "4", "--history-scatter4"])
        for key, original in baseline.items():
            expected = dict(original, settings=dict(original["settings"], history_batch_pages=4))
            self.assertEqual(batched[key], expected)
            scatter = read(self.out / key)
            self.assertEqual(scatter, dict(expected, history_scatter4=1))
            self.assertEqual(list(jobs(batched[key])), list(jobs(scatter)))
            self.assertTrue(all(j["reset"]["history_batch_pages"] == 4 for j in jobs(scatter)))
            self.assertTrue(all(j["reset"].get("history_batch_pages", 1) == 1 for j in jobs(original)))
        for invalid in (dict(history_scatter4=True), dict(history_batch_pages=2), dict(history_batch_pages=True)):
            with self.subTest(change=invalid), self.assertRaisesRegex(ValueError, "history"):
                plans(self.design, source, **invalid)
        override = dict(self.design, suites=[dict(self.design["suites"][0], settings=dict(history_batch_pages=1))])
        with self.assertRaisesRegex(ValueError, "history_batch_pages"):
            plans(override, source, history_batch_pages=4)

    @patch("builtins.print")
    def test_history_mask_changes_only_p_kernel(self, _):
        source = self.source.as_posix()
        control = plans(self.design, source, decode_tiles=True, decode_qkv=True)
        main(self.args + ["--decode-tiles", "--decode-qkv", "--prefill-history-mask"])
        for name, before in control.items():
            after = read(self.out / name)
            self.assertEqual(after, dict(before, prefill_history_mask=1))
            self.assertEqual(list(jobs(before)), list(jobs(after)))
        for change in (dict(prefill_tiles=0), dict(prefill_history_mask=1)):
            with self.assertRaisesRegex(ValueError, "prefill_history_mask"):
                plans(dict(self.design, **change), source, prefill_history_mask=True)

    @patch("builtins.print")
    def test_qkv_launch_composes_with_tiles_and_io(self, _):
        source = self.source.as_posix()
        flag = "prefill_history_progress"
        base = plans(self.design, source, flag)
        qkv = plans(self.design, source, flag, decode_qkv=True)
        main(self.args + ["--io-switch", flag, "--decode-tiles", "--decode-qkv"])
        for key, control in base.items():
            self.assertEqual(qkv[key], dict(control, decode_qkv=1))
            both = read(self.out / key)
            self.assertEqual(both, dict(control, decode_tiles=1, decode_qkv=1))
            self.assertEqual(list(jobs(both)), list(jobs(control)))
        for change in (dict(decode_qkv=1), dict(fused_rope=0), dict(decode_execution="eager"),
                       dict(attention_backend="triton"), dict(settings=dict(decode_qkv=0))):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "decode_qkv"):
                plans(dict(self.design, **change), source, flag, decode_qkv=True)

    @patch("builtins.print")
    def test_decode_kernel_isolated_on_a_progress_matrix(self, _):
        flag = "prefill_history_progress"
        original = plans(self.design, self.source.as_posix(), flag)
        main(self.args + ["--io-switch", flag, "--decode-tiles"])
        for key, control in original.items():
            changed = read(self.out / key)
            self.assertEqual(changed, dict(control, decode_tiles=1))
            self.assertEqual(len(list(jobs(changed))), 25)
        with self.assertRaisesRegex(ValueError, "disabled"):
            plans(dict(self.design, decode_tiles=1), str(self.source), decode_tiles=True)

    @patch("builtins.print")
    def test_staged_prefix_can_combine_with_progress_and_decode_tiles(self, _):
        original = plans(self.design, self.source.as_posix(), "prefill_history_progress", decode_tiles=True)
        main(self.args + ["--io-switch", "prefill_history_progress", "--reuse-staged-prefix", "--decode-tiles"])
        main(self.args + ["--io-switch", "prefill_history_progress", "--reuse-staged-prefix", "1", "--decode-tiles"])
        for key, control in original.items():
            changed = read(self.out / key)
            self.assertTrue(all(j["reset"]["reuse_staged_prefix"] == 1 for j in jobs(changed)))
            self.assertEqual(changed["settings"].pop("reuse_staged_prefix"), 1)
            self.assertEqual(changed, control)
        for matrix in (dict(self.design, settings={"reuse_staged_prefix": 1}),
                       dict(self.design, suites=[dict(self.design["suites"][0], settings={"reuse_staged_prefix": 0})])):
            with self.assertRaisesRegex(ValueError, "reuse_staged_prefix"):
                plans(matrix, self.source.as_posix(), reuse_staged_prefix=True)

    @patch("builtins.print")
    def test_rounds_rotate_reverse_and_pass_identical_due_time_source(self, _):
        main(self.args)
        self.assertEqual({p.name for p in self.out.iterdir()}, {"fixedAll01.json", "fixedAll23.json"})
        original = self.design["suites"][0]
        for suffix, start in (("01", 1), ("23", 6)):
            plan = read(self.out / f"fixedAll{suffix}.json")
            self.assertEqual(plan, dict(self.design, url=f"http://127.0.0.1:213{suffix}",
                                        fixed_arrivals=self.source.as_posix(), suites=plan["suites"]))
            runs = list(jobs(plan))
            self.assertEqual((len(plan["suites"]), len(runs)), (5, 25))
            for i, suite in enumerate(plan["suites"]):
                order = original["variants"][i:] + original["variants"][:i]
                if suffix == "23":
                    order.reverse()
                self.assertEqual(suite, dict(original, name=f"fixed{start+i:02d}", seeds=[0], variants=order))
                self.assertEqual([j["variant"] for j in runs if j["suite"] == suite["name"]], order)
            args = client_args(plan, runs[-1], self.root / "replay.jsonl")
            self.assertEqual(args[args.index("--fixed-arrivals")+1], self.source.as_posix())
            self.assertEqual(args[args.index("--seed")+1], "0")

    @patch("builtins.print")
    def test_preflight_both_files_before_writes_and_preserve_matching_design(self, _):
        self.out.mkdir()
        existing = self.out / "fixedAll23.json"
        existing.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Refusing"):
            main(self.args)
        self.assertFalse((self.out / "fixedAll01.json").exists())
        self.assertEqual(existing.read_bytes(), b"{}")
        same = encode(plans(self.design, self.source.as_posix())[existing.name])
        existing.write_bytes(same)
        main(self.args)
        main(self.args)
        self.assertEqual(existing.read_bytes(), same)

    def test_bad_matrix_and_unusable_arrival_sources(self):
        with self.assertRaisesRegex(ValueError, "21301"):
            plans(dict(self.design, url="http://127.0.0.1:21323"), self.source)
        with self.assertRaisesRegex(ValueError, "Missing or empty"):
            plans(self.design, self.root / "absent.jsonl")
        self.source.write_bytes(encode(dict(read(self.source), planned_arrival_s=.1)))
        with self.assertRaisesRegex(ValueError, "timing mismatch"):
            main(self.args)
        for cfg in (dict(seed=2, rate=30), dict(seed=0, rate=20), dict(seed=0, rate=30, fixed_arrivals="x")):
            self.summary.write_bytes(encode(dict(read(self.summary), config=cfg)))
            with self.assertRaisesRegex(ValueError, "seed-0"):
                main(self.args)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
