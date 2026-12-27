import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pd.agentic import token_digest
from scripts import check_v2_decode_samples as samples


def lines(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class DecodeSampleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.roots = self.path / "left", self.path / "right"
        self.picks = [(3, "B0", 42), (7, "D", 5)]
        self.cfg = dict(input_staging="prefill", attention_backend="triton_split_decode",
                        decode_execution="graph", overlap_schedule=1, block_size=256,
                        max_num_seqs=16, max_model_len=16384, max_batched_tokens=1024,
                        fused_rope=1, fused_rms=1, prefill_tiles=1)
        self.client = dict(session_id="user", client_id="user-0", request_id="a", turn=0,
                           prompt_tokens=3, input_tokens=3, input_sha256=token_digest([1, 2, 3]),
                           requested_output_tokens=3, output_token_ids=[4, 5, 6],
                           output_sha256=token_digest([4, 5, 6]), ok=True)
        self.events = [dict(kind="cache_lookup", rid="a", role=role, l1_pages=0, l2_pages=0)
                       for role in ("P", "D")]
        self.events.append(dict(kind="prefill_step", rid="a", start_s=1, start=0, tokens=3))
        self.events.extend(dict(kind="decode_batch", rid=None, rids=["a"], batch_id=i+1,
                                lookahead=bool(i), future_rows=i) for i in range(2))
        for root, (rnd, variant, index) in zip(self.roots, self.picks):
            suite = f"fixed{rnd:02d}"
            folder = root / suite / "s0" / variant / "attempt_002"
            folder.mkdir(parents=True)
            samples.save(root / "matrix.json", dict(suites=[dict(name=suite)], fixed_arrivals="source"))
            samples.save(folder / "run.json", dict(suite=suite, seed=0, variant=variant, status="ok",
                                                  failed=0, plan_sha256="a"*64))
            samples.save(folder / "reset.json", dict(config=dict(self.cfg, variant=variant)))
            lines(folder / "results.jsonl", dict(self.client, index=index))
            lines(folder / "events.jsonl", *self.events)
        self.last = folder

    def test_cli_two_renamed_roots_and_repeated_selection(self):
        out = self.path / "plan.json"
        samples.main(["--roots", *map(str, reversed(self.roots)), "--sample", "7:D:5",
                      "--sample", "03:B0:42", "--export-plan", str(out)])
        plan = samples.read(out)
        samples.check_plan(plan)
        self.assertEqual(list(plan["cases"]), ["fixed07/D/index5", "fixed03/B0/index42"])
        for case in plan["cases"].values():
            self.assertEqual(case["decode_tiles"], 0)
            self.assertEqual(case["expected_sha256"], self.client["output_sha256"])
            self.assertEqual(case["decode"], [[[True, 3, None]], [[True, 4, 0]]])
            samples.rows.validate(case, {self.client["input_sha256"]: [1, 2, 3]})

    def test_defaults_and_invalid_selection(self):
        self.assertEqual(len(set(samples.PICKS)), 8)
        for text in ("0:D:5", "1:bad:0", "1:B:-1", "2:4"):
            with self.assertRaises(ValueError):
                samples.sample(text)
        for picks in ([], self.picks * 2, [(1, "D", 0)], [(7, "D", 7)]):
            with self.assertRaises(ValueError):
                samples.export(self.roots, picks)

    def test_qkv_export_checks_source_config_and_preserves_tiles(self):
        matrix = self.roots[-1] / "matrix.json"
        samples.save(matrix, dict(samples.read(matrix), decode_qkv=1, decode_tiles=1))
        with self.assertRaisesRegex(ValueError, "configuration"):
            samples.export(self.roots, self.picks[-1:], "decode_qkv")
        samples.save(self.last / "reset.json", dict(config=dict(self.cfg, variant="D", decode_tiles=1, decode_qkv=1)))
        plan = samples.export(self.roots, self.picks[-1:], "decode_qkv")
        self.assertEqual(plan["switch"], "decode_qkv")
        self.assertEqual(samples.decode_mode(plan["cases"]["fixed07/D/index5"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "Mixed"):
            samples.export(self.roots, self.picks, "decode_qkv")

    def test_reject_stale_digest_duplicate_or_incomplete_row(self):
        row = dict(self.client, index=5)
        for rows in ([dict(row, output_sha256="a"*64)], [row, row], [dict(row, requested_output_tokens=4)]):
            lines(self.last / "results.jsonl", *rows)
            with self.assertRaises(ValueError):
                samples.export(self.roots, self.picks)

    def test_no_resident_substitution_or_short_trace(self):
        for events in (self.events[:-1], [self.events[0], dict(self.events[1], l2_pages=1), *self.events[2:]]):
            lines(self.last / "events.jsonl", *events)
            with self.assertRaisesRegex(ValueError, "complete transfer"):
                samples.export(self.roots, self.picks)

    def test_reject_mixed_plans_and_wrong_mode(self):
        path = self.last / "run.json"
        samples.save(path, dict(samples.read(path), plan_sha256="b"*64))
        with self.assertRaisesRegex(ValueError, "same plan"):
            samples.export(self.roots, self.picks)
        samples.save(self.last / "reset.json", dict(config=dict(self.cfg, variant="D", prefill_tiles=0)))
        with self.assertRaisesRegex(ValueError, "configuration"):
            samples.export(self.roots, self.picks[-1:])

    def test_replay_rejects_bad_plan_or_failed_comparison(self):
        plan = samples.export(self.roots, self.picks)
        with self.assertRaises(ValueError):
            samples.check_plan(dict(plan, kind="paired"))
        case = plan["cases"]["fixed07/D/index5"]
        for change in (dict(decode_tiles=1), dict(decode_tiles=True), dict(decode_qkv=False), dict(substituted_d_pages=1),
                       dict(decode=case["decode"][:1])):
            with patch.dict(case, change), self.assertRaises(ValueError):
                samples.check_plan(plan)
        path, out = self.path / "samples.json", self.path / "report.json"
        samples.save(path, plan)
        for matching, reproduced in ((2, 1), (1, 2)):
            report = dict(shapes=2, matching_shapes=matching, reproduced=reproduced)
            with patch.object(samples, "verify", return_value=report), patch("builtins.print"):
                with self.assertRaises(SystemExit) as exit_info:
                    samples.main(["--plan", str(path), "--output", str(out)])
                self.assertEqual(exit_info.exception.code, 1)
                self.assertEqual(samples.read(out), report)
