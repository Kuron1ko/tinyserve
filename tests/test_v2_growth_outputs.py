from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import encode, token_digest
from scripts.check_v2_fixed_outputs import check_plan
from scripts.export_v2_growth_outputs import collect, main
from scripts.v2_fixed_plans import FIXED_SWITCHES


class GrowthOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        label = "growth02_disjoint2"
        matrix = dict(suites=[dict(name=label, variants=["C", "B"])])
        (self.root / "matrix.json").write_bytes(encode(matrix))
        ids = [3, 5]
        sha = token_digest(ids)
        (self.root / "evaluation.jsonl").write_bytes(encode(
            dict(turns=[dict(input_sha256=sha, prompt_token_ids=ids)])))
        for i, v in enumerate("BC"):
            folder = self.root / label / "s0" / v / "attempt_001"
            folder.mkdir(parents=True)
            cfg = dict(input_staging="prefill", prefill_tiles=1, fused_rms=1, fused_rope=1, decode_tiles=1,
                       attention_backend="triton_split_decode", decode_execution="graph", overlap_schedule=1,
                       block_size=256, max_num_seqs=16, max_model_len=16384, max_batched_tokens=1024)
            (folder / "run.json").write_bytes(encode(dict(status="ok")))
            (folder / "reset.json").write_bytes(encode(dict(config=cfg)))
            tokens = [10+i, 1]
            row = dict(client_id="private-0", turn=0, request_id="r", input_tokens=2, input_sha256=sha,
                       output_token_ids=tokens, output_sha256=token_digest(tokens), planned_arrival_s=.1)
            (folder / "results.jsonl").write_bytes(encode(row))
            events = [dict(kind="cache_lookup", role="P", rid="r", l1_pages=0, l2_pages=0),
                      dict(kind="prefill_step", rid="r", start_s=.2, start=0, tokens=2)]
            (folder / "events.jsonl").write_bytes(b"\n".join(map(encode, events)))
        self.audit = dict(plan_sha256=dict(disjoint2="sha"), groups=dict(
            disjoint2=dict(runs=dict(growth02=dict(output_mismatches=1))),
            all=dict(totals=dict(B=dict(requests=3)), greedy_matches=2)))

    def test_version_order_and_private_export(self):
        with patch("scripts.export_v2_growth_outputs.report", return_value=self.audit) as report:
            plan = collect([self.root], self.root, decode_tiles=True)
            report.assert_called_once_with([self.root], self.root, decode_tiles=True, decode_qkv=False,
                                           p_send_done_queue_size=None)
            with self.assertRaisesRegex(ValueError, "decode_qkv"):
                collect([self.root], self.root, decode_tiles=True, decode_qkv=True)
        self.assertEqual(plan["switch"], "growth_preemption")
        self.assertNotIn(plan["switch"], FIXED_SWITCHES)
        for arm, token in (("off", 10), ("on", 11)):
            case = plan["cases"]["growth02_disjoint2/0/"+arm]
            self.assertEqual(case["expected_sha256"], token_digest([token]))
            self.assertEqual(case["decode_tiles"], 1)
        for k in (b"private", b"token_ids", b"request_id", b'"expected"'):
            self.assertNotIn(k, encode(plan))
        with self.assertRaisesRegex(ValueError, "switch"):
            check_plan(dict(plan, switch="unknown"))

    def test_reject_wrong_kernel_and_missing_mismatches(self):
        with patch("scripts.export_v2_growth_outputs.report", return_value=self.audit):
            with self.assertRaisesRegex(ValueError, "decode_tiles"):
                collect([self.root], self.root)
            self.audit["groups"]["disjoint2"]["runs"]["growth02"]["output_mismatches"] = 2
            with self.assertRaisesRegex(ValueError, "per-round"):
                collect([self.root], self.root, decode_tiles=True)

    def test_receipt_capacity_reaches_growth_audit(self):
        with patch("scripts.export_v2_growth_outputs.report", side_effect=ValueError("audit rejected")) as report:
            with self.assertRaisesRegex(ValueError, "audit rejected"):
                main(["01", "23", "--decode-tiles", "--decode-qkv", "--p-send-done-queue-size", "32",
                      "--frozen", str(self.root), "--output", "unused.json"])
            report.assert_called_once_with([Path("01"), Path("23")], self.root, decode_tiles=True, decode_qkv=True,
                                           p_send_done_queue_size=32)


if __name__ == "__main__":
    unittest.main()
