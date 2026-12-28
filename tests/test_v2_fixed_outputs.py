import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pd.agentic import encode, token_digest
from scripts.check_v2_fixed_outputs import MODE, adjacent, capture_modes, check_plan, mismatches, verify


class FixedOutputTests(unittest.TestCase):
    def test_adjacent_pairs_follow_version_order_and_require_complete_coverage(self):
        report = dict(plan_sha256="plan", rounds={"r": {"root": "p"}},
                      pairs={"C->D": {"mismatches": {"r": ["row"]}},
                             "B->C": {"mismatches": {"r": []}}})
        pair = {k: dict(turns=[dict(digest="input")], decode=[[]], decode_qkv=1,
                        expected_sha256=k) for k in ("off", "on")}
        with patch("scripts.check_v2_fixed_outputs.fixed", return_value=report), \
             patch("scripts.check_v2_fixed_outputs.next_attempt", side_effect=lambda p, _: (p, True)), \
             patch("scripts.check_v2_fixed_outputs.mismatches", return_value=[pair]) as trace:
            plan = adjacent([], None)
            check_plan(plan)
            pair["on"]["prefill_history_mask"] = 1
            with self.assertRaisesRegex(ValueError, "prefill_history_mask"):
                check_plan(plan)
            check_plan(dict(plan, switch="prefill_history_mask"))
            pair["on"]["prefill_history_mask"] = 0
            self.assertEqual(plan["plan_sha256"], "plan")
            self.assertEqual(set(plan["cases"]), {"r/C-D/0/off", "r/C-D/0/on"})
            trace.assert_called_once_with([Path("p/r/s0/C"), Path("p/r/s0/D")])
            trace.return_value = []
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                adjacent([], None)
            pair["on"]["decode_qkv"] = 0
            with self.assertRaisesRegex(ValueError, "decode_qkv"):
                check_plan(plan)

    def test_qkv_switch_keeps_tiles_and_capture_storage(self):
        runner = SimpleNamespace(cfg=SimpleNamespace(decode_qkv=True, decode_tiles=False))
        def capture():
            runner.graphs[2] = (runner.cfg.decode_tiles, runner.cfg.decode_qkv)

        runner.capture_cuda_graphs = capture
        cases = {f"row/{k}": dict(turns=[dict(digest="input")], decode=[[]],
                                  expected_sha256=k, decode_qkv=i, decode_tiles=1)
                 for i, k in enumerate(("off", "on"))}
        plan = dict(mode=MODE, switch="decode_qkv", cases=cases)
        check_plan(plan)
        graphs = capture_modes(runner, cases)
        self.assertEqual(graphs, {(1, 0): {2: (True, False)}, (1, 1): {2: (True, True)}})
        self.assertFalse(runner.cfg.decode_qkv or runner.cfg.decode_tiles)
        for change in (dict(decode_tiles=0), dict(decode_qkv=True), dict(decode_qkv=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_plan(dict(plan, cases={**cases, "row/on": dict(cases["row/on"], **change)}))

    def test_export_through_first_divergence(self):
        with TemporaryDirectory() as tmp:
            sides = [Path(tmp) / arm for arm in ("off", "on")]
            cfg = dict(prefill_tiles=1, fused_rope=1, fused_rms=1, input_staging="prefill",
                       attention_backend="triton_split_decode", decode_execution="graph", overlap_schedule=1,
                       block_size=256, max_num_seqs=16, max_model_len=16384, max_batched_tokens=1024)
            for i, folder in enumerate(sides):
                folder.mkdir()
                ids = [10, 11+i, 20]
                row = dict(client_id="private-0", request_id="request-id", turn=0, planned_arrival_s=.1,
                           input_sha256="input", input_tokens=500, output_token_ids=ids, output_sha256=token_digest(ids))
                events = [dict(kind="cache_lookup", role=r, rid=row["request_id"], l1_pages=int(r=="D"), l2_pages=0)
                          for r in ("P", "D")]
                events += [dict(kind="prefill_step", rid=row["request_id"], start_s=.2, start=0, tokens=500),
                           dict(kind="decode_batch", rid=None, rids=[row["request_id"]], lookahead=False)]
                (folder / "reset.json").write_bytes(encode(dict(config=cfg)))
                (folder / "results.jsonl").write_bytes(encode(row))
                (folder / "events.jsonl").write_bytes(b"\n".join(map(encode, events)))
            pair, = mismatches(sides)
            plan = dict(mode=MODE, switch="prefill_history_progress", plan_sha256="plan",
                        cases={"fixed01/B/0/"+k: v for k,v in pair.items()})
            check_plan(plan)
            with self.assertRaisesRegex(ValueError, "decode_tiles"):
                check_plan(dict(plan, switch="decode_tiles"))
            pair["on"]["decode_tiles"] = 1
            check_plan(dict(plan, switch="decode_tiles"))
            with self.assertRaisesRegex(ValueError, "decode_tiles"):
                check_plan(plan)
            pair["on"]["decode_tiles"] = 0
            for i, arm in enumerate(("off", "on")):
                self.assertEqual(pair[arm]["expected_sha256"], token_digest([10,11+i]))
                self.assertEqual(pair[arm]["substituted_d_pages"], 1)
                self.assertEqual(len(pair[arm]["decode"]), 1)
            for field in ("private", "request-id", "token_ids", '"expected":'):
                self.assertNotIn(field, json.dumps(plan))
            pair["on"]["expected_sha256"] = pair["off"]["expected_sha256"]
            with self.assertRaisesRegex(ValueError, "paired"):
                check_plan(plan)
            (folder / "reset.json").write_bytes(encode(dict(config=dict(cfg, prefill_tiles=0))))
            with self.assertRaisesRegex(ValueError, "tiles"):
                list(mismatches(sides))

    def test_no_mismatches_needs_no_gpu(self):
        plan = dict(mode=MODE, switch="reuse_evicted_pages", plan_sha256="plan", cases={})
        self.assertEqual(verify(plan, None, None)["shapes"], 0)
        plan["mode"] = "legacy"
        with self.assertRaisesRegex(ValueError, "mode"):
            check_plan(plan)


if __name__ == "__main__":
    unittest.main()
