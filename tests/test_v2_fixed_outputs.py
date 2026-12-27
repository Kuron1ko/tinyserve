import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import encode, token_digest
from scripts.check_v2_fixed_outputs import MODE, check_plan, mismatches, verify


class FixedOutputTests(unittest.TestCase):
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
