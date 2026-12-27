from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import encode, token_digest
from scripts.prepare_v2_rope_rows import collect, main, summarize
from scripts.run_v2_matrix import jobs, read
from scripts.v2_plans import optimization_plans, plans
from tests.test_v2_recency_report import write_round
from tests.test_v2_trials import make_matrix


class RopeRowsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def pair(self, seed, different=True):
        paths = [self.root / f"s{seed}{arm}" for arm in ("off", "on")]
        for mode, path in enumerate(paths):
            settings = dict(fused_rope=mode, input_staging="prefill", attention_backend="triton_split_decode",
                            decode_execution="graph", overlap_schedule=1, block_size=256,
                            max_num_seqs=16, max_model_len=16384, max_batched_tokens=1024)
            p = make_matrix(path, [("gpu", seed, 0)], length=257, service=settings,
                            devices="2,3" if seed else "0,1")
            matrix = path / "matrix.json"
            matrix.write_bytes(encode(dict(read(matrix), fused_rope=mode)))
            row = p / "results.jsonl"
            tokens = [1, 2 + (mode if different else 0)]
            row.write_bytes(encode(dict(read(row), turn=0, input_tokens=257, output_token_ids=tokens,
                                        output_sha256=token_digest(tokens))))
            events = [dict(kind="cache_lookup", rid="r", role=role, l1_pages=int(role == "D"), l2_pages=0)
                      for role in ("P", "D")]
            events.extend([dict(kind="prefill_step", rid="r", start_s=1, start=0, tokens=257),
                           dict(kind="decode_batch", rid=None, rids=["r"], lookahead=False)])
            with (p / "events.jsonl").open("ab") as f:
                for event in events:
                    f.write(b"\n" + encode(event))
        return paths

    def test_export_all_divergences_separates_observed_tokens(self):
        shape, expected = self.root / "shapes.json", self.root / "expected.json"
        with patch("builtins.print"):
            main([*map(str, self.pair(0)), "--also-pair", *map(str, self.pair(3)),
                  "--export-plan", str(shape), "--export-expected", str(expected)])
        entries = read(shape)
        self.assertEqual(set(entries), {f"C/s{s}/client-0/{arm}" for s in (0, 3) for arm in ("off", "on")})
        self.assertEqual(entries.keys(), read(expected).keys())
        for name, case in entries.items():
            self.assertNotIn("expected", case)
            self.assertEqual(case["substituted_d_pages"], 1)
            self.assertEqual(case["decode"], [[[True, 257, None]]])
            self.assertEqual(read(expected)[name], [1, 2 if name.endswith("/off") else 3])

    def test_skip_identical_outputs_and_reject_reversed_toggle(self):
        pair = self.pair(0, different=False)
        self.assertEqual(collect([pair]), {})
        with self.assertRaisesRegex(ValueError, "off/on"):
            collect([pair[::-1]])

    def test_lru_triplet_exports_only_d_and_checks_fused_output_for_both_arms(self):
        matrix = optimization_plans({}, plans("model", Path("frozen"), "slo")["limited"])["lru01"]
        (self.root / "matrix.json").write_bytes(encode(matrix))
        server = self.root / "servers" / "1"
        server.mkdir(parents=True)
        (server / "command.json").write_bytes(encode(dict(devices="0,1")))
        settings = dict(fused_rope=1, attention_backend="triton_split_decode", decode_execution="graph",
                        block_size=256, max_num_seqs=16, max_model_len=16384, max_batched_tokens=1024)
        for job in jobs(matrix):
            folder = write_round(self.root, job, extra=settings)
            if job["seed"] != 2 or job["variant"] != "D":
                continue
            path = folder / "results.jsonl"
            path.write_bytes(encode(dict(read(path), turn=0, input_tokens=256)))
            events = [dict(kind="cache_lookup", rid="r", role=role, l1_pages=int(role == "D"), l2_pages=0)
                      for role in ("P", "D")]
            events += [dict(kind="prefill_step", rid="r", start_s=1, start=0, tokens=256),
                       dict(kind="decode_batch", rid=None, rids=["r"], lookahead=False)]
            with (folder / "events.jsonl").open("ab") as f:
                for event in events:
                    f.write(b"\n" + encode(event))
        shapes, expected = self.root / "shapes.json", self.root / "expected.json"
        with patch("builtins.print"):
            main([str(self.root), "--l2-lru", "--export-plan", str(shapes), "--export-expected", str(expected)])
        labels = ["l2_lru/D/s2/client-0/lru_off/on", "l2_lru/D/s2/client-0/lru_on/on"]
        self.assertEqual(set(read(shapes)), set(labels))
        tokens = read(expected)
        self.assertEqual([tokens[k] for k in labels], [[1, 2], [1, 3]])
        # An incorrect operator result must not substitute for either observed arm.
        cases = {name: dict(off=dict(tokens=[9]), on=dict(tokens=tokens[name]), substituted_d_pages=1)
                 for name in labels}
        stats = summarize(dict(cases=cases), tokens)
        self.assertEqual(stats["mode"], "l2_lru")
        self.assertEqual(stats["operator_mismatches"], labels)
        self.assertEqual(stats["unreproduced"], [])
        with self.assertRaisesRegex(ValueError, "mode"):
            summarize(dict(cases=cases, mode="fused_rope"))
        with self.assertRaisesRegex(ValueError, "fused RoPE"):
            summarize(dict(cases={labels[0][:-2]+"off": cases[labels[0]]}))

    def test_reject_different_effective_kernel(self):
        pair = self.pair(0)
        matrix = pair[1] / "matrix.json"
        matrix.write_bytes(encode(dict(read(matrix), fused_rope=0)))
        with self.assertRaisesRegex(ValueError, "fused_rope"):
            collect([pair])

    def test_report_distinguishes_observed_reproduction_from_operator_match(self):
        off = dict(tokens=[1, 2], logits="x", p_kv="a", d_kv="b")
        results = dict(cases={"case/off": dict(off=off, on=off, substituted_d_pages=1),
                              "case/on": dict(off=off, on=dict(off, d_kv="c"), substituted_d_pages=0)})
        expected = {"case/off": [1, 3], "case/on": [1, 2]}
        report = summarize(results, expected)
        self.assertEqual(report["operator_mismatches"], ["case/on"])
        self.assertEqual(report["unreproduced"], ["case/off"])
        self.assertEqual(report["substituted"], 1)
        with self.assertRaisesRegex(ValueError, "Missing cases"):
            summarize(results, {})


if __name__ == "__main__":
    unittest.main()
