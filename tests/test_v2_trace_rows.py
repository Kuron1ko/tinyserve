import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_v2_trace_rows import export_plan, headroom_cases, trace, validate


class TraceRowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.write("results", [dict(request_id=r, client_id=f"{session}-{i}", turn=i,
                                    input_tokens=n, input_sha256=r, output_token_ids=[1, 2, 3])
                               for r, session, i, n in (("old", "x", 0, 259),
                                                        ("target", "x", 1, 275),
                                                        ("peer", "y", 0, 30))])
        self.events = [
            dict(kind="cache_lookup", role="P", rid="old", l1_pages=0, l2_pages=0),
            dict(kind="prefill_step", start_s=1, rid="old", start=0, tokens=259),
            dict(kind="cache_lookup", role="P", rid="target", l1_pages=0, l2_pages=1),
            dict(kind="cache_lookup", role="D", rid="target", l1_pages=0, l2_pages=0),
            dict(kind="prefill_step", start_s=2, rid="peer", start=0, tokens=30),
            dict(kind="prefill_step", start_s=2, rid="target", start=256, tokens=19),
            dict(kind="decode_batch", rid=None, rids=["peer"], lookahead=False),
            dict(kind="decode_batch", rid=None, rids=["peer", "target"], lookahead=True),
            dict(kind="decode_batch", rid=None, rids=["target"], lookahead=True),
        ]
        self.inputs = {"old": [1] * 259, "target": [1] * 256 + [2] * 19}

    def write(self, name, rows):
        (self.root / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))

    def load(self):
        self.write("events", self.events)
        return trace(self.root, "x", 1, 2)

    def test_p_row_order_and_decode_predecessors(self):
        plan = self.load()
        validate(plan, self.inputs)
        self.assertEqual(plan["turns"][1]["batches"], [[(False, 0, 30, 30), (True, 256, 19, 275)]])
        self.assertEqual(plan["decode"], [[(False, 31, 0), (True, 275, None)], [(True, 276, 1)]])

    def test_reject_unknown_history_or_missing_dependent_row(self):
        self.inputs["target"][0] = 3
        with self.assertRaisesRegex(ValueError, "Cached pages"):
            validate(self.load(), self.inputs)
        self.events[3]["l1_pages"] = 1
        with self.assertRaisesRegex(ValueError, "complete transfer"):
            self.load()

    def test_shape_only_export_can_be_validated_without_outputs(self):
        path = self.root / "shape.json"
        export_plan(path, {"probe": self.load()})
        plan = json.loads(path.read_bytes())["probe"]
        self.assertEqual(set(plan), {"turns", "decode"})
        self.assertTrue(all(set(t) == {"batches", "cached", "digest"} for t in plan["turns"]))
        validate(plan, self.inputs)

    def test_first_turn_requires_matching_external_page_generation(self):
        self.events[2].update(l1_pages=1, l2_pages=0)
        self.events[0:0] = [
            dict(kind="cache_ref", role="P", rid="old", page=3, version=2, action="allocate"),
            dict(kind="cache_ref", role="P", rid="target", page=3, version=2, action="hit"),
        ]
        rows = [json.loads(x) for x in (self.root / "results.jsonl").read_text().splitlines()]
        rows[1].update(client_id="other-0", turn=0)
        self.write("results", rows)
        self.write("events", self.events)
        case = trace(self.root, "other", 0, 0, shared_source=True)
        self.assertEqual([t["digest"] for t in case["turns"]], ["old", "target"])
        validate(case, self.inputs)
        self.events[1]["version"] = 3
        self.write("events", self.events)
        with self.assertRaisesRegex(ValueError, "physical prefix source"):
            trace(self.root, "other", 0, 0, shared_source=True)

    def test_headroom_pair_stops_at_first_different_token(self):
        original = self.root
        rows = [json.loads(x) for x in (original / "results.jsonl").read_text().splitlines()]
        for i, row in enumerate(rows):
            row.update(index=i, request_sha256=row["request_id"], ok=True)
        for arm in ("off", "on"):
            self.root = original / ("cap0" + arm) / "s0" / "C" / "attempt_001"
            self.root.mkdir(parents=True)
            rows[1]["output_token_ids"] = [1, 2, 3] if arm == "off" else [1, 8, 9]
            self.write("results", rows)
            self.write("events", self.events)
        cases = headroom_cases([original])
        self.assertEqual(set(cases), {"x-1/cap0off/C", "x-1/cap0on/C"})
        self.assertEqual(cases["x-1/cap0on/C"]["expected"], [1, 8])
        self.assertEqual(len(cases["x-1/cap0on/C"]["decode"]), 1)
        rows[1]["input_sha256"] = "another prompt"
        self.write("results", rows)
        with self.assertRaisesRegex(ValueError, "Incompatible headroom"):
            headroom_cases([original])
