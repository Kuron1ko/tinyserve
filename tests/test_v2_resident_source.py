import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.check_v2_trace_rows import export_plan, validate
from scripts.refine_v2_resident import publisher, refine


def lookup(role, rid):
    return dict(kind="cache_lookup", role=role, rid=rid, l1_pages=1, l2_pages=0, keys=["same"])


def ref(role, rid, action):
    return dict(kind="cache_ref", role=role, rid=rid, action=action, page=10, version=3)


class ResidentSourceTests(unittest.TestCase):
    def test_scoped_physical_owner(self):
        events = [ref("D", "d", "allocate"), ref("P", "p", "allocate"),
                  lookup("D", "d"), lookup("P", "d"), lookup("P", "p"),
                  dict(kind="reserve_decision", role="D", rid="d", layer="gpu", locked_pages=0),
                  ref("D", "r", "hit"), ref("P", "r", "hit"), lookup("D", "r"), lookup("P", "r")]
        self.assertEqual(publisher(events, "r", 0), ("p", "d"))
        for idx, changes in ((0, dict(version=2)), (9, dict(l1_pages=0, l2_pages=1)),
                             (5, dict(layer="cpu")), (5, dict(locked_pages=1)), (3, dict(keys=["other"]))):
            bad = events[:]
            bad[idx] = dict(events[idx], **changes)
            with self.assertRaises(ValueError):
                publisher(bad, "r", 0)

    def test_d_and_p_hit_different_publishers_across_turns(self):
        case = dict(turns=[dict(digest="first", cached=0),
                           dict(digest="earlier", cached=256, source_turns=[0]),
                           dict(digest="target", cached=768)])
        records = [dict(request_id=name, input_sha256=name, turn=0, input_tokens=1024,
                        client_id=name+"-0") for name in ("target", "first", "other")]
        with patch("scripts.refine_v2_resident.read_rows", side_effect=[records, []]), \
                patch("scripts.refine_v2_resident.publisher", return_value=("first", "other", ["first", "first"])), \
                patch("scripts.refine_v2_resident.rows.trace", return_value=dict(
                    turns=[dict(digest="other", cached=0)])):
            plan = refine(Path("."), case, 0)
        self.assertEqual(plan["turns"][-1]["source_turns"], [1, 1, 2])
        self.assertEqual(plan["turns"][2]["source_turns"], [1])
        self.assertEqual(plan["decode_sources"], [[0, 0]])
        self.assertNotIn("source_turns", case["turns"][-1])

    def test_decode_only_page_proof(self):
        turns = [dict(digest=k, cached=0, batches=[[[True, 0, 257, 257]]]) for k in ("a", "b")]
        case = dict(turns=turns, decode_sources=[[0, 0]], decode=[[[True, 257, None]]],
                    substituted_d_pages=1)
        inputs = dict(a=[7]*256+[9], b=[7]*257)
        validate(case, inputs)
        for src in ([[0, 1]], [[0, -1]], [[0, 0], [0, 0]], [[1, 0]]):
            with self.assertRaises(ValueError):
                validate(dict(case, decode_sources=src), inputs)
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate(case, dict(inputs, a=[8]*257))
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/"plan.json"
            export_plan(f, {"row": case})
            self.assertEqual(json.loads(f.read_bytes())["row"], case)
