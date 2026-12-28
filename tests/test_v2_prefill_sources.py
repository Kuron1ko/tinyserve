import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.check_v2_fixed_outputs import MODE
from scripts.refine_v2_prefill_sources import PAGE, direct_owners, producers, resolve


def req(rid, action, page=7, generation=1):
    return dict(kind="cache_ref", role="D", rid=rid, action=action, page=page, version=generation)


def grant(rid, n=0):
    return dict(kind="reserve_decision", role="D", rid=rid, layer="gpu",
                locked_pages=n, matched=n*PAGE)


class OriginTests(unittest.TestCase):
    @patch("scripts.refine_v2_prefill_sources.adjacent")
    @patch("scripts.refine_v2_prefill_sources.refine", side_effect=lambda p, c: dict(c, writer=p.parents[0].name))
    def test_adjacent_version_uses_pair_label_even_when_order_reversed(self, mock_refine, export):
        with TemporaryDirectory() as temp:
            roots = {"adjacent": [Path(temp)/"01", Path(temp)/"23"]}
            cases = {}
            for version, side in (("B", "on"), ("B0", "off")):
                folder = roots["adjacent"][1]/"fixed09"/"s0"/version/"attempt_001"
                folder.mkdir(parents=True)
                (folder/"reset.json").write_text(json.dumps(dict(config=dict(variant=version))))
                cases["fixed09/B0-B/0/"+side] = dict(turns=[dict(digest="x")], decode=[], expected_sha256=side)
            common = dict(mode=MODE, plan_sha256="plan", switch="fixed_versions")
            plan = dict(common, cases=cases)
            report = dict(common, shapes=2, reproduced=0, unreproduced=list(cases))
            export.return_value = plan
            src = Path(temp)/"source"
            result = resolve(plan, report, roots, source=src)["cases"]
            self.assertEqual([result[k]["writer"] for k in cases], ["B", "B0"])
            export.assert_called_once_with(roots["adjacent"], src)
            with self.assertRaisesRegex(ValueError, "adjacent roots"):
                resolve(plan, report, roots)
            export.return_value = dict(plan, cases={})
            with self.assertRaisesRegex(ValueError, "adjacent roots"):
                resolve(plan, report, roots, source=src)
            self.assertEqual(mock_refine.call_count, 2)

    @patch("scripts.refine_v2_prefill_sources.refine", side_effect=lambda p, c: dict(c, refined=True))
    def test_two_unresolved_arms_do_not_overwrite_one_another(self, mock_refine):
        with TemporaryDirectory() as temp:
            roots, cases = {}, {}
            for side in ("off", "on"):
                roots[side] = [Path(temp)/side]
                folder = roots[side][0]/"fixed09/s0/C/attempt_001"
                folder.mkdir(parents=True)
                cfg = dict(variant="C", p_send_done_queue_size=32)
                if side == "on":
                    cfg.update(p_send_done_batch=32)
                (folder/"reset.json").write_text(json.dumps(dict(config=cfg)))
                cases["fixed09/C/0/"+side] = dict(turns=[dict(digest="x")], decode=[], expected_sha256=side)
            common = dict(mode=MODE, plan_sha256="plan", switch="p_send_done_batch")
            plan = dict(common, cases=cases)
            report = dict(common, shapes=2, reproduced=0, unreproduced=list(cases))
            result = resolve(plan, report, roots)
            self.assertEqual(mock_refine.call_count, 2)
            self.assertTrue(all(c["refined"] for c in result["cases"].values()))
            self.assertFalse(any("refined" in c for c in cases.values()))
            with self.assertRaisesRegex(ValueError, "arm"):
                resolve(plan, report, dict(off=roots["on"], on=roots["off"]))
            with self.assertRaisesRegex(ValueError, "matching"):
                resolve(plan, dict(report, reproduced=1), roots)

    def test_failed_attempt_and_reused_physical_page(self):
        events = [req("a", "allocate"), grant("a"), req("r", "hit"), req("r", "release"),
                  req("a", "release"), req("b", "allocate", generation=2), grant("b"),
                  req("r", "hit", generation=2), grant("r", 1)]
        self.assertEqual(direct_owners(events, "r", 1), ["b"])

    def test_direct_only(self):
        events = [req("a", "allocate"), grant("a"), req("r", "hit"), grant("r", 1)]
        with self.assertRaises(ValueError):
            direct_owners(events, "r", 2)
        events[1]["layer"] = "cpu"
        with self.assertRaises(ValueError):
            direct_owners(events, "r", 1)
        with self.assertRaises(ValueError):
            direct_owners([dict(role="D", kind="preempt_plan")] + events, "r", 1)

    def test_d_sender_can_reuse_another_writer(self):
        steps = [(1, "a", 0, PAGE, [], [(7, 1)]),
                 (1, "b", 0, PAGE, [], [(8, 1)]),
                 (2, "p", PAGE, 3, [(8, 1)], [(7, 2)]),
                 (3, "t", PAGE, 1, [(7, 1)], [(9, 1)])]
        records = {rid: dict(input_sha256=rid, input_tokens=start+n) for _, rid, start, n, _, _ in steps}
        turns, decode = producers(steps, records, "t", ["p"])
        self.assertEqual([r["digest"] for r in turns], ["b", "a", "t"])
        self.assertEqual(turns[-1]["source_turns"], [1])
        self.assertEqual(decode, [[0, 0]])
        self.assertEqual(turns[0]["batches"][0][0], [False, 0, PAGE, PAGE])
        with self.assertRaises(ValueError):
            producers(steps, records, "t", ["p", "a"])
