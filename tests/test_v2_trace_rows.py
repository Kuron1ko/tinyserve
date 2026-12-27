import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_v2_trace_rows import _decode_inputs, export_plan, headroom_cases, trace, validate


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

    def test_drained_queue_restarts_from_recomputed_token_then_uses_gpu_rows(self):
        self.events.insert(-1, dict(kind="token", role="D", rid="target", index=1, token_id=2))
        self.events[-1].update(batch_id=3, rids=["target", "peer"], lookahead=False, future_rows=0)
        self.events.append(dict(kind="decode_batch", rid=None, batch_id=4, rids=["peer", "target"],
                                lookahead=True, future_rows=2))
        results = [json.loads(x) for x in (self.root / "results.jsonl").read_text().splitlines()]
        results[1]["output_token_ids"].append(4)
        self.write("results", results)
        self.write("events", self.events)
        case = trace(self.root, "x", 1, 3)
        path = self.root / "restart.json"
        export_plan(path, {"probe": case})
        replay = json.loads(path.read_bytes())["probe"]
        validate(replay, self.inputs)
        self.assertEqual(replay["decode_restarts"], [1])
        _, host, gpu = replay["decode"]
        self.assertEqual(host, [[True, 276, None], [False, 32, None]])
        self.assertEqual(gpu, [[False, 33, 1], [True, 277, 0]])
        previous = object()
        self.assertEqual(_decode_inputs(host, 17, previous), ((17, 1), None))
        self.assertEqual(_decode_inputs(gpu, 29, previous), ((-2, -1), previous))
        for bad in ([], [0], [2], [1, 1], [3]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "decode|restart"):
                validate(dict(replay, decode_restarts=bad), self.inputs)
        host[1][2] = 0
        with self.assertRaisesRegex(ValueError, "pending rows"):
            validate(replay, self.inputs)

    def test_reject_unproved_drain_or_incomplete_batch_trace(self):
        self.events[-1].update(batch_id=3, lookahead=False, future_rows=0)
        with self.assertRaisesRegex(ValueError, "published token"):
            self.load()
        self.events.insert(-1, dict(kind="token", role="D", rid="target", index=1, token_id=8))
        with self.assertRaisesRegex(ValueError, "published token"):
            self.load()
        self.events[-2]["token_id"] = 2
        self.events[-1]["future_rows"] = 1
        with self.assertRaisesRegex(ValueError, "future rows"):
            self.load()
        self.events[-1].update(future_rows=0, batch_id=4)
        with self.assertRaisesRegex(ValueError, "decode batch"):
            self.load()
        self.events.insert(-1, dict(kind="decode_batch", rid=None, rids=["peer"], lookahead=False))
        with self.assertRaisesRegex(ValueError, "consecutive target"):
            self.load()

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

    def test_recency_replay_marks_substituted_prefix_and_allows_new_filler(self):
        self.events[3]["l1_pages"] = 1
        self.events[-1]["rids"].append("old")
        self.write("events", self.events)
        case = trace(self.root, "x", 1, 2, substitute_prefix=True)
        self.assertEqual(case["substituted_d_pages"], 1)
        self.assertEqual(case["decode"][-1][-1], (False, 259, None))
        validate(case, self.inputs)
        path = self.root / "shape.json"
        export_plan(path, {"case": case})
        self.assertEqual(json.loads(path.read_bytes())["case"]["substituted_d_pages"], 1)

    def test_first_turn_can_have_two_physical_sources(self):
        ids = ("a", "b", "c")
        self.write("results", [dict(request_id=r, client_id=r+"-0", turn=0, input_tokens=i*256+256,
                                    input_sha256=r, output_token_ids=[55]) for i, r in enumerate(ids)])
        events = []
        for i, r in enumerate(ids):
            for j in range(i+1):
                events.append(dict(kind="cache_ref", role="P", rid=r, page=j, version=1,
                                   action="allocate" if i == j else "hit"))
            events.append(dict(kind="cache_lookup", role="P", rid=r, l1_pages=i, l2_pages=0))
            events.append(dict(kind="prefill_step", start_s=i, rid=r, start=i*256, tokens=256))
        self.write("events", events)
        case = trace(self.root, "c", 0, 0, shared_source=True)
        self.assertEqual([row["digest"] for row in case["turns"]], list(ids))
        validate(case, {r: [1] * (i*256+256) for i, r in enumerate(ids)})
        events[3]["version"] = 2  # The second source no longer inherited the same page.
        self.write("events", events)
        with self.assertRaisesRegex(ValueError, "physical prefix"):
            trace(self.root, "c", 0, 0, shared_source=True)

    def test_concurrent_publishers_can_mix_pages_from_overlapping_suffixes(self):
        # b and c both computed page 1, but only b published it. The target
        # needs b's page 1 and c's page 2, which includes attention to c's page 1.
        events, results, inputs = [], [], {}
        for i, (rid, hits, fresh) in enumerate([
                ("a", [], [1]), ("b", [1], [2]), ("c", [1], [3, 4]), ("d", [1, 2, 4], [5])]):
            length = (len(hits) + len(fresh)) * 256
            inputs[rid] = [1] * length
            results.append(dict(request_id=rid, client_id=rid+"-0", turn=0,
                                input_tokens=length, input_sha256=rid, output_token_ids=[8]))
            for page in hits + fresh:
                events.append(dict(kind="cache_ref", role="P", rid=rid, page=page, version=1,
                                   action="hit" if page in hits else "allocate"))
            events.append(dict(kind="cache_lookup", role="P", rid=rid, l1_pages=len(hits), l2_pages=0))
            events.append(dict(kind="prefill_step", start_s=i, rid=rid, start=len(hits)*256, tokens=len(fresh)*256))
        self.write("results", results)
        self.write("events", events)
        case = trace(self.root, "d", 0, 0, shared_source=True)
        self.assertEqual([t["digest"] for t in case["turns"]], list("abcd"))
        self.assertEqual(case["turns"][-1]["source_turns"], [0, 1, 2])
        validate(case, inputs)
        inputs["c"][300] = 2
        with self.assertRaisesRegex(ValueError, "producer prefix"):
            validate(case, inputs)
        events[-4]["page"] = 3  # same producer, wrong logical position
        self.write("events", events)
        with self.assertRaisesRegex(ValueError, "physical prefix source"):
            trace(self.root, "d", 0, 0, shared_source=True)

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
