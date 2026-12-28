import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.analyze_v2_reserve_race import allocation, analyze, build, grouped, pairs, race


def d_events(layer, at, ready=1.0):
    def state(t, value):
        return dict(time=t, kind="state", state=value)

    staged = layer == "cpu"
    events = [state(.2, "wait_reserve"),
              dict(time=.3 if staged else at+.01, kind="reserve_decision", x=4, layer=layer,
                   locked_pages=1, restored_pages=1, free_pages=12, headroom_tokens=256),
              dict(time=at, kind="occupancy", reason="promotion" if staged else "reserve", delta=3),
              state(at+.1, "commit"), state(at+.5, "done")]
    if staged:
        events.extend([state(ready, "wait_promote"), state(at+.05, "promoted")])
    return events


def replay(late):
    rows, events = [], []
    for i in (2, 3, 18, 78, 83, 84):
        rid = str(i)
        at = (3.0 if late else 1.1) if i == 3 else 1.4
        rows.append(dict(index=i, request_id=rid, client_id=rid, session_id=str({2: 3, 84: 83}.get(i, i)),
                         prompt_tokens=1024, ok=True, token_times_s=[at+.2], ttft_ms=1000*(at+.2)))
        for e in d_events("cpu" if i == 3 else "gpu", at):
            events.append(dict(e, role="D", rid=rid))
        for t, role, kind, fields in [
                (0., "global", "request", dict(client_id=rid, block_size=256)),
                (.1, "P", "cache_lookup", dict(levels=[1])),
                (.12, "P", "state", dict(state="prefilling")),
                (.6, "P", "prefill_step", {}),
                (at+.15, "D", "token", dict(index=0))]:
            events.append(dict(kind=kind, role=role, rid=rid, time=t, **fields))
    return analyze(rows, sorted(events, key=lambda e: e["time"]),
                   dict(block_size=256, pending_kv_bytes=256, resume_kv_bytes=128))


class ReserveRaceTests(unittest.TestCase):
    def test_gpu_order_cpu_grants_and_partial_overlap(self):
        def alloc(layer, at, ready=1.):
            return allocation(d_events(layer, at, ready), dict(prompt_tokens=1024), 256)

        a = alloc("cpu", 2.4)
        b = alloc("gpu", .8)
        self.assertLess(a["grant_s"], b["grant_s"])
        self.assertEqual(a["target_pages"], 5)
        self.assertEqual(a["new_pages"], 3)
        result = race(a, b)
        self.assertEqual(result["first"], "78")
        self.assertAlmostEqual(result["wait3_during78_ms"], 300.)
        self.assertAlmostEqual(result["wait3_minus_ready78_ms"], 200.)
        self.assertEqual(race(b, a)["first"], "3")
        self.assertIsNone(race(b, a)["wait3_minus_ready78_ms"])
        self.assertEqual(race(b, b)["first"], "tie")
        both = race(a, alloc("cpu", 1.8, .9))
        self.assertEqual(both["path"], "cpu/cpu")
        self.assertAlmostEqual(both["wait3_minus_ready78_ms"], 100.)

    def test_inconsistent_timeline_and_pages(self):
        row = dict(prompt_tokens=1024)
        events = d_events("cpu", .9)
        with self.assertRaisesRegex(ValueError, "chronology"):
            allocation(events, row, 256)
        events = d_events("gpu", .9)
        with self.assertRaisesRegex(ValueError, "counts"):
            allocation(events, dict(prompt_tokens=2048), 256)
        with self.assertRaisesRegex(ValueError, "occupancy"):
            allocation([dict(e, delta=4) for e in events], row, 256)
        events[1]["restored_pages"] = 4
        result = allocation([e for e in events if e["kind"] != "occupancy"], row, 256)
        self.assertEqual(result["allocated_s"], result["grant_s"])

    def test_session_sums_order_reversal_and_request_overlaps(self):
        early, late = replay(False), replay(True)
        stats = grouped({"a": dict(C=early, D=late), "b": dict(C=late, D=early)})
        self.assertEqual(set(stats["by_order"]), {"3->78", "78->3"})
        self.assertEqual(stats["all"]["variants"]["D"]["wait3_gt_1s"], 1)
        self.assertAlmostEqual(stats["all"]["delta"]["four_ms"]["mean"], 0.)
        self.assertAlmostEqual(stats["by_order"]["3->78"]["delta"]["focus_sessions_ms"]["mean"], 1900.)
        self.assertAlmostEqual(late["sessions_ms"]["3"], 4800.)
        self.assertAlmostEqual(late["requests"][18]["reserve_during_wait3_ms"], 410.)

    def test_matrix_pair_and_source_checks(self):
        a, b, c = map(Path, ("foo01", "foo23", "bar23"))
        self.assertEqual(pairs([a, b]), {"foo": (a, b)})
        for bad in ([], [a], [a, c], [a, b, a, b], [b, a], [a, Path("other/foo23")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pairs(bad)
        with patch("scripts.analyze_v2_reserve_race.fixed", return_value=dict(source_plan_sha256="other")):
            with self.assertRaisesRegex(ValueError, "fixed visit plan"):
                build([a, b], Path("source"))


if __name__ == "__main__":
    unittest.main()
