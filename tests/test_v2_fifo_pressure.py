import unittest

from scripts.analyze_v2_fifo_pressure import analyze, shared_upper_bound


def fixture():
    events = []
    clients = {}

    def add(kind, rid, t, role="D", **fields):
        events.append(dict(kind=kind, role=role, rid=rid, time=t, **fields))

    def request(rid, arrival, grant, key, target, client_seconds):
        clients[rid] = dict(client_id=rid, token_times_s=[client_seconds])
        add("request", rid, arrival, "global", client_id=rid)
        add("state", rid, arrival, state="wait_reserve")
        add("cache_lookup", rid, grant, keys=[key])
        add("reserve_decision", rid, grant, locked_pages=1, x=target - 1, layer="gpu")
        add("state", rid, grant, state="reserved")
        add("prefill_step", rid, grant + .2, "P")
        add("state", rid, grant + .3, state="commit")

    def pin(rid, t, page, end):
        add("cache_ref", rid, t, page=page, version=1, action="hit")
        add("cache_ref", rid, end, page=page, version=1, action="release")

    # a and b share page 1. Their three distinct pages leave exactly target
    # plus floor until page 2 is released. Equality fails the strict test.
    request("a", 0, .1, "shared", 2, 1)
    request("b", 1, 1.1, "shared", 2, 1)
    pin("a", .05, 1, 5)
    pin("a", .05, 2, 5)
    pin("b", 1.05, 1, 9)
    pin("b", 1.05, 3, 9)
    request("c", 3, 6, "private", 2, 4)
    request("d", 4, 8, "d", 1, 5)
    pin("c", 3.1, 4, 9)  # Its own provisional pin must not count against c.
    return sorted(events, key=lambda e: e["time"]), clients


def measure(events, clients, **settings):
    cfg = dict(variant="B0", gpu_pages_d=6, efloor_blocks=1)
    return analyze(events, clients, {**cfg, **settings})


class FifoPressureTests(unittest.TestCase):
    def test_longest_head_and_waiting_behind_it_are_distinct(self):
        result = measure(*fixture())
        c, d = result["by_head"][:2]
        self.assertEqual((c["client_id"], c["head_ms"], c["queue_ms"]), ("c", 3000, 0))
        self.assertEqual(c["head_page_blocked_ms"], 2000)
        self.assertEqual(c["top_occupancy"]["distinct_pages"], 3)
        self.assertEqual(c["top_occupancy"]["owners"], {"a": 2, "b": 2})
        self.assertEqual((d["head_ms"], d["queue_ms"]), (2000, 2000))
        self.assertEqual(d["queued_behind_ms"], {"c": 2000})
        self.assertAlmostEqual(c["prefill_after_grant_ms"], 200)
        self.assertAlmostEqual(c["handoff_ms"], 100)
        self.assertAlmostEqual(result["ttft_p99_ms"], 4970)
        self.assertEqual([r["client_id"] for r in result["tail"]], ["c", "d"])

    def test_shared_prefix_and_unknown_generated_suffix_are_credited(self):
        events, clients = fixture()
        next(e for e in events if e["kind"] == "cache_lookup" and e["rid"] == "c")["keys"] = ["shared"]
        c = measure(events, clients)["by_head"][0]
        self.assertEqual(c["head_page_blocked_ms"], 0)
        self.assertIsNone(c["top_occupancy"])
        self.assertEqual(shared_upper_bound(["x", "y"], ["x"], 3), 2)
        self.assertEqual(shared_upper_bound(["x", "y"], ["x", "z"], 3), 1)

    def test_uses_grant_target_including_capped_headroom(self):
        events, clients = fixture()
        grant = next(e for e in events if e["kind"] == "reserve_decision" and e["rid"] == "c")
        grant["x"] = 0
        result = measure(events, clients, cap_headroom=1, variant="A")
        c = result["by_head"][0]
        self.assertEqual((c["target_pages"], c["head_page_blocked_ms"]), (1, 0))

    def test_rejects_non_fifo_retraction_and_bad_page_versions(self):
        events, clients = fixture()
        for kind, edits in (("reserve_decision", {"layer": "cpu"}),
                            ("cache_ref", {"version": 2}), ("reserve_decision", {"kind": "recover"})):
            trace = [e.copy() for e in events]
            next(e for e in trace if e["kind"] == kind).update(edits)
            with self.assertRaises(ValueError):
                measure(trace, clients)
        next(e for e in events if e.get("state") == "reserved" and e["rid"] == "c")["rid"] = "d"
        with self.assertRaisesRegex(ValueError, "FIFO"):
            measure(events, clients)


if __name__ == "__main__":
    unittest.main()
