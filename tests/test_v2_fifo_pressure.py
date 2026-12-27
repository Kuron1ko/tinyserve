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
    def test_blocked_owner_transitions_and_shared_batch_start(self):
        events, clients = fixture()
        for event in events:
            if event["rid"] == "b" and event["kind"] == "prefill_step":
                event["time"] = 3.5
            if event["rid"] == "b" and event.get("state") == "commit":
                event["time"] = 3.7

        def add(rid, t, kind, **fields):
            events.append(dict(rid=rid, time=t, kind=kind, role="D", **fields))

        add("a", 1, "token", index=0)
        add("a", 1.1, "state", state="first_decode")
        add("a", 1.3, "decode_step", runner_start=1.2, batch_id=1)
        add("b", 3.75, "token", index=0)
        add("b", 4, "state", state="first_decode")
        add("a", 4.5, "decode_step", runner_start=4.25, batch_id=2)
        add("b", 4.5, "decode_step", batch_id=2)
        add("a", 4.75, "token", index=3, finished=True)
        add("b", 6, "token", index=2, finished=True)
        events.sort(key=lambda e: e["time"])
        result = measure(iter(events), clients)
        c = result["by_head"][0]["owner_pressure"]
        # During [3,5) a and b hold three distinct pages. Only during
        # [4.25,4.75) are all three needed by an executing decode.
        self.assertEqual(c["decode_only_blocked_ms"], 500)
        self.assertEqual(c["page_ms"], dict(prefill=500, handoff=250, first_to_decode=250,
                                             launch=250, decode=4500, release=250, unknown=0))
        self.assertEqual(c["share_pct"]["decode"], 75)
        self.assertEqual(result["owner_pressure"], c)

        # Without first-batch timing the later row must stay unattributed.
        next(e for e in events if e.get("batch_id") == 2).pop("runner_start")
        missing = measure(events, clients)["owner_pressure"]
        self.assertGreater(missing["page_ms"]["unknown"], 0)
        self.assertEqual(missing["decode_only_blocked_ms"], 0)

    def test_no_pressure_has_no_share_and_missing_tokens_are_unknown(self):
        result = measure(*fixture())
        self.assertEqual(result["owner_pressure"]["share_pct"]["unknown"], 100)
        self.assertEqual(result["owner_pressure"]["decode_only_blocked_ms"], 0)
        no_pressure = measure(*fixture(), gpu_pages_d=8)["owner_pressure"]
        self.assertTrue(all(x is None for x in no_pressure["share_pct"].values()))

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

    def test_waiters_use_their_own_target_and_sharing_without_provisional_pins(self):
        events, clients = fixture()

        def waiting():
            d = next(r for r in measure(events, clients)["by_head"] if r["client_id"] == "d")
            return d["queue_ms"], d["queue_page_blocked_ms"], d["queue_room_ms"]

        # Until t=5 three pinned pages remain, then two. The provisional
        # fourth page held by the head is optimistically excluded throughout.
        self.assertEqual(waiting(), (2000, 0, 2000))
        next(e for e in events if e["kind"] == "reserve_decision" and e["rid"] == "d")["x"] = 1
        self.assertEqual(waiting(), (2000, 1000, 1000))
        next(e for e in events if e["kind"] == "cache_lookup" and e["rid"] == "d")["keys"] = ["shared"]
        self.assertEqual(waiting(), (2000, 0, 1000))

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
