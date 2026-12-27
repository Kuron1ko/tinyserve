"""A provisional hit may precede DMA completion, be abandoned, or be shared."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import encode
from scripts.analyze_v2_prefetch import Prefetch, analyze, build


def event(kind, t=0, rid="a", role="D", **fields):
    return dict(kind=kind, rid=rid, role=role, time=t, **fields)


def move(key="k", page=1, t=0, elapsed=0, role="D", reason="prefetch"):
    return event("cache_move", t, role=role, key=key, page=page, direction="L2->L1",
                 reason=reason, elapsed_ms=elapsed, bytes=10)


def ref(action, page=1, rid="a", version=3):
    return event("cache_ref", rid=rid, page=page, action=action, version=version)


def evict(key="k", page=1, level=1):
    return event("cache_evict", key=key, page=page, level=level, version=77, reason="capacity")


def lookup(rid="a", keys=("k",), levels=(1,)):
    return event("cache_lookup", rid=rid, keys=keys, levels=levels,
                 l1_pages=levels.count(1), l2_pages=levels.count(2))


def count(*events):
    tracker = Prefetch()
    for e in events:
        tracker.observe(e)
    return tracker.finish([])


class PrefetchTests(unittest.TestCase):
    def test_staged_suffix_is_a_logical_hit_without_gpu_pins(self):
        hit = dict(lookup(keys=["k", "cpu"], levels=[2, 2]), staged_l2_pages=1)
        c = count(move(), move("cpu", 2), ref("hit"), hit, ref("release"))
        self.assertEqual((c["hit_pins"], c["lookup_pages"], c["staged_l2_pages"]), (1, 2, 1))
        self.assertEqual((c["confirmed_lookup"], c["unresolved"]), (1, 1))
        for invalid in (dict(hit, staged_l2_pages=-1), dict(hit, staged_l2_pages=True),
                        dict(hit, staged_l2_pages=2), dict(hit, levels=[2, 1], l1_pages=1, l2_pages=1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                count(ref("hit"), invalid)

    def test_cancel_retry_unmatched_suffix_and_censoring(self):
        c = count(move(), ref("hit"), ref("release"), evict(), move(), move("other", 2),
                  ref("hit"), lookup(keys=["k", "other"]), ref("release"),
                  evict(), evict("other", 2, level=2))
        self.assertEqual(c["prefetched"], 3)
        self.assertEqual((c["confirmed"], c["evicted_unconfirmed"], c["unresolved"]), (1, 1, 1))
        self.assertEqual((c["hit_pins"], c["lookup_pages"]), (2, 1))

    def test_inflight_and_two_readers_count_only_once(self):
        c = count(move(role="P"), move(reason="demand"), ref("hit"), move(),
                  ref("allocate", 2), lookup(levels=[2]), ref("hit", rid="b"),
                  lookup("b"), ref("release"), ref("release", rid="b"), evict())
        self.assertEqual((c["prefetched"], c["confirmed_lookup"], c["lookup_pages"]), (1, 1, 2))
        self.assertEqual((c["unresolved"], c["evicted_unconfirmed"]), (0, 0))
        self.assertEqual((c["prefetch_bytes"], c["prefetch_elided_pages"], c["prefetch_saved_bytes"]),
                         (10, 0, 0))

    def test_elided_repromotion_keeps_logical_lifecycle_and_physical_traffic_separate(self):
        restored = dict(move(), bytes=0, logical_bytes=10, copy_elided=True)
        del restored["elapsed_ms"]
        c = count(move(), evict(), restored, ref("hit"), lookup(), ref("release"), evict(),
                  restored, evict(), restored, dict(restored, role="P"), dict(restored, reason="demand"))
        self.assertEqual((c["prefetched"], c["confirmed_lookup"], c["unresolved"]), (4, 1, 1))
        self.assertEqual((c["evicted_unconfirmed"], c["evicted_capacity_unconfirmed"]), (2, 2))
        self.assertEqual((c["prefetch_bytes"], c["prefetch_elided_pages"], c["prefetch_saved_bytes"]),
                         (10, 3, 30))
        self.assertEqual((c["promotion_pages"], c["promotion_elided_pages"]), (5, 4))
        self.assertEqual((c["promotion_bytes"], c["promotion_saved_bytes"]), (10, 40))
        with self.assertRaisesRegex(ValueError, "physical"):
            count(dict(move(reason="demand"), bytes=0))
        for invalid in (dict(restored, bytes=10), dict(restored, logical_bytes=0)):
            with self.assertRaisesRegex(ValueError, "copy-elided"):
                count(invalid)

    def test_recovery_success_needs_a_live_hit(self):
        c = count(move(), ref("hit"), ref("release"), evict(), move("new"),
                  ref("hit", version=5), event("recover"), ref("release", version=5), evict("new"))
        self.assertEqual((c["confirmed_recovery"], c["evicted_unconfirmed"]), (1, 1))
        self.assertEqual(c["confirmed_lookup"], 0)

    def test_reject_mismatched_page_key_version_or_prefix(self):
        for trace in ([move(), move()], [move(), evict("other")], [move(), evict(page=2)],
                      [move(), ref("hit", 2), lookup()], [ref("hit"), ref("release", version=2)],
                      [ref("hit"), lookup(keys=[])], [lookup()], [move(elapsed=-1)]):
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                count(*trace)


def flow(rid="a", staged=True, prefill=4):
    def d(kind, t, **kw):
        return event(kind, t, rid=rid, **kw)
    rows = [d("request", 0, role="global", client_id=rid),
            d("state", 1, state="wait_reserve"),
            d("cache_lookup", 1.5, keys=["x"], levels=[], l1_pages=0, l2_pages=0),
            d("reserve_decision", 2, cpu_pages=2 if staged else 0),
            d("state", 2, state="reserved"), d("prefill_step", prefill, role="P")]
    if staged:
        rows += [d("state", 5, state="wait_promote"), d("occupancy", 7, reason="promotion")]
    rows += [d("state", 8, state="commit"), d("token", 9, index=0)]
    return rows


def client(rid):
    return dict(client_id=rid, request_id=rid, token_times_s=[9.1])


class PhaseTests(unittest.TestCase):
    def test_fully_reused_cpu_prefix_still_has_a_promotion_wait(self):
        rows = flow()
        rows[2].update(levels=[2], l2_pages=1, staged_l2_pages=1)
        rows[3].update(cpu_pages=0, staged_l2_pages=1)
        report = analyze(rows, {"a": client("a")})
        self.assertEqual(report["counts"]["staged_pages"], 1)
        self.assertEqual(report["counts"]["staged_requests"], 1)
        self.assertEqual(report["requests"][0]["cpu_pages"], 0)
        self.assertEqual(report["phases_ms"]["promotion_wait"]["mean"], 2000)
        rows[3]["staged_l2_pages"] = 0
        with self.assertRaisesRegex(ValueError, "lookup"):
            analyze(rows, {"a": client("a")})

    def test_ttft_tail_interpolates_the_client_endpoints_not_the_phase_quantiles(self):
        ids = [str(i) for i in range(57)]
        clients = {rid: dict(client(rid), token_times_s=[10 + i]) for i, rid in enumerate(ids)}
        events = [e for rid in ids for e in flow(rid, staged=rid != "56")]
        tail = analyze(events, clients)["ttft_tail"]
        self.assertEqual([(r["client_id"], r["weight"]) for r in tail["endpoints"]],
                         [("55", .56), ("56", .44)])
        self.assertAlmostEqual(tail["p99_ms"], 65440)
        self.assertAlmostEqual(tail["phases_ms"]["promotion_wait"], 1120)
        self.assertAlmostEqual(sum(tail["phases_ms"].values()), 65440)

    def test_only_staged_rows_contribute_to_wait_and_completion(self):
        # Prefill and reservation overlap. Two staged jobs share a wait window.
        events = flow() + flow("b", False, 1.5) + flow("c")
        events += [move(t=8, elapsed=2000), move("later", 2, t=8, elapsed=1000)]
        result = analyze(events, {rid: client(rid) for rid in "abc"})
        counts = result["counts"]
        self.assertEqual((counts["staged_requests"], counts["staged_pages"]), (2, 4))
        self.assertEqual(counts["started_during_stage_wait"], 1)
        phases = result["phases_ms"]
        self.assertEqual(phases["promotion_wait"]["samples"], 2)
        self.assertEqual(phases["promotion_wait"]["mean"], 2000)
        self.assertEqual(phases["promotion_to_commit"]["mean"], 1000)
        self.assertEqual(phases["prefill_after_grant"]["mean"], 4000/3)
        for r in result["requests"]:
            self.assertEqual(sum(r["phases_ms"].values()), 9000)
            self.assertIsNone(r["tpot_ms"])

    def test_direct_landing_and_bad_trace(self):
        rows = flow(staged=False)
        clients = {"a": client("a")}
        result = analyze(rows, clients)
        self.assertIsNone(result["phases_ms"]["promotion_wait"]["mean"])
        self.assertEqual(result["ttft_tail"]["phases_ms"]["promotion_wait"], 0)
        self.assertEqual(len(result["ttft_tail"]["endpoints"]), 1)
        for trace in (rows[:-1], rows + [event("reset")], rows + [event("token", index=0)],
                      flow(prefill=10), [r for r in flow() if r["kind"] != "occupancy"]):
            with self.assertRaises(ValueError):
                analyze(trace, clients)

    def test_matrix_roots_with_same_suite_are_separate(self):
        with TemporaryDirectory() as folder:
            roots = [Path(folder)/x for x in ("one", "two")]
            for root in roots:
                root.mkdir()
                (root/"matrix.json").write_bytes(encode(dict(suites=[dict(name="gpu", variants=["C1"])])))
                (root/"results.jsonl").write_bytes(encode(client("a")))
                trace = [dict(kind="config", config=dict(variant="C1")), *flow()]
                (root/"events.jsonl").write_bytes(b"\n".join(map(encode, trace)))
            run = dict(directory=".", success_rate=1, requests=1, plan_sha256="fixed")
            data = {"gpu": dict(versions=["C1"], runs={4: {"C1": run}})}
            with patch("scripts.analyze_v2_prefetch.load_matrix", return_value=data):
                result = build(roots, ["C1"], ["gpu"], [4])
                self.assertEqual(set(result), set(map(str, roots)))
                for item in result.values():
                    self.assertEqual(item["gpu"]["C1"]["seeds"][4]["counts"]["staged_pages"], 2)
                with self.assertRaises(ValueError):
                    build(roots, suites=["absent"])
