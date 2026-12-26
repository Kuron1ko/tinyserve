import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.v2_preemption import Active, PageState, StallTracker, choose_victims
from scripts.analyze_v2 import GIB, analyze, main


def event(time, kind, rid="a", role="D", **kwargs):
    return dict(kind=kind, role=role, rid=rid, time=time, **kwargs)


def request(t, rid="a"):
    return event(t, "request", rid, role="global", client_id=rid, block_size=256)


def result(rid="a", *, turn=0, prompt=256, ok=True):
    return dict(client_id=rid, request_id=rid if ok else None, turn=turn, ok=ok, session_id="s",
                prompt_tokens=prompt, token_times_s=[.1, .15] if ok else [],
                actual_send_s=turn*2, duration_s=1)


def lookup(t, rid, keys, levels=(), **kwargs):
    return event(t, "cache_lookup", rid, role="P", keys=keys, levels=levels,
                 matched_tokens=len(levels)*256, **kwargs)


class TestAnalyzeV2(unittest.TestCase):
    def test_lookup_sources_continuation_and_real_recomputation(self):
        rows = [result(prompt=6400), result("b", turn=1, prompt=4608), result("c", turn=2, ok=False)]
        levels = [1, 2, 1] * 4
        events = [
            request(-2, "warmup"), lookup(-1, "warmup", [1], [1]),
            request(0), lookup(.1, "a", list(range(25)), limit=24),
            event(.3, "prefill_step", role="P", start_s=.2, start=0, tokens=6400),
            request(2, "b"), lookup(2.1, "b", [*range(16), 99, 100], levels),
            event(2.4, "prefill_step", "b", "P", start_s=2.3, start=3072, tokens=1536),
            event(2.5, "prefill_step", "rebuild:b:1", "P", start=0, tokens=256),
            event(2.6, "transfer", "rebuild:b:1", "P", bytes=100),
            event(2.7, "transfer", "b", "P", bytes=300),
            event(2.8, "recover", "b", source="prefill", bytes=0, tokens=4300, elapsed_ms=80),
            event(3, "management", "b", "P", operation="admission", elapsed_ms=1, cpu_ms=.3),
            request(4, "c"), event(5, "error", "c", error="timeout"),
        ]
        report = analyze(reversed(events), rows)
        self.assertEqual(report["matched_requests"], 3)
        base, revisit = report["v2_0"], report["v2_3"]
        self.assertEqual(base["lookups"], 2)
        self.assertEqual(base["failed_before_lookup"], 1)
        self.assertAlmostEqual(base["queue_to_first_prefill_ms"]["mean"], 250)
        self.assertEqual(base["prompt_tokens"], 6400 + 4608)
        self.assertEqual(base["hit_rate"], 12 / 43)
        self.assertEqual(base["gpu_hit_rate"], 8 / 43)
        self.assertEqual(base["cpu_conditional_hit_rate"], 4 / (43-8))
        self.assertEqual(base["history_recomputed_tokens"], 1024)
        self.assertEqual(base["recovery_recomputed_tokens"], 256)
        self.assertEqual(base["transfers"]["P->D"]["bytes"], 400)
        self.assertAlmostEqual(base["management_ms"]["admission"]["cpu_per_request"], .1)
        self.assertEqual(revisit["hit_rate"], .75)
        self.assertEqual(revisit["l1_hit_rate"], .5)
        self.assertEqual(revisit["recomputed_tokens"], 1024)
        self.assertEqual(revisit["continuation"]["requests"], 2)
        self.assertEqual(revisit["continuation"]["success_rate"], .5)
        self.assertEqual(revisit["by_return_gap"]["within_window"]["requests"], 2)

    def test_partial_prefill_does_not_inflate_history(self):
        rows = [result(prompt=1024, ok=False), result("b", turn=1, prompt=1024, ok=False)]
        events = [request(0), lookup(.1, "a", [1, 2, 3, 4]),
                  event(.5, "prefill_step", "a", "P", start=0, tokens=256),
                  request(1, "b"), lookup(1.1, "b", [1, 2, 3, 4]),
                  event(1.2, "prefill_step", "b", "P", start=0, tokens=128)]
        report = analyze(events, rows)
        self.assertEqual(report["v2_3"]["reusable_tokens"], 256)
        self.assertEqual(report["v2_0"]["history_recomputed_tokens"], 128)

    def test_idle_integral_eviction_window_and_misses(self):
        rows = [result(prompt=257), result("b", turn=1, prompt=513)]
        events = [
            event(-1, "cache_idle", None, "P", level=1, pages=1, page_bytes=GIB),
            request(0), lookup(.1, "a", ["k"], [1]),
            event(1, "cache_evict", None, "P", level=1, key="k", reason="watermark"),
            event(1, "cache_evict", None, "D", level=1, key="k", reason="capacity"),
            event(1, "cache_evict", None, "P", level=1, key="j", reason="host_saturated"),
            event(1, "cache_evict", None, "P", level=1, key="k", reason="preemption"),
            event(1, "cache_evict", None, "P", level=2, key="j", reason="capacity"),
            event(2, "cache_idle", None, "P", level=1, pages=0, page_bytes=GIB),
            request(3.5, "b"), lookup(4, "b", ["k", "j"], [2]),
            event(4.1, "cache_move", None, "P", direction="L2->L1", key="k", bytes=13),
            event(4.2, "cache_evict", None, "P", level=2, key="k", reason="capacity"),
            event(5, "token", "b"), event(30, "metrics", None),
        ]
        report = analyze(events, rows, 3)
        self.assertEqual(report["duration_s"], 5)
        l1, l2 = report["v2_3"]["layers"].values()
        self.assertEqual(l1["observed"], 3)
        self.assertEqual(l1["wrong_eviction_rate"], 2/3)
        self.assertEqual(l1["p_idle_gib_s"], 2)
        self.assertEqual(l1["p_saved_tokens_per_gib_s"], 128)
        self.assertIsNone(l2["p_saved_tokens_per_gib_s"])
        self.assertEqual(l2["wrong"], 1)
        self.assertEqual(l2["censored"], 1)
        self.assertEqual(report["v2_3"]["reload_bytes"]["P"], 13)

    def test_occupancy_integral_until_forward_or_release(self):
        rows = [result(), result("b", ok=False)]
        events = [
            request(0), event(0, "state", state="wait_reserve"),
            event(.8, "occupancy", delta=1),
            event(1, "reserve_decision", layer="gpu", page_bytes=GIB, locked_pages=2),
            event(1, "state", state="reserved"),
            event(1.1, "state", state="first_kv"), event(1.2, "state", state="commit"),
            event(1.4, "occupancy", delta=1),
            event(1.5, "state", state="first_decode"), event(1.6, "occupancy", delta=-2),
            event(1.7, "decode_batch", None, batch=3), event(1.8, "decode_batch", None, batch=1),
            event(1.9, "state", state="wait_expand"), event(2, "state", state="expanded"),
            request(2, "b"), event(2, "stage_pages", "b", delta=5),
            event(2.1, "reserve_decision", "b", layer="cpu", page_bytes=GIB, locked_pages=0),
            event(2.2, "stage_copy", "b", direction="L1->L2", bytes=20, elapsed_ms=1),
            event(2.3, "state", "b", state="wait_promote"),
            event(2.5, "occupancy", "b", delta=1), event(2.5, "state", "b", state="promoted"),
            event(2.6, "stage_copy", "b", direction="L2->L1", bytes=20, elapsed_ms=2),
            event(2.6, "stage_pages", "b", delta=-5),
            event(2.7, "occupancy", "b", delta=-1), event(3, "error", "b", error="cancelled"),
        ]
        report = analyze(events, rows)
        r = report["v2_1"]
        self.assertAlmostEqual(r["occupancy_gib_s_per_success"], .6)
        self.assertAlmostEqual(r["occupancy_gib_s_per_request"], .4)
        self.assertAlmostEqual(r["held_ms"]["mean"], 350)
        self.assertEqual(r["effective_batch"]["mean"], 2)
        self.assertEqual(r["paths"]["gpu"]["ttft_ms"]["p50"], 100)
        self.assertAlmostEqual(r["paths"]["gpu"]["first_to_second_ms"]["p50"], 50)
        self.assertIsNone(r["paths"]["cpu"]["ttft_ms"]["p50"])
        self.assertEqual(r["stage_peak_pages"], 5)
        self.assertEqual(r["stage_final_pages"], 0)
        self.assertEqual(r["stage_bytes"], 40)
        self.assertEqual(r["stage_fraction"], .5)
        self.assertEqual(r["waits"]["wait_reserve_to_reserved_ms"]["p99"], 1000)
        self.assertAlmostEqual(r["waits"]["wait_promote_to_promoted_ms"]["mean"], 200)
        self.assertAlmostEqual(r["waits"]["wait_expand_to_expanded_ms"]["mean"], 100)
        self.assertAlmostEqual(r["waits"]["first_kv_to_first_decode_ms"]["mean"], 400)

    def test_repeated_pauses_censored_intervals_and_actual_release(self):
        rows = [result(), result("b", ok=False), result("c", ok=False)]
        tracker = StallTracker()
        events = [request(0, r) for r in "abc"]
        sequence = [(1, "pause", "a"), (2, "pause", "b"), (3, "pause", "c"),
                    (4, "resume", "a"), (5, "pause", "a"), (6, "resume", "b"),
                    (8, "resume", "a"), (9, "progress", "a"), (10, "finish", "b")]
        for t, name, rid in sequence:
            tracker.protected(t)
            events.append(event(t, "stall", rid, **getattr(tracker, name)(rid, t)))
        active = [Active("a", 0, 10, (1, 2), need=1), Active("b", 2, 10, (1, 3)),
                  Active("c", 10, 5, (4,))]
        pages = {i: PageState(2 if i == 1 else 1) for i in range(1, 5)}
        # The planned writeback count must not be used as a measured value.
        def plan_at(t, i, deficit):
            plan = choose_victims(active, pages, deficit, joint=True)
            return event(t, "preempt_plan", None, decision_id=i, **plan.metrics())
        events.extend([
            plan_at(1, 1, 3), plan_at(2, 2, 1), plan_at(3, 3, 1),
            event(3, "preempt_done", None, decision_id=1, victims=["a", "b"], release_pages=3,
                  writeback_pages=1, bytes=120, elapsed_ms=2000, recompute=["b"]),
            event(3.5, "preempt_done", None, decision_id=2, victims=["c"], release_pages=0,
                  writeback_pages=0, bytes=0, elapsed_ms=1500, recompute=[], cancelled_need=0),
            event(5, "recover", "a", source="host", tokens=5, elapsed_ms=10, bytes=75),
            event(10, "error", "b", error="cancelled"),
        ])
        report = analyze(events, rows)
        s = report["v2_2a"]
        self.assertEqual(s["pauses"], 4)
        self.assertEqual(s["repeat_rate"], 1/3)
        self.assertEqual(s["closed_stall_ms"]["p99"], 8000)
        self.assertEqual(s["no_progress_rate"], .5)
        self.assertEqual(s["unfinished_resumes"], 1)
        self.assertEqual(s["over_threshold_requests"], 3)
        self.assertEqual({e["reason"] for e in s["unfinished_stalls"]}, {"end_of_log", "cancelled"})
        p = report["v2_2b"]
        self.assertEqual(p["all"]["decisions"], 3)
        self.assertEqual(p["all"]["completed"], 2)
        self.assertEqual(p["all"]["pauses_per_released_page"], 1)
        self.assertEqual(p["all"]["writes_per_released_page"], 1/3)
        self.assertEqual(p["all"]["preemption_ms"]["union"], 2500)
        self.assertEqual(p["all"]["preemption_ms"]["sum"], 3500)
        self.assertEqual(p["recovery_bytes"], 75)
        self.assertEqual(p["single"]["zero_release_events"], 1)
        self.assertEqual(p["single"]["unresolved_events"], 1)
        self.assertEqual(p["multi"]["excess_pages"], 1)
        self.assertIsNone(p["single"]["writes_per_released_page"])

    def test_occupancy_charges_physical_shares_and_reused_page_versions(self):
        rows = [result(), result("b"), result("c", ok=False)]
        def ref(t, rid, action, count, version=1):
            return event(t, "cache_ref", rid, page=4, version=version, refs=count, action=action)
        events = [request(0), ref(.1, "a", "allocate", 1), event(.5, "occupancy", delta=1),
                  event(1, "reserve_decision", layer="gpu", page_bytes=GIB, locked_pages=0),
                  request(1.5, "b"), ref(2, "b", "hit", 2),
                  event(3, "reserve_decision", "b", layer="gpu", page_bytes=GIB, locked_pages=1),
                  event(4, "state", "a", state="first_decode"), ref(5, "a", "release", 1),
                  event(6, "state", "b", state="first_decode"), ref(7, "b", "release", 0),
                  request(8, "c"), ref(9, "c", "allocate", 1, 2),
                  event(10, "reserve_decision", "c", layer="cpu", page_bytes=GIB, locked_pages=0),
                  ref(10.5, "c", "release", 0, 2), event(11, "error", "c", error="cancelled")]
        stats = analyze(events, rows)["v2_1"]
        self.assertEqual(stats["occupancy_source"], "physical_refcounts")
        self.assertEqual(stats["occupancy_gib_s"], 4.5)
        self.assertEqual(stats["occupancy_gib_s_per_success"], 2)
        self.assertEqual(stats["exclusive_occupancy_gib_s"], 3)
        self.assertEqual(stats["paths"]["gpu"]["held_ms"]["mean"], 3000)
        self.assertEqual(stats["paths"]["cpu"]["held_ms"]["mean"], 500)

    def test_cli_and_empty_mechanism_counts(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            (d/"events").write_text(json.dumps({"kind": "config", "config": {}}) + "\n"
                                    + json.dumps(request(0)), encoding="utf-8")
            (d/"results").write_text(json.dumps(result()), encoding="utf-8")
            out = d/"report"/"mechanism.json"
            main(["--events", str(d/"events"), "--results", str(d/"results"),
                  "--output", str(out), "--window-s", "5"])
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["v2_3"]["window_s"], 5)
            self.assertIsNone(report["v2_0"]["hit_rate"])
            self.assertEqual(report["v2_2a"]["pauses"], 0)
            self.assertIsNone(report["v2_2a"]["no_progress_rate"])
            self.assertIsNone(report["v2_2b"]["all"]["writes_per_released_page"])
            self.assertIsNone(report["v2_1"]["stage_fraction"])

    def test_inconsistent_inputs(self):
        with self.assertRaisesRegex(ValueError, "window"):
            analyze([request(0)], [result()], 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analyze([request(0)], [result(), result()])
        with self.assertRaisesRegex(ValueError, "No server"):
            analyze([request(0, "other")], [result()])
        with self.assertRaisesRegex(ValueError, "Negative GPU"):
            analyze([request(0), event(1, "occupancy", delta=-1)], [result()])
        with self.assertRaisesRegex(ValueError, "Inconsistent cache"):
            analyze([request(0), lookup(1, "a", [], [1])], [result()])


if __name__ == "__main__":
    unittest.main()
