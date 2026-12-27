from collections import Counter
import unittest

from scripts.analyze_v2_eviction_windows import attribute, staged_pins, summarize, visibility


def visit(arrival=1, enqueue=3, p=2, d=6, length=0, rid="r"):
    lookup = dict(kind="cache_lookup", rid=rid, keys=["x", "y"], levels=[1]*length, limit=1)
    return [dict(kind="request", role="global", rid=rid, time=arrival),
            dict(lookup, role="P", time=p),
            dict(kind="state", state="wait_reserve", role="D", rid=rid, time=enqueue),
            dict(lookup, role="D", time=d)]


def drop(t, version, key="x", level=2, reason="watermark", role="D"):
    return dict(kind="cache_evict", time=t, role=role, key=key, version=version, level=level, reason=reason)


def attribute_rows(events):
    last = {(e["role"], e["key"], e["level"], e["version"]): True
            for e in events if e["kind"] == "cache_evict"}
    return attribute(sorted(events, key=lambda e: e["time"]), 12, last)


class EvictionWindowsTest(unittest.TestCase):
    def test_lifetime_is_worker_local_and_versioned(self):
        def loc(version, level, added=None, role="D"):
            return dict(kind="location", role=role, level=level, key="x", version=version,
                        present=added is None, replica_version=added or version)
        records = [loc(1, 1, role="P"), loc(1, 2), loc(2, 1), drop(2, 1), loc(3, 2, 1),
                   drop(3, 2, level=1), loc(4, 1, 2)]
        self.assertEqual(visibility(records), {("D", "x", 2, 1): False, ("D", "x", 1, 2): True})
        for bad in (records[:-1], records[2:], records+[loc(1, 2)],
                    records[:-1]+[loc(4, 1, 5)], records+[drop(4, 2, level=1)]):
            with self.assertRaises(ValueError):
                visibility(bad)

    def test_one_request_can_follow_multiple_evictions(self):
        rows = attribute_rows(visit(arrival=2, p=2.5)+[drop(1, 2), drop(2.2, 3), drop(3, 4)])
        counts = rows["D2"]
        self.assertEqual(counts["before_arrival"], 1)
        self.assertEqual(counts["after_arrival"], 1)
        self.assertEqual(counts["after_d_enqueue"], 1)
        self.assertEqual(counts["last_then_miss"], 3)
        self.assertEqual(counts["unique_misses"], 1)

    def test_confirmed_hit_is_not_recomputation(self):
        events = visit(length=1)+[drop(4, 2)] + visit(7, 9, 8, 10, rid="second")
        d = attribute_rows(events)["D2"]
        self.assertEqual(d["hit_at_next_lookup"], 1)
        self.assertEqual(d["wrong"], 1)
        self.assertEqual(d["dropped_last"], 1)
        self.assertEqual(d["last_then_miss"], 0)

    def test_unique_miss_split_uses_visibility_when_confirmed(self):
        def loc(t, version, level, prior=None, role="D"):
            return dict(kind="location", role=role, time=t, level=level, key="x",
                        version=version, replica_version=prior or version, present=prior is None)

        # Two drops map to the same D lookup. A surviving P copy alone does
        # not count. A local replacement can still miss the prefix lookup.
        history = [loc(.1, 1, 1, role="P"), loc(.2, 1, 2), drop(1, 1), loc(1.1, 2, 2, 1),
                   loc(2, 3, 2), drop(3, 3), loc(3.1, 4, 2, 3)]
        for extra, present in (([], 0), ([loc(5, 5, 1)], 1), ([loc(5, 5, 2)], 1),
                               ([loc(6.1, 5, 2)], 0)):
            with self.subTest(extra=extra):
                raw = sorted(visit()+history+extra, key=lambda e: e["time"])
                at_lookup = {}
                last = visibility(raw, at_lookup=at_lookup)
                measured = [e for e in raw if e["kind"] != "location"]
                d = attribute(measured, 12, last, at_lookup=at_lookup)["D2"]
                self.assertEqual((d["wrong"], d["last_then_miss"], d["unique_misses"]), (2, 2, 1))
                self.assertEqual(d["unique_republished_at_lookup"], present)
                self.assertEqual(d["unique_absent_at_lookup"], 1-present)

    def test_strict_next_demand_cutoff_and_censoring(self):
        events = visit()+[drop(.99, 1), drop(1, 2), drop(6, 3), drop(7, 4),
                         drop(7.001, 5), drop(5, 6, key="y"), drop(4, 7, reason="cancel")]
        events.append(dict(visit()[3], time=2, reason="prefetch"))
        d = attribute_rows(events)["D2"]
        self.assertEqual((d["observed"], d["censored"], d["wrong"]), (5, 1, 1))
        self.assertEqual(d["after_arrival"], 1)

    def test_incomplete_or_duplicate_requests(self):
        for rows in (visit()[:-1], visit()[1:], visit()+visit(), visit(enqueue=6.1)):
            with self.assertRaises(ValueError):
                attribute_rows(rows)

    def test_rates_use_group_totals(self):
        runs = {}
        for n, count in enumerate((1, 9)):
            layers = {k: Counter() for k in ("P1", "P2", "D1", "D2")}
            layers["D2"].update(observed=count, wrong=n)
            pair = dict(evictions=layers, reusable_tokens=count, saved_tokens=1,
                        saved_l1_tokens=0, recomputed_tokens=count-1)
            runs[n] = {"C": pair, "D": pair}
        out = summarize(runs)["D"]
        self.assertEqual(out["evictions"]["D2"]["rate"], .1)
        self.assertIsNone(out["evictions"]["P2"]["rate"])
        self.assertEqual(out["reusable_hit_rate"], .2)

    def test_pin_requires_current_pair_not_equal_keys(self):
        def pub(level, epoch, *, old=None):
            return dict(kind="location", role="D", key="x", level=level, version=epoch,
                        replica_version=old or epoch, present=old is None)

        def run(before=(), after=(), *, size=64, page=11, during_copy=()):
            prefix = [pub(2, 1), pub(1, 2),
                      dict(kind="cache_move", role="D", direction="L2->L1", key="x", page=page,
                           bytes=size, logical_bytes=64, copy_elided=not size)]
            grant = [dict(kind="cache_ref", role="D", rid="a", page=11, version=1, refs=1, action="hit"),
                     dict(kind="cache_lookup", role="D", rid="a", keys=["x", "y"], levels=[1]),
                     dict(kind="reserve_decision", role="D", rid="a", cpu_pages=1, layer="cpu",
                          locked_pages=1, restored_pages=0)]
            done = dict(kind="stage_copy", role="D", rid="a", direction="L2->L1")
            promote = dict(kind="occupancy", role="D", rid="a", reason="promotion")
            return staged_pins([*prefix, *before, *grant, *after, promote, *during_copy, done], {"a": 2})[2]

        self.assertEqual(run()["linked"], 1)
        self.assertTrue(run()["exclusive"])
        extra = dict(kind="cache_ref", role="D", rid="b", page=11, version=1, refs=2, action="hit")
        self.assertFalse(run(after=[extra])["exclusive"])
        self.assertTrue(run(during_copy=[extra])["exclusive"])
        with self.assertRaisesRegex(ValueError, "Transfer and held"):
            run(page=12)
        with self.assertRaisesRegex(ValueError, "Invalid D transfer"):
            run(page=0)
        for rid, version in (("missing", 1), ("a", 2), ("a", 1)):
            with self.subTest(rid=rid, version=version), self.assertRaises(ValueError):
                run(after=[dict(extra, rid=rid, version=version, action="release", refs=0)])
        self.assertEqual(run(size=0)["linked"], 0)
        new_gpu = run(before=[pub(1, 3, old=2), pub(1, 4)])
        self.assertEqual((new_gpu["backed"], new_gpu["linked"]), (1, 0))
        new_cpu = run(after=[pub(2, 3, old=1), pub(2, 4)])
        self.assertEqual((new_cpu["linked"], new_cpu["resident_until_copy"]), (1, 0))
        with self.assertRaises(ValueError):
            run(before=[pub(1, 3, old=2)])
        with self.assertRaises(ValueError):
            run(after=[pub(2, 4, old=1)])

    def test_pins_match_transfer_by_prefix_position_after_retry(self):
        rows = []
        for i, key in enumerate(("x", "y")):
            for level in (2, 1):
                epoch = 2*i + 3-level
                rows.append(dict(kind="location", role="D", key=key, level=level, present=True,
                                 version=epoch, replica_version=epoch))
            rows.append(dict(kind="cache_move", role="D", direction="L2->L1", key=key,
                             page=11+i, bytes=64, logical_bytes=64))

        def ref(page, action="hit"):
            return dict(kind="cache_ref", rid="a", role="D", page=page, version=1,
                        action=action, refs=int(action != "release"))

        # A released prior reference must not affect the current lease order.
        rows.extend([ref(12), ref(12, "release"), ref(11), ref(12),
                     dict(kind="cache_lookup", role="D", rid="a", keys=["x", "y"], levels=[1, 2]),
                     dict(kind="reserve_decision", role="D", rid="a", layer="cpu",
                          cpu_pages=1, locked_pages=1, restored_pages=1),
                     dict(kind="occupancy", role="D", rid="a", reason="promotion"),
                     dict(kind="stage_copy", role="D", rid="a", direction="L2->L1")])
        self.assertEqual(staged_pins(rows, {"a": 1})[1]["linked"], 2)
        rows[8], rows[9] = rows[9], rows[8]
        with self.assertRaisesRegex(ValueError, "Transfer and held"):
            staged_pins(rows, {"a": 1})
