from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import encode
from scripts.analyze_v2_reuse_distance import build, replay, summarize
from scripts.run_v2_matrix import read
from tests.test_v2_trials import make_matrix


def location(t, level, version, present=True):
    return dict(kind="location", role="P", key="k", time=t, level=level,
                replica_version=version, present=present)


def evict(t, level, version):
    return [dict(kind="cache_evict", role="P", key="k", time=t, level=level,
                 version=version, reason="capacity"), location(t, level, version, False)]


def demand(t, levels=(), limit=1):
    return dict(kind="cache_lookup", role="P", rid="r", time=t, keys=["k"],
                levels=levels, matched_tokens=len(levels)*4, limit=limit)


def report(events, arrival=4., reusable=1):
    events = [dict(kind="request", rid="r", time=arrival), *events]
    return summarize(replay(events, [dict(request_id="r", reusable_pages=reusable)], 4))


class ReuseDistanceTests(unittest.TestCase):
    def test_template_pools_only_matching_seeds_and_preserves_literal_selection(self):
        with TemporaryDirectory() as tmp, patch("scripts.analyze_v2_reuse_distance.validate_prefix"):
            root = Path(tmp)
            make_matrix(root, [("cap0off", 0, 0), ("cap0on", 0, 1), ("cap12on", 12, 1)],
                        variant="D", service=dict(block_size=4))
            for seed in (0, 12):
                folder = root / f"cap{seed}on" / f"s{seed}" / "D" / "attempt_001"
                cfg = read(folder / "reset.json")["config"]
                path = folder / "results.jsonl"
                path.write_bytes(encode(dict(read(path), reusable_pages=1)))
                trace = [dict(kind="config", config=cfg), dict(kind="request", rid="r", time=4),
                         location(0, 2, 1), *evict(1, 2, 1), demand(5+seed),
                         dict(kind="prefill_step", role="P", rid="r", start=0, tokens=4)]
                (folder / "events.jsonl").write_bytes(b"\n".join(map(encode, trace)))
            data = build([root], "cap{seed}on")["D"]
            self.assertEqual(set(data["seeds"]), {0, 12})
            totals = data["totals"]["P.L2_last_local"]
            self.assertEqual((totals["evictions"], totals["strict_requests"]), (2, 2))
            self.assertEqual(totals["strict_lookup_s"]["p50"], 10)
            self.assertEqual(data["seeds"][0], build([root], "cap0on", ["D"])["D"]["totals"])
            path = folder / "results.summary.json"
            path.write_bytes(encode(dict(read(path), workload=dict(data_sha256="other"))))
            with self.assertRaisesRegex(ValueError, "workload changed"):
                build([root], "cap{seed}on", ["D"])

    def test_template_rejects_wrong_seed_empty_selection_and_mixed_settings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_matrix(root, [("cap0on", 0, 1), ("cap1on", 1, 0), ("cap2off", 3, 0)])
            for pattern, error in (("cap{seed}on", "design"), ("cap{seed}off", "matching seed"),
                                   ("cap{seed}control", "No matching")):
                with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, error):
                    build([root], pattern)
            with self.assertRaisesRegex(ValueError, "one root"):
                build([root, root], "cap{seed}off")

    def test_reload_and_second_drop_do_not_double_count_a_hit(self):
        def reload(t, version, reason):
            return [location(t, 1, version), dict(kind="cache_move", role="P", key="k", time=t,
                    direction="L2->L1", bytes=16, reason=reason)]

        events = [location(0, 1, 1), location(1, 2, 2), *evict(2, 1, 1),
                  *reload(3, 3, "prefetch"), *evict(6, 1, 3), *reload(6.5, 4, "demand"),
                  demand(7, [2])]
        row = report(events)["P.L1_kept_L2"]
        self.assertEqual(row["next_lookup_bins"], {"1-5s": 1, ">=5s": 1})
        self.assertEqual(row["reload_bytes"], 32)
        self.assertEqual(row["reload_then_L1_drop_before_lookup"], 1)
        self.assertEqual(row["superseded_before_lookup"], 1)
        self.assertEqual(row["latest_outcome"], {"hit_L2": 1})
        self.assertEqual(row["latest_hit_s"]["p50"], 1)
        self.assertEqual(row["already_submitted"], 1)

    def test_last_local_loss_needs_actual_forwarded_span(self):
        events = [location(0, 1, 1), location(1, 2, 2), *evict(2, 1, 1), *evict(3, 2, 2),
                  demand(5), dict(kind="prefill_step", role="P", rid="r", start=0, tokens=3)]
        self.assertEqual(report(events)["P.L2_last_local"]["miss_pages_covered"], 0)
        events.append(dict(kind="prefill_step", role="P", rid="r", start=3, tokens=1))
        rows = report(events)
        self.assertEqual(rows["P.L1_kept_L2"]["miss_pages_covered"], 0)
        self.assertEqual(rows["P.L2_last_local"]["strict_last_loss_pages"], 1)
        self.assertEqual(rows["P.L2_last_local"]["strict_arrival_s"]["p50"], 1)
        self.assertEqual(rows["P.L2_last_local"]["strict_lookup_s"]["p50"], 2)
        for opts in (dict(arrival=1.), dict(reusable=0)):
            row = report(events, **opts)["P.L2_last_local"]
            self.assertEqual(row["miss_pages_covered"], 1)
            self.assertEqual(row["strict_last_loss_pages"], 0)

    def test_worker_isolation_and_aligned_prompt_limit(self):
        events = [location(0, 1, 1), location(1, 2, 2), *evict(2, 2, 2), demand(6, limit=0)]
        d = [location(0, 2, 1), *evict(3, 2, 1), demand(5),
             dict(kind="state", rid="r", state="received_chunk", received_tokens=4)]
        rows = report(events + [dict(e, role="D") for e in d])
        self.assertEqual(rows["P.L2_kept_L1"]["no_later_lookup"], 1)
        self.assertEqual(rows["D.L2_last_local"]["miss_work"], "received")
        self.assertEqual(rows["D.L2_last_local"]["strict_first_miss"], 1)

    def test_reject_stale_eviction_missing_removal_and_recovery(self):
        for tail in (evict(1, 2, 9), evict(1, 2, 1)[:1], [dict(kind="recover")]):
            with self.assertRaises(ValueError):
                report([location(0, 2, 1), *tail])


if __name__ == "__main__":
    unittest.main()
