from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import digest, encode, token_digest
from scripts.compare_v2_recency import cache_metrics, compare, main, slowest_two
from scripts.run_v2_matrix import jobs, location, read
from scripts.v2_plans import optimization_plans, plans


def write_round(root, job, *, extra=None, arrival=None, wrong_token=False):
    seed, suite = job["seed"], job["suite"]
    folder = location(root, job) / "attempt_001"
    folder.mkdir(parents=True, exist_ok=True)
    settings = {**job["reset"], **(extra or {})}
    entry = dict(client_id="client", depends_on=[], input_sha256="prompt", prompt_tokens=256,
                 requested_output_tokens=2, root_arrival_s=seed / 10 if arrival is None else arrival)
    plan = dict(header={"seed": seed}, entries=[entry])
    duration = 2 if suite.endswith("control") else 1
    tokens = [1, 3 if seed == 2 and suite.endswith("on") else 2]
    tick = .02 if suite.endswith("on") else .05
    client = dict(entry, request_id="r", ok=True, token_times_s=[tick, tick * 2],
                  output_token_ids=tokens, output_sha256=token_digest(tokens))
    summary = dict(duration_s=duration, requests=1, failed=0,
                   plan_sha256=digest(encode([plan["header"], plan["entries"]])))
    report = dict(summary, succeeded=1, plan_complete=True, workload=dict(data_sha256="data"),
                  config=dict(seed=seed, save_token_ids=True), slo=None)
    for filename, obj in [("results.plan.json", plan), ("results.jsonl", client),
                          ("run.json", dict(job, **summary, status="ok")),
                          ("reset.json", dict(config=settings, status="ok")),
                          ("after_metrics.json", dict(inflight_requests=0, workers={})),
                          ("results.summary.json", report)]:
        (folder / filename).write_bytes(encode(obj))
    trace = [dict(kind="config", config=settings),
             dict(kind="request", client_id="client", rid="r"),
             dict(kind="reserve_decision", role="D", rid="r", matched=256, page_bytes=16),
             dict(kind="state", role="D", rid="r", state="commit")]
    if wrong_token:
        tokens[0] += 1
    trace.extend(dict(kind="token", rid="r", index=i, token_id=token) for i, token in enumerate(tokens))
    (folder / "events.jsonl").write_bytes(b"\n".join(map(encode, trace)))
    return folder


class RecencyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        limited = plans("model", Path("frozen"), "slo")["limited"]
        self.plans = optimization_plans({}, limited)
        self.matrix = self.plans["recency01"]
        self.file = self.root / "matrix.json"
        self.file.write_bytes(encode(self.matrix))
        server = self.root / "servers" / "1"
        server.mkdir(parents=True)
        (server / "command.json").write_bytes(encode(dict(devices="0,1")))
        for job in jobs(self.matrix):
            write_round(self.root, job)
            if job["suite"] == "recency1on":
                self.on = job

    def lru_matrix(self):
        self.matrix = self.plans["lru01"]
        self.file.write_bytes(encode(self.matrix))
        for job in jobs(self.matrix):
            write_round(self.root, job, extra=dict(fused_rope=1))
            if job["suite"] == "lru1on":
                self.on = job

    def test_lru_cli_identifies_three_arms_and_keeps_cache_report(self):
        with self.assertRaisesRegex(ValueError, "triplet"):
            compare(self.root, l2_lru=True)
        self.lru_matrix()
        with self.assertRaisesRegex(ValueError, "triplet"):
            compare(self.root)
        output = self.root / "lru.json"
        with patch("scripts.compare_v2_recency.cache_metrics", return_value={}) as cache, patch("builtins.print"):
            main([str(self.root), "--l2-lru", "--cache", "--output", str(output)])
        cache.assert_called_once()
        data = read(output)
        self.assertEqual(data["switch"], "l2_lru")
        self.assertEqual(data["arms"], {"C": dict(variant="C", l2_lru=0),
                                        "off": dict(variant="D", l2_lru=0),
                                        "on": dict(variant="D", l2_lru=1)})
        self.assertEqual(data["settings"]["l2_recency"], 0)
        self.assertEqual(data["settings"]["fused_rope"], 1)
        self.assertEqual(set(data["pairs"]), {"C->off", "C->on", "off->on"})
        self.assertEqual(data["pairs"]["off->on"]["greedy_matches"], 4)
        self.assertEqual(data["cache"], {})

    def test_lru_rejects_conflicting_policies_wrong_launch_and_bad_trace(self):
        write_round(self.root, self.on, extra=dict(l2_lru=1))
        with self.assertRaisesRegex(ValueError, "l2_lru"):
            compare(self.root)
        self.lru_matrix()
        write_round(self.root, self.on, extra=dict(fused_rope=0))
        with self.assertRaisesRegex(ValueError, "fused_rope"):
            compare(self.root, l2_lru=True)
        write_round(self.root, self.on, extra=dict(fused_rope=1), wrong_token=True)
        with self.assertRaisesRegex(ValueError, "Trace audit"):
            compare(self.root, l2_lru=True)
        self.matrix["fused_rope"] = 0
        self.file.write_bytes(encode(self.matrix))
        with self.assertRaisesRegex(ValueError, "fused_rope"):
            compare(self.root, l2_lru=True)
        self.matrix["fused_rope"] = 1
        self.on["options"]["settings"]["l2_recency"] = 1
        self.file.write_bytes(encode(self.matrix))
        bad = next(j for j in jobs(self.matrix) if j["suite"] == self.on["suite"])
        write_round(self.root, bad, extra=dict(fused_rope=1))
        with self.assertRaisesRegex(ValueError, "l2_recency"):
            compare(self.root, l2_lru=True)

    def test_wait_and_transfer_are_separate_in_client_tail(self):
        rows = [dict(request_id=i, client_id=str(i), token_times_s=[i]) for i in (1, 3, 2)]
        events = []
        for rid in (2, 3):
            e = dict(role="D", rid=rid)
            events.extend([dict(e, kind="state", state="wait_reserve", time=0.),
                           dict(e, kind="reserve_decision", layer="cpu" if rid == 3 else "gpu"),
                           dict(e, kind="state", state="reserved", time=.5)])
        events.extend([dict(e, kind="state", state="wait_promote", time=1.),
                       dict(e, kind="occupancy", reason="promotion", time=2.),
                       dict(e, kind="stage_copy", direction="L2->L1", elapsed_ms=10.)])
        a, b = slowest_two(events, rows)
        self.assertEqual((a["client_id"], a["reserve_ms"], a["wait_promote_ms"], a["copy_ms"]),
                         ("3", 500., 1000., 10.))
        self.assertEqual((b["layer"], b["wait_promote_ms"], b["copy_ms"]), ("gpu", 0., 0.))

    @patch("scripts.compare_v2_recency.slowest_two", return_value=[])
    def test_cache_rates_pool_counts_with_censored_events(self, _):
        def sample(i):
            layers = dict(L1=dict(observed=0, wrong=0, censored=0),
                          L2=dict(observed=i, wrong=int(i > 0), censored=1))
            return dict(v2_3=dict(reusable_tokens=10, saved_tokens=i,
                                  recomputed_tokens=10-i, layers=layers))

        with patch("scripts.compare_v2_recency.analyze", side_effect=[sample(i) for i in range(5)] * 3) as run:
            metrics = cache_metrics(compare(self.root))
        self.assertTrue(all(call.args[2] == 5.0 for call in run.call_args_list))
        for item in metrics.values():
            t = item["totals"]
            self.assertEqual(t["hit_rate"], .2)
            self.assertEqual(t["L2"]["wrong_eviction_rate"], .4)
            self.assertEqual(t["L2"]["censored"], 5)
            self.assertIsNone(t["L1"]["wrong_eviction_rate"])

    def test_rotated_triplets_seven_metrics_and_greedy_counts(self):
        output = self.root / "results.json"
        with patch("builtins.print"):
            main([str(self.root), "--output", str(output)])
        report = read(output)
        pairs = report["pairs"]
        self.assertEqual(set(pairs), {"C->off", "C->on", "off->on"})
        self.assertEqual(report["requests_per_arm"], 5)
        self.assertEqual([p["greedy_matches"] for p in pairs.values()], [5, 4, 4])
        self.assertEqual(pairs["off->on"]["mismatches"]["2"], ["client"])
        for pair in pairs.values():
            self.assertEqual(len(pair["metrics"]), 7)
        throughput = pairs["C->on"]["metrics"]["output_tokens_per_s"]
        self.assertEqual((throughput["better"], throughput["improved"], throughput["paired_pct"]),
                         ("higher", 5, 100))
        latency = pairs["off->on"]["metrics"]["itl_p99_ms"]
        self.assertEqual((latency["better"], latency["improved"], latency["worsened"]), ("lower", 5, 0))
        self.assertAlmostEqual(latency["paired_pct"], -60)
        self.assertEqual(pairs["C->off"]["metrics"]["ttft_mean_ms"]["improved"], 0)

    def test_rejects_plan_service_and_trace_changes(self):
        for fields, expected in [({"arrival": 1.25}, "plan"),
                                 ({"extra": {"max_num_seqs": 99}}, "service settings"),
                                 ({"wrong_token": True}, "Trace audit")]:
            with self.subTest(fields=fields):
                write_round(self.root, self.on, **fields)
                with self.assertRaisesRegex(ValueError, expected):
                    compare(self.root)

    def test_rejects_missing_arm_and_wrong_flag(self):
        suite = next(s for s in self.matrix["suites"] if s["name"] == "recency1on")
        suite["settings"]["l2_recency"] = 0
        self.file.write_bytes(encode(self.matrix))
        write_round(self.root, next(j for j in jobs(self.matrix) if j["suite"] == suite["name"]))
        with self.assertRaisesRegex(ValueError, "l2_recency"):
            compare(self.root)
        self.matrix["suites"].remove(suite)
        self.file.write_bytes(encode(self.matrix))
        with self.assertRaisesRegex(ValueError, "triplet"):
            compare(self.root)


if __name__ == "__main__":
    unittest.main()
