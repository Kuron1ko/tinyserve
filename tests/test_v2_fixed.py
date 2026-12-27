from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import digest, encode, token_digest
from scripts.compare_v2_fixed import DEFAULT, build, check_plan, dispatch, main, worker_stats
from scripts.run_v2_matrix import jobs, location, read


def write_pair(root, card, plan):
    rounds = []
    for i in range(5):
        order = DEFAULT[i:] + DEFAULT[:i]
        rounds.append(dict(name=f"fixed{i + (1 if card == '0,1' else 6):02d}", seeds=[0],
                           variants=list(order if card == "0,1" else order[::-1])))
    matrix = dict(suites=rounds, fixed_arrivals="aa.jsonl")
    server = root / "servers/1"
    server.mkdir(parents=True)
    (server / "command.json").write_bytes(encode(dict(devices=card)))
    (root / "matrix.json").write_bytes(encode(matrix))
    for job in jobs(matrix):
        folder = location(root, job) / "attempt_001"
        folder.mkdir(parents=True)
        cfg = dict(job["reset"], pending_kv_bytes=100, resume_kv_bytes=20, block_size=256)
        hit = int(job["variant"] != "A")
        ttft = (.1 if hit else .2) + int(job["suite"][-2:])*.001
        row = dict(plan["entries"][0], ok=True, request_id="r", planned_arrival_s=0, actual_send_s=0,
                   duration_s=1., completion_s=1., dispatch_lag_s=0, token_times_s=[ttft, ttft+.1],
                   output_token_ids=[1, 2], output_sha256=token_digest([1, 2]))
        events = [dict(kind="request", role="global", rid="r", client_id="a", prompt_tokens=512, block_size=256)]
        for role in ("P", "D"):
            events.append(dict(kind="cache_lookup", role=role, rid="r", limit=1 if role == "P" else 2,
                               levels=[1]*hit, matched_tokens=256*hit, l1_pages=hit, l2_pages=0))
        events += [dict(kind="prefill_step", role="P", rid="r", start=256*hit, tokens=512-256*hit),
                   dict(kind="token", role="D", rid="r", index=0, token_id=1),
                   dict(kind="decode_step", role="D", rid="r", tokens=1),
                   dict(kind="token", role="D", rid="r", index=1, token_id=2)]
        trace = b"".join(encode(e)+b"\n" for e in events)
        (folder/"events.jsonl").write_bytes(encode(dict(kind="config", config=cfg))+b"\n"+trace)
        totals = dict(plan_sha256=digest(encode([plan["header"], plan["entries"]])),
                      requests=1, failed=0, duration_s=1.)
        report = dict(**totals, config=dict(seed=0, fixed_arrivals="aa.jsonl"), plan_complete=True,
                      succeeded=1, workload=dict(data_sha256="data"), slo=None)
        for name, item in [("results.plan.json", plan), ("results.summary.json", report),
                           ("results.jsonl", row), ("reset.json", dict(status="ok", config=cfg)),
                           ("run.json", dict(**job, **totals, trace_start=0, trace_stop=len(trace), status="ok"))]:
            (folder/name).write_bytes(encode(item))


class FixedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.roots = [self.base/"first", self.base/"second"]
        self.entry = dict(client_id="a", input_sha256="x", prompt_tokens=512, requested_output_tokens=2,
                          depends_on=[], root_arrival_s=0, dependency_wait_s=0)
        self.header = dict(data_sha256="data")
        self.sha = digest(encode([self.header, [self.entry]]))
        self.plan = dict(header=dict(self.header, arrival_mode="fixed", source_plan_sha256=self.sha),
                         entries=[dict(self.entry, fixed_arrival_s=0)])

    def test_ten_rounds_and_corrupt_trace(self):
        source = self.base/"aa.jsonl"
        source.write_bytes(encode(dict(self.entry, planned_arrival_s=0, actual_send_s=.001, completion_s=1, ok=True)))
        source.with_suffix(".summary.json").write_bytes(encode(
            dict(plan_sha256=self.sha, plan_complete=True, succeeded=1, failed=0)))
        for root, card in zip(self.roots, ("0,1", "2,3")):
            write_pair(root, card, self.plan)
        output = self.base/"stats.json"
        with patch("builtins.print"):
            main([*map(str, self.roots), "--source", str(source), "--output", str(output)])
        result = read(output)
        self.assertTrue(result["source_checked"])
        self.assertEqual(result["rounds"]["fixed07"]["order"], ["A", "D", "C", "B", "B0"])
        self.assertAlmostEqual(result["versions"]["A"]["ttft_mean_ms"]["mean"], 205.5)
        self.assertAlmostEqual(result["versions"]["A"]["ttft_mean_ms"]["std"], (82.5/9)**.5)
        stats = result["pairs"]["A->B0"]["metrics"]
        self.assertEqual(stats["p_hit_rate"]["improved"], 10)
        self.assertEqual(stats["ttft_mean_ms"]["improved"], 10)
        self.assertAlmostEqual(stats["ttft_mean_ms"]["paired_pct"], -5000*(1/205+1/206))
        self.assertIsNone(stats["p_hit_rate"]["paired_pct"])
        self.assertEqual(result["runs"]["fixed04"]["B"]["p_forward_tokens"], 256)
        trace = self.roots[0]/"fixed01/s0/A/attempt_001/events.jsonl"
        trace.write_bytes(trace.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            build(self.roots)

    def test_reject_nonfixed_or_rewritten_source_plan(self):
        for key, val in (("arrival_mode", "closed"), ("source_plan_sha256", "other")):
            with self.assertRaisesRegex(ValueError, "fixed plan"):
                check_plan(dict(self.plan, header={**self.plan["header"], key: val}), None)

    def test_overlap_does_not_change_frozen_due_time(self):
        a = self.plan["entries"][0]
        b = dict(a, client_id="b", depends_on=["a"], fixed_arrival_s=.5)
        rows = [dict(e, planned_arrival_s=t, actual_send_s=t, completion_s=t+1, duration_s=1,
                     dispatch_lag_s=0, token_times_s=[.1, .2]) for e, t in [(a, 0), (b, .5)]]
        self.assertEqual(dispatch(dict(entries=[a, b]), rows, 1.5)["overlap_ms"], 500)
        rows[1]["planned_arrival_s"] = 1.
        with self.assertRaisesRegex(ValueError, "timing"):
            dispatch(dict(entries=[a, b]), rows, 1.5)

    def test_unclosed_pressure_rejected(self):
        event = dict(kind="p_backpressure", role="P", admission_paused=True, forward_paused=True,
                     waiting_admission=0, time=2, pending_kv_bytes=101, pending_limit_bytes=100, resume_kv_bytes=20)
        with self.assertRaisesRegex(ValueError, "Unclosed"):
            worker_stats([event], [], dict(pending_kv_bytes=100, resume_kv_bytes=20))


if __name__ == "__main__":
    unittest.main()
