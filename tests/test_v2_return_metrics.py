from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import encode
from pd.agentic_metrics import set_outcome
from scripts.analyze_v2_return_metrics import audit, check_idle, outcomes, paired, pool


SLO = dict(ttft_ms=dict(short=100), max_gap_ms=50)


def row(turn, times):
    result = dict(client_id=str(turn), request_id=str(turn), ok=True, token_times_s=times,
                  length_group="short", turn=turn, session_id="s", prompt_tokens=513)
    set_outcome(result, SLO)
    return result


def workers(**changes):
    cache = dict(kv_page_bytes=1 << 30, kv_gpu_idle=0, kv_cpu_idle=0, kv_l1_evictions=0, kv_l2_evictions=0)
    return dict(P=dict(cache=dict(cache, **changes)), D=dict(cache=cache))


class ReturnMetricsTests(unittest.TestCase):
    def test_client_slo_and_mismatched_outcomes(self):
        rows = [row(0, [.1]), row(1, [.2]), row(2, [.09, .16]), row(3, [.12, .2])]
        summary = dict(slo=SLO, duration_s=2, succeeded=4, success_rate=1, slo_met=1, goodput_rps=.5)
        self.assertEqual(outcomes(rows, summary), dict(met=1, cont_met=0, ttft_only=1, gap_only=1, both=1))
        with self.assertRaisesRegex(ValueError, "goodput"):
            outcomes(rows, dict(summary, goodput_rps=2))
        rows[1]["slo_met"] = True
        with self.assertRaisesRegex(ValueError, "SLO"):
            outcomes(rows, summary)

    def test_idle_integral_checks_missing_transitions_and_wrong_snapshot(self):
        event = dict(kind="cache_idle", role="P", level=1, page_bytes=1 << 30, time=1., pages=1)
        trace = [event, dict(event, time=2., pages=2), dict(event, time=3.)]
        final = workers(kv_gpu_idle=1)
        self.assertEqual(check_idle(trace, 0., 6., workers(), final)["P1"], 6.)
        for bad in (trace[1:], trace[:-1], [dict(event, page_bytes=1024)]):
            with self.assertRaisesRegex(ValueError, "idle|Idle"):
                check_idle(bad, 0., 6., workers(), final)
        with self.assertRaisesRegex(ValueError, "eviction"):
            check_idle(trace, 0., 6., workers(), workers(kv_gpu_idle=1, kv_l1_evictions=1))

    def test_reuse_eviction_and_densities(self):
        rows = [row(0, [.02]), row(1, [.08])]
        events = [
            dict(kind="request", role="global", time=0., rid="0", client_id="0", block_size=256),
            dict(kind="cache_lookup", role="P", time=.1, rid="0", keys=["a", "b"], levels=[], matched_tokens=0),
            dict(kind="prefill_step", role="P", time=.2, rid="0", start=0, tokens=513),
            dict(kind="cache_idle", role="P", time=1., level=1, pages=1, page_bytes=1 << 30),
            dict(kind="cache_idle", role="P", time=2., level=1, pages=0, page_bytes=1 << 30),
            dict(kind="cache_evict", role="P", time=2., level=1, key="a", reason="watermark"),
            dict(kind="cache_idle", role="P", time=2., level=2, pages=1, page_bytes=1 << 30),
            dict(kind="request", role="global", time=3., rid="1", client_id="1", block_size=256),
            dict(kind="cache_idle", role="P", time=4., level=2, pages=0, page_bytes=1 << 30),
            dict(kind="cache_lookup", role="P", time=4., rid="1", keys=["a", "b"], levels=[2], matched_tokens=256),
            dict(kind="prefill_step", role="P", time=4.1, rid="1", start=256, tokens=257),
            dict(kind="cache_evict", role="P", time=6., level=1, key="b", reason="capacity"),
            dict(kind="token", role="D", rid="1", time=8.),
        ]
        summary = dict(slo=SLO, duration_s=8., succeeded=2, success_rate=1, slo_met=2, goodput_rps=.25)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, records in (("events", events), ("results", rows)):
                (folder / f"{name}.jsonl").write_bytes(b"\n".join(map(encode, records)))
            (folder / "results.summary.json").write_bytes(encode(summary))
            for name, data in (("before", workers()), ("after", workers(kv_l1_evictions=2))):
                (folder / f"{name}_metrics.json").write_bytes(encode(dict(workers=data)))
            result = audit(folder, dict(requests=2, duration_s=8.))
        self.assertEqual((result["eligible"], result["saved"], result["recomputed"]), (512, 256, 256))
        self.assertEqual((result["L1_wrong"], result["L1_observed"], result["L1_censored"]), (1, 1, 1))
        self.assertEqual((result["L1_density"], result["L2_density"]), (0, 128))
        self.assertEqual((result["cont_ttft_mean"], result["cont_ttft_p99"]), (80., 80.))
        self.assertEqual(result["cont_goodput_rps"], .125)
        more = dict(result, eligible=768, P2_idle_gib_s=6., L1_observed=3, L1_wrong=0)
        total = pool([result, more])
        self.assertEqual(total["reusable_hit_rate"], .4)
        self.assertEqual(total["L2_density"], 64)
        self.assertEqual(total["L1_wrong_eviction_rate"], .25)
        self.assertIsNone(total["L2_wrong_eviction_rate"])
        self.assertNotIn("cont_ttft_p99", total)

    def test_zero_denominator_and_missing_values(self):
        rounds = {i: dict(C=dict(k=x), D=dict(k=y))
                  for i, (x, y) in enumerate(((0., 2.), (10., 9.), (20., 22.), (None, 1.)))}
        s = paired(rounds, "k")
        self.assertEqual((s["n"], s["valid_pct"], s["up"], s["down"]), (3, 2, 2, 1))
        self.assertAlmostEqual(s["paired_pct"], 0.)
