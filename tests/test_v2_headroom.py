import unittest
from unittest.mock import patch
from dataclasses import replace
from math import ceil

from pd.config import PDConfig
from pd_server import build_parser, config_from_args
from scripts.analyze_v2_headroom import accounting
from scripts.run_v2_matrix import jobs
from scripts.v2_plans import optimization_plans

if __package__:
    from .test_v2_deadlock import BLOCK, controller, enqueue, running
else:
    from test_v2_deadlock import BLOCK, controller, enqueue, running


class HeadroomCapTests(unittest.TestCase):
    def test_audit_uses_effective_reservation_including_locks(self):
        cfg = dict(block_size=256, headroom_tokens=256, max_model_len=4096, cap_headroom=1)
        row = dict(request_id="r", input_tokens=511, requested_output_tokens=2)
        grant = dict(kind="reserve_decision", role="D", rid="r", layer="cpu", x=1,
                     locked_pages=1, cpu_pages=1, headroom_tokens=1)
        wait = dict(kind="state", role="D", rid="r", state="wait_promote", time=2)
        end = dict(kind="occupancy", role="D", rid="r", reason="promotion", time=2.5)
        stats = accounting([row], [grant, wait, end], cfg)
        self.assertEqual(stats["target_pages"], 2)
        self.assertEqual(stats["wait_promote_s"], .5)
        self.assertEqual(stats["excess_pages"], 0)
        fixed = dict(grant, x=2, headroom_tokens=256)
        base = accounting([row], [fixed, wait, end], dict(cfg, cap_headroom=0))
        self.assertEqual(base["excess_pages"], 1)
        for events in ([fixed], [dict(grant, x=2)], [grant, wait], [grant, end],
                       [grant, grant], [grant, wait, dict(end, time=1)], []):
            with self.assertRaises(ValueError):
                accounting([row], events, cfg)

    def test_opt_in_only(self):
        self.assertEqual(PDConfig("q", variant="B").cap_headroom, 0)
        self.assertEqual(PDConfig("q", variant="B").headroom_tokens, BLOCK)
        for value in (-1, 2, True, 1., "1"):
            with self.assertRaises(ValueError):
                PDConfig("q", variant="B", cap_headroom=value)
        with self.assertRaises(ValueError):
            PDConfig("q", cap_headroom=1)
        p = build_parser()
        with patch("pd_server.torch.cuda.device_count", return_value=2):
            cfg = config_from_args(p, p.parse_args(["--model", "q", "--variant", "C", "--cap-headroom", "1"]))
        self.assertEqual(cfg.cap_headroom, 1)

    def test_prompt_boundaries_and_limit(self):
        for variant in ("A", "B0", "B", "C1", "C", "D"):
            w = controller(variant)
            for h in (0, 13, BLOCK):
                w.cfg = replace(w.cfg, headroom_tokens=h, cap_headroom=1)
                for size, outputs in [(255, 1), (255, 2), (255, 3), (256, 1), (256, 2),
                                      (257, 256), (257, 257), (512, 1024), (4095, 4)]:
                    job = enqueue(w, str(len(w.jobs)), list(range(size)), outputs)
                    required = min(h, outputs - 1, 4096 - size)
                    self.assertEqual(job["headroom"], required)
                    self.assertEqual(job["target"], ceil((size + required) / BLOCK))

    def test_promotion_threshold_changes_only_for_unreachable_pages(self):
        for flag, outputs, target, layer in [(0, 8, 6, "cpu"), (1, 8, 5, "gpu"), (1, 257, 6, "cpu")]:
            w = controller("B")
            w.cfg = replace(w.cfg, headroom_tokens=256, cap_headroom=flag, pressure_factor=1.2)
            running(w, "active", 3)  # seven available pages
            job = enqueue(w, "next", list(range(4*BLOCK + 20)), outputs)
            self.assertTrue(w.reserve(job))
            self.assertEqual((job["target"], job["layer"]), (target, layer))
            self.assertEqual(job["wire_target"], 4*BLOCK + 20)
            w.remove("next")
            self.assertEqual(w.kv.host_free, w.cfg.cpu_pages)
            self.assertEqual(sum(w.kv.ref_cnt), 3)

    def test_first_token_can_finish_without_expansion(self):
        w = controller("B0")
        w.cfg = replace(w.cfg, headroom_tokens=256, cap_headroom=1)
        job = enqueue(w, "first", list(range(BLOCK)), 1)
        self.assertTrue(w.reserve(job))
        self.assertEqual(len(job["req"].block_ids), 1)
        job.update(received_tokens=BLOCK, received_chunks=1, final=dict(chunks=1, first_token=7))
        w.maybe_commit(job)
        self.assertFalse(w.jobs)
        self.assertFalse(w.decoding)
        self.assertEqual(sum(w.kv.ref_cnt), 0)
        toks = [e for e in w.results.queue if e["kind"] == "token"]
        self.assertEqual([(e["token_id"], e["finish_reason"]) for e in toks], [(7, "length")])

    def test_fixed_controls_across_all_versions(self):
        plans = optimization_plans({}, {"settings": {}})
        group = [job for key in ("cap01", "cap23") for job in jobs(plans[key])]
        self.assertEqual(len(group), 50)
        for seed in range(5):
            rows = [x for x in group if x["seed"] == seed]
            self.assertEqual(rows[0]["reset"]["cap_headroom"], seed % 2)
            self.assertEqual({x["variant"] for x in rows[:5]}, {"A", "B0", "B", "C", "D"})
            for x, y in zip(rows[:5], rows[5:]):
                self.assertEqual(dict(x["reset"], cap_headroom=1-seed%2), y["reset"])
                self.assertEqual(y["reset"]["input_staging"], "prefill")
