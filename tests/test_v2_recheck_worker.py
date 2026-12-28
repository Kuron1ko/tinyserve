"""Exercise P scheduling, delayed uploads, grant trimming and trace accounting."""
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

from pd.policy import PrefillPolicy, Slice
from scripts.compare_v2_fixed import worker_stats
from tests.test_v2_deadlock import BLOCK, V2Prefill, controller, history, prompt


def prefill(enabled=True, mixed=False):
    p = controller("D", V2Prefill)
    p.cfg = replace(p.cfg, prefill_chunk_recheck=int(enabled), prefill_chunk_tokens=512,
                    max_batched_tokens=1024)
    p.rank, p.geometry = 0, "test"
    p.new_cache()
    p.scheduler = PrefillPolicy(512, 1024)
    history(p, 100, 4)
    for _ in range(4):
        p.kv.reclaim(p.kv.total)
        p.kv.poll()
    p.kv._drain[1] = True
    for rid, ids in [("long", prompt(100, 4) + [0])] + ([("short", [8] * 512)] if mixed else []):
        p.waiting.append(dict(kind="add", rid=rid, session=rid, ids=ids, params={},
                              deadline=time.monotonic() + p.cfg.request_timeout_s))
    p.admit()
    p.kv.poll()
    return p


class RecheckWorkerTest(unittest.TestCase):
    def test_mixed_plan_keeps_the_other_row_and_charges_the_original_budget(self):
        p = prefill(mixed=True)
        self.assertEqual(p.plan_prefill(), [Slice("short", 0, 512)])
        self.assertEqual(list(p.rechecks), ["long"])
        self.assertEqual(p.scheduler.jobs["long"].computed_tokens, 512)
        self.assertEqual(p.plan_prefill(), [])
        job = p.jobs["long"]
        self.assertEqual(job["req"].num_computed_tokens, 0)
        with patch("torch.cuda.Event"):
            self.assertEqual(p.poll_pending_bytes(), 2 * p.page_bytes)
        self.assertEqual(job["req"].num_computed_tokens, 512)
        self.assertEqual(job["req"].num_cached_tokens, 0)
        self.assertEqual(len(job["ready_chunks"]), 1)
        p.grant(job, dict(rid="long", matched=512, blocks=5))
        self.assertEqual(p.poll_pending_bytes(), 0)
        self.assertEqual(len(job["ready_chunks"]), 0)

    def test_reuse_without_a_forward_then_sample_only_the_last_token(self):
        p = prefill()
        self.assertEqual(p.plan_prefill(), [])
        with patch("torch.cuda.Event"):
            self.assertEqual(p.poll_pending_bytes(), 4 * p.page_bytes)
        self.assertEqual(p.plan_prefill(), [Slice("long", 1024, 1)])
        self.assertEqual(len(p.jobs["long"]["ready_chunks"]), 2)

    def test_cancel_releases_hidden_references_and_disabled_path_computes(self):
        p = prefill()
        p.plan_prefill()
        p.cancel("long", "cancel")
        p.release("long")
        p.kv.poll()
        self.assertFalse(p.rechecks)
        self.assertEqual(p.poll_pending_bytes(), 0)
        self.assertFalse(any(p.kv.ref_cnt[1:]))
        p = prefill(enabled=False)
        self.assertEqual(p.plan_prefill(), [Slice("long", 0, 1024)])
        self.assertFalse(p.rechecks)

    def test_verified_reuse_is_a_hit_and_not_a_forward(self):
        cfg = dict(prefill_chunk_recheck=1, pending_kv_bytes=100, resume_kv_bytes=20,
                   block_size=BLOCK, variant="D")
        row = dict(request_id="r", client_id="a", prompt_tokens=513, requested_output_tokens=1)
        events = [dict(kind="request", role="global", rid="r", client_id="a",
                       prompt_tokens=513, block_size=BLOCK)]
        events += [dict(kind="location", role="P", key=k, level=2, present=True,
                        replica_version=i) for i, k in enumerate(("a", "b"), 1)]
        for role in ("P", "D"):
            events.append(dict(kind="cache_lookup", role=role, rid="r", limit=2,
                               keys=["a", "b"], levels=[], matched_tokens=0, l1_pages=0, l2_pages=0))
        pin = dict(kind="cache_ref", rid="r", role="P", action="hit", recheck=True)
        events.extend([dict(pin, page=1), dict(pin, page=2)])
        moves = [dict(kind="cache_move", role="P", reason="chunk_recheck", direction="L2->L1",
                      page=i, key=k, bytes=4096) for i, k in enumerate(("a", "b"), 1)]
        events.extend(moves)
        events.extend([dict(kind="prefill_reuse", rid="r", role="P", start=0, tokens=512),
                       dict(kind="prefill_step", rid="r", role="P", start=512, tokens=1)])
        info = worker_stats(events, [row], cfg)
        self.assertEqual(info["p_rechecked_tokens"], 512)
        self.assertEqual(info["p_forward_tokens"], 1)
        self.assertEqual(info["p_hit_rate"], 512/513)
        with self.assertRaises(ValueError):
            worker_stats(events, [row], dict(cfg, prefill_chunk_recheck=0))
        with self.assertRaisesRegex(ValueError, "different L2 generation"):
            worker_stats(events[:5] + [dict(events[1], replica_version=5)] + events[5:], [row], cfg)
        events.remove(moves[0])
        with self.assertRaisesRegex(ValueError, "before all transfers"):
            worker_stats(events, [row], cfg)
