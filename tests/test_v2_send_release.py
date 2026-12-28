"""Completion observations can lag D commit and overlap subsequent P work."""
import unittest

from scripts.analyze_v2_first_token import STAGES
from scripts.analyze_v2_send_release import analyze, summarize


def request(index=0, *, offset=0., full=False, last=.23, done=.24, ttft=.1):
    rid = f"req{index}"
    row = dict(request_id=rid, index=index, prompt_tokens=512, token_times_s=[ttft], ttft_ms=1000*ttft)
    events = []

    def emit(kind, role, t, **fields):
        events.append(dict(kind=kind, role=role, rid=rid, time=offset+t, **fields))

    emit("request", "global", 0., block_size=256)
    emit("cache_lookup", "P", .01, levels=[])
    emit("reserve_decision", "D", .018, matched=512 if full else 0)
    emit("prefill_step", "P", .025, start_s=offset+.02, start=0, tokens=256)
    emit("prefill_step", "P", .045, start_s=offset+.04, start=256, tokens=256)
    if not full:
        for seq, submitted, observed in ((0, .03, .04), (1, .05, last)):
            emit("state", "P", submitted, state="transferring", chunk_seq=seq)
            emit("state", "D", submitted+.005, state="received_chunk",
                 chunk_seq=seq, received_tokens=(seq+1)*256)
            emit("transfer", "P", observed, chunk_seq=seq)
    emit("state", "D", .08, state="commit")
    emit("token", "D", .09, index=0)
    emit("state", "P", done, state="done")
    return row, sorted(events, key=lambda e: e["time"])


class SendReleaseTests(unittest.TestCase):
    def test_stages_overlap_receipts_and_unique_batch_starts(self):
        trials = [request(), request(1, offset=.1, ttft=.11), request(2, offset=.1, ttft=.12)]
        events = sorted((e for _, batch in trials for e in batch), key=lambda e: e["time"])
        result = analyze([r for r, _ in trials], events)
        own = result["details"][0]
        self.assertAlmostEqual(own["first_transferring_to_commit_ms"], 50.)
        self.assertAlmostEqual(own["commit_to_done_ms"], 160.)
        self.assertAlmostEqual(own["commit_to_last_transfer_positive_ms"], 150.)
        self.assertEqual(own["new_p_forwards"], 2)
        self.assertEqual(result["windows"]["commit_to_done_ms"]["over_100ms"], 3)
        self.assertEqual(result["tail_indices"], [1, 2])
        self.assertAlmostEqual(result["ttft_p99"]["ttft"], 119.8)
        for field in ("ttft_mean", "ttft_p99"):
            self.assertAlmostEqual(sum(result[field][k] for k in STAGES), result[field]["ttft"])

    def test_full_hit_is_a_missing_transfer_sample_not_zero(self):
        row, events = request(full=True)
        full = analyze([row], events)
        self.assertEqual(full["no_transfer"], 1)
        self.assertEqual(full["windows"]["commit_to_done_ms"]["samples"], 1)
        key = "commit_to_last_transfer_positive_ms"
        self.assertIsNone(full["windows"][key]["mean"])
        self.assertIsNone(summarize([full])["windows"][key]["p99"])
        row, events = request(last=.06, done=.079)
        early = analyze([row], events)
        self.assertEqual(early["windows"][key]["mean"], 0)
        self.assertEqual(early["done_before_commit"], 1)
        self.assertAlmostEqual(early["windows"]["commit_to_done_ms"]["mean"], -1.)
        combined = summarize([full, early])
        self.assertEqual(combined["requests"], 2)
        self.assertEqual(combined["windows"][key]["samples"], 1)
        self.assertEqual(combined["windows"][key]["nonempty_rounds"], 1)

    def test_reject_missing_or_duplicate_receipts_and_markers(self):
        row, events = request()
        for i, event in enumerate(events):
            if event["kind"] == "prefill_step":
                continue  # compare_v2_fixed checks the continuity of the entire prefill.
            with self.subTest(event=event), self.assertRaises(ValueError):
                analyze([row], events[:i] + events[i+1:])
            with self.subTest(duplicate=event), self.assertRaises(ValueError):
                analyze([row], events[:i] + [event] + events[i:])

    def test_reject_dropped_tail_and_impossible_timing(self):
        row, events = request()
        truncated = [e for e in events if e.get("chunk_seq") != 1]
        with self.assertRaisesRegex(ValueError, "Incomplete D prompt"):
            analyze([row], truncated)
        with self.assertRaises(ValueError):
            analyze([row], [e for e in events if "chunk_seq" not in e])
        row, events = request(last=.25, done=.2)
        with self.assertRaises(ValueError):
            analyze([row], events)
