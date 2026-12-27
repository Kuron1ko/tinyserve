"""D first-interval attribution uses the last submission known at token zero."""
import unittest

from scripts.analyze_v2_handoff import analyze, summarize


def event(t, kind, rid="a", **fields):
    return dict(kind=kind, role="D", rid=rid, time=t, **fields)


def batch(t, rid, number, lookahead=False):
    return event(t, "decode_batch", None, rids=[rid], batch=1,
                 batch_id=number, lookahead=lookahead)


def step(t, rid, number):
    return event(t, "decode_step", rid, batch_id=number, runner_start=t-1, runner_end=t-.5)


def experiment(*, layer="gpu", hit=256, prompt=1024):
    clients = {
        "a": dict(client_id="a", prompt_tokens=12, token_times_s=[0, 4, 6]),
        "b": dict(client_id="b", prompt_tokens=prompt, token_times_s=[0, 20]),
    }
    # The b progress update occurs AFTER the second batch, at the same clock
    # timestamp. It must not retroactively qualify that batch for one chunk.
    events = [
        event(0, "token", index=0),
        event(.1, "reserve_decision", "b", matched=hit, layer=layer),
        event(.2, "state", "b", state="reserved"),
        batch(1, "a", 1), batch(2, "a", 2, True),
        event(2, "state", "b", state="received_chunk", received_tokens=prompt),
        event(3, "state", "b", state="commit"), event(4, "token", "b", index=0),
        step(5, "a", 1), event(5.1, "token", index=1),
        batch(6, "b", 3, True), step(7, "a", 2), event(7.1, "token", index=2),
        step(8, "b", 3), event(9, "token", "b", index=1),
    ]
    return events, clients


class HandoffAnalysisTests(unittest.TestCase):
    def test_two_deep_first_and_later_tail(self):
        events, clients = experiment()
        counts, rows = analyze(iter(events), clients, 512)
        result = summarize(counts, rows)
        self.assertEqual(result["submission_depth"], {"1": 1, "2": 2})
        self.assertEqual(result["lookahead_batches"], 2)
        self.assertEqual(result["first"]["gaps"], 2)
        self.assertEqual(result["later"]["gaps"], 1)
        self.assertEqual(result["first"]["tail"], 1)
        self.assertEqual(result["later"]["tail"], 0)
        self.assertAlmostEqual(result["all"]["client_ms"]["p99"], 19680)
        self.assertEqual(result["first_depth"][2]["all"]["prior_ms"]["mean"], 3000)
        self.assertEqual(result["first_depth"][2]["all"]["remaining_d_ms"]["mean"], 2000)
        self.assertEqual(result["first_depth"][2]["all"]["submit_ms"]["mean"], 2000)
        self.assertEqual(rows[-1]["prior_batch"], 2)
        self.assertEqual(rows[-1]["remaining_at_last_submit"], 768)
        self.assertEqual(result["snapshots"]["one_chunk"]["lookahead_batches"], 0)
        self.assertEqual(result["snapshots"]["two_chunks"],
                         dict(lookahead_batches=1, depth_two_first=1, depth_two_first_tail=1))

    def test_positive_remaining_only_and_inclusive_bounds(self):
        for n, expected in ((0, 0), (256, 3), (512, 2), (1024, 1), (1025, 0)):
            with self.subTest(remaining=n):
                events, clients = experiment(hit=0, prompt=1536)
                events.insert(4, event(1.5, "state", "b", state="received_chunk",
                                       received_tokens=1536-n))
                result = summarize(*analyze(events, clients, 512))
                self.assertEqual(sum(s["depth_two_first"] for s in result["snapshots"].values()),
                                 expected)

    def test_cpu_and_retraction_are_separate_from_gpu_matches(self):
        for path in ("cpu", "retraction"):
            with self.subTest(path=path):
                events, clients = experiment(layer="cpu" if path == "cpu" else "gpu")
                if path == "retraction":
                    events.insert(8, event(4.5, "stall", "b", stall_event="pause", no_progress=False))
                result = summarize(*analyze(events, clients, 512))
                self.assertEqual(result["first_depth"][2]["paths"], {path: 1})
                stats = result["snapshots"]["two_chunks"]
                self.assertEqual(stats["lookahead_batches"], int(path == "retraction"))
                self.assertEqual(stats["depth_two_first"], 0)

    def test_unrelated_reservation_counts_once_and_never_credits_another_request(self):
        events, clients = experiment(hit=0, prompt=2048)
        for rid in "cd":
            clients[rid] = dict(client_id=rid, prompt_tokens=64, token_times_s=[.5])
            events[3:3] = [event(.5, "reserve_decision", rid, layer="gpu", matched=0),
                           event(.5, "state", rid, state="reserved")]
        for rid in "cd":
            events.extend([event(10, "state", rid, state="commit"), event(10, "token", rid, index=0)])
        result = summarize(*analyze(events, clients, 512))
        self.assertEqual(result["single_token"], 2)
        self.assertEqual(result["snapshots"]["one_chunk"],
                         dict(lookahead_batches=2, depth_two_first=0, depth_two_first_tail=0))

    def test_serial_unnumbered_batches_and_tied_client_tail(self):
        events = [event(0, "token", index=0), event(1, "decode_batch", None, rids=["a"], batch=1),
                  event(2, "decode_step", runner_start=1, runner_end=1.5), event(3, "token", index=1)]
        clients = {"a": dict(client_id="a", token_times_s=[0, 3])}
        result = summarize(*analyze(events, clients, 512))
        self.assertEqual(result["first_depth"][0]["all"]["gaps"], 1)
        self.assertEqual(result["tail"]["gaps"], 0)
        self.assertIsNone(result["later"]["client_ms"]["p99"])

    def test_inconsistent_input_is_not_mistaken_for_idle(self):
        events, clients = experiment()
        events[4]["lookahead"] = False
        with self.assertRaisesRegex(ValueError, "lookahead"):
            analyze(events, clients, 512)
        events, clients = experiment()
        events[5]["received_tokens"] = 255
        with self.assertRaisesRegex(ValueError, "received_tokens"):
            analyze(events, clients, 512)
