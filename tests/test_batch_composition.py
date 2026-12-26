import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from bench_pd import composition_snapshot
from pd.batch_composition import BatchComposition, enabled, measurement_delta


def row(prompt_len, total_tokens, start, count):
    return SimpleNamespace(req=SimpleNamespace(prompt_len=prompt_len, num_tokens=total_tokens),
                           num_computed=start, num_new=count)


class BatchCountsTest(unittest.TestCase):
    def test_one_token_prompt_and_cached_prompt_suffix_remain_prefill(self):
        counts = BatchComposition()
        counts.record([row(1, 1, 0, 1), row(257, 257, 256, 1)], False)
        pure = counts.snapshot()["pure_prefill"]
        self.assertEqual((pure["steps"], pure["prefill_rows"], pure["prefill_tokens"], pure["decode_rows"]),
                         (1, 2, 2, 0))

    def test_history_recompute_and_genuine_decode_are_separate(self):
        counts = BatchComposition()
        counts.record([row(3, 8, 2, 3), row(3, 8, 5, 1), row(3, 8, 7, 1)], False)
        mixed = counts.snapshot()["mixed"]
        self.assertEqual(mixed, dict(steps=1, prefill_rows=2, prefill_tokens=1,
                                     recompute_tokens=3, decode_rows=1, graph_replay_steps=0))

    def test_warmup_subtraction_and_snapshots_are_independent(self):
        counts = BatchComposition()
        batch = [row(3, 4, 3, 1)]
        counts.record(batch, True)
        before = {"D": counts.snapshot()}
        counts.record(batch * 3, False)
        counts.record(batch * 5, True)
        after = {"D": counts.snapshot()}
        result = measurement_delta(before, after)["D"]["pure_decode"]
        self.assertEqual((result["steps"], result["decode_rows"], result["graph_replay_steps"]), (2, 8, 1))
        with self.assertRaises(ValueError):
            measurement_delta(after, before)

    def test_diagnostic_is_opt_in(self):
        with patch.dict(os.environ, {"TINYSERVE_BATCH_COMPOSITION": "0"}):
            self.assertFalse(enabled())
        with patch.dict(os.environ, {"TINYSERVE_BATCH_COMPOSITION": "1"}):
            self.assertTrue(enabled())


class SnapshotTest(unittest.IsolatedAsyncioTestCase):
    async def test_fresh_idle_workers_after_warmup_on_both_topologies(self):
        snapshots = {}
        counts = BatchComposition().snapshot()

        def serve(request):
            host = request.url.host
            snapshots[host] = snapshots.get(host, 0) + 1
            stamp = 0 if snapshots[host] == 1 else time.monotonic()
            roles = ("P", "D") if host == "pd" else ("mixed",)
            key = "time" if host == "pd" else "snapshot_time"
            return httpx.Response(200, json={"workers": {role: {key: stamp, "requests": 0,
                                               "batch_composition": counts} for role in roles},
                                  "inflight_requests": 0, "transport": "nccl" if host == "pd" else "local"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
            result = await composition_snapshot(client, ["http://pd","http://replica0","http://replica1"])
        self.assertEqual(set(result), {"http://pd/P", "http://pd/D", "http://replica0/mixed", "http://replica1/mixed"})
        self.assertEqual(snapshots, {"pd": 2, "replica0": 2, "replica1": 2})
