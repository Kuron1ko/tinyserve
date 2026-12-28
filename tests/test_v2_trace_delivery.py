import io
import json
import pickle
import unittest

from pd.event_batch import unpack_events
from scripts.bench_v2_trace_delivery import benchmark, pack, select_windows, summarize, window


class TraceDeliveryTest(unittest.TestCase):
    def setUp(self):
        self.metadata = [
            dict(kind="cache_ref", role="P", rid="a", page=1),
            dict(kind="location", role="P", version=3, level=2),
            dict(kind="cache_move", role="D", reason="restore"),
            dict(kind="request", role="global"),
            dict(kind="cache_ref", role="D", rid="b", page=3),
        ]
        first = dict(kind="token", index=1, rid="b", role="D", time=1.0)
        self.events = [dict(kind="config"), first, *self.metadata, dict(first, index=2, time=1.02)]
        self.row = dict(trace="events.jsonl", token_index=2, prev_token_line=2, token_line=8,
                        p_records=2, d_records=2, d_start_s=1.0, d_end_s=1.02, client_over=True)

    def test_metadata_never_crosses_a_role_or_nonmetadata_boundary(self):
        selected = window(self.events, self.row)
        payloads = [unpack_events(pickle.loads(b), 32) for b in pack(selected, 32)]
        self.assertEqual(list(map(len, payloads)), [2, 1, 1])
        self.assertEqual(len(pack(selected, 1)), 4)
        self.assertEqual([x for p in payloads for x in p], self.metadata[:3]+self.metadata[-1:])
        self.assertEqual(len(select_windows([self.row], 2)), 1)
        for edit in (dict(client_over=False), dict(token_index=1)):
            self.assertFalse(select_windows([dict(self.row, **edit)], 2))

    def test_bounds_and_metadata_counts_are_checked(self):
        for edit in (dict(prev_token_line=0), dict(prev_token_line=3), dict(d_records=4),
                     dict(token_index=3), dict(d_end_s=1.04)):
            with self.assertRaises(ValueError):
                window(self.events, dict(self.row, **edit))

    def test_lookup_is_unbatched_but_counted(self):
        rows = [self.metadata[0], dict(kind="cache_lookup", role="P"), self.metadata[1]]
        frames = pack(rows, 32)
        self.assertEqual([pickle.loads(x) for x in frames], rows)

    def test_output_must_round_trip_before_timing(self):
        with self.assertRaises(ValueError):
            benchmark(self.metadata, 32, io.StringIO(), lambda e: b"{}", 6)
        result = benchmark(self.metadata, 32, io.StringIO(), lambda e: json.dumps(e).encode(), 6)
        self.assertEqual((result["events"], result["packets"]), (4, 3))
        self.assertEqual(summarize([]), {"windows": 0})
