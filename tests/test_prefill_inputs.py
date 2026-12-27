import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from pd.config import PDConfig
from pd.prefill_inputs import PrefillInputs
from pd.v2_workers import CacheWorker
from scripts.run_v2_matrix import jobs
from scripts.v2_plans import optimization_plans
from serve import ModelRunner, Request, SamplingParams, ScheduledRequest


class PrefillTests(unittest.TestCase):
    def test_inputs_and_row_selection(self):
        r = object.__new__(ModelRunner)
        r.cfg = SimpleNamespace(block_size=4, max_num_seqs=4, max_model_len=16)
        r.graphs = {}
        r.max_blocks_per_seq = 4
        r.block_table = torch.zeros((4, 4), dtype=torch.int32)
        for key in ("input_ids", "positions", "slot_mapping"):
            setattr(r, key, torch.zeros(16, dtype=torch.long))
        for key in ("query_start_loc", "cu_seqlens_k"):
            setattr(r, key, torch.zeros(5, dtype=torch.int32))
        r.model = Mock(side_effect=lambda ids, pos: torch.nn.functional.one_hot(ids, 32).float())
        r.model.logits.side_effect = lambda h: h

        def part(n, start, size):
            req = Request(str(n), list(range(1, n+1)), SamplingParams(temperature=0))
            req.block_ids = [3, 11, 14, 2][: (n+3)//4]
            return ScheduledRequest(req, start, size)

        batch = [part(7, 3, 3), part(8, 4, 4), part(10, 8, 1), part(3, 2, 1)]
        for subset in [batch, batch[:1], batch[1:2], batch[-1:], batch[::-1]]:
            r.packed_prefill = False
            n, ref, rows = r._prepare(subset)
            ids, pos = r.input_ids[:n].clone(), r.positions[:n].clone()
            expected, scores = r.run(subset)
            r.packed_prefill = True
            t, meta, selected = r._prepare(subset)
            self.assertEqual((t, selected, r._packed_rows.tolist()), (n, rows, rows))
            self.assertTrue(torch.equal(r._packed_ids, ids))
            self.assertTrue(torch.equal(r._packed_positions, pos))
            for key, value in vars(ref).items():
                other = getattr(meta, key)
                if isinstance(value, torch.Tensor):
                    self.assertEqual(other.dtype, value.dtype)
                    self.assertTrue(torch.equal(other, value))
                else:
                    self.assertEqual(other, value)
            actual, packed_scores = r.run(subset)
            self.assertEqual(actual, expected)
            if scores is None:
                self.assertIsNone(packed_scores)
            else:
                self.assertTrue(torch.equal(scores, packed_scores))

    def test_options_and_reset(self):
        for variant, mode in [("V1", "prefill"), ("B", "invalid"), ("C", "both")]:
            with self.assertRaises(ValueError):
                PDConfig("q", variant=variant, input_staging=mode)
        for rank in (0, 1):
            w = SimpleNamespace(rank=rank, engine=SimpleNamespace(runner=SimpleNamespace()))
            for mode in ("both", "prefill", "decode", "legacy"):
                w.cfg = PDConfig("q", variant="B", input_staging=mode, decode_execution="graph")
                CacheWorker.configure_inputs(w)
                self.assertEqual(w.engine.runner.packed_prefill, not rank and mode in ("both", "prefill"))
                self.assertEqual(w.engine.runner.persistent_decode, rank and mode in ("both", "decode"))

    def test_bounded_host_slots(self):
        obj = PrefillInputs(torch.zeros((4, 4), dtype=torch.int32), 16)
        guard = Mock()
        guard.query.return_value = False
        obj.fences[0] = guard
        obj.upload([1], [3], [2**36], [0, 1], [4], np.ones((1, 4)), [0])
        guard.synchronize.assert_called_once()
        guard.record.assert_called_once()
        with self.assertRaises(ValueError):
            obj.upload([1]*17, [0]*17, [0]*17, [0, 17], [17], np.ones((1, 4)), [])

    def test_metadata_stays_aligned_across_packed_shapes(self):
        obj = PrefillInputs(torch.zeros((16, 64), dtype=torch.int32), 1024)
        for b in range(1, 17):
            table = np.arange(b * 64, dtype=np.int32).reshape(b, 64)
            for t in (1023, 1024):
                data = np.arange(t)
                boundaries = np.linspace(0, t, b + 1, dtype=np.int32)
                lengths = np.diff(boundaries) + 13
                for n in (0, 1, b):
                    rows = (boundaries[1:1+n] - 1).tolist()
                    ids, pos, index, (slots, qsl, cuk, bt) = obj.upload(
                        data, data+1, data+2, boundaries, lengths, table, rows)
                    for part in (slots, qsl, cuk, bt):
                        self.assertEqual(part.data_ptr() % 16, 0)
                    for actual, expected in zip((ids, pos, slots, index, qsl, cuk, bt),
                            (data, data+1, data+2, rows, boundaries, np.cumsum([0, *lengths]), table)):
                        np.testing.assert_array_equal(actual.numpy(), expected)
                    self.assertLessEqual(bt.storage_offset() + bt.numel(),
                                         6*t + 2*n + 2*(b+1) + b*64 + 8)

        # At the exact capacity the three gaps can be 2, 3 and 3 words.
        obj = PrefillInputs(torch.zeros((16, 64), dtype=torch.int32), 1023)
        data = np.arange(1023)
        qsl = np.linspace(0, 1023, 17, dtype=np.int32)
        _, _, _, (_, _, _, bt) = obj.upload(data, data, data, qsl, np.diff(qsl),
                                            np.ones((16, 64)), qsl[1:]-1)
        self.assertEqual(bt.storage_offset() + bt.numel(), obj.packet.numel())

    def test_full_crossover(self):
        cfg = optimization_plans({}, {"settings": {}})
        controls = [j for key in ("inputs01", "inputs23") for j in jobs(cfg[key])]
        self.assertEqual(len(controls), 20)
        for seed in range(5):
            arms = [j["reset"] for j in controls if j["seed"] == seed]
            self.assertEqual({r.pop("input_staging") for r in arms}, {"prefill", "decode", "both", "legacy"})
            self.assertTrue(all(r == arms[0] and r["variant"] == "B" for r in arms))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_many_dynamic_packed_batches(self):
        stream = torch.cuda.Stream()
        saved = []
        with torch.cuda.stream(stream):
            obj = PrefillInputs(torch.zeros((4, 4), device="cuda", dtype=torch.int32), 1024)
            for i in range(47):
                n = [1024, 33, 1, 542, 127][i % 5]
                t = np.arange(n) + i
                table = np.arange(4, dtype=np.int32).reshape(1, 4) + i
                ids, pos, index, rest = obj.upload(t, t+2, t+2**33, [0, n], [n+i], table, [n-1])
                for part in rest:
                    self.assertEqual(part.data_ptr() % 16, 0)
                saved.append(([x.clone() for x in (ids, pos, index, *rest)],
                              [t, t+2, [n-1], t+2**33, [0, n], [0, n+i], table]))
        stream.synchronize()
        for observed, expected in saved:
            for actual, reference in zip(observed, expected):
                np.testing.assert_array_equal(actual.cpu().numpy(), reference)
