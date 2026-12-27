import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from pd.decode_inputs import prepare_decode
from serve import ModelRunner, Request, SamplingParams, ScheduledRequest


def runner(device="cpu"):
    obj = object.__new__(ModelRunner)
    obj.cfg = SimpleNamespace(block_size=4, max_num_seqs=5, max_model_len=16)
    obj.max_blocks_per_seq = 4
    obj.block_table = torch.zeros((5, 4), dtype=torch.int32, device=device)
    obj._decode_packet = None
    return obj


def row(name, position, pages):
    req = Request(name, [7] * position, SamplingParams(temperature=0))
    req.token_ids.append(11 + position)
    req.block_ids = list(pages)
    return ScheduledRequest(req, position, 1)


def legacy(ref, batch, pad, sources):
    # Reproduce the old _prepare loop without re-entering the fast path.
    n = max(len(batch), pad)
    ids, pos, slots, qsl, lengths, rows = [], [], [], [0], [], []
    table = np.zeros((n, ref.max_blocks_per_seq), dtype=np.int32)
    for i, step in enumerate(batch):
        start = step.num_computed
        pages = np.asarray(step.req.block_ids)
        p = np.arange(start, start + 1)
        ids.append(step.req.token_ids[start] if sources is None else sources[i])
        pos.extend(p.tolist())
        slots.extend((pages[p // 4] * 4 + p % 4).tolist())
        table[i, :len(pages)] = pages
        lengths.append(start + 1)
        qsl.append(qsl[-1] + 1)
        if sources is not None or step.completes_prompt:
            rows.append(i)
    for _ in range(len(batch), n):
        ids.append(0)
        pos.append(0)
        slots.append(0)
        lengths.append(1)
        qsl.append(qsl[-1] + 1)
    inputs = ref._stage_decode(ids, pos, slots, qsl, lengths, table)
    return n, inputs, qsl, lengths, rows


def visible(obj, result):
    # Compare all graph-visible bytes. Gaps beyond n in legacy torch.empty
    # packets are uninitialized and never passed to the model.
    n, inputs, *meta = result
    tensors = (obj._decode_rows[0, :n], obj._decode_rows[1, :n], *inputs)
    return [n, *meta], [t.clone() for t in tensors]


class DecodeInputTests(unittest.TestCase):
    def assert_packet(self, actual, expected):
        self.assertEqual(actual[0], expected[0])
        self.assertEqual(len(actual[1]), len(expected[1]))
        for lhs, rhs in zip(actual[1], expected[1]):
            self.assertEqual((lhs.dtype, lhs.shape), (rhs.dtype, rhs.shape))
            self.assertEqual(lhs.cpu().numpy().tobytes(), rhs.numpy().tobytes())

    def test_reorder_replacement_expansion_padding_and_fixed_addresses(self):
        obj, ref = runner(), runner()
        warm = legacy(obj, [], 5, None)
        addr = obj._decode_packet.data_ptr()
        a, b, c = row("a", 7, [4, 11]), row("b", 1, [1]), row("c", 12, [1, 3, 8, 9])

        def compare(batch, n, ids=None):
            result = prepare_decode(obj, batch, n, ids)
            self.assert_packet(visible(obj, result), visible(ref, legacy(ref, batch, n, ids)))
            self.assertEqual(addr, obj._decode_packet.data_ptr())
            for new, old in zip(result[1], warm[1]):
                self.assertEqual(new.data_ptr(), old.data_ptr())

        compare([a, b, c], 4)
        a.req.block_ids[0] = 7  # Same length, same last page and same request.
        compare([a, b, c], 4)
        a.req.block_ids[1] = 1 << 30  # Slot exceeds int32.
        compare([a, b, c], 4)
        compare([c, b], 4)
        compare([b], 1)
        a.req.block_ids.append(13)
        a.req.token_ids.append(37)
        compare([ScheduledRequest(a.req, 8, 1), c, b], 5)
        compare([b, a], 0)

    def test_future_rows_need_no_host_token(self):
        obj, ref = runner(), runner()
        a, b = row("a", 8, [1, 2, 3]), row("b", 3, [8])
        a.req.token_ids.pop()
        b.req.token_ids.pop()
        batch, sources = [a, row("new", 5, [5, 7]), b], (-2, 28, -1)
        result = prepare_decode(obj, batch, 4, sources)
        self.assert_packet(visible(obj, result), visible(ref, legacy(ref, batch, 4, sources)))
        self.assertEqual(result[-1], [0, 1, 2])

    def test_busy_slots_use_transient_storage(self):
        obj, ref = runner(), runner()
        for i in range(3):
            prepare_decode(obj, [row("old", i + 1, [i + 4])], 2, None)
            obj._decode_inputs.slots[-1].fence = Mock(query=Mock(return_value=False))
        pool = obj._decode_inputs.slots
        saved = [slot.host.clone() for slot in pool]
        batch = [row("new", 6, [2, 8])]
        result = prepare_decode(obj, batch, 2, None)
        self.assert_packet(visible(obj, result), visible(ref, legacy(ref, batch, 2, None)))
        self.assertEqual(len(pool), 3)
        for slot, before in zip(pool, saved):
            self.assertTrue(torch.equal(slot.host, before))
            slot.fence.synchronize.assert_not_called()

    def test_invalid_shapes(self):
        obj, a = runner(), row("a", 1, [1])
        for args in [([], 2, None), ([a], 6, None), ([a], 1, (1, 2)),
                     ([ScheduledRequest(a.req, 0, 2)], 1, None)]:
            with self.assertRaises(ValueError):
                prepare_decode(obj, *args)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_back_to_back_cuda_copies(self):
        obj, ref = runner("cuda"), runner()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        captured = []
        with torch.cuda.stream(stream):
            legacy(obj, [], 5, None)
            for i in range(60):
                n = i % 5 + 1
                batch = [row(str(j), 4 + j % 4, [i + 1, 100 + j]) for j in range(n)]
                sources = tuple(-j - 1 for j in range(n)) if i % 2 else None
                pad = 5 if n > 2 else 2
                actual = visible(obj, prepare_decode(obj, batch, pad, sources))
                expected = visible(ref, legacy(ref, batch, pad, sources))
                captured.append((actual, expected))
        stream.synchronize()
        for actual, expected in captured:
            self.assert_packet(actual, expected)


if __name__ == "__main__":
    unittest.main()
