"""Single-stream input staging for an eager prefill runner."""
import numpy as np
import torch


class PrefillInputs:
    """One GPU packet plus three independent, fenced CPU staging slots.

    The forward, row selection and next upload run on the same CUDA stream.
    Host buffers only wait for their own upload on wraparound, never for
    the forward using the data. Dynamic offsets keep short uploads small.
    """

    def __init__(self, table, max_tokens):
        self.max_tokens = max_tokens
        self.max_rows, self.width = table.shape
        # int64 ids, positions, slots, final rows; int32 boundaries and table.
        # Triton specializes tensor pointers by alignment. Reserve at most
        # 2+3+3 extra int32 words for QSL, CUK and BT, respectively.
        words = 6 * max_tokens + 2 * self.max_rows + 2 * (self.max_rows + 1) + table.numel() + 8
        self.packet = table.new_empty(words, dtype=torch.int32)
        self.buffers = [torch.empty(words, dtype=torch.int32, device="cpu",
                                    pin_memory=table.is_cuda) for _ in range(3)]
        self.fences = [torch.cuda.Event() if table.is_cuda else None for _ in self.buffers]
        self.index = 0

    def upload(self, ids, positions, slots, qsl, lengths, table, rows):
        t, b = len(ids), len(lengths)
        if (t > self.max_tokens or b > self.max_rows or len(rows) > b
                or table.shape != (b, self.width)):
            raise ValueError("Prefill input exceeds packet capacity")
        split = 2 * (3 * t + len(rows))
        # Keep every metadata pointer in the same 16-byte alignment class
        # as the warmup tensors, regardless of final rows and batch size.
        start = (split + 3) & ~3
        stride = (b + 4) & ~3
        cu = start + stride
        base = cu + stride
        end = base + b * self.width
        host, fence = self.buffers[self.index], self.fences[self.index]
        self.index = (self.index + 1) % len(self.buffers)
        if fence is not None and not fence.query():
            fence.synchronize()
        data = host.numpy()
        large = data[:split].view(np.int64)
        large[:3*t].reshape(3, t)[:] = (ids, positions, slots)
        large[3*t:] = rows
        data[start:start+b+1] = qsl
        data[cu] = 0
        np.cumsum(lengths, out=data[cu+1:cu+b+1])
        data[base:end] = table.reshape(-1)
        packet = self.packet
        packet[:end].copy_(host[:end], non_blocking=True)
        if fence is not None:
            fence.record()
        long_data = packet[:split].view(torch.int64)
        return (long_data[:t], long_data[t:2*t], long_data[3*t:],
                (long_data[2*t:3*t], packet[start:start+b+1], packet[cu:cu+b+1],
                 packet[base:end].view(b, self.width)))
