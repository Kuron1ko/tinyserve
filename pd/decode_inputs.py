"""Stage one-token graph batches at the addresses captured by ModelRunner."""

import numpy as np
import torch


class _Slot:
    """One CPU packet, immutable from H2D submission until its fence is ready."""

    def __init__(self, packet, size, width, *, reusable):
        self.host = torch.zeros(packet.numel(), dtype=packet.dtype, device="cpu",
                                pin_memory=packet.is_cuda)
        data = self.host.numpy()
        self.ids, self.positions, self.slots = data[:6 * size].view(np.int64).reshape(3, size)
        cu = 6 * size + size + 1
        # Every graph row, including padding, has exactly one query.
        data[6 * size:cu] = range(size + 1)
        self.cumulative = data[cu:cu + size + 1]
        self.table = data[cu + size + 1:].reshape(size, width)
        self.keys = [()] * size
        self.fence = torch.cuda.Event() if reusable and packet.is_cuda else None

    def set_pages(self, row, pages):
        # A request can change physical pages without changing length or identity.
        old = self.keys[row]
        if pages != old:
            n = len(pages)
            self.table[row, :n] = pages
            if n < len(old):
                self.table[row, n:len(old)] = 0
            self.keys[row] = pages


class _Packets:
    def __init__(self, runner):
        self.size = runner.cfg.max_num_seqs
        self.width = runner.max_blocks_per_seq
        self.split = 6 * self.size
        self.cu = self.split + self.size + 1
        self.base = self.cu + self.size + 1
        if runner._decode_packet is None:
            # Synthetic runners may not have gone through graph capture.
            runner._decode_packet = runner.block_table.new_empty(self.base + self.size * self.width)
            runner._decode_rows = runner._decode_packet[:self.split].view(torch.int64).view(3, self.size)
        self.packet = runner._decode_packet
        self.slots = []
        self.views = {}

    def acquire(self):
        for slot in self.slots:
            if slot.fence is None or slot.fence.query():
                return slot
        if len(self.slots) < 3:
            slot = _Slot(self.packet, self.size, self.width, reusable=True)
            self.slots.append(slot)
            return slot
        # Preserve the old event-aware PyTorch allocator fallback on saturation.
        # Never wait on an occupied slot or retain unbounded pinned storage.
        return _Slot(self.packet, self.size, self.width, reusable=False)

    def inputs(self, runner, n):
        if n not in self.views:
            self.views[n] = (
                runner._decode_rows[2, :n],
                self.packet[self.split:self.split + n + 1],
                self.packet[self.cu:self.cu + n + 1],
                self.packet[self.base:self.base + n * self.width].view(n, self.width),
            )
        return self.views[n]


def prepare_decode(runner, batch, pad_to, overlap_ids):
    """Prepare nonempty, single-token graph batches on the runner's decode stream."""
    n = max(len(batch), pad_to)
    if not batch or n > runner.cfg.max_num_seqs:
        raise ValueError("Expected a nonempty batch within the graph capacity")
    if overlap_ids is not None and len(overlap_ids) != len(batch):
        raise ValueError("Expected one token source per real decode row")
    packets = getattr(runner, "_decode_inputs", None)
    if packets is None or packets.packet is not runner._decode_packet:
        packets = runner._decode_inputs = _Packets(runner)
    host = packets.acquire()
    bs = runner.cfg.block_size
    lengths, rows = [], []
    total = 0
    for i, step in enumerate(batch):
        if step.num_new != 1:
            raise ValueError("Graph decode requires one token per request")
        pos = step.num_computed
        pages = tuple(step.req.block_ids)
        host.set_pages(i, pages)
        host.ids[i] = step.req.token_ids[pos] if overlap_ids is None else overlap_ids[i]
        host.positions[i] = pos
        host.slots[i] = pages[pos // bs] * bs + pos % bs
        lengths.append(pos + 1)
        total += pos + 1
        host.cumulative[i + 1] = total
        if overlap_ids is not None or step.completes_prompt:
            rows.append(i)
    for i in range(len(batch), n):
        host.set_pages(i, ())
        host.ids[i] = host.positions[i] = host.slots[i] = 0
        lengths.append(1)
        total += 1
        host.cumulative[i + 1] = total

    end = packets.base + n * packets.width
    packets.packet[:end].copy_(host.host[:end], non_blocking=True)
    if host.fence is not None:
        host.fence.record(torch.cuda.current_stream(packets.packet.device))
    return n, packets.inputs(runner, n), list(range(n + 1)), lengths, rows
