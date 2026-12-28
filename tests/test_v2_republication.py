"""P-side duplicate KV must retain its metadata across later chunk publication."""
import unittest

import torch

from pd.v2_cache import RadixKV
from pd.v2_storage import Done
from tests.test_v2_cache import req


class RepublicationTest(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.kv = RadixKV([torch.zeros(2, 9, 2, 1, 1)], role="P", namespace="republication",
                          cpu_pages=8, weighted=True, prefill_history_progress=True,
                          clock=lambda: self.now)
        # Two simultaneous writers share only the first page at acquisition.
        # The first publishes the next two pages before the second finishes.
        first = req("first", range(7))
        self.writer = req("writer", range(9))
        self.assertEqual(self.kv.acquire(first, "first"), (0, 0))
        self.publish(first, 2, 101.)
        self.now = 102.
        self.assertEqual(self.kv.acquire(self.writer, "writer"), (1, 0))
        self.publish(first, 6, 103.)
        self.parent, *self.old = [self.kv._owner[p] for p in first.block_ids]
        self.kv.free_request(first)
        self.publish(self.writer, 4, 104.)
        self.publish(self.writer, 6, 105.)
        self.assertEqual([node.used for node in self.old], [104., 105.])
        self.assertEqual([self.kv._owner[p] for p in self.writer.block_ids[1:]], [None, None])

    def publish(self, request, tokens, now):
        self.now = now
        self.assertTrue(self.kv.ensure(request, tokens // self.kv.block_size))
        request.num_computed_tokens = tokens
        self.kv.publish(request, tokens, Done())
        self.kv.poll()

    def offload(self):
        # Keep the writer's three GPU pins. Reclaim the old leaf, then its
        # parent. Each transfer becomes visible only when the controller polls.
        for _ in range(2):
            self.kv.reclaim(self.kv.total - 3)
            self.kv.poll()
        self.assertEqual(self.kv.num_free, self.kv.total - 3)

    def prune(self):
        self.offload()
        for node in reversed(self.old):
            self.kv._evict(node, 2, "capacity")
        self.assertFalse(self.parent.children)

    def finish_writer(self):
        previous = self.writer.block_ids.copy()
        self.publish(self.writer, 8, 110.)
        self.assertEqual(previous, self.writer.block_ids[:3])
        self.assertEqual(self.kv._owner[self.writer.block_ids[3]].used, 110.)
        return [self.kv._owner[p] for p in previous[1:]]

    def test_recreated_pages_keep_their_distinct_original_access_times(self):
        self.prune()
        nodes = self.finish_writer()
        self.assertEqual(self.parent.used, 102.)
        self.assertEqual([n.used for n in nodes], [104., 105.])
        for n in nodes:
            self.assertIn("writer", n.sessions)
        # Only one observation of this request despite its three publications.
        self.assertEqual(self.kv._sessions["writer"].intervals, 0)
        self.kv.free_request(self.writer)
        self.assertEqual(len(self.kv._sessions["writer"].previous), 4)
        self.assertEqual(self.kv._score(nodes[1], self.now), 6.)

    def test_l2_only_pages_keep_their_history_on_takeover(self):
        self.offload()
        self.assertTrue(all(not n.gpu and n.host is not None for n in self.old))
        nodes = self.finish_writer()
        self.assertEqual(nodes, self.old)
        self.assertEqual([n.used for n in nodes], [104., 105.])
        for n in nodes:
            self.assertEqual(n.sessions, {"first", "writer"})

    def test_trim_keeps_only_the_retained_private_prefix(self):
        self.prune()
        self.kv.trim(self.writer, keep_pages=2)
        self.assertEqual(self.writer._v2_lease.private_used, {1: 104.})
        self.publish(self.writer, 6, 110.)
        retained, recomputed = (self.kv._owner[p] for p in self.writer.block_ids[1:])
        self.assertEqual((retained.used, recomputed.used), (104., 110.))
        self.assertEqual(retained.sessions, {"writer"})
        self.assertFalse(self.writer._v2_lease.private_used)

    def test_takeover_preserves_newer_access_and_adds_private_writer(self):
        self.prune()
        later = req("later", range(7))
        self.now = 106.
        self.assertEqual(self.kv.acquire(later, "later"), (1, 0))
        self.publish(later, 6, 107.)
        self.kv.free_request(later)
        self.offload()
        nodes = self.finish_writer()
        self.assertEqual(self.parent.used, 106.)
        for n in nodes:
            self.assertEqual(n.used, 107.)
            self.assertEqual(n.sessions, {"later", "writer"})

    def test_no_takeover_does_not_refresh_resident_pages(self):
        self.prune()
        later = req("later", range(7))
        self.now = 106.
        self.assertEqual(self.kv.acquire(later, "later"), (1, 0))
        self.publish(later, 6, 107.)
        canonical = [self.kv._owner[p] for p in later.block_ids[1:]]
        self.assertEqual(self.finish_writer(), [None, None])
        self.assertEqual(self.parent.used, 106.)
        for n in canonical:
            self.assertEqual(n.used, 107.)
            self.assertEqual(n.sessions, {"later"})


if __name__ == "__main__":
    unittest.main()
