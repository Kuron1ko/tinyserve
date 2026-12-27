import unittest
from unittest.mock import patch

import torch

from pd.v2_cache import RadixKV, _Node, _Session
from scripts.check_v2_lru import CheckedCache, revisit


class SelectionCheckTests(unittest.TestCase):
    def test_contrary_rankings_check_the_selected_layer(self):
        events = []
        kv = CheckedCache([torch.zeros(2, 9, 2, 1, 4)], role="P", namespace="test",
                          weighted=True, l2_lru=True, cpu_pages=4,
                          emit=lambda kind, **kw: events.append((kind, kw)), clock=lambda: 10.)
        kv._sessions["hot"] = _Session(last=2., mean=8., intervals=3, m2=2., computed=7, reused=6)
        hot = _Node("old", used=2., sessions={"hot"})
        new = _Node("new", used=7.)
        missing = _Node("unknown", used=9., sessions={"gone"})
        for node in (hot, new, missing):
            self.assertEqual(revisit(node, kv._sessions, 10., 1.), kv._score(node, 10.))
        self.assertIs(kv._victim(iter([new, hot]), level=1), new)
        self.assertIs(kv._victim(iter([new, hot]), level=2), hot)
        self.assertEqual([(e["level"], e["different"]) for k, e in events if k == "victim_check"],
                         [(1, True), (2, True)])
        clock = kv._clock
        with patch.object(RadixKV, "_victim", return_value=new):
            with self.assertRaisesRegex(RuntimeError, "Unexpected L2"):
                kv._victim([new, hot], level=2)
        self.assertIs(kv._clock, clock)
