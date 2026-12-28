import unittest
from weakref import proxy

from scripts.analyze_v2_prefill_choices import choices
from scripts.v2_series import decode_mode


def event(t, kind, **fields):
    return dict(time=t, kind=kind, role="P", level=2, **fields)


def timeline():
    return [
        event(0, "location", key="a", replica_version=1, present=True),
        event(0, "location", key="b", replica_version=2, present=True),
        dict(time=.5, kind="request", role="global", rid="r"),
        event(1, "p_leaf_choice", lru="a", lru_version=1, scored="b",
              scored_version=2, picked="b", candidates=2, selection_s=1),
        event(1.1, "cache_evict", key="b", version=2),
        event(1.2, "location", key="b", replica_version=2, present=False),
        event(6, "cache_lookup", rid="r", limit=1, keys=["a", "b"]),
    ]


class ChoiceAuditTests(unittest.TestCase):
    def test_boundary_and_censoring(self):
        stats = choices(timeline(), "D", 6)["L2"]
        self.assertEqual(stats["lru_only"], 1)
        self.assertEqual(stats["lru_only_submitted"], 1)
        self.assertEqual(stats["lru_only_survived"], 1)
        self.assertEqual(choices(timeline(), "D", 5.99)["L2"]["censored"], 1)
        rows = timeline()
        rows[-1]["limit"] = 2
        self.assertEqual(choices(rows, "D", 6)["L2"]["both"], 1)

    def test_repeated_opportunity_and_reload(self):
        rows = timeline()
        rows.insert(4, dict(rows[3], time=1.05, selection_s=1.05))
        rows[-1:-1] = [event(2, "location", key="a", replica_version=1, present=False),
                       event(3, "location", key="a", replica_version=9, present=True)]
        stats = choices(rows, "D", 7)["L2"]
        self.assertEqual(stats["lru_only"], 2)
        self.assertEqual(stats["lru_only_unique"], 1)
        self.assertEqual(stats["lru_only_survived"], 0)

    def test_reject_wrong_arm_and_unpublished_candidates(self):
        with self.assertRaises(ValueError):
            choices(timeline(), "C", 10)
        rows = timeline()
        rows[3]["lru_version"] = 3
        with self.assertRaisesRegex(ValueError, "live"):
            choices(rows, "D", 10)
        for extra in (dict(audit_send_done=True), dict(audit_lru_selection=True),
                      dict(suites=[dict(variants=["C"])])):
            cfg = dict(audit_prefill_choices=True, suites=[dict(variants=["C", "D"])])
            with self.assertRaisesRegex(ValueError, "isolated"):
                decode_mode({**cfg, **extra})

    def test_victim_is_always_the_production_winner(self):
        try:
            from pd.v2_cache import RadixKV, _Node, _Session
            from scripts.check_v2_prefill_choices import trace_choice
        except ModuleNotFoundError as err:
            if err.name == "torch":
                self.skipTest("requires torch")
            raise
        kv = RadixKV.__new__(RadixKV)
        kv.role = "P"
        kv.l2_lru = kv.l2_recency = False
        kv.epsilon = 1.
        clock = kv._clock = lambda: 10.
        logged = []
        kv._emit = lambda kind, **event: logged.append(event)
        kv._sessions = {"s": _Session(last=0., mean=10., intervals=1, computed=1, reused=1)}
        a = _Node("a", None, used=0., sessions={"s"}, replicas={2: 2})
        b = _Node("b", None, used=5., replicas={2: 3})
        for weighted, expected in ((True, b), (False, a)):
            kv.weighted = weighted
            self.assertIs(trace_choice(proxy(kv), [a, b], 2), expected)
            self.assertIs(kv._clock, clock)
            self.assertEqual((logged[-1]["lru"], logged[-1]["scored"]), ("a", "b"))
            self.assertEqual(logged[-1]["picked"], expected.key)
