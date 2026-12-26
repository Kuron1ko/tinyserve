import unittest

from pd.config import PDConfig
from pd.fifo_cost import head_forwards
from pd.policy import PrefillJob, PrefillPolicy


class ConstantModel:
    def __init__(self, callback=lambda batch: 10.0):
        self.callback = callback
        self.calls = []

    def estimate_ms(self, batch):
        self.calls.append(tuple(batch))
        return self.callback(batch)


def make(model, *jobs, threshold=0.0, slots=16):
    policy = PrefillPolicy(512, 1024, max_seqs=slots, long_compute_chunk_tokens=1024,
                           policy="fifo_cost", cost_model=model, cost_max_extra_ms=threshold)
    for args in jobs:
        policy.add(PrefillJob(*args))
    return policy


def pieces(plan):
    return [(s.request_id, s.count) for s in plan]


class FifoCostTests(unittest.TestCase):
    def test_model_required_only_by_opt_in_policy(self):
        with self.assertRaisesRegex(ValueError, "prefill-cost-model"):
            PDConfig(model="x", prefill_policy="fifo_cost")
        with self.assertRaisesRegex(ValueError, "calibrated"):
            PrefillPolicy(512, 1024, policy="fifo_cost")
        with self.assertRaisesRegex(ValueError, "finite"):
            make(ConstantModel(), threshold=float("nan"))
        self.assertEqual(PDConfig(model="x", prefill_policy="fifo", prefill_cost_model="absent").prefill_policy, "fifo")

    def test_all_changed_forwards_use_actual_context_and_final_row_projection(self):
        model = ConstantModel()
        p = make(model, ("head", 3524, 1024), ("short", 400))
        self.assertEqual(pieces(p.schedule()), [("head", 512), ("short", 400)])
        self.assertCountEqual(model.calls, [
            ((1024, 512, False), (0, 400, True)), ((1536, 1024, False),), ((2560, 964, True),),
            ((1024, 1024, False),), ((2048, 1024, False),), ((3072, 452, True), (0, 400, True))])
        self.assertEqual(p.policy_metrics()["fifo_cost_allowed_delta_ms_sum"], 0)
        self.assertEqual(p.policy_metrics()["fifo_slack_bypasses"], 1)

    def test_nominal_trajectories_match_real_fifo_until_the_head_finishes(self):
        for cached in (0, 256):
            for slots in (2, 3):
                jobs = [("head", 3524, 1024), ("next", 280), ("s", 400, cached), ("tail", 3072)]
                for bypass in (False, True):
                    with self.subTest(cached=cached, slots=slots, bypass=bypass):
                        p = make(ConstantModel(), *jobs, slots=slots)
                        short = p.jobs["next"]
                        expected = list(head_forwards(p.jobs["head"], short, 512, p, bypass=bypass))
                        # Replay the proposed first decision, then strict FIFO.
                        if not bypass:
                            p.policy = "fifo"
                        observed = []
                        while "head" in p.jobs:
                            lengths = {k: j.prompt_tokens for k, j in p.jobs.items()}
                            observed.append(tuple((s.start, s.count, s.start+s.count == lengths[s.request_id])
                                                  for s in p.schedule()))
                            p.policy = "fifo"
                        self.assertEqual(expected, observed)

    def test_protects_head_when_future_tail_is_more_expensive(self):
        # Immediate mixed step is cheaper (4 vs 10). The enlarged last step
        # costs 7 ms extra, so the full head completion forecast is 1 ms worse.
        penalties = {((0, 512, False), (0, 400, True)): 4, ((1536, 964, True),): 17}
        model = ConstantModel(lambda batch: penalties.get(tuple(batch), 10))
        p = make(model, ("long", 2500), ("short", 400))
        allocations = []
        self.assertEqual(pieces(p.schedule(lambda r, n: allocations.append((r, n)) or True)), [("long", 1024)])
        self.assertEqual(allocations, [("long", 1024)])
        self.assertEqual(p.policy_metrics()["fifo_cost_rejected_slower_delta_ms_sum"], 1)
        self.assertEqual(p.policy_metrics()["fifo_cost_rejected_slower"], 1)
        q = make(model, ("long", 2500), ("short", 400), threshold=1)
        self.assertEqual(pieces(q.schedule()), [("long", 512), ("short", 400)])

    def test_out_of_domain_falls_back_and_short_allocation_failure_is_distinct(self):
        for unsupported in (None, float("nan")):
            p = make(ConstantModel(lambda _: unsupported), ("a", 2500), ("b", 400))
            self.assertEqual(pieces(p.schedule()), [("a", 1024)])
            self.assertEqual(p.policy_metrics()["fifo_cost_rejected_uncovered"], 1)
            self.assertEqual(p.policy_metrics()["fifo_cost_allocation_fallbacks"], 0)
        p = make(ConstantModel(), ("a", 2500), ("b", 400))
        self.assertEqual(pieces(p.schedule(lambda rid, n: rid != "b")), [("a", 1024)])
        self.assertEqual(p.policy_metrics()["fifo_cost_allocation_fallbacks"], 1)
        self.assertEqual(p.policy_metrics()["fifo_slack_bypasses"], 0)
        self.assertEqual(p.jobs["b"].computed_tokens, 0)

    def test_no_candidate_when_nominal_slack_is_insufficient(self):
        model = ConstantModel()
        p = make(model, ("head", 3000), ("short", 450))
        self.assertEqual(pieces(p.schedule()), [("head", 1024)])
        self.assertFalse(model.calls)
        self.assertEqual(p.policy_metrics()["fifo_cost_candidates"], 0)


class FifoWaitCostTests(unittest.TestCase):
    def make(self, model, extra=0):
        p = PrefillPolicy(512, 1024, long_compute_chunk_tokens=1024, policy="fifo_wait_cost", cost_model=model)
        for rid, size in [("head", 2500), ("short", 400)] + [(str(i), 3000) for i in range(extra)]:
            p.add(PrefillJob(rid, size))
        return p

    def test_backlog_charge_reverses_decision_even_with_identical_trajectories(self):
        model = ConstantModel(lambda batch: 14 if batch[0] == (0, 512, False) else 10)
        # 30 ms FIFO end, 34 ms bypass end, 14 ms bypass first. Gain 16;
        # per-other-job charge 4. Equal gain/charge must stay strict FIFO.
        for extra, expected in [(0, True), (2, True), (3, False), (4, False)]:
            with self.subTest(extra=extra):
                p = self.make(model, extra)
                plan = p.schedule()
                self.assertEqual(len(plan) == 2, expected)
                m = p.policy_metrics()
                self.assertEqual(m["fifo_wait_cost_gain_request_ms_sum"], 16)
                self.assertEqual(m["fifo_wait_cost_charge_request_ms_sum"], 4*(1+extra))
                self.assertEqual(m["fifo_wait_cost_bypasses"], int(expected))
                self.assertEqual(m["fifo_wait_cost_rejected_charge"], int(not expected))

    def test_full_coverage_and_no_mutations_on_model_rejection(self):
        # An unsupported changed-context future step, despite known first steps.
        p = self.make(ConstantModel(lambda batch: None if batch[0] == (512, 1024, False) else 10))
        attempts = []
        self.assertEqual(pieces(p.schedule(lambda rid, n: attempts.append((rid, n)) or True)), [("head", 1024)])
        self.assertEqual(attempts, [("head", 1024)])
        self.assertEqual(p.policy_metrics()["fifo_wait_cost_rejected_uncovered"], 1)
        self.assertEqual(p.jobs["short"].computed_tokens, 0)

    def test_no_charge_for_negative_extra_time_and_separate_allocator_fallback(self):
        p = self.make(ConstantModel(lambda batch: 7 if batch[0] == (0, 512, False) else 10))
        self.assertEqual(pieces(p.schedule(lambda rid, n: rid == "head")), [("head", 1024)])
        m = p.policy_metrics()
        self.assertEqual(m["fifo_wait_cost_allowed"], 1)
        self.assertEqual(m["fifo_wait_cost_allowed_gain_request_ms_sum"], 23)
        self.assertEqual(m["fifo_wait_cost_allowed_charge_request_ms_sum"], 0)
        self.assertEqual(m["fifo_wait_cost_allocation_fallbacks"], 1)
        self.assertEqual(m["fifo_wait_cost_bypasses"], 0)

    def test_requires_model_but_no_extra_time_threshold(self):
        with self.assertRaisesRegex(ValueError, "fifo_wait_cost"):
            PDConfig(model="x", prefill_policy="fifo_wait_cost")
        with self.assertRaisesRegex(ValueError, "calibrated"):
            self.make(None)
        p = PrefillPolicy(512, 1024, policy="fifo_wait_cost", cost_model=ConstantModel(),
                          cost_max_extra_ms=float("nan"))
        self.assertEqual(p.policy, "fifo_wait_cost")


if __name__ == "__main__":
    unittest.main()
