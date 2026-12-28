import unittest

from scripts.analyze_v2_recheck_effect import STAGES, paired, paused_ms, summary


def item(initial, late, ms):
    return dict(signature=("a", "x", .2, 3, 256), initial=initial, late=late, tail=False, paused=0.,
                forward=2049-initial-late, output="y", ttft=ms,
                **{k: ms if k == "prefill_span" else 0. for k in STAGES})


class RecheckEffectTest(unittest.TestCase):
    def test_pause_is_a_subset_of_lookup_wait_even_across_forward_changes(self):
        edges = [dict(time=t, admission_paused=p)
                 for t, p in [(1., True), (2., True), (3., False), (5., True), (7., False)]]
        self.assertEqual(paused_ms(edges, 1.5, 5.5), 2000.)
        self.assertEqual(paused_ms(edges, 3., 5.), 0.)
        with self.assertRaises(ValueError):
            paused_ms(edges[:-1], 1., 2.)

    def test_initial_hits_can_offset_late_hits_and_move_the_gain_to_other_requests(self):
        off = {0: item(512, 0, 32.), 1: item(0, 0, 29.)}
        on = {0: item(0, 512, 33.), 1: item(256, 0, 25.)}
        rows = list(paired(off, on))
        self.assertEqual(rows[0]["net"], 0)
        values = summary(rows)
        self.assertEqual((values["late"], values["initial_delta"], values["net"]), (512, -256, 256))
        self.assertEqual(values["mean_delta_ms"]["ttft"], -1.5)
        self.assertEqual(values["improved"], 1)
        self.assertEqual(summary([]), {"requests": 0})

    def test_reject_unpaired_or_incomplete_measurements(self):
        off = {0: item(256, 0, 10.)}
        for on in ({}, {0: dict(item(256, 256, 8.), signature=())},
                   {0: dict(item(256, 256, 8.), forward=1793)}):
            with self.assertRaises(ValueError):
                list(paired(off, on))
        with self.assertRaises(ValueError):
            list(paired({0: item(0, 256, 8.)}, off))
