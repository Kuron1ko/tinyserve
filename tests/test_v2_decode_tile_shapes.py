from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from pd.agentic import token_digest
from scripts.check_v2_decode_tile_shapes import _Dispatch, compare, cross_mode, verify
from scripts.check_v2_fixed_outputs import MODE


class DecodeTileShapesTest(unittest.TestCase):
    def test_no_decode_does_not_claim_equivalence_or_need_gpu(self):
        cases = {"fixed01/B/0/" + name: dict(turns=[dict(digest="input")], decode=[],
                                            expected_sha256=token_digest([23+i]), decode_tiles=i)
                 for i, name in enumerate(("off", "on"))}
        plan = dict(mode=MODE, switch="decode_tiles", plan_sha256="seed0", cases=cases)
        result = verify(plan, None, None)
        self.assertEqual(result["without_decode"], 2)
        self.assertEqual(result["decode_shapes"], 0)
        self.assertEqual(result["matching_shapes"], 0)
        self.assertEqual(result["reproduced"], 0)
        cases.pop("fixed01/B/0/on")
        with self.assertRaises(ValueError):
            verify(plan, None, None)

    def test_dispatch_checks_capture_and_forwards_to_real_launch(self):
        kernel = MagicMock()
        launch = kernel.__getitem__.return_value
        capture = MagicMock(side_effect=[False, True])
        wrapped = _Dispatch(kernel, True, capture)
        options = dict(PART_TOKENS=512, BN=64, PAGE_ALIGNED=True)
        for _ in range(2):
            result = wrapped[8, 12, 32]("q", **options)
            self.assertIs(result, launch.return_value)
        self.assertEqual(launch.call_count, 2)
        self.assertEqual(wrapped.calls, {8: 1})
        with self.assertRaisesRegex(RuntimeError, "dispatch"):
            wrapped[8, 12, 32]("q", **dict(options, PAGE_ALIGNED=False))
        with self.assertRaisesRegex(RuntimeError, "dispatch"):
            wrapped[8, 12]("q", **options)
        self.assertEqual(launch.call_count, 2)

    def check_case(self, original=0, replays=2, switch="decode_tiles", **changes):
        runner = SimpleNamespace(decode_graph_replays=500, cfg=SimpleNamespace(decode_tiles=False))
        graphs = [{1: "base"}, {1: "tiles"}]
        case = dict(decode=[1, 2], expected_sha256=token_digest([1, 2, 3]), **{switch: original})
        common = dict(tokens=[1, 2, 3], p_kv="p", d_kv="d", logits="scores")
        calls = []

        def replay(active, inputs, shape, mode, prefill_tiles):
            self.assertIs(shape, case)
            self.assertIs(active.graphs, graphs[len(calls)])
            self.assertTrue(prefill_tiles)
            self.assertEqual(mode, "prefill")
            self.assertFalse(active.cfg.decode_tiles)
            active.decode_graph_replays += replays
            calls.append(shape)
            return common if len(calls) == 1 else dict(common, **changes)

        with patch("scripts.check_v2_decode_tile_shapes.rows.replay", replay):
            return compare(runner, graphs, {}, case, switch)

    def test_qkv_uses_recorded_variant_and_stable_tiles(self):
        cases = {"a": dict(decode_tiles=1), "b": dict(decode_tiles=1, decode_qkv=1)}
        self.assertEqual(cross_mode(cases, "decode_qkv"), dict(decode_qkv=True, decode_tiles=True))
        with self.assertRaisesRegex(ValueError, "Mixed decode_qkv"):
            cross_mode(cases, "decode_tiles")
        self.assertEqual(self.check_case(1, switch="decode_qkv", tokens=[1, 2, 4]), (["tokens"], False))

    def test_hidden_hash_difference_with_unchanged_argmax(self):
        self.assertEqual(self.check_case(), ([], True))
        for key in ("logits", "d_kv", "p_kv"):
            self.assertEqual(self.check_case(**{key: "changed"}), ([key], True))

    def test_online_reproduction_is_separate_from_cross_check(self):
        self.assertEqual(self.check_case(0, tokens=[1, 2, 4]), (["tokens"], True))
        self.assertEqual(self.check_case(1, tokens=[1, 2, 4]), (["tokens"], False))

    def test_refuse_missing_graph_or_incomplete_hashes(self):
        for kwargs in (dict(replays=1), dict(tokens=[1, 2]), dict(d_kv=None)):
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                self.check_case(**kwargs)


if __name__ == "__main__":
    unittest.main()
