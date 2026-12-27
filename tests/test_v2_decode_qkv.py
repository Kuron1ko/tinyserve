from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serve import Attention, Config, ModelRunner


class DecodeQKVTest(unittest.TestCase):
    @staticmethod
    def attention(model_type="qwen2"):
        cfg = SimpleNamespace(model_type=model_type, num_attention_heads=12, hidden_size=384,
                              num_key_value_heads=2, rms_norm_eps=1e-6)
        return Attention(cfg, 0).eval()

    def test_pack_keeps_individual_parameter_names_shapes_and_storage(self):
        a = self.attention()
        before = {key: value.clone() for key, value in a.state_dict().items()}
        x = torch.randn(4, 384)
        projections = (a.q_proj, a.k_proj, a.v_proj)
        orig = [p(x) for p in projections]
        a.pack_decode_qkv()
        ptr = a._qkv_weight.data_ptr()
        a.pack_decode_qkv()
        self.assertEqual(ptr, a._qkv_weight.data_ptr())
        self.assertEqual(a._qkv_widths, (384, 64, 64))
        self.assertEqual(before.keys(), a.state_dict().keys())
        for key, value in a.state_dict().items():
            self.assertTrue(torch.equal(before[key], value))
        for name in ("weight", "bias"):
            packed = getattr(a, "_qkv_" + name)
            pieces = packed.split(a._qkv_widths)
            for p, view in zip(projections, pieces):
                self.assertTrue(getattr(p, name).is_contiguous())
                self.assertEqual(view.data_ptr(), getattr(p, name).data_ptr())
        for p, value in zip(projections, orig):
            self.assertTrue(torch.equal(value, p(x)))
        dense = torch.nn.functional.linear(x, a._qkv_weight, a._qkv_bias)
        torch.testing.assert_close(dense, torch.cat(orig, -1), rtol=2e-5, atol=2e-6)

    def test_does_not_pack_incompatible_architectures(self):
        for model_type in ("qwen3", "llama"):
            with self.assertRaisesRegex(ValueError, "Qwen2"):
                self.attention(model_type).pack_decode_qkv()

    def test_config_and_load_guards(self):
        self.assertFalse(Config(model="test", attention_backend="torch").decode_qkv)
        with self.assertRaisesRegex(ValueError, "decode_qkv"):
            Config(model="test", attention_backend="torch", decode_qkv=True)
        cfg = SimpleNamespace(seed=0, model="test", dtype=torch.bfloat16, max_model_len=4096,
                              fused_rope=True, decode_qkv=True)
        model = SimpleNamespace(cfg=SimpleNamespace(model_type="llama"), layers=[])
        with patch("serve.load_model", return_value=model):
            with self.assertRaisesRegex(ValueError, "Qwen2"):
                ModelRunner(cfg)


if __name__ == "__main__":
    unittest.main()
