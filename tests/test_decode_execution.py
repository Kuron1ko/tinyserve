import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from pd.config import PDConfig


class GraphModeTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_graph_packet_offsets_and_async_reuse(self):
        import numpy as np
        from serve import ModelRunner
        runner = object.__new__(ModelRunner)
        runner.cfg = SimpleNamespace(max_num_seqs=5)
        runner.block_table = torch.zeros((5, 3), dtype=torch.int32, device="cuda")
        runner._decode_packet = None
        saved = []
        for i in range(40):
            n = 1 + i % 5
            ids = [42+i] * n
            pos = list(range(i, i+n))
            slots = [2**33 + i] * n
            qsl = list(range(n+1))
            lengths = [j+1 for j in pos]
            table = np.arange(n*3, dtype=np.int32).reshape(n, 3) + i
            views = runner._stage_decode(ids, pos, slots, qsl, lengths, table)
            observed = (runner._decode_rows[0, :n], runner._decode_rows[1, :n], *views)
            expected = (ids, pos, slots, qsl, [0, *np.cumsum(lengths)], table.tolist())
            saved.append(([x.clone() for x in observed], expected))
        for row, expected in saved:
            self.assertEqual(tuple(x.tolist() for x in row), expected)

    def test_opt_in_and_reference_rejection(self):
        self.assertEqual(PDConfig(model="unused").decode_execution, "eager")
        with self.assertRaisesRegex(ValueError, "graph-compatible"):
            PDConfig(model="unused", attention_backend="torch", decode_execution="graph")
        with self.assertRaisesRegex(ValueError, "eager or graph"):
            PDConfig(model="unused", decode_execution="invalid")

    def test_only_d_enables_graph_in_pd(self):
        from pd.worker import make_engine
        config = PDConfig(model="unused", decode_execution="graph")
        with patch("pd.worker.Engine"), patch("pd.worker.Config") as core:
            make_engine(config, "P")
            self.assertFalse(core.call_args.kwargs["use_cuda_graphs"])
            make_engine(config, "D")
            self.assertTrue(core.call_args.kwargs["use_cuda_graphs"])

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires CUDA and Triton")
    @torch.inference_mode()
    def test_graph_replay_on_decode_executor_with_dynamic_pages_and_padded_batch(self):
        from pd.decode import DecodeExecutor
        from serve import Config, Model, ModelRunner, Request, SamplingParams, ScheduledRequest
        cfg = Config(model="synthetic", block_size=256, max_model_len=768, max_num_seqs=5,
                     max_num_batched_tokens=256, dtype=torch.bfloat16, attention_backend="triton")
        architecture = SimpleNamespace(model_type="qwen2", hidden_size=64, intermediate_size=128,
            num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1, vocab_size=64,
            rms_norm_eps=1e-6, tie_word_embeddings=True)
        torch.manual_seed(3)
        model = Model(architecture, 768).cuda().to(torch.bfloat16).eval()
        with patch("serve.load_model", return_value=model):
            runner = ModelRunner(cfg)
        runner.allocate_kv_cache()
        runner.capture_cuda_graphs()
        self.assertEqual(runner.decode_metrics()["decode_graph_buckets"], [1, 2, 4, 5])
        cache = model.layers[0].self_attn.kv_cache
        params = SamplingParams(temperature=0)
        def item(i, context, pages):
            req = Request(str(i), [3] * context, params)
            req.token_ids.append(i + 5)
            req.block_ids = pages
            return ScheduledRequest(req, context, 1)
        batches = [[item(0, 256, [3, 4]), item(1, 1, [1]), item(2, 511, [2, 5])],
                   [item(2, 1, [7]), item(1, 510, [5, 9]), item(0, 257, [1, 6])]]
        # Distinct context contents let stale input lengths or physical pages affect logits.
        initial = torch.randn_like(cache)
        initial[:, 0].zero_()
        cache.copy_(initial)
        torch.cuda.synchronize()
        captured = runner.graphs
        runner.graphs = {}
        with torch.inference_mode():
            reference = []
            for batch in batches:
                cache.copy_(initial)
                tokens, logits = runner.run(batch)
                reference.append((tokens, logits.clone()))
        runner.graphs = captured
        executor = DecodeExecutor(runner, PDConfig(model="synthetic"), torch.device("cuda:0"))
        import_stream = torch.cuda.Stream()
        try:
            for batch, (tokens, ref_logits) in zip(batches, reference):
                with torch.cuda.stream(import_stream):
                    cache.copy_(initial)
                    imported = torch.cuda.Event()
                    imported.record()
                executor.submit(batch, {}, [imported])
                result = executor.results.get(timeout=30)
                result["done"].synchronize()
                self.assertEqual(result["tokens"], tokens)
                # Consume logits from the same dynamic page table and padded shape.
                _, graph_logits = runner.run(batch)
                torch.testing.assert_close(graph_logits, ref_logits, atol=.15, rtol=.025)
                torch.cuda.synchronize()
            self.assertEqual(runner.decode_metrics()["decode_graph_replays"], 4)
            prefill = Request("prompt", [17], params)
            prefill.block_ids = [11]
            runner.run([ScheduledRequest(prefill, 0, 1), batches[0][1]])
            self.assertEqual(runner.decode_metrics()["decode_graph_replays"], 4)
        finally:
            executor.close()


if __name__ == "__main__":
    unittest.main()
