import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from serve import Engine, ModelRunner, Request, SamplingParams, ScheduledRequest, sample
from pd.batch_composition import BatchComposition


class ChunkSamplingTests(unittest.TestCase):
    def setUp(self):
        self.runner = object.__new__(ModelRunner)
        self.runner.cfg = SimpleNamespace(block_size=4, max_num_seqs=4, max_model_len=16)
        self.runner.graphs = {}
        self.runner.decode_graph_replays = 0
        self.runner._decode_packet = None
        self.runner.max_blocks_per_seq = 4
        for name in ("input_ids", "positions", "slot_mapping", "query_start_loc", "cu_seqlens_k"):
            setattr(self.runner, name, torch.zeros(16, dtype=torch.long))
        self.runner.block_table = torch.zeros((4, 4), dtype=torch.int32)
        self.runner.model = Mock(side_effect=lambda ids, pos: torch.nn.functional.one_hot(ids, 16).float())
        self.runner.model.logits.side_effect = lambda hidden: hidden

    def part(self, name, ids, start, count):
        params = SamplingParams(temperature=0, return_logprobs=True, max_tokens=8)
        req = Request(name, ids, params)
        req.block_ids = [1, 2, 3, 4]
        return ScheduledRequest(req, start, count)

    def test_only_intermediate_chunks_still_run_forward(self):
        batch = [self.part("a", [1, 2, 3], 0, 2), self.part("b", [5, 6, 7], 0, 1)]
        with patch("serve.sample", wraps=sample) as sampler:
            self.assertEqual(self.runner.run(batch), ([], None))
            sampler.assert_not_called()
        self.assertEqual(self.runner.model.call_args.args[0].tolist(), [1, 2, 5])
        self.runner.model.logits.assert_not_called()

    def test_mixed_step_maps_tokens_parameters_and_logprobs(self):
        batch = [self.part("mid", [1, 2, 3], 0, 2), self.part("end", [4, 5, 6], 1, 2),
                 self.part("another-mid", [8, 9], 0, 1), self.part("dec", [10], 0, 1)]
        # Simulate a decode with its prompt KV already present.
        batch[-1].req.token_ids.append(11)
        batch[-1].num_computed = 1
        batch[1].req.params.forced_token_ids = [12]
        engine = object.__new__(Engine)
        engine.runner = self.runner
        engine.scheduler = Mock()
        engine.scheduler.schedule.return_value = batch
        engine.cfg = self.runner.cfg
        engine.stop_ids = set()
        engine.detok = {s.req.request_id: Mock() for s in batch}
        with patch("serve.sample", wraps=sample) as sampler:
            outputs = engine.step()
        self.assertEqual(self.runner.model.call_args.args[0].tolist(), [1, 2, 5, 6, 8, 11])
        logits, params = sampler.call_args.args
        self.assertEqual(logits.argmax(-1).tolist(), [6, 11])
        self.assertEqual([id(p) for p in params], [id(batch[i].req.params) for i in (1, 3)])
        self.assertEqual([o.request_id for o in outputs], ["end", "dec"])
        self.assertEqual([o.token_ids[-1] for o in outputs], [12, 11])
        self.assertEqual([o.logprobs[-1].argmax().item() for o in outputs], [6, 11])
        self.assertEqual([s.req.output_ids for s in batch[::2]], [[], []])

    def test_graph_padding_is_excluded_from_projection(self):
        batch = [self.part(str(i), [i], 1, 1) for i in range(3)]
        for item in batch:
            item.req.token_ids.append(7)
        graph = Mock()
        self.runner.graphs[4] = graph, torch.eye(16)[:4]
        self.runner.batch_composition = BatchComposition()
        tokens, logits = self.runner.run(batch)
        graph.replay.assert_called_once()
        self.assertEqual(tokens, [0, 1, 2])
        self.assertEqual(logits.shape, (3, 16))
        metrics = self.runner.decode_metrics()["batch_composition"]["pure_decode"]
        self.assertEqual((metrics["steps"], metrics["decode_rows"], metrics["graph_replay_steps"]), (1, 3, 1))

    def test_one_token_prefill_forces_eager_mixed_batch(self):
        self.runner.graphs[2] = Mock(), torch.eye(16)[:2]
        self.runner.batch_composition = BatchComposition()
        prefill = self.part("prefill", [2, 3], 1, 1)
        decode = self.part("decode", [4, 5], 2, 1)
        decode.req.token_ids.append(6)
        self.runner.run([prefill, decode])
        self.runner.graphs[2][0].replay.assert_not_called()
        metrics = self.runner.decode_metrics()["batch_composition"]["mixed"]
        self.assertEqual((metrics["steps"], metrics["prefill_tokens"], metrics["decode_rows"],
                          metrics["graph_replay_steps"]), (1, 1, 1, 0))
