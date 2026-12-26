import asyncio
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from bench_pd import run
from pd.workloads import load_workload
from prepare_openthoughts import render_pair


class Tokenizer:
    def get_vocab(self):
        return {str(i):i for i in range(16)}

    def __len__(self):
        return 16


def fixture(directory):
    path = Path(directory)/"samples.jsonl"
    rows = [{"source_id":"a", "prompt_token_ids":[1,2], "input_tokens":2, "output_tokens":4},
            {"source_id":"b", "prompt_token_ids":[3,4,5], "input_tokens":3, "output_tokens":6}]
    data = "".join(json.dumps(row)+"\n" for row in rows).encode()
    vocab = json.dumps(Tokenizer().get_vocab(),ensure_ascii=False,sort_keys=True).encode()
    metadata = {"format_version":1,"dataset":"fixture","revision":"fixed",
                "data_sha256":hashlib.sha256(data).hexdigest(),
                "tokenizer_vocab_sha256":hashlib.sha256(vocab).hexdigest(),
                "selection":{"max_model_len":16}}
    path.write_bytes(data)
    path.with_suffix(".meta.json").write_text(json.dumps(metadata))
    return path


class WorkloadTests(unittest.TestCase):
    def test_order_and_targets_are_frozen_and_samples_are_not_repeated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture(directory)
            rows, metadata = load_workload(path,Tokenizer(),2)
            self.assertEqual([row["source_id"] for row in rows],["a","b"])
            self.assertEqual([row["output_tokens"] for row in rows],[4,6])
            self.assertEqual(metadata["replayed_samples"],2)
            with self.assertRaisesRegex(ValueError,"not repeated"):
                load_workload(path,Tokenizer(),3)

    def test_changed_file_and_wrong_tokenizer_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture(directory)
            tokenizer = Tokenizer()
            tokenizer.get_vocab = lambda: {"other":0}
            with self.assertRaisesRegex(ValueError,"vocabulary"):
                load_workload(path,tokenizer,2)
            with path.open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError,"hash"):
                load_workload(path,Tokenizer(),2)

    def test_context_limit_is_checked_before_sending(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture(directory)
            meta_path = path.with_suffix(".meta.json")
            metadata = json.loads(meta_path.read_text())
            metadata["selection"]["max_model_len"] = 5
            meta_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,"Invalid workload sample"):
                load_workload(path,Tokenizer(),2)

    def test_source_system_and_reference_reasoning_are_preserved(self):
        prompt, answer = render_pair({"system":"original system", "conversations":[
            {"from":"user","value":"question"},{"from":"assistant","value":"reasoning and answer"}]})
        self.assertEqual(prompt,"System: original system\n\nUser: question\n\nAssistant: ")
        self.assertEqual(answer,"reasoning and answer")

    def test_benchmark_sends_and_validates_each_samples_output_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fixture(directory)
            output = Path(directory)/"result.jsonl"
            sent = []

            async def handle(request):
                body = json.loads(request.content)
                if not body.get("stream"):
                    return httpx.Response(200,json={})
                sent.append(body)
                chunks = ["data: "+json.dumps({"id":f"request-{len(sent)}", "choices":[{"text":"x"}],"x_token_id":1})+"\n\n"
                          for _ in range(body["max_tokens"])]
                return httpx.Response(200,content="".join(chunks)+"data: [DONE]\n\n")

            args = SimpleNamespace(model="fixture",workload_file=str(path),requests=2,seed=0,
                urls="http://fixture",warmup_urls=None,rate=1e9,timeout=5,output=str(output),
                short_tokens=128,long_tokens=2048,short_fraction=.8,shared_prefix_tokens=0,output_tokens=128)
            client = httpx.AsyncClient
            with patch("bench_pd.AutoTokenizer.from_pretrained",return_value=Tokenizer()), \
                    patch("bench_pd.httpx.AsyncClient",side_effect=lambda **kw: client(transport=httpx.MockTransport(handle),**kw)), \
                    redirect_stdout(io.StringIO()):
                asyncio.run(run(args))
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(sorted(body["max_tokens"] for body in sent),[4,6])
            self.assertTrue(all(body["ignore_eos"] for body in sent))
            self.assertTrue(all(row["ok"] for row in rows))
            self.assertEqual({row["request_id"] for row in rows}, {"request-1", "request-2"})
            self.assertEqual([len(row["token_times_s"]) for row in rows],[4,6])
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertIsNone(summary["config"]["output_tokens"])
            self.assertEqual(summary["lengths"]["all"]["mean_requested_output_tokens"],5)
            self.assertEqual(summary["lengths"]["all"]["mean_received_output_tokens"],5)


if __name__ == "__main__":
    unittest.main()
