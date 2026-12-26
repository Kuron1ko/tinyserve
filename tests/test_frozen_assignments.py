import asyncio
from argparse import Namespace
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from frozen_assignments import check_replicas, engine_args, load_source, validate_plan


class FrozenAssignmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "results.jsonl"
        self.workload = self.folder / "workload.jsonl"
        self.seed, self.rate = 4, 5000
        self.router = "http://router"
        self.backends = ["http://replica0", "http://replica1"]
        self.samples = [dict(source_id=f"id:{i}", input_tokens=1, prompt_token_ids=[10+i], output_tokens=2) for i in range(3)]
        self.write_lines(self.workload,self.samples)
        self.sha = hashlib.sha256(self.workload.read_bytes()).hexdigest()
        self.rows, clock, rng = [], 0., random.Random(self.seed)
        for i, dest in enumerate([1, 1, 0]):
            self.rows.append(dict(index=i, ok=True, url=self.router, workload_source_id=f"id:{i}", prompt_tokens=1,
                                  requested_output_tokens=2, planned_arrival_s=clock, backend_index=str(dest), route_sequence=str(i)))
            clock += rng.expovariate(self.rate)
        self.write_lines(self.source,self.rows)
        config = dict(urls=self.router, warmup_urls=",".join(self.backends), seed=self.seed, rate=self.rate, requests=3)
        summary = dict(config=config, requests=3,succeeded=3,failed=0, workload={"data_sha256":self.sha})
        self.source.with_suffix(".summary.json").write_text(json.dumps(summary))
        (self.folder / "commands.json").write_text("{}")
        for name, assigned in (("before",[0,0]),("after",[1,2])):
            meta=dict(router=dict(policy="most_free_kv",backends=self.backends,assigned=assigned,arrivals=sum(assigned)),
                      replicas=[{},{}])
            (self.folder / f"{name}_metrics.json").write_text(json.dumps(meta))

    def write_lines(self, path, rows):
        path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")

    def source_plan(self, seed=None, rate=None):
        return load_source(self.source, self.workload, self.sha, 3, self.seed if seed is None else seed,
                           self.rate if rate is None else rate)[0]

    def test_wrong_request_or_backend_cannot_replay(self):
        plan = self.source_plan()
        self.assertEqual([r[-1] for r in plan["rows"]], [1,1,0])
        for key, value in (("index",0),("workload_source_id","other"),("prompt_tokens",17),("requested_output_tokens",99),
                           ("planned_arrival_s",0.2),("backend_index",None),("backend_index","2"),("route_sequence","0")):
            with self.subTest(key=key):
                changed = [dict(r) for r in self.rows]
                changed[1][key] = value
                self.write_lines(self.source,changed)
                with self.assertRaises(ValueError):
                    self.source_plan()
        self.write_lines(self.source,self.rows)
        for kwargs in (dict(seed=10),dict(rate=16)):
            with self.assertRaises(ValueError):
                self.source_plan(**kwargs)
        with self.assertRaisesRegex(ValueError, "SHA"):
            validate_plan(dict(plan, assignment_sha256="x"), [(s["source_id"],1,2) for s in self.samples],
                          [r["planned_arrival_s"] for r in self.rows], self.seed,self.rate,self.sha)

    def test_model_settings_and_port(self):
        a = ["python","-u","baseline_server.py","--device","0","--port","8001","--decode-execution","graph"]
        b = a.copy()
        b[6] = "18901"
        self.assertEqual(engine_args(a),engine_args(b))
        attrs = dict(device=0,model="q",attention_backend="triton",decode_execution="graph",decode_graph_buckets=[1,2],
                     max_model_len=8192,block_size=256,total_kv_blocks=1024)
        c = [attrs,dict(attrs,device=1)]
        check_replicas(c,c)
        with self.assertRaisesRegex(ValueError,"block_size"):
            check_replicas(c,[dict(attrs,block_size=16),c[1]])

    def test_warmup_and_sse_contacts_the_frozen_destinations(self):
        import bench_pd
        import httpx
        plan = self.source_plan()
        planfile = self.folder / "plan.json"
        planfile.write_text(json.dumps(plan))
        out = self.folder / "direct" / "results.jsonl"
        args = Namespace(model="q", seed=self.seed,rate=self.rate,requests=3,timeout=2,workload_file=str(self.workload),
                         urls=",".join(self.backends),warmup_urls=",".join(self.backends),
                         assignment_plan=str(planfile),output=str(out))
        warm, measured = [], {}
        def serve(request):
            payload = json.loads(request.content)
            host = request.url.host
            if isinstance(payload["prompt"],str):
                warm.append(host)
                return httpx.Response(200,json={"choices":[]})
            i = payload["prompt"][0]-10
            measured[i] = host
            if i == 2:
                raise httpx.ConnectError("offline test")
            data = 'data: {"choices": [{}]}\n\ndata: {"choices": [{}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200,text=data)
        client = httpx.AsyncClient
        with (patch.dict(os.environ,{"TINYSERVE_BATCH_COMPOSITION":"0"}),
              patch.object(bench_pd.AutoTokenizer,"from_pretrained",return_value=None),
              patch.object(bench_pd,"load_workload",return_value=(self.samples,{"data_sha256":self.sha})),
              patch.object(bench_pd.httpx,"AsyncClient",side_effect=lambda **kw: client(transport=httpx.MockTransport(serve),**kw)),
              redirect_stdout(io.StringIO())):
            asyncio.run(bench_pd.run(args))
        self.assertEqual(warm,["replica0","replica1"])
        self.assertEqual(measured,{0:"replica1",1:"replica1",2:"replica0"})
        rows = [json.loads(line) for line in out.read_bytes().splitlines()]
        self.assertEqual([row["backend_index"] for row in rows], ["1","1","0"])
        self.assertEqual([row["url"] for row in rows], [self.backends[i] for i in (1,1,0)])
        self.assertTrue(all(row["assignment_sha256"] == plan["assignment_sha256"] for row in rows))
        self.assertEqual([row["error"] for row in rows if not row["ok"]], ["offline test"])
        self.assertEqual(json.loads(out.with_suffix(".summary.json").read_bytes())["succeeded"],2)


if __name__=="__main__":
    unittest.main()
