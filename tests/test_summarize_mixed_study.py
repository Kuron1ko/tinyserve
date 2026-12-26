import io
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_mixed_study import pairs, read_runtime, suite
from bench_prefill_policies import add_workload_args, check_replay_input, checked_workload, WORKLOAD, XSUM_SHA256


class MixedStudyTests(unittest.TestCase):
    def test_pinned_holdout_requires_the_same_bytes_and_metadata(self):
        p = argparse.ArgumentParser()
        add_workload_args(p)
        self.assertEqual(p.parse_args([]).workload, WORKLOAD)
        self.assertEqual(p.parse_args([]).workload_sha256, XSUM_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "holdout.jsonl"
            content = b'{"sample": 1}\n{"sample": 2}\n'
            sha = hashlib.sha256(content).hexdigest()
            file.write_bytes(content)
            file.with_suffix(".meta.json").write_text(json.dumps({"data_sha256":sha}))
            args = p.parse_args(["--workload", str(file), "--workload-sha256", sha.upper()])
            args.requests = 2
            check_replay_input(args, p)
            self.assertEqual(args.workload_sha256,sha)
            file.write_bytes(content + b"\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                checked_workload(file,sha)

    def test_families_separate_duplicate_fifo_and_group_distributed_cells(self):
        base = Path("experiments")
        for cell, name in [("cost_r30", "cost"), ("io_layer_s7", "io"), ("io_triton_s7", "io"),
                           ("delivery_r30_s10_fifo_wait_cost", "delivery"), ("delivery_r30_s10_replicas", "delivery")]:
            self.assertEqual(suite(base / cell), str(base / name))

    def test_paired_deltas_only_include_jointly_successful_requests(self):
        shared = dict(seed=1, count=2, rate=30, kind="formal", runtime_code="abc", suite="delivery", arrivals_sha256="123")
        a, b = dict(shared,path="A"), dict(shared,path="B")
        rows = {"A": [(True, 50, 15), (False, 10, 20)], "B": [(True,30,8), (True,20,9)]}
        expected = [("x",80,24),("y",2100,24)]
        detail = io.StringIO()
        data = pairs([a,b],rows,expected,detail)[0]["groups"]["all"]
        self.assertEqual(data["ttft_delta_median_ms"], -20)
        self.assertEqual(data["request_p99_itl_delta_median_ms"], -7)
        self.assertEqual(data["counts"], {"both_ok":1,"right_only":1})
        self.assertIsNone(json.loads(detail.getvalue().splitlines()[1])["delta_ttft_ms"])
        with self.assertRaisesRegex(ValueError, "Unpaired arrival trace"):
            pairs([a,dict(b,arrivals_sha256="other")],rows,expected,None)

    def test_replica_capture_uses_real_snapshot_and_replay_deltas(self):
        cmds = {name:["python", "baseline_server.py", "--model","Q", "--decode-execution","graph"]
                for name in ("replica0","replica1")}
        cmds["router"] = ["python","baseline_router.py","--policy","most_free_kv"]
        r = dict(healthy=True, attention_backend="triton", decode_execution="graph", total_kv_blocks=128,
                 free_kv_blocks=128, block_size=256, running=0,waiting=0,requests=0)
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)
            for file, counts in [("before_metrics.json",(0,0)),("after_metrics.json",(2,3))]:
                snap = dict(router=dict(policy="most_free_kv",queued=0,active=[0,0],assigned=counts),
                            replicas=[dict(r,decode_graph_replays=c) for c in counts])
                (f/file).write_text(json.dumps(snap))
            config, audit=read_runtime(f,cmds)
            self.assertEqual(config["architecture"],"replicas")
            self.assertEqual(config["decode_execution"],"graph")
            self.assertTrue(audit["resources_restored"])
            self.assertEqual(audit["graph_replays"],{"replica0":2,"replica1":3})
            self.assertEqual(audit["router_assigned"],[2,3])

    def test_offline_replay_pairs_only_its_source_across_client_versions(self):
        common = dict(rate=30, count=1, seed=1, kind="formal", arrivals_sha256="arrivals")
        reference = dict(common, path="routed", suite="original", runtime_code="old-client",
                         settings={"policy":"most_free_kv"}, audit={"source_jsonl_sha256":"source","assignment_sha256":"plan"})
        direct = dict(common, path="direct", suite="offline", runtime_code="new-client",
                      settings={"policy":"frozen_direct"}, audit={"source_jsonl_sha256":"source","assignment_sha256":"plan"})
        unrelated = dict(reference, path="other", suite="other",
                         audit={"source_jsonl_sha256":"different","assignment_sha256":"plan"})
        rows = {r["path"]:[(True,t,12)] for r,t in [(reference,60),(direct,45),(unrelated,55)]}
        result = pairs([direct,unrelated,reference],rows,[("id",256,10)],None)
        self.assertEqual(len(result),1)
        self.assertEqual((result[0]["left"],result[0]["right"],result[0]["matching"]),
                         ("routed","direct","same_requests_arrivals_and_replica"))
        self.assertEqual(result[0]["groups"]["all"]["ttft_delta_median_ms"],-15)
        with self.assertRaisesRegex(ValueError,"assignments"):
            pairs([reference,dict(direct,audit={"source_jsonl_sha256":"source","assignment_sha256":"wrong"})],rows,[],None)


if __name__ == "__main__":
    unittest.main()
