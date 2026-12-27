import asyncio
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

import bench_agentic as bench
import prepare_freeinference as prep
from pd.agentic import (digest, encode, flatten, make_mapper, parse_root, read_workload,
                        split_for, token_digest)
from pd.agentic_metrics import paired, set_outcome, summarize
from scripts import run_v2_matrix as matrix
from scripts.audit_v2_runs import audit_arrivals
from scripts.compare_v2_sessions import timeline


class Vocabulary:
    all_special_ids = [0, 1023]

    def __len__(self):
        return 1024

    def get_vocab(self):
        return {str(i): i for i in range(len(self))}


def request(step, start, blocks, target=2, child=None, tail=0):
    return {"step": step, "turn_index": 0, "step_trigger": "tool" if step else "user",
            "start_ms": start, "end_ms": start+10, "provider_tokens": {"prompt": 999, "completion": target},
            "role_tokens": {"user": len(blocks)*16+tail}, "block_ids": blocks,
            "mutation": {"transition": "append"} if step else None,
            "tool_calls": [{"subagent": child}] if child else []}


def root_id(group):
    return next(f"root-{n}" for n in range(1000) if split_for(f"root-{n}", 0, .5) == group)


def release(folder):
    stem = folder / "release" / "week"
    (stem / "traces").mkdir(parents=True)
    blocks = list(range(17))
    branch = {"session_id": "child", "requests": [request(0, 115, blocks, target=1)]}
    roots = [
        {"session_id": root_id("calibration"), "requests": [
            request(0, 100, blocks, child=branch, tail=3),
            request(1, 160, blocks + [17, 18]),
            request(2, 180, list(range(15)) + [199])]},
        {"session_id": root_id("evaluation"), "requests": [
            request(0, 200, blocks), request(1, 215, blocks + [789])]},
        {"session_id": "overlong", "requests": [request(0, 90, blocks), request(1, 120, list(range(40)))]},
        {"session_id": "zero", "requests": [request(0, 100, [1], target=0), request(1, 120, [3])]},
    ]
    data = b"".join(encode(dict(week="week", **r)) + b"\n" for r in roots)
    path = stem / "traces" / "day.jsonl"
    path.write_bytes(data)
    manifest = {"format_version": 1, "block_tokens": 16, "tokenizer": "o200k_base", "week": "week",
                "files": {"traces/day.jsonl": {"lines": len(roots), "bytes": len(data), "sha256": digest(data)}}}
    (stem / "manifest.json").write_bytes(encode(manifest))
    return path


def response(payload, *, token=345, error=False, partial=False):
    events = []
    target = payload["max_tokens"]
    for i in range(target):
        events.append({"id": "server-" + payload["x_request_id"], "x_token_id": token,
                       "choices": [{"finish_reason": "length" if i+1 == target else None}]})
        if partial or error:
            break
    if error:
        events.append({"error": {"message": "request_timeout"}})
    stream = b"".join(b"data: " + encode(event) + b"\n\n" for event in events)
    return httpx.Response(200, content=stream + (b"" if partial else b"data: [DONE]\n\n"))


class AgenticTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = release(self.folder)
        self.args = prep.parse_args(["--source", tmp.name, "--model", "toy", "--max-model-len", "512",
                                     "--calibration-fraction", ".5", "--output-dir", tmp.name])
        with redirect_stdout(io.StringIO()):
            self.coverage = prep.prepare(self.args, Vocabulary())
        self.workload = self.folder / "calibration.jsonl"

    def options(self, name, *opts):
        return bench.parse_args(["--model", "toy", "--workload-file", str(self.workload),
                                 "--output", str(self.folder / (name + ".jsonl")), "--no-warmup", *opts])

    def measure(self, args, handler):
        with redirect_stdout(io.StringIO()):
            return asyncio.run(bench.benchmark(args, Vocabulary(), httpx.MockTransport(handler)))

    def test_freeze_complete_sessions_and_prefix_pages(self):
        roots, meta = read_workload(self.workload, Vocabulary())
        self.assertEqual((len(roots), meta["requests"]), (1, 4))
        first, branch, second, third = roots[0]
        self.assertEqual(first["input_tokens"], 275)
        self.assertEqual(first["provider_prompt"], 999)
        self.assertEqual(first["synthetic_tail_tokens"], 3)
        self.assertEqual(branch["wait_ms"], 5)
        self.assertEqual(second["wait_ms"], 50)
        self.assertEqual(second["depends_on"], [first["client_id"], branch["client_id"]])
        self.assertEqual(second["prompt_token_ids"][:272], first["prompt_token_ids"][:272])
        self.assertEqual((second["trace_prefix_tokens"], second["reusable_pages"]), (272, 1))
        self.assertEqual((third["synthetic_prefix_tokens"], third["reusable_pages"]), (240, 0))
        self.assertEqual(token_digest(first["prompt_token_ids"]), first["input_sha256"])
        self.assertFalse({0, 1023} & set(first["prompt_token_ids"]))
        mapper = make_mapper(Vocabulary())
        self.assertNotEqual(mapper("week-1", 7), mapper("week-2", 7))
        other, other_meta = read_workload(self.folder / "evaluation.jsonl", Vocabulary())
        self.assertEqual(other[0][0]["prompt_token_ids"], first["prompt_token_ids"][:272])
        self.assertEqual(meta["short_max_tokens"], other_meta["short_max_tokens"])
        self.assertNotEqual(first["root_id"], other[0][0]["root_id"])
        report = self.coverage["aggregate"]
        self.assertEqual(report["contexts"]["512"]["complete_valid"]["sessions"], 2)
        self.assertEqual(report["contexts"]["8192"]["complete_valid"]["sessions"], 3)
        self.assertEqual(report["excluded_sessions_by_reason_nonexclusive"],
                         {"max_model_len": 1, "invalid_output": 1})
        self.assertEqual(report["selected"]["requests"], 6)

    def test_detects_manifest_and_release_changes(self):
        self.workload.write_bytes(self.workload.read_bytes() + b" \n")
        with self.assertRaises(ValueError):
            read_workload(self.workload, Vocabulary(), sessions=1)
        self.source.write_bytes(self.source.read_bytes().replace(b"999", b"998"))
        with self.assertRaisesRegex(ValueError, "release manifest"):
            prep.prepare(self.args, Vocabulary())

    def test_trace_arrivals_or_poisson_and_clamping(self):
        roots = [flatten(parse_root(line)) for line in self.source.read_bytes().splitlines()[:2]]
        for root in roots:
            for turn in root:
                turn["prompt_token_ids"] = [7]
        raw = bench.build_plan(roots, self.options("raw"), 1)[0]
        self.assertEqual(raw[-1]["root_arrival_s"], .1)
        self.assertEqual(raw[2]["dependency_wait_s"], .05)
        poisson = self.options("p", "--rate", "1", "--seed", "3", "--wait-scale", ".1")
        a = bench.build_plan(roots, poisson, 1)[0]
        b = bench.build_plan(roots, poisson, 1)[0]
        self.assertEqual(a, b)
        self.assertNotEqual(a[-1]["root_arrival_s"], .1)
        self.assertEqual(a[2]["dependency_wait_s"], .005)
        line = self.source.read_bytes().splitlines()[1].replace(b'"start_ms":215', b'"start_ms":205')
        last = flatten(parse_root(line))[-1]
        self.assertEqual((last["trace_wait_ms"], last["wait_ms"]), (-5, 0))

    def test_continue_after_failure_incomplete_and_timeout(self):
        sent = []

        async def handle(req):
            body = json.loads(req.content)
            sent.append(body)
            if len(sent) == 1:
                return response(body, error=True)
            if len(sent) == 2:
                await asyncio.sleep(1)
            return response(body, partial=len(sent) == 3)

        args = self.options("errors", "--save-token-ids", "--timeout", ".05", "--wait-scale", "0")
        result = self.measure(args, handle)
        self.assertEqual(result["failures_by_reason"], {"server_timeout": 1, "client_timeout": 1,
                                                        "incomplete_stream": 1})
        self.assertTrue(result["plan_complete"])
        self.assertEqual((result["requests"], result["succeeded"], result["complete_sessions"]), (4, 1, 0))
        self.assertEqual(result["partial_output_tokens"], 2)
        self.assertIsNone(result["goodput_rps"])
        rows = [json.loads(line) for line in Path(args.output).read_bytes().splitlines()]
        self.assertEqual(rows[-1]["output_token_ids"], [345, 345])
        self.assertGreaterEqual(rows[2]["actual_send_s"], rows[1]["completion_s"])
        frozen, _ = read_workload(self.workload, Vocabulary())
        self.assertEqual([b["prompt"] for b in sent], [t["prompt_token_ids"] for t in frozen[0]])
        self.assertTrue(all(b["stream"] and b["ignore_eos"] for b in sent))

    def test_slo_calibration_and_same_plan_pairing(self):
        slo = str(self.folder / "slo.json")
        fit = self.options("fit", "--wait-scale", "0", "--write-slo", slo)
        self.measure(fit, lambda req: response(json.loads(req.content)))
        left = self.options("a", "--wait-scale", "0", "--slo-file", slo)
        right = self.options("b", "--wait-scale", "0", "--slo-file", slo)
        a = self.measure(left, lambda req: response(json.loads(req.content)))
        b = self.measure(right, lambda req: response(json.loads(req.content), token=7))
        self.assertEqual(a["plan_sha256"], b["plan_sha256"])
        self.assertIsNotNone(a["goodput_rps"])
        comparison = paired(left.output, right.output)
        self.assertEqual(comparison["common_successes"], 4)
        self.assertEqual(len(comparison["output_mismatches"]), 4)
        regression = self.options("v1", "--first-turn-only", "--slo-file", slo)
        result = self.measure(regression, lambda req: response(json.loads(req.content)))
        self.assertEqual(result["requests"], 1)
        with self.assertRaisesRegex(ValueError, "different replay plans"):
            paired(left.output, regression.output)

    def test_fixed_arrivals_preserve_plan_but_do_not_wait_for_parent(self):
        source = self.options("source")
        old = self.measure(source, lambda req: response(json.loads(req.content)))
        path = Path(source.output)
        previous = list(map(json.loads, path.read_bytes().splitlines()))
        # Results can be in completion order, independent of request order.
        path.write_bytes(b"".join(encode(r) + b"\n" for r in reversed(previous)))
        args = self.options("results", "--fixed-arrivals", source.output)
        released = asyncio.Event()

        async def handler(req):
            body = json.loads(req.content)
            if body["x_request_id"] == previous[0]["client_id"]:
                await asyncio.wait_for(released.wait(), timeout=2)
            else:
                released.set()
            return response(body)

        new = self.measure(args, handler)
        self.assertEqual(new["succeeded"], 4)
        self.assertNotEqual(new["plan_sha256"], old["plan_sha256"])
        rows = list(map(json.loads, Path(args.output).read_bytes().splitlines()))
        self.assertEqual({r["client_id"]: r["planned_arrival_s"] for r in rows},
                         {r["client_id"]: r["planned_arrival_s"] for r in previous})
        self.assertEqual(len(timeline(rows)["requests"]), 4)
        counts, errors = Counter(), []
        audit_arrivals(self.folder, rows, new, counts, errors)
        self.assertFalse(errors)
        self.assertGreaterEqual(counts["overlapping_dependencies"], 1)
        self.assertEqual(counts["fixed_arrivals"], 4)
        audit_arrivals(self.folder, rows, old, Counter(), errors)
        self.assertTrue(errors)
        rows[0]["planned_arrival_s"] += 1
        errors = []
        audit_arrivals(self.folder, rows, new, Counter(), errors)
        self.assertTrue(errors)

    def test_fixed_arrivals_reject_edited_or_unpaired_sources(self):
        source = self.options("source")
        self.measure(source, lambda req: response(json.loads(req.content)))
        args = self.options("new", "--fixed-arrivals", source.output)
        with self.assertRaisesRegex(ValueError, "same plan"):
            self.measure(self.options("changed", "--fixed-arrivals", source.output, "--wait-scale", "0"),
                         lambda req: self.fail("must not dispatch"))
        file = Path(source.output)
        rows = list(map(json.loads, file.read_bytes().splitlines()))
        for bad in (rows[:-1], rows[1:] + [rows[1]], [dict(rows[0], ok=False), *rows[1:]],
                    [dict(rows[0], planned_arrival_s=1), *rows[1:]]):
            file.write_bytes(b"".join(encode(r) + b"\n" for r in bad))
            with self.assertRaises(ValueError):
                self.measure(args, lambda req: self.fail("must not dispatch"))

    def test_single_output_and_failed_rows_never_inflate_goodput(self):
        slo = {"ttft_ms": {"short": 200, "long": 250}, "max_gap_ms": 80}
        rows = []
        for i, (ok, times) in enumerate([(True, [.2]), (True, [.16, .17, .27]), (False, [.01])]):
            row = dict(length_group="short", root_id="x", turn=i, ok=ok, token_times_s=times,
                       prompt_tokens=16, requested_output_tokens=3, failure_kind="error",
                       actual_send_s=i, dispatch_lag_s=0)
            set_outcome(row, slo)
            rows.append(row)
        stats = summarize(rows, 4, slo)
        self.assertEqual(stats["goodput_rps"], .25)
        self.assertEqual(stats["measured_intervals"], 2)
        self.assertAlmostEqual(stats["max_gap_ms_p99"], 100)
        self.assertEqual(stats["groups"]["long"]["ttft_ms"]["samples"], 0)
        self.assertIsNone(stats["groups"]["long"]["goodput_rps"])
        self.assertEqual(stats["groups"]["first"]["slo_rate"], 1)
        self.assertEqual(stats["session_success_rate"], 0)

    def test_matrix_calls_real_bench_and_exports_only_complete_calibration(self):
        trace = self.folder / "server.jsonl"
        trace.write_bytes(b'{"kind":"warmup"}\n')
        slo_path = self.folder / "thresholds.json"
        config = {"url": "http://127.0.0.1:8000", "model": "toy", "workload_file": str(self.workload),
                  "suites": [{"name": "fit", "variants": ["B0"], "wait_scale": 0,
                              "write_slo": str(slo_path)}]}

        def endpoint(req):
            if req.url.path == "/metrics":
                return httpx.Response(200, json={"variant": "B0", "inflight_requests": 0,
                                                 "workers": {"P": {"requests": 0}, "D": {"requests": 0}}})
            body = json.loads(req.content)
            if req.url.path == "/v2/reset":
                return httpx.Response(200, json={"status": "ok", "config": body})
            with trace.open("ab") as f:
                f.write(encode({"kind": "request", "client_id": body["x_request_id"]}) + b"\n")
            return response(body)

        real_benchmark = bench.benchmark

        async def simulated(args, tokenizer):
            return await real_benchmark(args, tokenizer, httpx.MockTransport(endpoint))

        job = next(matrix.jobs(config))
        folder = self.folder / "attempt_001"
        with httpx.Client(base_url=config["url"], transport=httpx.MockTransport(endpoint)) as control:
            with patch("bench_agentic.benchmark", new=simulated), patch("scripts.run_v2_matrix.time.sleep"):
                state = matrix.run_one(control, config, job, folder, Vocabulary(), trace, {})
        self.assertEqual(state["status"], "ok")
        self.assertEqual(state["requests"], 4)
        self.assertEqual(slo_path.read_bytes(), (folder / "slo.json").read_bytes())
        events = [json.loads(line) for line in (folder / "events.jsonl").read_bytes().splitlines()]
        self.assertEqual([e["kind"] for e in events], ["config"] + ["request"] * 4)


if __name__ == "__main__":
    unittest.main()
