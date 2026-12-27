from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pd.agentic import digest, encode, token_digest
from scripts.compare_v2_reuse import analyze as reuse_report, analyze_demand
from scripts.compare_v2_trials import compare, main
from scripts.run_v2_matrix import jobs, location, read


def make_matrix(root, suites, variant="C", devices="0,1", output=1, workload="data", slo=None, length=256,
                duration=1, rate=30, service=None):
    url = f"http://127.0.0.1:811{devices[0]}"
    config = dict(url=url, rate=rate, suites=[
        dict(name=name, variants=[variant], seeds=[seed], settings=dict(recovery_wait_weight=weight))
        for name, seed, weight in suites])
    server = root / "servers" / "1"
    server.mkdir(parents=True)
    (server / "command.json").write_bytes(encode(dict(devices=devices)))
    (root / "matrix.json").write_bytes(encode(config))
    for job in jobs(config):
        p = location(root, job) / "attempt_001"
        p.mkdir(parents=True)
        entry = dict(client_id="client", prompt_tokens=length, input_sha256="x", requested_output_tokens=2,
                     root_arrival_s=job["seed"] / 10)
        plan = dict(header={"seed": job["seed"]}, entries=[entry])
        summary = dict(duration_s=duration, requests=1, failed=0, plan_sha256=digest(encode([plan["header"], [entry]])))
        report = dict(summary, succeeded=1, plan_complete=True, workload=dict(data_sha256=workload),
                      config=dict(seed=job["seed"], url=url, rate=rate), slo=slo)
        tokens = [output, 2]
        row = dict(entry, request_id="r", ok=True, token_times_s=[.05, .1], output_token_ids=tokens,
                   output_sha256=token_digest(tokens))
        settings = {**job["reset"], **(service or {})}
        trace = [dict(kind="config", config=settings), dict(kind="request", client_id="client", rid="r")]
        for i, event in enumerate(("pause", "resume", "progress")):
            trace.append(dict(kind="stall", rid="r", stall_event=event, stall_since=1, time=1+i*3,
                              stall_ms=i*3000, was_protected=i > 0, over_threshold=i > 0,
                              resume_result="progress" if i == 2 else None))
        for filename, obj in [("results.summary.json", report), ("results.plan.json", plan),
                              ("results.jsonl", row), ("run.json", dict(job, **summary, status="ok")),
                              ("reset.json", dict(status="ok", config=settings))]:
            (p / filename).write_bytes(encode(obj))
        (p / "events.jsonl").write_bytes(b"\n".join(map(encode, trace)))
    return p


def add_reuse_trace(path, job, i, token):
    state = read(path / "run.json")
    state.update(job, start_unix_ns=2*i, end_unix_ns=2*i+1)
    (path / "run.json").write_bytes(encode(state))
    summary = read(path / "results.summary.json")
    summary["config"]["save_token_ids"] = True
    (path / "results.summary.json").write_bytes(encode(summary))
    row = dict(read(path / "results.jsonl"), depends_on=[])
    (path / "results.jsonl").write_bytes(encode(row))
    (path / "after_metrics.json").write_bytes(encode(dict(inflight_requests=0, workers={})))
    extra = [dict(kind="cache_ref", action="hit", page=1, version=1, refs=1),
             dict(kind="cache_lookup", keys=["x"], levels=[1], l1_pages=1, l2_pages=0),
             dict(kind="cache_ref", action="release", page=1, version=1, refs=0),
             dict(kind="reserve_decision", matched=256, page_bytes=16),
             dict(kind="state", state="commit"),
             dict(kind="token", index=0, token_id=token), dict(kind="token", index=1, token_id=2)]
    with (path / "events.jsonl").open("ab") as f:
        for event in extra:
            f.write(b"\n" + encode(dict(event, role="D", rid="r")))


class TrialTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.before = self.root / "base"
        self.suites = [("gpu", 0, 0)]
        make_matrix(self.before, self.suites)

    def test_same_version_reports_output_mismatch_and_closed_stall(self):
        path = self.root / "after"
        make_matrix(path, self.suites, output=3)
        result = compare(self.before, path, "gpu")["versions"]["C"]
        self.assertEqual((result["greedy_matches"], result["greedy_total"]), (0, 1))
        self.assertEqual(result["seeds"][0]["mismatches"], ["client"])
        self.assertEqual(result["metrics"]["pause_to_progress_p50_ms"]["before"], 6000)
        self.assertEqual(result["protected"], [1, 1])
        self.assertEqual(result["metrics"]["ttft_mean_ms"]["improved"], 0)

    def test_explicit_setting_change_and_template_pairing(self):
        path = self.root / "wait"
        make_matrix(path, [("expand0off", 0, 0), ("expand1on", 1, 1),
                           ("expand1off", 1, 0), ("expand0on", 0, 1)])
        args = path, path, "expand{seed}off", "expand{seed}on"
        with self.assertRaisesRegex(ValueError, "setting"):
            compare(*args)
        result = compare(*args, allow=["recovery_wait_weight"])["versions"]["C"]
        self.assertEqual(result["changes"], {"recovery_wait_weight": [0, 1]})
        self.assertEqual(result["greedy_matches"], 2)
        self.assertEqual(result["metrics"]["itl_p99_ms"]["seed_pct"], {0: 0, 1: 0})

    def test_reject_mismatches(self):
        for key, value in [("variant", "D"), ("devices", "1,0"), ("slo", {}), ("length", 128),
                           ("workload", "other"), ("suites", [("gpu", 1, 0)])]:
            path = self.root / key
            make_matrix(path, **{"suites": self.suites, key: value})
            with self.subTest(change=key), self.assertRaises(ValueError):
                compare(self.before, path, "gpu")

    def test_repeatable_cli_pools_seed_changes_and_records_device_pairs(self):
        after, output = self.root / "after", self.root / "report.json"
        make_matrix(after, [("gpu", 0, 1)], duration=2)
        args = [str(self.before), str(after), "--suite", "gpu", "--output", str(output),
                "--allow-setting", "recovery_wait_weight"]
        for seed, cards, left, right in [(1, "2,3", .5, .25), (2, "0,1", 2, 1.6)]:
            a, b = self.root / f"base{seed}", self.root / f"after{seed}"
            make_matrix(a, [("gpu", seed, 0)], devices=cards, duration=left)
            make_matrix(b, [("gpu", seed, 1)], devices=cards, duration=right, output=seed)
            args.extend(["--also-pair", str(a), str(b)])
        with patch("builtins.print"):
            main(args)
        result = read(output)
        self.assertEqual([(p["devices"], p["seeds"]) for p in result["pairs"]],
                         [("0,1", [0]), ("2,3", [1]), ("0,1", [2])])
        row = result["versions"]["C"]
        self.assertEqual((row["greedy_matches"], row["greedy_total"]), (2, 3))
        self.assertEqual(row["pauses"], [3, 3])
        metric = row["metrics"]["output_tokens_per_s"]
        self.assertEqual((metric["paired_pct"], metric["improved"], metric["n"]), (25, 2, 3))

    def test_reject_incompatible_extra_pairs(self):
        after = self.root / "after"
        make_matrix(after, [("gpu", 0, 1)])
        for index, (shared, changed) in enumerate([
                (dict(seed=0), {}), (dict(variant="D"), {}), (dict(workload="other"), {}),
                (dict(slo={"ttft": 100}), {}), (dict(length=257), {}), (dict(rate=5), {}),
                (dict(service={"cpu_pages": 72}), {}), ({}, dict(weight=2)), ({}, dict(devices="1,0"))]):
            a, b = self.root / f"a{index}", self.root / f"b{index}"
            seed, weight = shared.pop("seed", 1), changed.pop("weight", 1)
            make_matrix(a, [("gpu", seed, 0)], **shared)
            make_matrix(b, [("gpu", seed, weight)], **shared, **changed)
            with self.subTest(index=index), self.assertRaises(ValueError):
                compare(self.before, after, "gpu", allow=["recovery_wait_weight"], also_pairs=[(a, b)])

    def test_validate_prompt_length_and_saved_greedy_ids(self):
        for key, value in [("prompt_tokens", 257), ("output_token_ids", [3, 4])]:
            path = self.root / key
            file = make_matrix(path, self.suites) / "results.jsonl"
            file.write_bytes(encode({**read(file), key: value}))
            with self.subTest(change=key), self.assertRaises(ValueError):
                compare(self.before, path, "gpu")

    def test_reuse_order_and_repeat_greedy_control(self):
        block = []
        for i, flag in enumerate((1, 0, 0, 1)):
            root = self.root / str(i)
            block.append(root)
            settings = dict(reuse_evicted_pages=flag)
            token = 3 if i == 2 else 1
            path = make_matrix(root, self.suites, service=settings, output=token, duration=2 - flag)
            matrix = dict(read(root / "matrix.json"), settings=settings)
            (root / "matrix.json").write_bytes(encode(matrix))
            add_reuse_trace(path, next(jobs(matrix)), i, token)
        v = reuse_report([block], versions=["C"])["versions"]["C"]
        self.assertEqual(v["greedy_matches"], dict(requests_per_position=1, first=1, reverse=0,
                                                   off_repeat=0, on_repeat=1))
        self.assertEqual(v["metrics"]["output_tokens_per_s"]["paired_pct"], 100)
        self.assertEqual(v["metrics"]["itl_p50_ms"]["n"], 1)
        with self.assertRaisesRegex(ValueError, "chronological"):
            reuse_report([block[::-1]], versions=["C"])

    def test_demand_alternating_controls_disallow_unexpected_prefetch(self):
        roots = []
        for seed, cards in enumerate(("0,1", "2,3")):
            root = self.root / str(seed)
            roots.append(root)
            flags = (seed % 2, 1 - seed % 2)
            names = [f"demand{seed}" + ("on" if f else "off") for f in flags]
            make_matrix(root, [(name, seed, 0) for name in names], devices=cards)
            matrix = read(root / "matrix.json")
            matrix["settings"] = dict(prefetch_k=0)
            for suite, flag in zip(matrix["suites"], flags):
                suite["settings"]["reuse_evicted_pages"] = flag
            (root / "matrix.json").write_bytes(encode(matrix))
            for i, job in enumerate(jobs(matrix)):
                path = location(root, job) / "attempt_001"
                cfg = job["reset"]
                (path / "reset.json").write_bytes(encode(dict(config=cfg, status="ok")))
                items = (path / "events.jsonl").read_bytes().splitlines()
                items[0] = encode(dict(kind="config", config=cfg))
                (path / "events.jsonl").write_bytes(b"\n".join(items))
                add_reuse_trace(path, job, i, 1)
        report = analyze_demand(roots, versions=["C"])
        self.assertEqual(report["cards"], [("0,1", [0]), ("2,3", [1])])
        v = report["versions"]["C"]
        self.assertEqual(v["greedy_matches"]["first"], 2)
        self.assertEqual(v["request_summary"]["p99_endpoints"], 2)
        self.assertEqual(v["metrics"]["itl_p50_ms"]["paired_pct"], 0)
        with (path / "events.jsonl").open("ab") as f:
            f.write(b"\n" + encode(dict(kind="cache_move", role="P", reason="prefetch")))
        with self.assertRaisesRegex(ValueError, "Unexpected prefetch"):
            analyze_demand(roots, versions=["C"])
