from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode, token_digest
from scripts.compare_v2_trials import compare
from scripts.run_v2_matrix import jobs, location, read


def make_matrix(root, suites, variant="C", devices="0,1", output=1, workload="data", slo=None, length=256):
    config = dict(suites=[dict(name=name, variants=[variant], seeds=[seed],
                               settings=dict(recovery_wait_weight=weight))
                          for name, seed, weight in suites])
    server = root / "servers" / "1"
    server.mkdir(parents=True)
    (server / "command.json").write_bytes(encode(dict(devices=devices)))
    (root / "matrix.json").write_bytes(encode(config))
    for job in jobs(config):
        p = location(root, job) / "attempt_001"
        p.mkdir(parents=True)
        entry = dict(client_id="client", prompt_tokens=length, input_sha256="x", requested_output_tokens=2)
        plan = dict(header={"seed": job["seed"]}, entries=[entry])
        summary = dict(duration_s=1, requests=1, failed=0, plan_sha256=digest(encode([plan["header"], [entry]])))
        report = dict(summary, succeeded=1, plan_complete=True, workload=dict(data_sha256=workload),
                      config=dict(seed=job["seed"]), slo=slo)
        tokens = [output, 2]
        row = dict(entry, request_id="r", ok=True, token_times_s=[.05, .1], output_token_ids=tokens,
                   output_sha256=token_digest(tokens))
        trace = [dict(kind="config", config=job["reset"]), dict(kind="request", client_id="client", rid="r")]
        for i, event in enumerate(("pause", "resume", "progress")):
            trace.append(dict(kind="stall", rid="r", stall_event=event, stall_since=1, time=1+i*3,
                              stall_ms=i*3000, was_protected=i > 0, over_threshold=i > 0,
                              resume_result="progress" if i == 2 else None))
        for filename, obj in [("results.summary.json", report), ("results.plan.json", plan),
                              ("results.jsonl", row), ("run.json", dict(job, **summary, status="ok")),
                              ("reset.json", dict(status="ok", config=job["reset"]))]:
            (p / filename).write_bytes(encode(obj))
        (p / "events.jsonl").write_bytes(b"\n".join(map(encode, trace)))
    return p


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

    def test_validate_prompt_length_and_saved_greedy_ids(self):
        for key, value in [("prompt_tokens", 257), ("output_token_ids", [3, 4])]:
            path = self.root / key
            file = make_matrix(path, self.suites) / "results.jsonl"
            file.write_bytes(encode({**read(file), key: value}))
            with self.subTest(change=key), self.assertRaises(ValueError):
                compare(self.before, path, "gpu")
