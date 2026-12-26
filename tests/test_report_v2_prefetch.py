import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode
from pd.agentic_metrics import summarize
from scripts.report_v2_prefetch import build, main


def fixture(root, seed, k, changed=False):
    suite = f"k{k}_seed{seed}"
    folder = root / suite / f"s{seed}" / "B" / "attempt_001"
    folder.mkdir(parents=True)
    config = dict(variant="B", prefetch_k=k, gpu_pages_d=95 if changed else 96)
    ident = dict(client_id="c", session_id="s", root_id="s", turn=0, prompt_tokens=16,
                 input_sha256="input", requested_output_tokens=2)
    row = dict(ident, ok=True, actual_send_s=0, dispatch_lag_s=0, length_group="short",
               token_times_s=[.1 + k*.01, .2], request_id="r", output_sha256="output", slo_met=True)
    header = {"seed": seed}
    report = summarize([row], 1, {"active": True})
    report.update(config=dict(seed=seed, output=str(folder)), plan_sha256=digest(encode([header, [ident]])),
                  plan_complete=True, workload={"data_sha256": "data"}, slo={"active": True})
    (folder / "run.json").write_bytes(encode(dict(status="ok", start_unix_ns=k if seed else 2-k)))
    (folder / "reset.json").write_bytes(encode(dict(status="ok", config=config)))
    (folder / "results.summary.json").write_bytes(encode(report))
    (folder / "results.jsonl").write_bytes(encode(row))
    (folder / "results.plan.json").write_bytes(encode(dict(header=header, entries=[ident])))
    events = [dict(kind="config", config=config),
              dict(kind="request", role="global", time=0, rid="r", client_id="c"),
              dict(kind="reserve_decision", role="D", rid="r", time=.01, layer="cpu",
                   page_bytes=1024, locked_pages=0)]
    for role in ["P", "D", "D"]:
        events.append(dict(kind="cache_move", role=role, time=.02, bytes=1024,
                           direction="L2->L1", reason="prefetch" if k else "demand"))
    events.extend([
        dict(kind="state", role="D", rid="r", state="wait_promote", time=.03),
        dict(kind="stage_copy", role="D", rid="r", direction="L2->L1", time=.05+k*.01, elapsed_ms=5, bytes=1024),
        dict(kind="state", role="D", rid="r", state="promoted", time=.051+k*.01),
        dict(kind="state", role="D", rid="r", state="first_decode", time=.09),
    ])
    (folder / "events.jsonl").write_bytes(b"\n".join(encode(e) for e in events))
    return dict(name=suite, seeds=[seed], variants=["B"], settings={"prefetch_k": k})


class PrefetchReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def matrix(self, suites):
        (self.root / "matrix.json").write_bytes(encode(dict(suites=suites)))

    def test_pairs_by_seed_and_preserves_input_tree(self):
        self.matrix([fixture(self.root, seed, k) for seed in range(5)
                     for k in ((0, 2) if seed % 2 else (2, 0))])
        out = self.root / "ablation.json"
        main(["--root", str(self.root), "--output", str(out)])
        result = json.loads(out.read_bytes())
        self.assertFalse(list(self.root.rglob("mechanism.json")))
        self.assertEqual(len(result["seeds"]), 5)
        self.assertEqual(result["seeds"][0]["order"], [2, 0])
        self.assertEqual(result["seeds"][1]["order"], [0, 2])
        stats = result["metrics"]
        self.assertEqual(stats["p_prefetch_pages"]["delta"]["median"], -1)
        self.assertEqual(stats["d_prefetch_pages"]["delta"]["median"], -2)
        self.assertAlmostEqual(stats["d_queue_mean_ms"]["baseline"]["median"], 35)
        self.assertAlmostEqual(stats["d_queue_mean_ms"]["candidate"]["median"], 15)
        self.assertAlmostEqual(stats["ttft_ms.p99"]["delta"]["median"], -20)
        self.assertEqual(stats["v2_1.stage_fraction"]["candidate"]["median"], 1)

    def test_rejects_incomplete_or_confounded_comparison(self):
        left = fixture(self.root, 0, 2)
        self.matrix([left])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            build(self.root)
        self.matrix([left, fixture(self.root, 0, 0, changed=True)])
        with self.assertRaisesRegex(ValueError, "Settings"):
            build(self.root)

    def test_rejects_changed_plan_even_if_each_hash_is_valid(self):
        self.matrix([fixture(self.root, 0, k) for k in (0, 2)])
        folder = self.root / "k0_seed0/s0/B/attempt_001"
        path = folder / "results.plan.json"
        plan = json.loads(path.read_bytes())
        plan["entries"][0]["dependency_wait_s"] = 3
        path.write_bytes(encode(plan))
        path = folder / "results.summary.json"
        summary = json.loads(path.read_bytes())
        summary["plan_sha256"] = digest(encode([plan["header"], plan["entries"]]))
        path.write_bytes(encode(summary))
        with self.assertRaisesRegex(ValueError, "arrival plan"):
            build(self.root)


if __name__ == "__main__":
    unittest.main()
