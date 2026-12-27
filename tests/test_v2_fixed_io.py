import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode, token_digest
from scripts.compare_v2_fixed_io import CORE, history, inspect, main, read, totals
from scripts.run_v2_matrix import jobs, location
from tests.test_v2_fixed import write_pair


def matrix(root, card, plan, enabled):
    write_pair(root, card, plan)
    for i, job in enumerate(jobs(read(root / "matrix.json"))):
        folder = location(root, job) / "attempt_001"
        reset = read(folder / "reset.json")
        reset["config"]["reuse_evicted_pages"] = enabled
        (folder / "reset.json").write_bytes(encode(reset))
        events = list(map(json.loads, (folder / "events.jsonl").read_bytes().splitlines()))
        events[0]["config"] = reset["config"]
        hit = int(job["variant"] != "A")
        for event in events:
            if event["kind"] == "cache_lookup":
                event["keys"] = ["key"]
        if hit:
            lease = dict(kind="cache_ref", role="D", rid="r", page=1, version=1)
            events.insert(2, dict(lease, action="hit"))
            events.append(dict(lease, action="release"))
        if enabled and job["variant"] == "B":
            row = read(folder / "results.jsonl")
            events[-2]["token_id"] = 3
            row.update(output_sha256=token_digest([1, 3]), output_token_ids=[1, 3],
                       token_times_s=[t / 2 for t in row["token_times_s"]])
            (folder / "results.jsonl").write_bytes(encode(row))
        trace = b"".join(encode(e)+b"\n" for e in events[1:])
        (folder / "events.jsonl").write_bytes(encode(events[0])+b"\n"+trace)
        state = read(folder / "run.json")
        state.update(start_unix_ns=i*2, end_unix_ns=i*2+1, trace_stop=len(trace))
        (folder / "run.json").write_bytes(encode(state))


class FixedReuseTests(unittest.TestCase):
    def test_p_progress_counts_each_move_only_once(self):
        write = dict(kind="cache_move", role="P", direction="L1->L2", elapsed_ms=4.)
        step = dict(kind="prefill_step", role="P", start_s=2., time=3.)
        moves = [dict(write, time=1.), dict(write, time=2.3), step, step, dict(write, time=4.)]
        self.assertEqual(totals(history(moves, False))["p_history"],
                         dict(writebacks=3, in_forward=1, elapsed_ms=12.))

    def test_demand_prefetch_and_restore(self):
        base = dict(kind="cache_move", role="D", direction="L2->L1", time=1., page=2, key="k")
        events = [dict(base, reason="restore", bytes=12), dict(base, reason="demand", bytes=12),
                  dict(base, reason="prefetch", bytes=0, logical_bytes=12, copy_elided=True),
                  dict(kind="cache_evict", role="D", level=1, page=2, key="k", reason="capacity")]
        report = totals(history(events, True))
        self.assertEqual(report["total"], dict(pages=3, physical_pages=2, elided_pages=1,
                                               physical_bytes=24, logical_bytes=36))
        self.assertEqual(report["demand"]["pages"], 1)
        self.assertEqual(report["prefetch"]["evicted_unconfirmed"], 1)
        with self.assertRaisesRegex(ValueError, "disabled"):
            history(events, False)

    def test_paired_report(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            entry = dict(client_id="a", input_sha256="sensitive", prompt_tokens=512, requested_output_tokens=2,
                         depends_on=[], root_arrival_s=0, dependency_wait_s=0)
            header = dict(data_sha256="data")
            sha = digest(encode([header, [entry]]))
            plan = dict(header=dict(header, arrival_mode="fixed", source_plan_sha256=sha),
                        entries=[dict(entry, fixed_arrival_s=0)])
            source, output = base / "aa.jsonl", base / "report.json"
            source.write_bytes(encode(dict(entry, planned_arrival_s=0, actual_send_s=.001, completion_s=1, ok=True)))
            source.with_suffix(".summary.json").write_bytes(encode(
                dict(config=dict(seed=0), plan_sha256=sha, plan_complete=True, succeeded=1, failed=0)))
            args = ["--switch", "reuse_evicted_pages", "--source", str(source), "--output", str(output)]
            for enabled, side in enumerate(("off", "on")):
                args.append("--" + side)
                for card in ("0,1", "2,3"):
                    root = base / side / card
                    matrix(root, card, plan, enabled)
                    args.append(str(root))
            main(args)
            report = read(output)["versions"]
            self.assertNotIn("sensitive", output.read_text())
            self.assertNotIn(temp, output.read_text())
            self.assertEqual(report["B"]["greedy"], dict(compared=10, mismatches=10))
            self.assertEqual(report["A"]["greedy"]["mismatches"], 0)
            self.assertEqual(set(report["B"]["metrics"]), set(CORE))
            metric = report["B"]["metrics"]["ttft_mean_ms"]
            self.assertEqual((metric["paired_pct"], metric["improved"]), (-50, 10))
            folder = root / "fixed06/s0/D/attempt_001"
            with self.assertRaisesRegex(ValueError, "order"):
                inspect(folder, 1, 25)
            with self.assertRaisesRegex(ValueError, "reuse_evicted_pages"):
                inspect(folder, 0, 0)
            inspect(folder, 0, 0, "prefill_history_progress")
            inspect(folder, 0, 0, "decode_tiles")
            with self.assertRaisesRegex(ValueError, "decode_tiles"):
                inspect(folder, 1, 0, "decode_tiles")
            with self.assertRaisesRegex(ValueError, "prefill_history_progress"):
                inspect(folder, 1, 0, "prefill_history_progress")
            for path in (base / "on").glob("*/fixed*/s0/*/*/results.summary.json"):
                path.write_bytes(encode(dict(read(path), slo={"ttft": 42})))
            with self.assertRaisesRegex(ValueError, "SLO"):
                main(args)


if __name__ == "__main__":
    unittest.main()
