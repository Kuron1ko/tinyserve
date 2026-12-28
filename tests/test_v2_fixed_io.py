import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode, token_digest
from scripts.compare_v2_fixed_io import CORE, STAGING, history, inspect, main, read, staging, totals
from scripts.run_v2_matrix import jobs, location
from tests.test_v2_fixed import write_pair


def matrix(root, card, plan, enabled, switch="reuse_evicted_pages"):
    write_pair(root, card, plan)
    config = read(root / "matrix.json")
    if switch == STAGING:
        config["settings"] = {STAGING: enabled, "prefill_history_progress": 1}
    kernels = {}
    if switch == "decode_qkv":
        kernels = dict(attention_backend="triton_split_decode", decode_execution="graph",
                       fused_rope=1, decode_tiles=1, decode_qkv=enabled)
    if switch in ("history_batch_pages", "history_scatter4"):
        if switch == "history_scatter4" or enabled:
            config["settings"] = dict(history_batch_pages=4)
        if switch == "history_scatter4" and enabled:
            kernels["history_scatter4"] = 1
    if switch == "p_send_done_queue_size":
        kernels[switch] = 32 if enabled else 2
    if switch == "p_send_done_batch":
        kernels["p_send_done_queue_size"] = 32
        if enabled:  # Older control archives omit the limit, which was always two.
            kernels[switch] = 32
    config.update(kernels)
    (root / "matrix.json").write_bytes(encode(config))
    for i, job in enumerate(jobs(config)):
        folder = location(root, job) / "attempt_001"
        reset = read(folder / "reset.json")
        reset["config"].update(job["reset"], **kernels)
        if switch not in ("history_batch_pages", "history_scatter4", "p_send_done_queue_size", "p_send_done_batch"):
            reset["config"][switch] = enabled
        (folder / "reset.json").write_bytes(encode(reset))
        events = list(map(json.loads, (folder / "events.jsonl").read_bytes().splitlines()))
        events[0]["config"] = reset["config"]
        hit = int(job["variant"] != "A")
        for event in events:
            if event["kind"] == "cache_lookup":
                event["keys"] = ["key"]
        if switch == STAGING:
            cpu = job["variant"] in ("B", "C", "D")
            reused = int(cpu and enabled)
            if cpu:
                hit = reused
                events[3].update(l1_pages=0, l2_pages=hit, staged_l2_pages=reused,
                                 matched_tokens=256*hit, levels=[2]*hit)
            new = 2-hit if cpu else 0
            events.insert(4, dict(kind="reserve_decision", role="D", rid="r", layer="cpu" if cpu else "gpu",
                                  staged_l2_pages=reused, cpu_pages=new, page_bytes=2560, matched=256*hit,
                                  locked_pages=hit-reused, restored_pages=0))
            events.insert(6, dict(kind="transfer", role="P", rid="r", chunk_seq=0, bytes=(2-hit)*2560))
            if cpu:
                events[7:7] = [dict(kind="stage_copy", role="D", rid="r", direction="L1->L2", bytes=new*2560),
                               dict(kind="stage_copy", role="D", rid="r", direction="L2->L1", bytes=5120)]
        if hit and (switch != STAGING or not cpu):
            lease = dict(kind="cache_ref", role="D", rid="r", page=1, version=1)
            events.insert(2, dict(lease, action="hit"))
            events.append(dict(lease, action="release"))
        if switch != STAGING and enabled and job["variant"] == "B":
            row = read(folder / "results.jsonl")
            events[-2]["token_id"] = 3
            row.update(output_sha256=token_digest([1, 3]), output_token_ids=[1, 3],
                       token_times_s=[t / 2 for t in row["token_times_s"]])
            (folder / "results.jsonl").write_bytes(encode(row))
        trace = b"".join(encode(e)+b"\n" for e in events[1:])
        (folder / "events.jsonl").write_bytes(encode(events[0])+b"\n"+trace)
        state = read(folder / "run.json")
        state.update(job, start_unix_ns=i*2, end_unix_ns=i*2+1, trace_stop=len(trace))
        (folder / "run.json").write_bytes(encode(state))


class FixedReuseTests(unittest.TestCase):
    def test_p_send_done_queue_pair(self):
        self.paired_report("p_send_done_queue_size")

    def test_p_send_done_batch_pair(self):
        self.paired_report("p_send_done_batch")

    def test_staged_padding_full_hit_and_invalid_transfers(self):
        def rows(rid, prompt, layer, restored=0, reuse=0):
            matched = 4*(restored+reuse)
            missing = (prompt-matched+3)//4
            new = missing if layer == "cpu" else 0
            result = [dict(kind="request", rid=rid, prompt_tokens=prompt, block_size=4),
                      dict(kind="cache_lookup", rid=rid, levels=[2]*(restored+reuse), l1_pages=0,
                           l2_pages=restored+reuse, matched_tokens=matched, staged_l2_pages=reuse),
                      dict(kind="reserve_decision", rid=rid, layer=layer, page_bytes=40, locked_pages=0,
                           restored_pages=restored, cpu_pages=new, staged_l2_pages=reuse, matched=matched)]
            for seq in range(missing):
                result.append(dict(kind="transfer", rid=rid, bytes=40, chunk_seq=seq))
            for direction, n in (("L1->L2", new), ("L2->L1", new+reuse)):
                if n:
                    result.append(dict(kind="stage_copy", rid=rid, bytes=n*40, direction=direction))
            return result
        cpu = rows("a", 13, "cpu", restored=1, reuse=1)
        total = staging(cpu + rows("b", 9, "gpu", restored=1) + rows("c", 8, "cpu", reuse=2), "B", 1, 3)
        self.assertEqual((total["requests"], total["cpu_grants"], total["reused_requests"]), (3, 2, 2))
        self.assertEqual((total["cpu_pages"], total["staged_l2_pages"]), (2, 3))
        self.assertEqual((total["d2h_bytes"], total["h2d_bytes"]), (80, 200))
        self.assertEqual((total["wire_bytes"], total["wire_valid_bytes"], total["gpu_wire_bytes"]), (160, 100, 80))
        for v, flag in (("B", 0), ("A", 1), ("B0", 1), ("C1", 1)):
            with self.assertRaisesRegex(ValueError, "grant"):
                staging(cpu, v, flag, 1)
        for bad in (cpu[:-1], cpu + [cpu[3]], cpu[:3] + cpu[4:], cpu[:1] + cpu[2:],
                    [cpu[0], dict(cpu[1], matched_tokens=4), *cpu[2:]]):
            with self.assertRaises(ValueError):
                staging(bad, "D", 1, 1)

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

    def test_staged_report(self):
        self.paired_report(STAGING)

    def test_paired_report(self):
        self.paired_report("reuse_evicted_pages")

    def test_paired_qkv_report(self):
        self.paired_report("decode_qkv")

    def test_history_arms_accept_legacy_missing_defaults(self):
        for key in ("history_batch_pages", "history_scatter4"):
            with self.subTest(switch=key):
                self.paired_report(key)

    def test_history_arms_reject_wrong_batch_size_and_combined_changes(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "run.json").write_bytes(encode(dict(start_unix_ns=1, end_unix_ns=2)))
            for key, arm, pages, scatter in (
                    ("history_batch_pages", 0, 4, 0), ("history_batch_pages", 1, 2, 0),
                    ("history_batch_pages", 1, 4, 1), ("history_batch_pages", 0, True, 0),
                    ("history_scatter4", 0, 1, 0), ("history_scatter4", 1, 1, 1),
                    ("history_scatter4", 1, 4, True), ("history_scatter4", 1, 4, 0)):
                cfg = dict(history_batch_pages=pages, history_scatter4=scatter)
                (folder / "reset.json").write_bytes(encode(dict(config=cfg)))
                with self.subTest(key=key, arm=arm, cfg=cfg), self.assertRaisesRegex(ValueError, "history"):
                    inspect(folder, arm, 0, key)

    def paired_report(self, switch):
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
            args = ["--switch", switch, "--source", str(source), "--output", str(output)]
            for enabled, side in enumerate(("off", "on")):
                args.append("--" + side)
                for card in ("0,1", "2,3"):
                    root = base / side / card
                    matrix(root, card, plan, enabled, switch)
                    args.append(str(root))
            main(args)
            report = read(output)["versions"]
            self.assertNotIn("sensitive", output.read_text())
            self.assertNotIn(temp, output.read_text())
            if switch == STAGING:
                self.assertEqual(report["A"]["staging"]["on"]["gpu_wire_bytes"], 51200)
                self.assertEqual(report["B0"]["staging"]["on"]["reused_requests"], 0)
                traffic = report["D"]["staging"]
                self.assertEqual((traffic["off"]["wire_bytes"], traffic["on"]["wire_bytes"]), (51200, 25600))
                self.assertEqual(traffic["rounds"]["fixed10"]["on"]["staged_l2_pages"], 1)
                self.assertEqual(traffic["metrics"]["d2h_bytes"]["paired_pct"], -50)
                self.assertEqual(traffic["metrics"]["h2d_bytes"]["paired_pct"], 0)
                with self.assertRaisesRegex(ValueError, STAGING):
                    inspect(root / "fixed06/s0/D/attempt_001", 0, 0, STAGING)
                return
            self.assertNotIn("staging", report["D"])
            self.assertEqual(report["B"]["greedy"], dict(compared=10, mismatches=10))
            self.assertEqual(report["A"]["greedy"]["mismatches"], 0)
            self.assertEqual(set(report["B"]["metrics"]), set(CORE))
            metric = report["B"]["metrics"]["ttft_mean_ms"]
            self.assertEqual((metric["paired_pct"], metric["improved"]), (-50, 10))
            folder = root / "fixed06/s0/D/attempt_001"
            if switch in ("decode_qkv", "history_batch_pages", "history_scatter4"):
                with self.assertRaisesRegex(ValueError, switch):
                    inspect(folder, 0, 0, switch)
                return
            inspect(folder, 0, 0, "decode_qkv")  # pre-switch archive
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
