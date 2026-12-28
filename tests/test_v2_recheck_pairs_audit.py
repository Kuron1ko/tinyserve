"""Synthetic fixed archives only. No server or GPU is started here."""
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode, token_digest
from scripts.analyze_v2 import read_rows
from scripts.audit_v2_recheck_pairs import main, paired_folders
from scripts.run_v2_matrix import CHUNK_RECHECK, location, read, save
from scripts.v2_recheck_pairs import design
from tests.test_v2_fixed_io import matrix


def archive(roots, card, plan):
    for root in roots:
        matrix(root, card, plan, 0)
        server = root/"servers/1"
        save(server/"command.json", dict(devices=card, command=["pd_server.py", "--trace", "servers/1/events.jsonl"]))
        save(server/"warmup_metrics.json", dict(ready=True))
    matrices, pairs = design(read(roots[0]/"matrix.json"))
    save(roots[1]/"matrix.json", matrices[1])
    generation = stop = 0
    for pair in pairs:
        for arm, job in pair:
            generation += 1
            folder = location(roots[arm], job)/"attempt_001"
            reset = read(folder/"reset.json")
            reset["config"][CHUNK_RECHECK] = job["reset"].get(CHUNK_RECHECK, 0)
            save(folder/"reset.json", dict(reset, generation=generation))
            trace = folder/"events.jsonl"
            events = list(read_rows(trace))
            events[0]["config"] = reset["config"]
            if job["variant"] == "B":
                # All ten treatment rounds reuse one page late. In the first
                # round the control would already have had it at admission.
                if arm or job["suite"] != "fixed01":
                    lookup = next(e for e in events if e["kind"] == "cache_lookup" and e["role"] == "P")
                    lookup.update(levels=[], l1_pages=0, matched_tokens=0)
                    if not arm:
                        step = next(e for e in events if e["kind"] == "prefill_step")
                        step.update(start=0, tokens=512)
                    else:
                        pos = events.index(lookup)
                        events.insert(pos, dict(kind="location", role="P", key="key", level=2,
                                                replica_version=1, present=True))
                        events[pos+2:pos+2] = [
                            dict(kind="cache_ref", action="hit", role="P", rid="r", page=1, recheck=True),
                            dict(kind="cache_move", role="P", page=1, key="key", direction="L2->L1",
                                 reason="chunk_recheck", bytes=256),
                            dict(kind="prefill_reuse", role="P", rid="r", start=0, tokens=256)]
                if arm and job["suite"] == "fixed02":
                    next(e for e in events if e["kind"] == "token")["token_id"] = 9
                    row = read(folder/"results.jsonl")
                    save(folder/"results.jsonl", dict(row, output_token_ids=[9, 2], output_sha256=token_digest([9, 2])))
            data = b"".join(encode(e)+b"\n" for e in events[1:])
            trace.write_bytes(encode(events[0])+b"\n"+data)
            state = read(folder/"run.json")
            state.update(job, start_unix_ns=generation*2, end_unix_ns=generation*2+1,
                         trace_start=stop, trace_stop=stop+len(data))
            stop += len(data)
            save(folder/"run.json", state)


@contextmanager
def changed(path, **fields):
    data = read(path)
    save(path, dict(data, **fields))
    try:
        yield
    finally:
        save(path, data)


class RecheckPairsAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        base = Path(temporary.name)
        cls.source = base/"closed.jsonl"
        entry = dict(client_id="a", input_sha256="x", prompt_tokens=512, requested_output_tokens=2,
                     depends_on=[], root_arrival_s=0, dependency_wait_s=0)
        header = dict(data_sha256="data")
        sha = digest(encode([header, [entry]]))
        save(cls.source, dict(entry, planned_arrival_s=0, actual_send_s=0, completion_s=1, ok=True))
        save(cls.source.with_suffix(".summary.json"), dict(config=dict(seed=0), plan_sha256=sha,
                                                          plan_complete=True, succeeded=1, failed=0))
        plan = dict(header=dict(header, arrival_mode="fixed", source_plan_sha256=sha),
                    entries=[dict(entry, fixed_arrival_s=0)])
        cls.off, cls.on = [[base/arm/card for card in ("01", "23")] for arm in ("off", "on")]
        for i, card in enumerate(("0,1", "2,3")):
            archive((cls.off[i], cls.on[i]), card, plan)

    def test_full_cli_reports_separate_aa_and_actual_chunks(self):
        path = self.source.parent/"report.json"
        with redirect_stdout(StringIO()):
            main(["--off", *map(str, self.off), "--on", *map(str, reversed(self.on)),
                  "--source", str(self.source), "--output", str(path)])
        report = read(path)
        self.assertNotIn("A", report["versions"])
        self.assertEqual(report["aa"]["comparison"], "A/A")
        self.assertEqual(report["aa"]["rounds_with_recheck"], 0)
        b = report["versions"]["B"]
        self.assertEqual((b["first_compared"], b["first_changed"], b["first_changed_rechecked"]), (10, 1, 1))
        self.assertEqual((b["on"]["p_rechecked_chunks"], b["on"]["p_rechecked_requests"]), (10, 10))
        self.assertEqual((b["on"]["p_rechecked_tokens"], b["p_forward_delta"]), (2560, -2304))
        self.assertEqual(b["rounds"]["fixed01"]["order"], ["off", "on"])
        self.assertEqual(b["rounds"]["fixed02"]["order"], ["on", "off"])
        self.assertEqual(report["versions"]["D"]["rounds_with_recheck"], 0)

    def test_cross_arm_interleaving_and_trace_integrity(self):
        first_on = self.on[0]/"fixed01/s0/A/attempt_001"
        second_off = self.off[0]/"fixed02/s0/B0/attempt_001"
        for folder, filename, update in [(first_on, "reset.json", dict(generation=3)),
                                         (first_on, "run.json", dict(start_unix_ns=2)),
                                         (first_on, "run.json", dict(trace_start=0)),
                                         (second_off, "reset.json", dict(generation=11))]:
            with self.subTest(update=update), changed(folder/filename, **update):
                with self.assertRaisesRegex(ValueError, "adjacent"):
                    paired_folders(self.off, self.on)

    def test_different_service_or_effective_flag_fails(self):
        with changed(self.on[0]/"servers/1/warmup_metrics.json", ready=False):
            with self.assertRaisesRegex(ValueError, "launch or warmup"):
                paired_folders(self.off, self.on)
        for variant, flag in [("A", 1), ("C", 0)]:
            path = self.on[0]/"fixed01/s0"/variant/"attempt_001/reset.json"
            with changed(path, config={**read(path)["config"], CHUNK_RECHECK: flag}):
                with self.assertRaisesRegex(ValueError, "switch"):
                    paired_folders(self.off, self.on)


if __name__ == "__main__":
    unittest.main()
