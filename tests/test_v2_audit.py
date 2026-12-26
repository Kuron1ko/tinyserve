import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_v2_runs import audit


class AuditTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.attempt = self.root / "gpu/s0/B/attempt_001"
        self.attempt.mkdir(parents=True)
        self.save("run.json", dict(status="ok", suite="gpu", variant="B", plan_sha256="h", seed=0))
        self.save("results.summary.json", dict(requests=1, succeeded=1, failed=0, plan_complete=True))
        self.save("results.jsonl", dict(client_id="c", ok=True, depends_on=[], request_id="r",
                  requested_output_tokens=1, token_times_s=[.1], prompt_tokens=260,
                  output_sha256=hashlib.sha256(struct.pack("<I", 52)).hexdigest()))
        self.save("after_metrics.json", dict(inflight_requests=0, workers=dict(D=dict(requests=0))))
        self.events = [
            dict(kind="request", client_id="c"), dict(kind="reserve_decision", page_bytes=64, matched=256),
            dict(kind="cache_ref", action="allocate", page=1, version=1, refs=1),
            dict(kind="transfer", chunk_seq=0, bytes=64), dict(kind="state", state="received_chunk",
                  chunk_seq=0, received_tokens=260), dict(kind="state", state="commit"),
            dict(kind="token", index=0, token_id=52),
            dict(kind="cache_ref", action="release", page=1, version=1, refs=0)
        ]

    def save(self, f, obj):
        (self.attempt/f).write_text(json.dumps(obj))

    def check_events(self):
        (self.attempt/"events.jsonl").write_text("".join(
            json.dumps(dict(e, role="D", rid="r"))+"\n" for e in self.events))
        return audit(self.root)

    def test_partial_transfer(self):
        result = self.check_events()
        self.assertFalse(result["findings"])
        self.assertEqual(result["counts"]["avoided_bytes"], 64)
        self.assertEqual(result["counts"]["verified_tokens"], 1)

    def test_missing_commit_and_live_reference(self):
        self.events.pop()
        self.events.pop(5)
        errors = next(iter(self.check_events()["findings"].values()))
        self.assertEqual(len(errors), 2)

    def test_wrong_bytes_and_tokens(self):
        self.events[3]["bytes"] = 128
        self.events[6]["token_id"] = 51
        errors = next(iter(self.check_events()["findings"].values()))
        self.assertEqual(len(errors), 2)
