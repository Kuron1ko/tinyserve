import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import v2_revisit as revisit


def session(i):
    rid = f"root{i:02}"
    start = 105 if i == 2 else i*100
    return [dict(root_id=rid, session_id=rid, turn=j, client_id=f"{rid}-{j}",
                 depends_on=[f"{rid}-{j-1}"] if j else [], wait_ms=0, trace_wait_ms=0,
                 input_tokens=256, output_tokens=128, blocks=16, week="example",
                 start_ms=start+j, end_ms=start+j+1, mutation=None) for j in range(4)]


class RevisitCohortTests(unittest.TestCase):
    def test_complete_linear_session_and_inclusive_budgets(self):
        turns = session(0)
        turns[-1]["wait_ms"] = 30_000
        self.assertTrue(revisit.eligible(turns))
        self.assertFalse(revisit.eligible(turns[:-1]))
        for change in (dict(wait_ms=30_001), dict(output_tokens=129), dict(session_id="child"),
                       dict(depends_on=[]), dict(turn=5)):
            with self.subTest(change=change):
                self.assertFalse(revisit.eligible(turns[:-1] + [dict(turns[-1], **change)]))

    def test_rebuild_exclusions_and_preserve_trace_order(self):
        # Balanced bins leave 02, 07, 12. The closest arrival pair is 01, 02.
        raw = b"".join(json.dumps(dict(turns=session(i))).encode() + b"\n"
                       for i in reversed(range(15)))
        expected = b"root12\nroot07\n"
        sha = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as temp, patch.object(revisit, "DATA_SHA256", sha), \
                patch.object(revisit, "ROOTS_SHA256", hashlib.sha256(expected).hexdigest()):
            folder = Path(temp)
            (folder/"evaluation.jsonl").write_bytes(raw)
            (folder/"evaluation.meta.json").write_text(json.dumps(
                dict(data_sha256=sha, sessions=15, page_tokens=256)))
            self.assertEqual(revisit.select(folder), expected)
            (folder/"original.roots").write_text("root00\nroot01\n")
            with self.assertRaisesRegex(ValueError, "Exclusion"):
                revisit.select(folder)
            (folder/"original.roots").write_text("root01\nroot02\n")
            with patch.object(revisit, "ROOTS_SHA256", "wrong"), self.assertRaisesRegex(
                    ValueError, "holdout digest"):
                revisit.select(folder)
            (folder/"evaluation.jsonl").write_bytes(b" " + raw)
            with self.assertRaisesRegex(ValueError, "workload"):
                revisit.select(folder)
