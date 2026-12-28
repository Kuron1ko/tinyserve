import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import v2_mutation as mutation


def session(i=0):
    rid = f"r{i:02}"
    start = 105 if i == 2 else i * 100
    return [dict(root_id=rid, session_id=rid, turn=j, client_id=f"{rid}-{j}",
                 depends_on=[f"{rid}-{j-1}"] if j else [], wait_ms=0, trace_wait_ms=0,
                 input_tokens=256, prompt_token_ids=[i] * 256, output_tokens=200,
                 blocks=16, week="example", start_ms=start+2*j, end_ms=start+2*j+1,
                 mutation="mutation" if j == 1 else "append") for j in range(3)]


def digest(data):
    return hashlib.sha256(data).hexdigest()


class MutationCohortTests(unittest.TestCase):
    def test_interior_label_inclusive_budgets_and_complete_dependencies(self):
        turns = session()
        turns[1].update(mutation="switch", wait_ms=120_000, output_tokens=1648)
        self.assertTrue(mutation.eligible(turns))
        self.assertFalse(mutation.eligible(turns[:2]))
        for change in (dict(wait_ms=1), dict(output_tokens=201), dict(session_id="child"),
                       dict(depends_on=[]), dict(turn=1), dict(trace_wait_ms=-1)):
            with self.subTest(change=change):
                self.assertFalse(mutation.eligible(turns[:-1] + [dict(turns[-1], **change)]))
        turns[1]["mutation"] = "append"
        turns[0]["mutation"] = turns[-1]["mutation"] = "mutation"
        self.assertFalse(mutation.eligible(turns))

    def test_adjacent_complete_pages_and_predict_only_subsequent_transitions(self):
        def prompt(*pages):
            return dict(prompt_token_ids=[x for x in pages for _ in range(256)] + [9])

        # The third prompt returns to the first. Its adjacent match is still
        # one page. A second session must start with no reuse history.
        a = [prompt(1, 2, 3), prompt(1, 5, 3), prompt(1, 2, 3), prompt(1, 2, 3)]
        b = [prompt(4), prompt(4), prompt(4)]
        self.assertEqual(mutation.prompt_stats([a, b]), dict(
            transitions=5, transitions_losing_pages=2, matched_pages=7,
            previous_full_pages=11, cumulative_q_below_one=3, with_next_transition=2,
            roots_with_next_transition=1, max_from_one_root=2,
            next_transitions_losing_pages=1, next_pages_lost=2, next_previous_full_pages=6))

    def test_rebuild_prior_groups_and_keep_unchanged_prefixes_in_file_order(self):
        # Balanced selection leaves 02, 07, 12. Original arrival pair removes 02.
        # Added roots exceed the balanced and original time limits.
        rows = [session(i) for i in reversed(range(15))]
        for i in range(15, 19):
            turns = session(i)
            turns[-1]["wait_ms"] = 40_000
            if i == 15:
                turns[0]["output_tokens"] = 512  # first-turn growth
            elif i in (16, 17):
                turns[0]["prompt_token_ids"] = [16] * 256
                turns[1]["output_tokens"] = 768  # shared multi-turn growth
            else:
                turns[-1]["wait_ms"] = 20_000
                turns[-1]["output_tokens"] = 80
                turns.append(dict(turns[-1], turn=3, client_id="r18-3",
                                  depends_on=["r18-2"], output_tokens=32, wait_ms=0))
            rows.append(turns)
        data = b"".join(json.dumps(dict(root_id=t[0]["root_id"], turns=t)).encode() + b"\n"
                        for t in rows)
        expected = b"r12\nr07\n"
        prior = "".join(f"r{i:02}\n" for i in range(19) if i not in (7, 12)).encode()
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
                mutation, DATA_SHA256=digest(data), ROOTS_SHA256=digest(expected),
                EXCLUDED_SHA256=digest(prior)):
            folder = Path(tmp)
            (folder/"evaluation.jsonl").write_bytes(data)
            (folder/"evaluation.meta.json").write_text(json.dumps(
                dict(sessions=len(rows), page_tokens=256, data_sha256=digest(data))))
            roots, summary = mutation.select(folder)
            self.assertEqual(roots, expected)
            self.assertEqual(summary["prefill_serial"]["cumulative_q_below_one"], 0)
            self.assertEqual(summary["output_tokens"], 1200)
            with patch.object(mutation, "EXCLUDED_SHA256", "wrong"), self.assertRaisesRegex(
                    ValueError, "prior cohort"):
                mutation.select(folder)
            with patch.object(mutation, "ROOTS_SHA256", "wrong"), self.assertRaisesRegex(
                    ValueError, "holdout digest"):
                mutation.select(folder)
            (folder/"evaluation.jsonl").write_bytes(b" " + data)
            with self.assertRaisesRegex(ValueError, "workload"):
                mutation.select(folder)
