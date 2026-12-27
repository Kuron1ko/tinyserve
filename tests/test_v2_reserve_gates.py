from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd.agentic import digest, encode
from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_reserve_gates import build, main, partition, summarize
from scripts.run_v2_matrix import read
from tests.test_v2_fixed import write_pair


def event(kind, t, i, **kw):
    return dict(kind=kind, time=t, role="D", rid=str(i), **kw)


def state(t, i, name="wait_reserve"):
    return event("state", t, i, state=name)


def grant(t, i, cpu=0, locked=0, restored=0):
    return event("reserve_decision", t, i, layer="cpu" if cpu else "gpu",
                 x=(cpu or 1)+restored, cpu_pages=cpu, locked_pages=locked, restored_pages=restored)


class ReserveGateTests(unittest.TestCase):
    def test_exclusive_gates_and_head(self):
        ids = {str(i): i for i in range(4)}
        # Request 0 has no GPU prefix while receiving. Its promotion takes
        # precedence over the pinned receiver 1, then 1 blocks on its own.
        trace = [state(0, 0), grant(1, 0, cpu=1), state(2, 1),
                 event("cache_ref", 3, 1, action="hit", page=1), grant(4, 1, cpu=2, restored=1),
                 state(5, 2), state(6, 3), state(7, 0, "wait_promote"),
                 event("metrics", 8, None, wait_reserve=2, wait_promote=1, retracted=0),
                 event("occupancy", 9, 0, reason="promotion", delta=1), state(10, 1, "wait_promote"),
                 event("occupancy", 13, 1, reason="promotion", delta=2), grant(14, 2), grant(16, 3)]
        result = partition(trace, ids, [1, 2, 3], capacity=16, floor=2)
        self.assertEqual(result[1]["gate_ms"]["unclassified"], 2000)
        self.assertEqual(result[2]["gate_ms"], dict(staged=5000, receiving=3000, fifo=0, unclassified=1000))
        self.assertEqual(result[3]["gate_ms"], dict(staged=5000, receiving=2000, fifo=1000, unclassified=2000))
        parts = result[3]["segments"]
        self.assertEqual([s["owner"] for s in parts], [1, 0, 1, 1, 2, None])
        self.assertEqual(parts[0]["owner_grant"]["restored_pages"], 1)
        self.assertEqual([s["owner"] for s in parts if "capacity" in s], [1])
        self.assertEqual(parts[3]["capacity"]["insufficient_ms"], 0)
        self.assertIsNone(parts[3]["capacity"]["first_release"])
        self.assertEqual(parts[-1]["end_ms"], result[3]["grant"]["wait_ms"])
        single = partition([state(1, 3), grant(2, 3)], {"3": 3}, [3])
        report = summarize({"a": result[3], "b": single[3]}, 3)
        self.assertEqual(report["gates"]["staged"]["at_head_mean_ms"], 0)
        self.assertEqual(report["gates"]["unclassified"]["at_head_mean_ms"], 1500)
        self.assertEqual(report["gates"]["receiving"]["owners"], [
            dict(index=1, rounds=["a"], affected_mean_ms=2000, mean_ms=1000)])

    def test_locked_prefix_and_same_time_grant(self):
        trace = [state(0, 1), event("cache_ref", 0, 1, action="hit", page=1),
                 grant(1, 1, cpu=1, locked=1), state(2, 0), state(3, 1, "wait_promote"),
                 event("occupancy", 4, 1, reason="promotion", delta=1), grant(4, 0)]
        trace.insert(4, dict(state(-1, 1), role="P"))
        result = partition(trace, {"0": 0, "1": 1}, [0], capacity=8, floor=2)
        self.assertEqual(result[0]["gate_ms"], dict(staged=1000, receiving=1000, fifo=0, unclassified=0))

    def test_shared_page_final_release_and_promotion_allocation(self):
        def ref(t, i, p, count, action="allocate"):
            return event("cache_ref", t, i, page=p, refs=count, action=action)

        trace = [state(0, 0), ref(1, 0, 2, 1), ref(1, 0, 3, 1), ref(1, 0, 4, 1), grant(1, 0),
                 state(2, 2), ref(2, 2, 2, 2, "hit"), grant(2, 2),
                 state(3, 1), ref(3, 1, 1, 1, "hit"), grant(3, 1, cpu=2, restored=1),
                 state(4, 3), state(5, 1, "wait_promote"),
                 ref(6, 2, 2, 1, "release"), ref(7, 0, 2, 0, "release"),
                 ref(8, 2, 5, 1), ref(9, 0, 3, 0, "release"),
                 ref(10, 1, 6, 1), ref(11, 1, 7, 1),
                 event("occupancy", 12, 1, reason="promotion", delta=2), grant(13, 3)]
        ids = {str(i): i for i in range(4)}
        row = partition(trace, ids, [3], capacity=7, floor=1)[3]
        s = row["segments"][1]
        cap = s["capacity"]
        self.assertEqual(s["ms"], 7000)
        self.assertEqual(cap["initial_holders"], {0: 3, 2: 1, 1: 1})
        self.assertEqual((cap["initial_unique_pages"], cap["initial_upper"], cap["need"]), (4, 3, 2))
        self.assertEqual(cap["insufficient_ms"], 3000)
        self.assertEqual(cap["first_release"], dict(index=0, at_ms=3000))
        self.assertEqual(cap["windows"], [dict(start_ms=1000, end_ms=3000, released_by=0),
                                          dict(start_ms=4000, end_ms=5000, released_by=0)])
        trace[6]["refs"] = 1
        with self.assertRaisesRegex(ValueError, "physical"):
            partition(trace, ids, [3], capacity=7, floor=1)

    def test_reject_ambiguous_traces(self):
        ids = {"0": 0}
        for bad in ([dict(kind="config", config=dict(reuse_staged_prefix=1))],
                    [dict(grant(2, 0), staged_l2_pages=2)], [event("preempt_plan", 1, 0)],
                    [grant(2, 0, cpu=1, locked=1)], [grant(2, 0, cpu=1)],
                    [event("metrics", 2, 0, wait_reserve=0, wait_promote=0, retracted=0)],
                    [grant(0, 0)], [], [state(2, 0)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                partition([state(1, 0), *bad], ids, [0])
        with self.assertRaisesRegex(ValueError, "admission gates"):
            partition([state(1, 0), state(2, 1), grant(3, 1)], {**ids, "1": 1}, [0])
        with self.assertRaisesRegex(ValueError, "unique"):
            build([], None, [0, 0])

    def test_cli_checks_both_card_pairs_and_fixed_source(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            source, output = base/"aa.jsonl", base/"gates.json"
            header = dict(data_sha256="data")
            entry = dict(index=0, client_id="a", input_sha256="x", prompt_tokens=512,
                         requested_output_tokens=2, depends_on=[], root_arrival_s=0, dependency_wait_s=0)
            sha = digest(encode([header, [entry]]))
            source.write_bytes(encode(dict(entry, planned_arrival_s=0, actual_send_s=.001, completion_s=1, ok=True)))
            source.with_suffix(".summary.json").write_bytes(encode(
                dict(plan_sha256=sha, plan_complete=True, succeeded=1, failed=0)))
            plan = dict(header=dict(header, arrival_mode="fixed", source_plan_sha256=sha),
                        entries=[dict(entry, fixed_arrival_s=0)])
            roots = [base/"first", base/"second"]
            for root, devices in zip(roots, ("2,3", "0,1")):
                write_pair(root, devices, plan)
                for trace in root.glob("fixed*/s0/[CD]/attempt_001/events.jsonl"):
                    events = list(read_rows(trace))
                    events[2:2] = [state(0, "r"), grant(1, "r")]
                    for i, e in enumerate(events):
                        if e.get("role") == "D":
                            e["time"] = float(i)
                    run = trace.parent/"run.json"
                    payload = b"".join(encode(e)+b"\n" for e in events[1:])
                    trace.write_bytes(encode(events[0])+b"\n"+payload)
                    run.write_bytes(encode(dict(read(run), trace_stop=len(payload))))
            main([*map(str, roots), "--source", str(source), "--output", str(output), "--indices", "0"])
            out = read(output)
            self.assertEqual(out["devices"]["fixed06"], "2,3")
            self.assertEqual(out["versions"]["D"]["0"]["rounds"], 10)
            self.assertEqual(out["versions"]["C"]["0"]["mean_ms"], 1000)
            with self.assertRaisesRegex(ValueError, "indices"):
                build(roots, source)


if __name__ == "__main__":
    unittest.main()
