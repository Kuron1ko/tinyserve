import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analyze_pd_profile import summarize_rows, summarize_timeline
from pd.config import PDConfig
from pd.profiling import ForwardProfiler


class FakeEvent:
    instances = []

    def __init__(self, **_):
        self.ready = False
        self.synchronized = False
        self.instances.append(self)

    def record(self):
        pass

    def query(self):
        return self.ready

    def synchronize(self):
        self.synchronized = self.ready = True

    def elapsed_time(self, _):
        return 4.0


class ProfilingTests(unittest.TestCase):
    def test_sampling_gap_refers_to_previous_real_step_not_previous_sample(self):
        clock = [100.0]
        with tempfile.TemporaryDirectory() as directory, patch("pd.profiling.torch.cuda.Event", FakeEvent), \
                patch("pd.profiling.time.monotonic", side_effect=lambda: clock[0]):
            profile = ForwardProfiler(PDConfig(model="m", profile_dir=directory, profile_sample_every=2), "D", "cuda:0")
            def run(batch):
                clock[0] += 1
                return [1], None
            runner = SimpleNamespace(run=run)
            batch = [SimpleNamespace(num_computed=5, num_new=1, req=SimpleNamespace(request_id="r"))]
            for _ in range(3):
                profile.run(runner, batch, {})
                clock[0] += .25
            profile.close()
            rows = [json.loads(line) for line in Path(directory, "D.steps.jsonl").read_text().splitlines()]
            forwards = [r for r in rows if r["kind"] == "forward"]
            self.assertEqual([r["step"] for r in forwards], [1, 3])
            self.assertEqual(forwards[1]["busy_gap_ms"], 250)

    def test_forward_preserves_outputs_without_per_step_synchronization(self):
        FakeEvent.instances = []
        with tempfile.TemporaryDirectory() as directory, patch("pd.profiling.torch.cuda.Event", FakeEvent):
            profile = ForwardProfiler(PDConfig(model="m", profile_dir=directory, profile_sample_every=1), "D", "cuda:0")
            runner = SimpleNamespace(run=lambda batch: ([23], None))
            batch = [SimpleNamespace(num_computed=512, num_new=1, req=SimpleNamespace(request_id="r"))]
            profile.mark_commit("r")
            self.assertEqual(profile.run(runner, batch, {}), ([23], None))
            profile.mark_idle()
            profile.run(runner, batch, {})
            profile.poll()
            self.assertEqual(len(profile.pending), 2)
            self.assertFalse(any(e.synchronized for e in FakeEvent.instances))
            profile.close()
            rows = [json.loads(line) for line in Path(directory, "D.steps.jsonl").read_text().splitlines()]
            forwards = [r for r in rows if r["kind"] == "forward"]
            self.assertEqual(len(forwards), 2)
            self.assertEqual(forwards[1]["cuda_span_ms"], 4)
            self.assertIsNone(forwards[1]["busy_gap_ms"])
            self.assertIsNotNone(forwards[1]["since_previous_forward_ms"])
            self.assertEqual(forwards[0]["context_tokens_max"], 513)
            self.assertEqual(forwards[0]["requests"], [{"rid": "r", "start": 512, "tokens": 1}])
            self.assertGreaterEqual(forwards[0]["end_s"], forwards[0]["time_s"])
            self.assertEqual(sum(r["kind"] == "first_decode_selected" for r in rows), 1)
            with self.assertRaises(FileExistsError):
                ForwardProfiler(PDConfig(model="m", profile_dir=directory), "D", "cuda:0")

    def test_analysis_excludes_profiler_and_filters_time_and_idle_gaps(self):
        base = dict(kind="forward", elapsed_s=20, profiled=False, previous_profiled=False,
                    batch_size=4, context_tokens_mean=700, context_tokens_max=800,
                    runner_wall_ms=10, runner_thread_cpu_ms=5, cuda_span_ms=9, busy_gap_ms=None,
                    queues={"not_selected": 0})
        rows = [base, {**base, "busy_gap_ms": 2}, {**base, "profiled": True, "runner_wall_ms": 999},
                {**base, "previous_profiled": True}, {**base, "elapsed_s": 0}]
        report = summarize_rows(rows, after_s=5)
        self.assertEqual(report["usable_samples"], 2)
        self.assertEqual(report["excluded_profiler_samples"], 2)
        self.assertEqual(report["by_batch"]["4"]["busy_gap_ms"]["samples"], 1)
        self.assertEqual(report["by_batch"]["4"]["runner_wall_ms"]["p99"], 10)
        self.assertEqual(report["cpu_clock_exceeds_wall_samples"], 0)
        skewed = summarize_rows([{**base, "runner_thread_cpu_ms": 20}])
        self.assertEqual(skewed["cpu_clock_exceeds_wall_samples"], 1)
        first = dict(kind="first_decode_selected", elapsed_s=20, profiled=False,
                     previous_profiled=True, commit_to_decode_start_ms=999)
        self.assertEqual(summarize_rows([first])["commit_to_first_decode_start_ms"]["samples"], 0)

    def test_trace_kernel_overlap_is_unioned_and_clipped_to_window(self):
        events = [dict(name="tinyserve.profile_window", cat="user_annotation", ph="X", ts=10, dur=100),
                  dict(name="tinyserve.profile_window", cat="gpu_user_annotation", ph="X", ts=20, dur=50)]
        for ts, dur in [(0, 30), (20, 40), (100, 30)]:
            events.append(dict(name="gemm", cat="kernel", ph="X", ts=ts, dur=dur, args={"device": 1}))
        events.append(dict(name="copy", cat="gpu_memcpy", ph="X", ts=60, dur=40, args={"device": 1}))
        result = summarize_timeline({"traceEvents": events})
        self.assertTrue(result["cuda_kernels_present"])
        self.assertAlmostEqual(result["devices"]["1"]["kernel_union_ms"], .06)
        self.assertAlmostEqual(result["devices"]["1"]["kernel_busy_pct_of_window"], 60)
        self.assertAlmostEqual(result["devices"]["1"]["gpu_activity_union_ms"], .1)

    def test_profile_configuration_rejects_invalid_windows(self):
        for kwargs in ({"profile_sample_every": 0}, {"profile_trace_steps": -1},
                       {"profile_trace_after_s": -1}, {"profile_trace_steps": 1}, {"profile_trace_role": "bad"}):
            with self.assertRaises(ValueError):
                PDConfig(model="m", **kwargs)


if __name__ == "__main__":
    unittest.main()
