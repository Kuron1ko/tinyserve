"""Diagnostic-only entry point for P completion queue waits, without a profiler.

The transport already times its put when a callback is attached. Install it
before the first request and never attach a hook to D. Its extra events can
perturb the schedule, so use pd_server.py for the actual latency comparison.
"""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ in ("__main__", "__mp_main__"):
    from pd import v2_workers

    class TracedPrefill(v2_workers.V2Prefill):
        def __init__(self, *args):
            super().__init__(*args)
            self.channel.trace_send_done = self.event

    v2_workers.V2Prefill = TracedPrefill
    if __name__ == "__main__":
        from pd_server import main
        main()
