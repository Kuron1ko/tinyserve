"""Time P's notification puts and cross-check the FIFO path against D.

Diagnostic runs only. Input roots must contain both queue sizes on each
device pair. A slow put includes CPU scheduling time. Reconstructed forward
overlap is host-side and is not a measurement of GPU occupancy or savings.
"""
import argparse
from collections import Counter, defaultdict
from itertools import pairwise
import json
from pathlib import Path
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import quantiles
from scripts.analyze_v2 import read_rows
from scripts.compare_v2_fixed import check_plan, dispatch
from scripts.run_v2_matrix import check_launch_settings, read
from scripts.v2_fixed_plans import SEND_QUEUE


def queue_stats(events, size):
    """Validate a successful uninterrupted run and count producer wall time once."""
    steps, submitted, received, consumed, put = {}, {}, {}, {}, {}
    next_seq = Counter()
    for e in events:
        kind, role = e["kind"], e.get("role")
        if kind in ("error", "recover", "preempt_plan"):
            raise ValueError("Expected a complete run without retraction")
        if kind == "prefill_step" and role == "P":
            # One event per request. The first row is closest to host return.
            steps.setdefault(e["start_s"], e["time"])
        if "chunk_seq" not in e:
            continue
        key = e["rid"], e["chunk_seq"]
        if (kind, role, e.get("state")) == ("state", "P", "transferring"):
            if key[1] != next_seq[key[0]]:
                raise ValueError("P chunk sequence is discontinuous")
            next_seq[key[0]] += 1
            table = submitted
        elif (kind, role, e.get("state")) == ("state", "D", "received_chunk"):
            table = received
        elif kind == "transfer" and role == "P":
            table = consumed
        elif kind == "send_done_put" and role == "P":
            if (type(e["capacity"]) is not int or e["capacity"] != size or
                    not 0 <= e["start_s"] <= e["end_s"] <= e["time"]):
                raise ValueError("Unexpected queue capacity or clock")
            table = put
        else:
            continue
        if key in table:
            raise ValueError("Duplicate notification")
        table[key] = e
    order = list(submitted)
    if not order or any(list(other) != order for other in (received, consumed, put)):
        raise ValueError("Missing or reordered FIFO events")
    spans = sorted(steps.items())
    if any(b < a for a, b in spans) or any(b > c for (_, b), (c, _) in pairwise(spans)):
        raise ValueError("Invalid P forward spans")
    waits, within, backlog, within_backlog = [], 0., 0., 0.
    previous_end, i = 0., 0
    for j, key in enumerate(order):
        a, b = put[key]["start_s"], put[key]["end_s"]
        if a < previous_end or consumed[key]["time"] < a:
            raise ValueError("P send thread intervals inconsistent")
        previous_end = b
        waits.append(1000*(b-a))
        # State emission is after submit(). If the next task's state is
        # already visible, the single producer has useful FIFO work waiting.
        ready = max(a, submitted[order[j+1]]["time"]) if j+1 < len(order) else b
        backlog += max(0., b-ready)
        while i < len(spans) and spans[i][1] <= a:
            i += 1
        k = i
        while k < len(spans) and spans[k][0] < b:
            lo, hi = spans[k]
            within += max(0., min(hi, b)-max(lo, a))
            within_backlog += max(0., min(hi, b)-max(lo, ready))
            k += 1
    return dict(chunks=len(waits), put_ms=sum(waits), puts_over_ms=sum(t > 1 for t in waits),
                max_ms=max(waits), p99_ms=quantiles(waits)["p99"],
                during_forward_ms=1000*within, next_ready_ms=1000*backlog,
                during_forward_next_ready_ms=1000*within_backlog)


def build(roots, source):
    trials, common, samples = {}, {}, defaultdict(list)
    for root in roots:
        cfg, audit = read(root/"matrix.json"), read(root/"audit.json")
        if not cfg.get("audit_send_done") or audit["findings"] or audit["counts"]["failed"]:
            raise ValueError("Expected an audited diagnostic matrix with no failures")
        server, = (root/"servers").glob("*/command.json")
        launch = read(server)
        size, devices = cfg[SEND_QUEUE], launch["devices"]
        cmd = launch["command"]
        if (devices not in ("0,1", "2,3") or size not in (2, 32) or
                "scripts/check_v2_send_done.py" not in cmd or
                cmd[cmd.index("--p-send-done-queue-size")+1] != str(size)):
            raise ValueError("Unexpected diagnostic launcher")
        suite, = cfg["suites"]
        if suite["seeds"] != [0] or set(suite["variants"]) != {"C", "D"} or len(suite["variants"]) != 2:
            raise ValueError("Expected paired V2.2 and V2.3 diagnostics")
        for v in suite["variants"]:
            key = devices + "/" + v
            slot = trials.setdefault(key, {})
            if size in slot:
                raise ValueError("Repeated diagnostic trial")
            folder = root/suite["name"]/"s0"/v/"attempt_001"
            effective = read(folder/"reset.json")["config"]
            check_launch_settings(cfg, effective)
            plan = read(folder/"results.plan.json")
            check_plan(plan, source)
            summary = read(folder/"results.summary.json")
            rows = list(read_rows(folder/"results.jsonl"))
            if (effective["variant"] != v or len(rows) != len(plan["entries"])
                    or not all(r["ok"] for r in rows)):
                raise ValueError("Wrong variant or incomplete diagnostic")
            dispatch(plan, rows, summary["duration_s"])
            signature = (summary["plan_sha256"], {k: val for k, val in effective.items()
                                                    if k not in (SEND_QUEUE, "variant")})
            if common.setdefault("signature", signature) != signature:
                raise ValueError("Plan or settings changed")
            data = queue_stats(read_rows(folder/"events.jsonl"), size)
            slot[size] = data
            samples[size].append(data)
    if len(trials) != 4 or any(set(slot) != {2, 32} for slot in trials.values()):
        raise ValueError("Expected both queue sizes on both device pairs")
    averages = {n: {k: fmean(row[k] for row in group) for k in group[0]} for n, group in samples.items()}
    return dict(plan_sha256=common["signature"][0], trials=trials, mean_per_trial=averages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs=4)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.roots, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(result["mean_per_trial"])
