"""Audit the alternating warm-service pairs produced by v2_recheck_pairs.py.

python scripts/audit_v2_recheck_pairs.py --off old01 old23 --on new01 new23 \
    --source closed/results.jsonl --output recheck.json

P totals include rebuilds. D's first token is compared by client within each
pair. A/A is reported separately. Committed reuse and net forward change are
different quantities: a changed schedule also changes admission hits.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.compare_v2_fixed_io import build as compare_io
from scripts.run_v2_matrix import CHUNK_RECHECK, location, read
from scripts.v2_recheck_pairs import design


ARMS = ("off", "on")


def services(roots):
    result = {}
    for root in roots:
        files = list((root / "servers").glob("*/command.json"))
        if len(files) != 1:
            raise ValueError(f"Expected one server launch in {root}")
        log = files[0].parent
        command = read(files[0])
        devices = command["devices"]
        cmd = command["command"]
        if (cmd.count("--trace") != 1 or cmd[-1] == "--trace" or devices in result
                or Path(cmd[cmd.index("--trace")+1]).parts[-3:] != ("servers", log.name, "events.jsonl")):
            raise ValueError(f"Ambiguous device or service trace in {root}")
        result[devices] = root, (log.name, command, read(log/"warmup_metrics.json"))
    if result.keys() != {"0,1", "2,3"}:
        raise ValueError("Expected both physical pairs")
    return result


def paired_folders(off, on):
    """Return round -> variant -> arm -> attempt path, in recorded pair order."""
    control, treatment = services(off), services(on)
    rounds = {}
    for devices in sorted(control):
        a, left = control[devices]
        b, right = treatment[devices]
        if left != right or a.resolve() == b.resolve():
            raise ValueError(f"Different launch or warmup for {devices}")
        matrices, pairs = design(read(a/"matrix.json"))
        if matrices[1] != read(b/"matrix.json"):
            raise ValueError("On matrix must only change the P recheck setting")
        previous_end = previous_stop = generation = 0
        for pair in pairs:
            name, variant = pair[0][1]["suite"], pair[0][1]["variant"]
            expected_order = [0, 1] if int(name[5:]) % 2 else [1, 0]
            if [arm for arm, _ in pair] != expected_order:
                raise ValueError(f"Invalid odd/even order in {name}/{variant}")
            if variant in rounds.setdefault(name, {}):
                raise ValueError(f"Repeated pair {name}/{variant}")
            folders = rounds[name][variant] = {}
            for arm, job in pair:
                root = location((a, b)[arm], job)
                folder = root / "attempt_001"
                if list(root.glob("attempt_*")) != [folder]:
                    raise ValueError(f"Missing or repeated attempt in {root}")
                state, reset = read(folder/"run.json"), read(folder/"reset.json")
                cfg = reset["config"]
                flag = cfg.get(CHUNK_RECHECK)
                if (state["status"] != "ok" or reset["status"] != "ok"
                        or any(state[k] != v for k, v in job.items())
                        or cfg["variant"] != variant or type(flag) is not int
                        or flag != int(arm and variant != "A")):
                    raise ValueError(f"Incorrect arm or effective switch in {folder}")
                generation += 1
                if (type(reset["generation"]) is not int or reset["generation"] != generation
                        or not previous_end <= state["start_unix_ns"] < state["end_unix_ns"]
                        or not previous_stop <= state["trace_start"] < state["trace_stop"]):
                    raise ValueError(f"Expected adjacent alternating resets and trace slices in {folder}")
                previous_end, previous_stop = state["end_unix_ns"], state["trace_stop"]
                folders[ARMS[arm]] = folder
    return rounds


def observe(folder):
    """Read committed events only, after compare_io has verified transfers and outputs."""
    clients, first, reused = {}, {}, set()
    counts = Counter(p_forward_tokens=0, p_rechecked_chunks=0, p_rechecked_tokens=0)
    for event in read_rows(folder/"events.jsonl"):
        role, kind, rid = event.get("role"), event["kind"], event.get("rid")
        if kind == "request":
            clients[rid] = event["client_id"]
        elif (role, kind) == ("D", "token") and event["index"] == 0:
            first[rid] = event["token_id"]
        elif (role, kind) == ("P", "prefill_reuse"):
            counts["p_rechecked_chunks"] += 1
            counts["p_rechecked_tokens"] += event["tokens"]
            reused.add(rid)
        elif (role, kind) == ("P", "prefill_step"):
            counts["p_forward_tokens"] += event["tokens"]
    if not clients or first.keys() != clients.keys() or not reused <= clients.keys():
        raise ValueError(f"Incomplete first tokens or unknown recheck in {folder}")
    counts["p_rechecked_requests"] = len(reused)
    return counts, {clients[k]: token for k, token in first.items()}, {clients[k] for k in reused}


def summarize(rounds, variant, checked):
    totals, rows = {s: Counter() for s in ARMS}, {}
    for name, group in rounds.items():
        pair = group[variant]
        off, left, control = observe(pair["off"])
        on, right, reused = observe(pair["on"])
        if control or (variant == "A" and reused) or left.keys() != right.keys():
            raise ValueError(f"Unexpected control recheck or mismatched clients for {name}/{variant}")
        changed = {k for k, token in left.items() if right[k] != token}
        rows[name] = dict(order=list(pair), off=off, on=on,
                          p_forward_delta=on["p_forward_tokens"] - off["p_forward_tokens"],
                          first_compared=len(left), first_changed=len(changed),
                          first_changed_rechecked=len(changed & reused))
        totals["off"].update(off)
        totals["on"].update(on)
    first = {k: sum(r[k] for r in rows.values())
             for k in ("first_compared", "first_changed", "first_changed_rechecked")}
    if (first["first_compared"] != checked["greedy"]["compared"]
            or first["first_changed"] > checked["greedy"]["mismatches"]):
        raise ValueError("First tokens disagree with the audited full output digests")
    delta = totals["on"]["p_forward_tokens"] - totals["off"]["p_forward_tokens"]
    return dict(comparison=checked["comparison"], effective_switch=checked["effective_switch"],
                metrics=checked["metrics"], greedy=checked["greedy"], **first, **totals,
                p_forward_delta=delta, p_forward_delta_pct=100*delta/totals["off"]["p_forward_tokens"],
                rounds_with_recheck=sum(r["on"]["p_rechecked_chunks"] > 0 for r in rows.values()),
                rounds=rows)


def build(off, on, source):
    rounds = paired_folders(off, on)
    # Reuse the fixed-plan, cross-arm config, SLO, output, timing, generation
    # and page-transfer checks. Its compact output omits raw P event counts.
    report = compare_io(off, on, source, CHUNK_RECHECK)
    versions = {v: summarize(rounds, v, checked) for v, checked in report["versions"].items()}
    return dict(switch=CHUNK_RECHECK, plan_sha256=report["plan_sha256"],
                source_plan_sha256=report["source_plan_sha256"],
                aa=versions.pop("A"), versions=versions,
                note="Deltas are on minus off. Counts include all repeated request occurrences. "
                     "First-token changes are paired observations, not proof of a recheck error.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ARMS:
        parser.add_argument("--"+side, type=Path, nargs=2, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(args.off, args.on, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for variant, data in {"A": report["aa"], **report["versions"]}.items():
        print(variant, data["comparison"], "rounds", data["rounds_with_recheck"],
              "reused", data["on"]["p_rechecked_tokens"], "forward delta", data["p_forward_delta"],
              "first-token changes", data["first_changed"])


if __name__ == "__main__":
    main()
