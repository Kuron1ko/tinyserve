"""Separate observed late P hits from net work saved over the same requests.

The hit cohort is selected after treatment. Its TTFT breakdown is descriptive,
not a causal estimate. Whole-run performance comes from compare_v2_fixed_io.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean, median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_first_token import STAGES, split, tail
from scripts.run_v2_matrix import read


def paused_ms(edges, submit, lookup):
    if not submit <= lookup or (edges and edges[-1]["admission_paused"]):
        raise ValueError("Invalid pause window")
    return 1000 * sum(max(0., min(lookup, b["time"]) - max(submit, a["time"]))
                      for a, b in zip(edges, edges[1:]) if a["admission_paused"])


def trial(folder):
    block = read(folder / "reset.json")["config"]["block_size"]
    rows = list(read_rows(folder / "results.jsonl"))
    late, computed = Counter(), Counter()
    edges, submit, lookup = [], {}, {}

    def observed():
        for e in read_rows(folder / "events.jsonl"):
            if e["kind"] == "prefill_reuse":
                late[e["rid"]] += e["tokens"]
            elif e["kind"] == "prefill_step":
                computed[e["rid"]] += e["tokens"]
            elif e["kind"] == "request":
                submit[e["rid"]] = e["time"]
            elif e["kind"] == "cache_lookup" and e["role"] == "P":
                lookup[e["rid"]] = e["time"]
            elif e["kind"] == "p_backpressure":
                edges.append(e)
            yield e

    parts = split(rows, observed())
    slowest, _ = tail(parts)
    if set(computed) != {r["request_id"] for r in rows} or not late.keys() <= computed.keys():
        raise ValueError("Expected completed prompts without additional rebuilds")
    for r in rows:
        i, rid = r["index"], r["request_id"]
        k = parts[i]["p_hits"] * block
        if (not r["ok"] or not 0 <= late[rid] <= k or late[rid] % block
                or k + computed[rid] != r["prompt_tokens"]):
            raise ValueError("Inconsistent prefix and forward accounting")
        parts[i].update(forward=computed[rid], initial=k-late[rid], late=late[rid],
                        paused=paused_ms(edges, submit[rid], lookup[rid]),
                        tail=i in slowest, output=r["output_sha256"],
                        signature=(r["client_id"], r["input_sha256"], r["planned_arrival_s"],
                                   r["requested_output_tokens"], block))
    return parts


def paired(off, on):
    if off.keys() != on.keys():
        raise ValueError("Request indices differ")
    for i in sorted(off):
        a, b = off[i], on[i]
        if a["late"] or a["signature"] != b["signature"]:
            raise ValueError("Expected matching requests with recheck off on the first side")
        net = a["forward"] - b["forward"]
        initial = b["initial"] - a["initial"]
        if net != initial + b["late"]:
            raise ValueError("Saved tokens differ from hit changes")
        yield dict(index=i, late=b["late"], initial_delta=initial, net=net,
                   lookup_pause_delta_ms=b["paused"]-a["paused"],
                   output_changed=a["output"] != b["output"], off_tail=a["tail"], on_tail=b["tail"],
                   **{k: b[k] - a[k] for k in (*STAGES, "ttft")})


def summary(rows):
    if not rows:
        return {"requests": 0}
    return dict(requests=len(rows), unique_indices=len({r["index"] for r in rows}),
                improved=sum(r["ttft"] < 0 for r in rows),
                mean_lookup_pause_delta_ms=fmean(r["lookup_pause_delta_ms"] for r in rows),
                median_ttft_delta_ms=median(r["ttft"] for r in rows),
                mean_delta_ms={k: fmean(r[k] for r in rows) for k in (*STAGES, "ttft")},
                **{k: sum(r[k] for r in rows) for k in
                   ("late", "initial_delta", "net", "output_changed", "off_tail", "on_tail")})


def build(off, on):
    from scripts.audit_v2_recheck_pairs import paired_folders

    versions, rounds = defaultdict(list), defaultdict(dict)
    for name, runs in paired_folders(off, on).items():
        for version, paths in runs.items():
            off_trial, on_trial = trial(paths["off"]), trial(paths["on"])
            pairs = list(paired(off_trial, on_trial))
            rounds[version][name] = dict(
                **summary(pairs),
                pause_ms={k: fmean(x["paused"] for x in trial_rows.values())
                          for k, trial_rows in (("off", off_trial), ("on", on_trial))})
            for r in pairs:
                versions[version].append(dict(suite=name, **r))
    report = {}
    for version, rows in versions.items():
        hits = [r for r in rows if r["late"]]
        report[version] = dict(all=summary(rows), rounds=rounds[version], hit=summary(hits),
                               other=summary([r for r in rows if not r["late"]]), hits=hits)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for side in ("off", "on"):
        cli.add_argument("--" + side, nargs=2, type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = build(args.off, args.on)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
