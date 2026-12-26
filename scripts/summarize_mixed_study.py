"""Audit frozen XSum PD / mixed-replica cells and pair identical arrivals across configurations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

from bench_prefill_policies import SHORT_LIMIT, XSUM_SHA256, add_workload_args, checked_workload, group_metrics, save
from frozen_assignments import signature as assignment_signature


def load(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    x = (len(ordered)-1)*p/100
    lo = int(x)
    return ordered[lo] + (ordered[min(lo+1, len(ordered)-1)]-ordered[lo])*(x-lo)


def arg(cmd, flag, default=None):
    return cmd[cmd.index(flag)+1] if flag in cmd else default


def suite(directory):
    # Directory labels identify independently randomized experiments, never
    # actual engine settings. Multiple named cells can belong to the same set.
    for pattern, name in [(r"cost_r[\d.]+$", "cost"), (r"io_.+_s\d+$", "io"),
                          (r"delivery_r[^_]+_s\d+_.+$", "delivery")]:
        if re.fullmatch(pattern, directory.name):
            return str(directory.parent / name)
    return str(directory)


def require(value, message):
    if not value:
        raise ValueError(message)


def close(a, b):
    return a == b if a is None or b is None else math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-10)


def read_runtime(folder, commands):
    before, after = [load(folder / n) for n in ("before_metrics.json", "after_metrics.json")]
    if "P" in commands:
        arch = "pd"
        cmd = commands["P"]
        a, b = before["workers"], after["workers"]
        policy = b["P"]["prefill_policy"]
        require(policy == arg(cmd, "--prefill-policy", "mixed"), "P policy CLI/live mismatch")
        roles = ("P", "D")
        actual_copy = b["P"].get("kv_page_copy", arg(cmd, "--kv-page-copy", "layer"))
        require(actual_copy == arg(cmd, "--kv-page-copy", "layer"), "P KV copy CLI/live mismatch")
        require(b["D"].get("kv_page_copy", actual_copy) == actual_copy, "P/D KV copy modes differ")
        decode = b["D"].get("decode_execution", arg(cmd, "--decode-execution", "eager"))
        require(b["P"].get("decode_execution", "eager") == "eager", "Unexpected P graph mode")
        pending = {"inflight": after["inflight_requests"]}
        for role, fields in {"P": ("short", "active_long", "waiting_long", "waiting_admission", "pending_kv_bytes", "fifo_queued"),
                             "D": ("wait_reserve", "wait_expand", "forward_inflight", "pending_imports", "retiring", "decoding")}.items():
            pending.update({role+"_"+k: b[role][k] for k in fields if k in b[role]})
        counters = {k: x-a["P"][k] for k, x in b["P"].items()
                    if k.startswith(("fifo_cost_", "fifo_wait_cost_", "fifo_slack_", "adaptive_")) and k in a["P"]}
        routing = None
        transport = after["transport"]
    else:
        arch = "replicas"
        cmd = commands["replica0"]
        for flag in ("--model", "--attention-backend", "--decode-execution", "--max-num-seqs", "--max-batched-tokens"):
            require(arg(cmd, flag) == arg(commands["replica1"], flag), f"replica settings differ for {flag}")
        roles = ("replica0", "replica1")
        a, b = [dict(zip(roles, m["replicas"])) for m in (before, after)]
        if "router" in commands:
            policy = after["router"]["policy"]
            require(policy == arg(commands["router"], "--policy") == "most_free_kv", "Unexpected replica router")
            routing = [y-x for x, y in zip(before["router"]["assigned"], after["router"]["assigned"])]
            pending = {"router_queued": after["router"]["queued"], "router_active": sum(after["router"]["active"])}
        else:
            policy = "frozen_direct"
            require("--assignment-plan" in commands["bench"] and before["router"] is None and after["router"] is None,
                    "Direct replica run must use frozen assignments and omit the router")
            routing, pending = None, {}
        actual_copy, transport, counters = None, "local", {}
        decode = b["replica0"].get("decode_execution", arg(cmd, "--decode-execution", "eager"))
        require(b["replica1"].get("decode_execution", decode) == decode, "Replica graph modes differ")
        for role in roles:
            pending.update({role+"_"+k: b[role][k] for k in ("running", "waiting")})
    backend = arg(cmd, "--attention-backend", "triton")
    require(all(b[r]["attention_backend"] == backend for r in roles), "Attention CLI/live mismatch")
    require(decode == arg(cmd, "--decode-execution", "eager"), "Decode execution CLI/live mismatch")
    replay, kv = {}, {}
    for role in roles:
        pre, post = a[role], b[role]
        pending[role+"_requests"] = post["requests"]
        kv[role] = {"free_before": pre["free_kv_blocks"], "free_after": post["free_kv_blocks"],
                    "total_before": pre["total_kv_blocks"], "total_after": post["total_kv_blocks"]}
        replay[role] = (post["decode_graph_replays"]-pre["decode_graph_replays"]
                        if "decode_graph_replays" in pre and "decode_graph_replays" in post else None)
    clean = not any(pending.values()) and all(x["free_before"] == x["free_after"]
            and x["total_before"] == x["total_after"] for x in kv.values())
    settings = dict(architecture=arch, policy=policy, attention_backend=backend, decode_execution=decode,
                    kv_page_copy=actual_copy, transport=transport, max_seqs=int(arg(cmd, "--max-num-seqs", 16)),
                    budget=int(arg(cmd, "--max-batched-tokens", 1024)), model=Path(arg(cmd, "--model")).name,
                    long_cap=int(arg(cmd, "--long-compute-chunk-tokens", 0)) if arch == "pd" else None)
    if policy == "fifo_cost":
        settings["max_extra_ms"] = float(arg(cmd, "--prefill-cost-max-extra-ms", 0.0))
    audit = dict(gates=counters, graph_replays=replay, kv=kv, pending=pending, resources_restored=clean,
                 decode_mode_from_live=all("decode_execution" in b[r] for r in roles),
                 copy_mode_from_live=arch=="pd" and all("kv_page_copy" in b[r] for r in roles),
                 router_assigned=routing)
    return settings, audit


def read_cell(folder, manifest, expected, api, workload_sha256=XSUM_SHA256):
    rows = jsonl(folder / "results.jsonl")
    summary = load(folder / "results.summary.json")
    commands = load(folder / "commands.json")
    seed = int(folder.parent.name.removeprefix("seed"))
    n, rate = manifest["requests"], manifest["rate"]
    cfg = summary["config"]
    require((cfg["seed"], cfg["rate"], cfg["requests"]) == (seed, rate, n), "Seed/rate/count mismatch")
    require(manifest["workload_sha256"] == summary["workload"]["data_sha256"] == workload_sha256, "Wrong workload hash")
    require(cfg["workload_file"] == arg(commands["bench"], "--workload-file"), "Benchmark workload does not match its command")
    if "workload" in manifest:
        require(cfg["workload_file"] == manifest["workload"], "Benchmark workload does not match its manifest")
    require(len(rows) == n == len(expected[:n]), "Wrong request count")
    settings, audit = read_runtime(folder, commands)
    if settings["policy"] in ("fifo_cost", "fifo_wait_cost"):
        settings["calibration_sha256"] = manifest["prefill_cost_model_sha256"]
    measurements, timeline = [], []
    clock, rng = 0.0, random.Random(seed)
    for i, (row, (source, tokens, target)) in enumerate(zip(rows, expected)):
        require((row["index"], row["workload_source_id"], row["prompt_tokens"], row["requested_output_tokens"])
                == (i, source, tokens, target), f"Frozen workload row {i} differs")
        ts = row["token_times_s"]
        require(all(math.isfinite(t) and t >= 0 for t in ts) and ts == sorted(ts), f"Invalid token timestamps at {i}")
        require(not row["ok"] or len(ts) == target, f"Successful stream {i} does not match output target")
        planned = row["planned_arrival_s"]
        require(math.isclose(planned, clock, abs_tol=1e-9, rel_tol=1e-12), f"Seeded arrival mismatch at {i}")
        clock += rng.expovariate(rate)
        timeline.append((source, tokens, target, planned))
        measurements.append((bool(row["ok"]), ts[0]*1000 if ts else None,
                             quantile([(b-a)*1000 for a,b in zip(ts,ts[1:])], 99)))
    outcomes = {g: group_metrics(batch) for g, batch in (
        ("all", rows), ("short", [r for r in rows if r["prompt_tokens"] <= SHORT_LIMIT]),
        ("long", [r for r in rows if r["prompt_tokens"] > SHORT_LIMIT]))}
    all_rows = outcomes["all"]
    require((summary["requests"], summary["succeeded"], summary["failed"]) ==
            (n, all_rows["succeeded"], all_rows["failed"]), "Summary success/failure mismatch")
    for k in ("ttft", "itl"):
        require(close(all_rows[k+"_p99_ms"], summary[k+"_ms"]["p99"]), f"Raw and summary {k} P99 differ")
    lag = quantile([r["dispatch_lag_s"]*1000 for r in rows], 99)
    require(close(lag, summary["client_dispatch_lag_ms_p99"]), "Dispatch lag mismatch")
    if audit["router_assigned"] is not None:
        client = Counter(str(r.get("backend_index")) for r in rows)
        require(all(r.get("backend_index") in ("0","1") for r in rows if r["ok"]), "Missing assignment on a success")
        require(all(client[str(i)] <= x for i, x in enumerate(audit["router_assigned"])), "Router assignments mismatch")
    if settings["policy"] == "frozen_direct":
        plan = load(folder / "frozen_assignments.json")
        direct_urls = cfg["urls"].split(",")
        require(len(direct_urls) == 2 and len(set(direct_urls)) == 2 and cfg["urls"] == cfg["warmup_urls"],
                "Both direct endpoints must receive a warmup")
        actual = []
        for i, r in enumerate(rows):
            idx = r.get("backend_index")
            require(idx in ("0", "1") and r["url"] == direct_urls[int(idx)] and r.get("route_sequence") is None
                    and r["assignment_sha256"] == plan["assignment_sha256"], f"Direct endpoint mismatch at {i}")
            actual.append([i, *timeline[i], int(idx)])
        ref = manifest["offline_assignment_replay"]
        require(actual == plan["rows"] and assignment_signature(actual) == plan["assignment_sha256"]
                == ref["assignment_sha256"] == summary["offline_assignment_replay"]["assignment_sha256"]
                and plan["source_jsonl_sha256"] == ref["source_jsonl_sha256"] == summary["offline_assignment_replay"]["source_jsonl_sha256"],
                "Direct assignments disagree with their source fingerprint")
        audit.update(assignment_sha256=plan["assignment_sha256"], source_jsonl_sha256=plan["source_jsonl_sha256"],
                     direct_assigned=[sum(row[-1] == i for row in actual) for i in (0, 1)])
    elif settings["policy"] == "most_free_kv" and all(r.get("backend_index") in ("0", "1") for r in rows):
        audit["assignment_sha256"] = assignment_signature([[i, *timeline[i], int(r["backend_index"])] for i,r in enumerate(rows)])
        audit["source_jsonl_sha256"] = hashlib.sha256((folder / "results.jsonl").read_bytes()).hexdigest()
    gates = audit["gates"]
    for mode, rejected in (("fifo_cost", "slower"), ("fifo_wait_cost","charge")):
        if settings["policy"] == mode:
            require(gates[mode+"_candidates"] == gates[mode+"_allowed"] + gates[mode+"_rejected_"+rejected] +
                    gates[mode+"_rejected_uncovered"], "Gate dispositions do not account for all candidates")
            require(gates[mode+"_allowed"] == gates["fifo_slack_bypasses"] + gates[mode+"_allocation_fallbacks"],
                    "Allowed decisions do not match executed bypasses plus allocation fallbacks")
    return dict(path=str(folder), seed=seed, rate=rate, count=n, kind=manifest["kind"], runtime_code=api,
                settings=settings, metrics=outcomes, dispatch_lag_p99_ms=lag, output_tokens_s=summary["output_tokens_per_s"],
                errors=dict(Counter(r.get("error") or "<empty>" for r in rows if not r["ok"])),
                arrivals_sha256=digest(timeline), audit=audit), measurements


def med(values):
    return statistics.median(values) if values and all(x is not None for x in values) else None


def by_config(runs):
    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["suite"],r["kind"],r["runtime_code"],r["rate"],r["count"],json.dumps(r["settings"],sort_keys=True))].append(r)
    result = []
    for (series, kind, code, rate, count, config), group in sorted(grouped.items()):
        seeds = [r["seed"] for r in group]
        require(len(set(seeds)) == len(seeds), f"Repeated cell for configuration/seed in {series}; split independent repeats")
        metrics = {}
        for g in ("all", "short", "long"):
            values = [r["metrics"][g] for r in group]
            n, ok = sum(v["requests"] for v in values), sum(v["succeeded"] for v in values)
            metrics[g] = dict(requests=n, succeeded=ok, failed=n-ok, success_rate=ok/n if n else None,
                              ttft_p99_ms=med([v["ttft_p99_ms"] for v in values]),
                              itl_p99_ms=med([v["itl_p99_ms"] for v in values]))
        gates = Counter()
        for r in group:
            gates.update(r["audit"]["gates"])
        roles = group[0]["audit"]["graph_replays"]
        replays = {role: (sum(r["audit"]["graph_replays"][role] for r in group)
                   if all(r["audit"]["graph_replays"][role] is not None for r in group) else None) for role in roles}
        result.append(dict(suite=series, kind=kind, runtime_code=code, rate=rate, requests_per_run=count,
                      settings=json.loads(config), seeds=sorted(seeds), metrics=metrics, gate_totals=dict(gates),
                      graph_replay_totals=replays, resources_restored=all(r["audit"]["resources_restored"] for r in group),
                      dispatch_lag_p99_ms=med([r["dispatch_lag_p99_ms"] for r in group]),
                      output_tokens_s=med([r["output_tokens_s"] for r in group])))
    return result


def pairs(runs, observations, expected, detail):
    groups = defaultdict(list)
    references, offline = defaultdict(list), []
    for r in runs:
        policy = r.get("settings", {}).get("policy")
        if policy == "frozen_direct":
            offline.append(r)
            continue
        groups[(r["suite"],r["kind"],r["runtime_code"],r["rate"],r["count"],r["seed"])].append(r)
        if policy == "most_free_kv" and "source_jsonl_sha256" in r["audit"]:
            references[r["audit"]["source_jsonl_sha256"]].append(r)
    comparisons = [sorted(group,key=lambda r:r["path"]) for group in groups.values()]
    for direct in offline:
        for source in references[direct["audit"]["source_jsonl_sha256"]]:
            require(source["audit"]["assignment_sha256"] == direct["audit"]["assignment_sha256"],
                    "Direct replay disagrees with routed source assignments")
            comparisons.append([source, direct])
    paired = []
    for group in comparisons:
        for a, b in itertools.combinations(group, 2):
            require(a["arrivals_sha256"] == b["arrivals_sha256"], f"Unpaired arrival trace: {a['path']} vs {b['path']}")
            ad, bd = observations[a["path"]], observations[b["path"]]
            summaries = {}
            for tag in ("all", "short", "long"):
                ttft, itl, outcomes = [], [], Counter()
                for i, ((ok_a,t_a,l_a),(ok_b,t_b,l_b)) in enumerate(zip(ad,bd)):
                    source, length, _ = expected[i]
                    if tag != "all" and (length <= SHORT_LIMIT) != (tag == "short"):
                        continue
                    key = ("both_ok" if ok_a and ok_b else "left_only" if ok_a else "right_only" if ok_b else "both_failed")
                    outcomes[key] += 1
                    dt = (t_b-t_a) if ok_a and ok_b else None
                    dl = (l_b-l_a) if ok_a and ok_b and l_a is not None and l_b is not None else None
                    if dt is not None:
                        ttft.append(dt)
                    if dl is not None:
                        itl.append(dl)
                    if detail and tag == "all":
                        detail.write(json.dumps(dict(left=a["path"],right=b["path"],index=i,source_id=source,
                                     prompt_tokens=length, outcome=key,delta_ttft_ms=dt,delta_request_p99_itl_ms=dl))+"\n")
                summaries[tag] = dict(counts=dict(outcomes), ttft_delta_median_ms=med(ttft),
                                      ttft_delta_p99_ms=quantile(ttft,99), right_faster_count=sum(x<0 for x in ttft),
                                      request_p99_itl_delta_median_ms=med(itl))
            match = "same_requests_arrivals_and_replica" if b.get("settings",{}).get("policy") == "frozen_direct" else "same_requests_and_arrivals"
            paired.append(dict(left=a["path"],right=b["path"],rate=a["rate"],seed=a["seed"],matching=match,groups=summaries))
    return paired


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="Study roots or manifest-containing cell collections")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs-jsonl", type=Path, help="Write detailed matched-row comparisons as JSONL")
    add_workload_args(parser)
    parser.add_argument("--allow-incomplete", action="store_true", help="Accept pending runs while monitoring")
    args=parser.parse_args()
    raw_workload=checked_workload(args.workload, args.workload_sha256)
    expected=[(r["source_id"],r["input_tokens"],r["output_tokens"])
              for r in (json.loads(line) for line in raw_workload.splitlines() if line.strip())]
    manifests, raw, planned_cells = set(), set(), set()
    for root in args.roots:
        root=root.resolve()
        require(root.is_dir(),f"Missing study root: {root}")
        manifests.update(root.rglob("manifest.json")); raw.update(root.rglob("results.jsonl"))
        for plan in root.rglob("delivery_plan.json"):
            planned_cells.update(plan.parent / cell["cell"] for cell in load(plan))
    runs, observations, missing, errors, consumed = [], {}, [], [], set()
    for f in sorted(manifests):
        manifest=load(f)
        if not {"kind","seeds","workload_sha256","rate","requests"}.issubset(manifest):
            continue
        # Use the executing service + benchmark source fingerprint. Runner-only
        # changes are logged but do not split otherwise identical matched cells.
        code=digest({k:v for k,v in manifest["code_sha256"].items() if not k.startswith("scripts/")})
        policies=manifest.get("policies", [manifest.get("policy")])
        for seed, name in itertools.product(manifest["seeds"],policies):
            folder=f.parent / f"seed{seed}" / name
            required=["commands.json","results.jsonl","results.summary.json","before_metrics.json","after_metrics.json"]
            consumed.add(folder / "results.jsonl")
            absent=[n for n in required if not (folder/n).is_file()]
            if absent:
                missing.append(dict(path=str(folder), files=absent)); continue
            try:
                r, obs=read_cell(folder,manifest,expected,code,args.workload_sha256)
                r["suite"]=suite(f.parent)
                runs.append(r); observations[r["path"]]=obs
                if not r["audit"]["resources_restored"]:
                    errors.append(dict(path=str(folder), error="KV/queues failed to return to their initial idle state"))
                if r["settings"]["decode_execution"]=="graph" and not any(
                        x is not None and x>0 for x in r["audit"]["graph_replays"].values()):
                    errors.append(dict(path=str(folder), error="Graph requested without recorded decode replays"))
            except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                errors.append(dict(path=str(folder), error=str(exc)))
    missing.extend(dict(path=str(p.parent), files=["recognized experiment manifest"]) for p in sorted(raw-consumed))
    missing.extend(dict(path=str(cell), files=["manifest.json (planned delivery cell)"])
                   for cell in sorted(planned_cells) if not (cell / "manifest.json").is_file())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    detail=None
    if args.pairs_jsonl:
        require(args.pairs_jsonl.resolve()!=args.output.resolve(),"Provide distinct summary and paired JSONL paths")
        args.pairs_jsonl.parent.mkdir(parents=True,exist_ok=True)
        detail=args.pairs_jsonl.open("w",encoding="utf8")
    configurations, comparisons = [], []
    try:
        configurations=by_config(runs)
        comparisons=pairs(runs,observations,expected,detail)
    except ValueError as exc:
        errors.append(dict(path=None, error=str(exc)))
    finally:
        if detail: detail.close()
    report=dict(method="Median of per-seed percentiles; ITL pools adjacent tokens from successful requests. "
                       "Pair deltas are right minus left on jointly successful requests only. "
                       "Worker counter deltas include client warmup outside request timings. Null replay counts are uninstrumented.",
                workload=str(args.workload.resolve()), workload_sha256=args.workload_sha256,
                by_run=runs,by_configuration=configurations,paired=comparisons,missing=missing,invalid=errors)
    save(args.output,report)
    print(f"{len(runs)} audited runs, {len(configurations)} configurations, {len(comparisons)} paired comparisons; "
          f"{len(missing)} incomplete, {len(errors)} invalid. {args.output}")
    return int(bool(errors or not runs or (missing and not args.allow_incomplete)))


if __name__=="__main__":
    sys.exit(main())
