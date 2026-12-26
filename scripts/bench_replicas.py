"""Replay the frozen XSum workload against two new most-free-KV mixed replicas per seed."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

from bench_prefill_policies import (MAX_BATCHED_TOKENS, ROOT, SHORT_LIMIT, add_workload_args,
                                    aggregate, check_replay_input, describe_run, save, stop)
from frozen_assignments import check, check_engine_source, check_replicas, engine_args, load_source


def read_json(opener, url):
    with opener.open(url, timeout=3) as response:
        return json.load(response)


def check_ports(port, direct=False):
    for candidate in range(port + int(direct), port+3):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", candidate))


def snapshot(opener, router, backends, args):
    since = time.monotonic()
    while time.monotonic() - since < 30:
        state = read_json(opener, router + "/metrics") if router else None
        replicas = [read_json(opener, url + "/routing_state") for url in backends]
        if state is not None and (state["policy"] != "most_free_kv" or state["backends"] != backends):
            raise RuntimeError("Router does not serve the requested most_free_kv replica pair")
        for i, r in enumerate(replicas):
            if (not r["healthy"] or r["device"] != i or r["attention_backend"] != args.attention_backend
                    or r.get("decode_execution") != args.decode_execution or r["block_size"] != 256):
                raise RuntimeError(f"Replica {i} differs from requested configuration: {r}")
        if ((state is None or (not state["queued"] and not any(state["active"]))) and
                all(r["snapshot_time"] >= since and not r["requests"] for r in replicas)):
            return {"router": state, "replicas": replicas}
        time.sleep(.15)
    raise TimeoutError("Router/replicas did not reach a fresh idle state")


def audit_requests(folder, plan=None, backends=None):
    received = Counter()
    errors = Counter()
    sequences = set()
    with (folder / "results.jsonl").open(encoding="utf8") as rows, (folder / "request_metrics.jsonl").open("w") as out:
        for line in rows:
            r = json.loads(line)
            idx, sequence = r.get("backend_index"), r.get("route_sequence")
            if plan is not None:
                ref = plan["rows"][r["index"]]
                check(ref[:-1] == [r["index"], r["workload_source_id"], r["prompt_tokens"],
                                   r["requested_output_tokens"], r["planned_arrival_s"]] and
                      idx == str(ref[-1]) and r["url"] == backends[ref[-1]] and sequence is None and
                      r["assignment_sha256"] == plan["assignment_sha256"], f"Direct replay mismatch at request {r['index']}")
            elif idx is not None and (idx not in ("0", "1") or sequence is None):
                raise ValueError(f"Invalid routing headers on request {r['index']}")
            if r["ok"] and idx is None:
                raise ValueError(f"Missing routing headers on successful request {r['index']}")
            if sequence is not None:
                if sequence in sequences:
                    raise ValueError(f"Duplicate route sequence: {sequence}")
                sequences.add(sequence)
            received[idx if idx is not None else "unknown"] += 1
            if not r["ok"]:
                errors[r["error"]] += 1
            ts = r["token_times_s"]
            metric = dict(index=r["index"], source_id=r["workload_source_id"], ok=r["ok"], error=r["error"],
                          backend_index=int(idx) if idx is not None else None,
                          route_sequence=int(sequence) if sequence is not None else None,
                          input_tokens=r["prompt_tokens"], received_tokens=len(ts), ttft_ms=ts[0]*1000 if ts else None,
                          itl_ms=[(b-a)*1000 for a, b in zip(ts, ts[1:])])
            out.write(json.dumps(metric) + "\n")
    if plan is not None:
        return dict(direct_assigned=[received[str(i)] for i in range(2)], assignment_sha256=plan["assignment_sha256"],
                    source_jsonl_sha256=plan["source_jsonl_sha256"], failure_reasons=dict(errors))
    return dict(assignments_with_client_headers=dict(received), failure_reasons=dict(errors))


def run_seed(args, seed, folder, source=None):
    folder.mkdir(parents=True)
    router = f"http://127.0.0.1:{args.port}" if source is None else None
    backends = [f"http://127.0.0.1:{args.port+i+1}" for i in range(2)]
    common = ["--model", str(args.model), "--max-model-len", "8192", "--max-num-seqs", "32",
              "--max-batched-tokens", str(MAX_BATCHED_TOKENS), "--gpu-memory-utilization", "0.8",
              "--request-timeout-s", "120", "--attention-backend", args.attention_backend,
              "--decode-execution", args.decode_execution]
    py = [sys.executable, "-u"]
    commands = {f"replica{i}": [*py, "baseline_server.py", *common, "--device", str(i), "--port", str(args.port+i+1)]
                for i in range(2)}
    if router:
        commands["router"] = [*py, "baseline_router.py", "--backends", ",".join(backends), "--policy", "most_free_kv",
                              "--port", str(args.port), "--timeout", "120"]
    servers = list(commands)
    commands["bench"] = [*py, "bench_pd.py", "--model", str(args.model), "--workload-file", str(args.workload),
                         "--urls", router or ",".join(backends), "--warmup-urls", ",".join(backends), "--requests", str(args.requests),
                         "--rate", str(args.rate), "--seed", str(seed), "--timeout", "120",
                         "--output", str(folder / "results.jsonl")]
    plan = None
    if source is not None:
        plan, old_commands, old_replicas = source
        for name in servers:
            check(engine_args(commands[name]) == engine_args(old_commands[name]), f"Source/current options differ for {name}")
        plan_file = folder / "frozen_assignments.json"
        save(plan_file, plan)
        commands["bench"].extend(["--assignment-plan", str(plan_file)])
    save(folder / "commands.json", commands)
    opener = build_opener(ProxyHandler({}))
    with ExitStack() as stack:
        processes = {}
        def launch(name):
            f = stack.enter_context((folder / f"{name}.log").open("w"))
            p = subprocess.Popen(commands[name], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            stack.callback(stop, p)
            processes[name] = p
            return p
        def check_live():
            for name in servers:
                if processes[name].poll() is not None:
                    raise RuntimeError(f"{name} exited; inspect {folder}/{name}.log")
        for name in servers:
            launch(name)
        end = time.monotonic() + 480
        while time.monotonic() < end:
            check_live()
            try:
                if all(read_json(opener, url + "/health").get("status") == "ok" for url in ([router] if router else backends)):
                    break
            except (OSError, ValueError):
                pass
            time.sleep(.5)
        else:
            raise TimeoutError(f"Services did not become ready; inspect {folder}")
        before = snapshot(opener, router, backends, args)
        if source is not None:
            check_replicas(old_replicas, before["replicas"])
        save(folder / "before_metrics.json", before)
        bench = launch("bench")
        while bench.poll() is None:
            check_live()
            time.sleep(.5)
        if bench.returncode:
            raise RuntimeError(f"Benchmark failed; inspect {folder}/bench.log")
        after = snapshot(opener, router, backends, args)
        save(folder / "after_metrics.json", after)
    result = describe_run(folder, args.requests, args.workload_sha256)
    result.update(audit_requests(folder, plan, backends))
    if router:
        result["router_assigned"] = [b-a for a, b in zip(before["router"]["assigned"], after["router"]["assigned"])]
        result["router_arrivals"] = after["router"]["arrivals"] - before["router"]["arrivals"]
        for i, assigned in enumerate(result["router_assigned"]):
            if result["assignments_with_client_headers"].get(str(i), 0) > assigned:
                raise ValueError(f"Client assignments exceed replica {i} router counter")
    save(folder / "by_length.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workload_args(parser)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen2.5-1.5B")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--rate", type=float, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    parser.add_argument("--port", "--base-port", type=int, default=18900, help="Router, replica0/1 use PORT, PORT+1/+2")
    parser.add_argument("--attention-backend", default="triton", help="Forwarded to both baseline servers")
    parser.add_argument("--decode-execution", choices=("eager", "graph"), default="eager")
    parser.add_argument("--replay-assignments", type=Path, metavar="ROUTED_RESULTS_JSONL",
                        help="Offline proxy-overhead control: freeze a completed most_free_kv run's destinations and contact both replicas directly; one seed per invocation")
    parser.add_argument("--output-dir", type=Path, help="New output directory")
    args = parser.parse_args()
    args.model = args.model.resolve()
    if sys.platform != "linux" or not args.model.is_dir():
        parser.error("Run on the Linux GPU host with the local model directory")
    if not (0 < args.port <= 65533 and args.rate > 0 and math.isfinite(args.rate)):
        parser.error("Invalid port or rate")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Require distinct seeds")
    check_replay_input(args, parser)
    source = None
    if args.replay_assignments:
        if len(args.seeds) != 1:
            parser.error("One routed JSONL corresponds to one seed; specify --seeds SOURCE_SEED")
        try:
            source = load_source(args.replay_assignments, args.workload, args.workload_sha256,
                                 args.requests, args.seeds[0], args.rate)
            source[0]["source_engine_sha256"] = check_engine_source(args.replay_assignments, ROOT)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
    policy = "frozen_direct" if source else "most_free_kv"
    check_ports(args.port, direct=bool(source))
    visible = os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1").split(",")[:2]
    if len(visible) != 2:
        parser.error("Two visible GPUs are required")
    gpu = ["nvidia-smi", "--id="+",".join(visible)]
    if subprocess.check_output([*gpu, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
        parser.error("Selected GPUs already have compute processes")
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        parent = ROOT / "artifacts/experiments/triton_xsum"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"replicas_r{args.rate:g}_", dir=parent))
    print(f"Results: {output}", flush=True)
    code = sorted([*ROOT.glob("*.py"), *ROOT.glob("pd/*.py"), Path(__file__).resolve(),
                   ROOT / "scripts/bench_prefill_policies.py", ROOT / "scripts/frozen_assignments.py"])
    save(output / "manifest.json", dict(kind="formal",rate=args.rate, requests=args.requests, seeds=args.seeds,
         policy=policy, offline_assignment_replay=({k:v for k,v in source[0].items() if k != "rows"} if source else None),
         decode_execution=args.decode_execution, attention_backend=args.attention_backend,
         short_max_tokens=SHORT_LIMIT, workload=str(args.workload), workload_sha256=args.workload_sha256,
         cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
         python=sys.version, code_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in code}))
    (output / "gpus.csv").write_bytes(subprocess.check_output([*gpu, "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv"]))
    with (output / "environment.freeze.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)

    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    runs = {policy: {}}
    for seed in args.seeds:
        print(f"Starting replicas seed={seed}", flush=True)
        result = run_seed(args, seed, output / f"seed{seed}/{policy}", source)
        runs[policy][seed] = result
        done = len(runs[policy])
        save(output / "comparison.json", dict(kind="formal", complete=done == len(args.seeds), completed_runs=done,
             by_seed=runs, by_policy=aggregate(runs), method="seed-level p99 (linear), then median; counts and success rate pooled across seeds"))
        print(f"Finished seed={seed}: {json.dumps(result['all'])} assigned={result.get('router_assigned', result.get('direct_assigned'))}", flush=True)


if __name__ == "__main__":
    main()
