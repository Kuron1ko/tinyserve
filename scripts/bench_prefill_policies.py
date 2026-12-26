"""Compare prefill policies on the frozen mixed XSum workload on two local GPUs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = ROOT / "artifacts/workloads/xsum_input_heavy_mixed_300.jsonl"
XSUM_SHA256 = "05777bbbb63bd6640ac4294f922e5b2fdd7eb95ca00f0a009b0f1ad4aaf15159"
DEFAULT_POLICIES = ("current", "fifo", "adaptive")
# The mixed scheduler keeps the single-request full-budget rule in fixed512.
POLICIES = {"current": ("mixed", 1024), "fifo": ("fifo", 1024),
            "adaptive": ("adaptive", 1024), "fixed512": ("mixed", 512),
            "fifo_slack": ("fifo_slack", 1024), "fifo_cost": ("fifo_cost", 1024),
            "fifo_wait_cost": ("fifo_wait_cost", 1024)}
SHORT_LIMIT = 512
MAX_BATCHED_TOKENS = 1024


def add_workload_args(parser):
    def parse_hash(value):
        if len(value) != 64 or any(c not in "0123456789abcdefABCDEF" for c in value):
            raise argparse.ArgumentTypeError("Expected a 64-digit SHA-256 hex digest")
        return value.lower()
    parser.add_argument("--workload", type=Path, default=WORKLOAD, help="Frozen pretokenized workload JSONL")
    parser.add_argument("--workload-sha256", type=parse_hash, default=XSUM_SHA256,
                        help="Expected SHA-256 of the exact workload JSONL bytes")


def checked_workload(path, expected_sha256):
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Workload hash mismatch for {path}: expected {expected_sha256}, found {actual}")
    return data


def check_replay_input(args, parser):
    args.workload = args.workload.expanduser().resolve()
    try:
        raw = checked_workload(args.workload, args.workload_sha256)
        meta = json.loads(args.workload.with_suffix(".meta.json").read_bytes())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if meta.get("data_sha256") != args.workload_sha256:
        parser.error("Workload metadata does not match the pinned JSONL SHA-256")
    count = sum(bool(line.strip()) for line in raw.splitlines())
    if not 0 < args.requests <= count:
        parser.error(f"Need between 1 and {count} requests for this workload")


def prefill_options(long_cap, attention_backend="triton"):
    return ["--devices", "0,1", "--transport", "nccl", "--attention-backend", attention_backend,
            "--block-size", "256", "--prefill-chunk-tokens", str(SHORT_LIMIT),
            "--max-batched-tokens", str(MAX_BATCHED_TOKENS), "--long-compute-chunk-tokens", str(long_cap),
            "--long-active-limit", "4", "--max-num-seqs", "32", "--max-model-len", "8192",
            "--reserve-timing", "admission", "--p-send-done-queue-size", "16",
            "--gpu-memory-utilization", "0.8", "--request-timeout-s", "120"]


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def group_metrics(rows):
    def p99(samples):
        if len(samples) < 2:
            return samples[0] if samples else None
        return statistics.quantiles(samples, n=100, method="inclusive")[-1]

    successes = [r for r in rows if r["ok"]]
    times = [r["token_times_s"] for r in successes]
    intervals = [1000 * (b-a) for ts in times for a, b in zip(ts, ts[1:])]
    return dict(requests=len(rows), succeeded=len(successes), failed=len(rows)-len(successes),
                success_rate=len(successes)/len(rows) if rows else None,
                ttft_p99_ms=p99([ts[0]*1000 for ts in times]), itl_p99_ms=p99(intervals),
                measured_intervals=len(intervals))


def describe_run(directory, count, workload_sha256=None):
    if workload_sha256 is not None:
        summary = json.loads((directory / "results.summary.json").read_bytes())
        if summary.get("workload", {}).get("data_sha256") != workload_sha256:
            raise ValueError(f"Benchmark replayed a different workload in {directory}")
    rows = [json.loads(s) for s in (directory / "results.jsonl").read_text().splitlines() if s.strip()]
    if len(rows) != count or [r["index"] for r in rows] != list(range(count)):
        raise ValueError(f"Incomplete or unordered benchmark output in {directory}")
    # Hash only the input identity, target, and planned arrival. Actual timing is measured.
    schedule = [[r["workload_source_id"], r["prompt_tokens"], r["requested_output_tokens"],
                 r["planned_arrival_s"]] for r in rows]
    return dict(arrivals_sha256=hashlib.sha256(json.dumps(schedule).encode()).hexdigest(),
                all=group_metrics(rows),
                short=group_metrics([r for r in rows if r["prompt_tokens"] <= SHORT_LIMIT]),
                long=group_metrics([r for r in rows if r["prompt_tokens"] > SHORT_LIMIT]))


def aggregate(runs):
    summary = {}
    for policy, seeds in runs.items():
        groups = {}
        for group in ("all", "short", "long"):
            values = [entry[group] for entry in seeds.values()]
            count = sum(v["requests"] for v in values)
            ok = sum(v["succeeded"] for v in values)
            metrics = dict(requests=count, succeeded=ok, failed=count-ok,
                           success_rate=ok/count if count else None)
            for key in ("ttft_p99_ms", "itl_p99_ms"):
                per_seed = [v[key] for v in values]
                metrics[key] = statistics.median(per_seed) if all(v is not None for v in per_seed) else None
            groups[group] = metrics
        summary[policy] = groups
    return summary


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=35)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    # A crashed supervisor can leave a spawned GPU worker alive in this session.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def idle_snapshot(opener, url, folder, filename, policy, decode_execution=None):
    # /metrics caches worker events. Their monotonic clocks share the runner's
    # Linux host, so require both workers to publish *after* the benchmark ends.
    since = time.monotonic()
    last = None
    while time.monotonic() - since < 30:
        with opener.open(url + "/metrics", timeout=3) as response:
            last = json.load(response)
        workers = last.get("workers", {})
        if (last.get("inflight_requests") == 0 and
            all(workers.get(role, {}).get("time", 0) >= since and workers[role].get("requests") == 0
                for role in ("P", "D"))):
            save(folder / filename, last)
            if workers["P"].get("prefill_policy") != policy:
                raise RuntimeError(f"Requested policy {policy} differs from live P metrics; see {folder}/{filename}")
            if decode_execution is not None:
                if workers["P"].get("decode_execution") != "eager" or workers["D"].get("decode_execution") != decode_execution:
                    raise RuntimeError(f"Live worker execution differs from requested decode mode; see {folder}/{filename}")
            return last
        time.sleep(.15)
    save(folder / filename, last)
    raise TimeoutError(f"No fresh idle P/D snapshot; see {folder}/{filename}")


def run_one(args, seed, policy, folder):
    folder.mkdir(parents=True)
    url = f"http://127.0.0.1:{args.port}"
    opener = build_opener(ProxyHandler({}))
    engine_policy, long_cap = POLICIES[policy]
    decode_execution = getattr(args, "decode_execution", "eager")
    with tempfile.TemporaryDirectory(prefix="tinyserve-policy-", dir="/tmp") as ipc, ExitStack() as stack:
        p_cmd = [sys.executable, "-u", "p_server.py", "--model", str(args.model),
                 "--port", str(args.port), "--ipc-dir", ipc, *prefill_options(long_cap, args.attention_backend),
                 "--prefill-policy", engine_policy]
        if engine_policy in ("fifo_cost", "fifo_wait_cost"):
            p_cmd.extend(["--prefill-cost-model", str(args.prefill_cost_model)])
            if engine_policy == "fifo_cost":
                p_cmd.extend(["--prefill-cost-max-extra-ms", str(args.prefill_cost_max_extra_ms)])
        if args.kv_page_copy != "layer":
            p_cmd.extend(["--kv-page-copy", args.kv_page_copy])
        if decode_execution != "eager":
            p_cmd.extend(["--decode-execution", decode_execution])
        if args.diagnostic:
            p_cmd.extend(["--profile-dir", str(folder), "--profile-trace-steps", "0",
                          "--profile-sample-every", "20"])
        commands = {"P": p_cmd, "D": [sys.executable, "-u", "d_server.py", "--ipc-dir", ipc],
                    "bench": [sys.executable, "-u", "bench_pd.py", "--model", str(args.model),
                              "--urls", url, "--warmup-urls", url, "--workload-file", str(args.workload),
                              "--requests", str(args.requests), "--rate", str(args.rate), "--seed", str(seed),
                              "--timeout", "120", "--output", str(folder / "results.jsonl")]}
        save(folder / "commands.json", commands)

        def start(name):
            log = stack.enter_context((folder / f"{name}.log").open("w"))
            process = subprocess.Popen(commands[name], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            stack.callback(stop, process)
            return process

        # Close in reverse order so P can notify D to release its worker.
        d, p = start("D"), start("P")
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            if p.poll() is not None or d.poll() is not None:
                raise RuntimeError(f"Startup failed; see {folder}/P.log and D.log")
            try:
                with opener.open(url + "/health", timeout=2) as response:
                    if json.load(response).get("status") == "ok":
                        break
            except (OSError, ValueError):
                pass
            time.sleep(.5)
        else:
            raise TimeoutError(f"Startup timed out; see {folder}/P.log and D.log")
        before = idle_snapshot(opener, url, folder, "before_metrics.json", engine_policy, decode_execution)
        bench = start("bench")
        while bench.poll() is None:
            if p.poll() is not None or d.poll() is not None:
                raise RuntimeError(f"Server exited during replay; see {folder}")
            time.sleep(.5)
        if bench.returncode:
            raise RuntimeError(f"Replay failed; see {folder}/bench.log")
        after = idle_snapshot(opener, url, folder, "after_metrics.json", engine_policy, decode_execution)
        replays = after["workers"]["D"]["decode_graph_replays"] - before["workers"]["D"]["decode_graph_replays"]
        if decode_execution == "graph" and not replays:
            raise RuntimeError("The graph benchmark completed without a D CUDA graph replay")
    if args.diagnostic:
        with (folder / "analyze_ttft.log").open("w") as log:
            subprocess.run([sys.executable, "analyze_ttft.py", str(folder)], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        report = json.loads((folder / "ttft_breakdown.json").read_text())
        if report["invalid_partitions"] or any(r["ok"] for r in report["missing_requests"]):
            raise RuntimeError(f"Incomplete TTFT diagnostics; see {folder}/ttft_breakdown.json")
    result = describe_run(folder, args.requests, args.workload_sha256)
    result.update(prefill_policy=engine_policy, long_compute_chunk_tokens=long_cap,
                  max_batched_tokens=MAX_BATCHED_TOKENS, decode_execution=decode_execution,
                  decode_graph_replays=replays)
    save(folder / "by_length.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workload_args(parser)
    parser.add_argument("--model", type=Path, default=ROOT / "models/Qwen2.5-1.5B")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--rate", type=float, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(DEFAULT_POLICIES),
                        help="Default: current fifo adaptive. fixed512 uses mixed with a 512-token long cap.")
    parser.add_argument("--prefill-cost-model", type=Path, help="Measured forward cost JSON for the cost-based FIFO modes")
    parser.add_argument("--prefill-cost-max-extra-ms", type=float, default=0.0,
                        help="Maximum estimated increase in head completion time (ms) for fifo_cost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--kv-page-copy", choices=("layer", "triton"), default="layer")
    parser.add_argument("--decode-execution", choices=("eager", "graph"), default="eager")
    parser.add_argument("--attention-backend", choices=("triton", "triton_split_decode"), default="triton")
    parser.add_argument("--output-dir", type=Path, help="New directory; defaults to a unique run directory")
    parser.add_argument("--diagnostic", action="store_true", help="Collect TTFT traces in a separate run")
    args = parser.parse_args()
    calibration = None
    if any(policy in ("fifo_cost", "fifo_wait_cost") for policy in args.policies):
        if not args.prefill_cost_model or not args.prefill_cost_model.is_file():
            parser.error("Cost-based FIFO policies require an existing --prefill-cost-model")
        if "fifo_cost" in args.policies and not math.isfinite(args.prefill_cost_max_extra_ms):
            parser.error("--prefill-cost-max-extra-ms must be finite")
        calibration = args.prefill_cost_model.read_bytes()
    args.model = args.model.resolve()
    if sys.platform != "linux" or not args.model.is_dir():
        parser.error("Run on the Linux GPU host and supply the local model directory")
    if not (math.isfinite(args.rate) and args.rate > 0 and 0 < args.port < 65536):
        parser.error("Require a positive finite rate and a valid port")
    if len(set(args.policies)) != len(args.policies) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Each seed and policy must appear only once")
    check_replay_input(args, parser)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", args.port))
        except OSError as exc:
            parser.error(f"Port {args.port} is unavailable: {exc}")
    visible = os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1").split(",")[:2]
    if len(visible) != 2:
        parser.error("The serving processes require two visible CUDA devices")
    gpu = ["nvidia-smi", "--id=" + ",".join(visible)]
    busy = subprocess.check_output([*gpu, "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if busy.strip():
        parser.error(f"Selected GPU(s) already have compute processes: {busy.strip()}")

    kind = "diagnostic" if args.diagnostic else "formal"
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        parent = ROOT / ("artifacts/diagnostics" if args.diagnostic else "artifacts/experiments/triton_xsum")
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"pd_policies_{kind}_r{args.rate:g}_", dir=parent))
    print(f"Results: {output}", flush=True)
    calibration_info = {}
    if calibration is not None:
        calibration_info = dict(prefill_cost_model_source=str(args.prefill_cost_model.resolve()),
                                prefill_cost_model_sha256=hashlib.sha256(calibration).hexdigest())
        if "fifo_cost" in args.policies:
            calibration_info["prefill_cost_max_extra_ms"] = args.prefill_cost_max_extra_ms
        args.prefill_cost_model = output / "prefill_cost_model.json"
        args.prefill_cost_model.write_bytes(calibration)
    code = sorted([*ROOT.glob("*.py"), *ROOT.glob("pd/*.py"), Path(__file__).resolve()])
    save(output / "manifest.json", dict(kind=kind, rate=args.rate, requests=args.requests, seeds=args.seeds,
         policies=args.policies, decode_execution=args.decode_execution, kv_page_copy=args.kv_page_copy,
         short_max_tokens=SHORT_LIMIT, workload=str(args.workload), workload_sha256=args.workload_sha256,
         cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], python=sys.version,
         code_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
         **calibration_info))
    (output / "gpus.csv").write_bytes(subprocess.check_output(
        [*gpu, "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv"]))
    with (output / "environment.freeze.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)

    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    runs = {}
    for i, seed in enumerate(args.seeds):
        offset = i % len(args.policies)
        order = args.policies[offset:] + args.policies[:offset]
        arrivals = None
        for policy in order:
            print(f"Starting {kind} seed={seed} policy={policy}", flush=True)
            result = run_one(args, seed, policy, output / f"seed{seed}" / policy)
            if arrivals is not None and arrivals != result["arrivals_sha256"]:
                raise ValueError(f"Arrival/input mismatch across policies at seed {seed}")
            arrivals = result["arrivals_sha256"]
            runs.setdefault(policy, {})[seed] = result
            finished = sum(len(entries) for entries in runs.values())
            save(output / "comparison.json", dict(kind=kind, completed_runs=finished,
                 complete=finished == len(args.policies)*len(args.seeds), by_seed=runs, by_policy=aggregate(runs),
                 method="seed-level p99 (linear), then median; counts and success rate pooled across seeds"))
            print(f"Finished seed={seed} policy={policy}: {json.dumps(result['all'])}", flush=True)


if __name__ == "__main__":
    main()
