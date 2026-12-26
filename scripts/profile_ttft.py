"""Start isolated P/D launchers, replay a workload, collect and archive TTFT diagnostics.

Run on the GPU host with its venv Python. Only processes started by this script
are stopped. This is a diagnostic run, not a performance benchmark.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request


def stop(process, timeout=45):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload-file", required=True, help="Pretokenized JSONL with a matching .meta.json file")
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--transport", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trace-role", choices=("P", "D", "both"), default="both")
    parser.add_argument("--trace-steps", type=int, default=6, help="0: phases only; no heavy CPU/CUDA profiler")
    parser.add_argument("--trace-after-s", type=float, default=5)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.8)
    parser.add_argument("--output-dir", type=Path, help="Must not exist; otherwise create a unique diagnostics directory")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Run on Linux/WSL in the serving venv")
    if args.requests < 1 or args.rate <= 0 or args.trace_steps < 0 or args.trace_after_s < 0:
        parser.error("Invalid request/rate/profiling settings")
    root = Path(__file__).resolve().parents[1]
    workload = Path(args.workload_file).resolve()
    if not workload.is_file():
        parser.error(f"Workload not found: {workload}")
    # Fail before launching anything if an existing service occupies this port.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", args.port))
        except OSError:
            parser.error(f"Port {args.port} is in use; stop the previous P service first or select --port")
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        parent = root / "artifacts/diagnostics"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"ttft_r{args.rate:g}_n{args.requests}_", dir=parent))
    print(f"Diagnostic directory: {output}", flush=True)
    print("This script starts P, D, client and GPU monitor; no separate terminals are needed.", flush=True)
    model = str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model
    url = f"http://127.0.0.1:{args.port}"
    status, processes, logs = {"ok": False, "started_utc": datetime.now(timezone.utc).isoformat()}, {}, []
    code = [*root.glob("*.py"), *root.glob("pd/*.py"), *root.glob("scripts/*.py")]
    (output / "code.sha256").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}\n" for p in sorted(code)), encoding="utf-8")
    (output / "workload.json").write_text(json.dumps({"path": str(workload),
        "sha256": hashlib.sha256(workload.read_bytes()).hexdigest()}, indent=2), encoding="utf-8")
    meta = workload.with_suffix(".meta.json")
    if meta.exists():
        shutil.copyfile(meta, output / "workload.meta.json")
    with (output / "environment.txt").open("w") as env:
        env.write(f"Python: {sys.executable}\n{sys.version}\n")
        env.flush()
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=env, stderr=subprocess.STDOUT, check=False)
    def launch(name, cmd):
        handle = (output / f"{name}.log").open("w")
        logs.append(handle)
        process = subprocess.Popen(cmd, cwd=root, stdout=handle, stderr=subprocess.STDOUT)
        processes[name] = process
        return process
    error = None
    with tempfile.TemporaryDirectory(prefix="tinyserve-ttft-") as ipc:
        p_cmd = [sys.executable, "-u", "p_server.py", "--model", model,
                 "--devices", args.devices, "--transport", args.transport, "--attention-backend", "triton",
                 "--port", str(args.port), "--ipc-dir", ipc, "--profile-dir", str(output),
                 "--profile-sample-every", "1", "--profile-trace-steps", str(args.trace_steps),
                 "--profile-trace-after-s", str(args.trace_after_s), "--profile-trace-role", args.trace_role,
                 "--gpu-memory-utilization", str(args.gpu_memory_utilization)]
        d_cmd = [sys.executable, "-u", "d_server.py", "--ipc-dir", ipc]
        bench_cmd = [sys.executable, "-u", "bench_pd.py", "--model", model, "--urls", url,
                     "--warmup-urls", url, "--workload-file", str(workload), "--requests", str(args.requests),
                     "--rate", str(args.rate), "--seed", str(args.seed), "--output", str(output / "results.jsonl")]
        (output / "commands.json").write_text(json.dumps(dict(P=p_cmd, D=d_cmd, bench=bench_cmd), indent=2), encoding="utf-8")
        try:
            p, d = launch("P", p_cmd), launch("D", d_cmd)
            if shutil.which("nvidia-smi"):
                launch("gpu", ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
                               "--format=csv", "-lms", "500"])
            deadline = time.monotonic() + 360
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while time.monotonic() < deadline:
                if p.poll() is not None or d.poll() is not None:
                    raise RuntimeError("P/D exited during startup; inspect P.log and D.log")
                try:
                    with opener.open(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Startup timed out; inspect P.log and D.log")
            print("P/D ready. Replaying workload; progress every 10 seconds.", flush=True)
            bench = launch("bench", bench_cmd)
            next_update = 0
            started = time.monotonic()
            while bench.poll() is None:
                if p.poll() is not None or d.poll() is not None:
                    raise RuntimeError("P/D exited during replay")
                now = time.monotonic()
                if now >= next_update:
                    try:
                        with opener.open(url + "/metrics", timeout=2) as response:
                            m = json.load(response)
                        counts = {r: {k: v for k, v in w.items() if k in
                            ("requests", "short", "active_long", "waiting_long", "paused", "pending_kv_bytes",
                             "decoding", "wait_reserve", "wait_expand", "forward_inflight", "pending_imports", "retiring")}
                                  for r, w in m.get("workers", {}).items()}
                        print(f"{now-started:.0f}s inflight={m.get('inflight_requests')} {json.dumps(counts)}", flush=True)
                    except (OSError, ValueError) as exc:
                        print(f"Metrics unavailable: {exc}", flush=True)
                    next_update = now + 10
                time.sleep(.5)
            if bench.returncode:
                raise RuntimeError(f"bench exited {bench.returncode}; inspect bench.log")
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            stop(processes.get("bench"))
            stop(processes.get("P"))
            d = processes.get("D")
            if d is not None and d.poll() is None:
                try:
                    d.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    stop(d)
            stop(processes.get("gpu"), timeout=5)
            for handle in logs:
                handle.close()
    status["exit_codes"] = {k: p.returncode for k, p in processes.items()}
    if error is None:
        try:
            for script, filename, more in (
                ("analyze_pd_profile.py", "forward_report.json", ["--after-s", "0"]),
                ("analyze_ttft.py", "ttft_breakdown.json", [])):
                with (output / (script.removesuffix('.py') + '.log')).open("w") as log:
                    subprocess.run([sys.executable, script, str(output), "--output", str(output / filename), *more],
                                   cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            report = json.loads((output / "ttft_breakdown.json").read_text())
            if report["invalid_partitions"] or any(r["ok"] for r in report["missing_requests"]):
                raise RuntimeError("Incomplete or inconsistent TTFT records; inspect ttft_breakdown.json")
            status.update(ok=True, requests=report["requests"], failed=report["failed"],
                          matched=report["matched_requests"], missing=len(report["missing_requests"]),
                          invalid_partitions=report["invalid_partitions"])
            expected = ("P", "D") if args.trace_role == "both" else (args.trace_role,)
            status["missing_timelines"] = [r for r in expected if args.trace_steps and
                                            not (output / f"{r}.timeline.json").exists()]
            if status["missing_timelines"]:
                print("Profiler delay was not reached for: " + str(status["missing_timelines"]), flush=True)
            print((output / "analyze_ttft.log").read_text(), flush=True)
        except BaseException as exc:
            error = f"Analysis failed: {type(exc).__name__}: {exc}"
    status["error"] = error
    (output / "run_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    package = output.with_name(output.name + ".tar.gz")
    with tarfile.open(package, "x:gz") as archive:
        archive.add(output, arcname=output.name)
    print(f"Download this archive: {package}", flush=True)
    if error:
        raise SystemExit(error)


if __name__ == "__main__":
    main()
