"""Start, warm and tear down a dedicated 1P1D pair for one frozen matrix."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from urllib.parse import urlsplit

import httpx
from run_v2_matrix import jobs, next_attempt, read, run


@contextmanager
def server(config, devices, variant, logdir):
    """Only terminate the child started here. A failed bind must not reset another server."""
    url = urlsplit(config["url"])
    if url.hostname != "127.0.0.1" or not url.port or url.scheme != "http":
        raise ValueError("A dedicated http://127.0.0.1:PORT endpoint is required")
    import socket
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((url.hostname, url.port))
    logdir.mkdir(parents=True, exist_ok=False)
    trace = logdir / "events.jsonl"
    cmd = [sys.executable, "-u", "pd_server.py", "--devices", "0,1", "--port", str(url.port),
           "--model", config["model"], "--variant", variant, "--transport", "nccl",
           "--attention-backend", "triton", "--kv-page-copy", "triton",
           "--prefill-chunk-tokens", "512", "--max-batched-tokens", "1024",
           "--max-num-seqs", "16", "--max-model-len", "16384", "--reserve-timing", "admission",
           "--trace", str(trace)]
    if variant != "V1":
        cmd += ["--experiment-reset", "1"]
    (logdir/"command.json").write_text(json.dumps(dict(command=cmd, devices=devices)))
    with (logdir / "server.log").open("w") as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices, OMP_NUM_THREADS="1"))
        try:
            with httpx.Client(base_url=config["url"], timeout=120, trust_env=False) as client:
                for _ in range(360):
                    if child.poll() is not None:
                        raise RuntimeError(f"Failed startup, see {logdir}/server.log")
                    try:
                        if client.get("/health", timeout=2).is_success:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError("Startup timed out")
                for size in (1024, 513):
                    result = client.post("/v1/completions", json=dict(prompt=[928]*size, temperature=0.,
                        ignore_eos=True, max_tokens=8)).raise_for_status().json()
                    if result["usage"]["completion_tokens"] != 8:
                        raise ValueError("Incomplete warmup")
                time.sleep(.5)
            yield trace
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--devices", default="0,1", help="Physical GPU indices")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    schedule = list(jobs(config))
    versions = {job["variant"] for job in schedule}
    if "V1" in versions and versions != {"V1"}:
        raise ValueError("V1 must use its own series")
    if (args.root / "matrix.json").exists() and (
            not args.resume or read(args.root / "matrix.json") != config):
        raise ValueError("Choose a new root or resume the exact same series")
    v1 = versions == {"V1"}
    resume = args.resume
    for _ in range(len(schedule) if v1 else 1):
        if resume and all(next_attempt(args.root / j["suite"] / f"s{j['seed']}" /
                                       j["variant"], True)[1] for j in schedule):
            break
        directory = args.root / "servers" / str(time.time_ns())
        with server(config, args.devices, "V1" if v1 else "B0", directory) as trace:
            run(config, args.root, trace=trace, resume=resume)
        resume = True


if __name__ == "__main__":
    main()
