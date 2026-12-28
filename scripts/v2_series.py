"""Run one 1P1D matrix with top-level decode_execution ("eager" or "graph")."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from urllib.parse import urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.config import KERNEL_FLAGS
from scripts.run_v2_matrix import (check_launch_settings, jobs, location, matrix_fused_kernels,
                                   matrix_history_pages, matrix_overlap, matrix_page_copy, matrix_resume_bytes,
                                   matrix_send_queue, next_attempt, read, run)


def decode_mode(config):
    # The runner captures CUDA graphs at startup. /v2/reset only changes policy.
    suites = config.get("suites", [])
    matrix_send_queue(config)
    diagnostic = config.get("audit_send_done", False)
    choices = config.get("audit_prefill_choices", False)
    if type(choices) is not bool or (choices and (
            diagnostic or config.get("audit_lru_selection") or not suites or
            any(set(s["variants"]) != {"C", "D"} for s in suites))):
        raise ValueError("audit_prefill_choices requires an isolated C/D diagnostic")
    if (type(diagnostic) is not bool or (diagnostic and (config.get("audit_lru_selection")
            or any("V1" in s.get("variants", ()) for s in suites)))):
        raise ValueError("audit_send_done requires a standalone V2 diagnostic run")
    batch = config.get("cache_event_batch", 1)
    if (type(batch) is not int or batch < 1 or "cache_event_batch" in config.get("settings", {})
            or any("cache_event_batch" in s or "cache_event_batch" in s.get("settings", {})
                   or (batch > 1 and "V1" in s.get("variants", ())) for s in suites)):
        raise ValueError("cache_event_batch must be a positive top-level V2 launch setting")
    if ("attention_backend" in config.get("settings", {})
            or any("attention_backend" in s or "attention_backend" in s.get("settings", {}) for s in suites)
            or config.get("attention_backend", "triton") not in ("triton", "triton_split_decode")):
        raise ValueError("Set attention_backend to triton or triton_split_decode at matrix top level")
    if ("decode_execution" in config.get("settings", {})
            or any("decode_execution" in s or "decode_execution" in s.get("settings", {}) for s in suites)):
        raise ValueError("Set decode_execution only at matrix top level, outside suites and reset settings")
    matrix_fused_kernels(config)
    matrix_resume_bytes(config)
    matrix_page_copy(config)
    mode = config.get("decode_execution", "eager")
    if mode not in ("eager", "graph"):
        raise ValueError("decode_execution must be eager or graph")
    if matrix_overlap(config) and mode != "graph":
        raise ValueError("overlap_schedule requires top-level decode_execution=graph")
    matrix_history_pages(config)
    return mode


def verify_warmup(client, mode, logdir, overlap=False, history_pages=1):
    # Workers publish metrics periodically. A captured but unused graph is a
    # different experiment, even when the command and reset config say graph.
    for _ in range(10):
        metrics = client.get("/metrics").raise_for_status().json()
        workers = metrics["workers"]
        p, d = workers.get("P", {}), workers.get("D", {})
        if (p.get("decode_execution") == "eager" and d.get("decode_execution") == mode
                and metrics.get("overlap_schedule", 0) == int(overlap)
                and metrics.get("history_batch_pages", 1) == history_pages
                and (mode == "eager" or d.get("decode_graph_replays", 0) > 0)):
            break
        time.sleep(.25)
    else:
        raise RuntimeError(f"Expected P=eager and D={mode} after warmup, "
                           f"overlap_schedule={int(overlap)}, history_batch_pages={history_pages}, got {metrics}")
    (logdir / "warmup_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


@contextmanager
def server(config, devices, variant, logdir):
    """Only terminate the child started here. A failed bind must not reset another server."""
    mode = decode_mode(config)
    overlap = matrix_overlap(config)
    history_pages = matrix_history_pages(config)
    import httpx
    url = urlsplit(config["url"])
    if url.hostname != "127.0.0.1" or not url.port or url.scheme != "http":
        raise ValueError("A dedicated http://127.0.0.1:PORT endpoint is required")
    import socket
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((url.hostname, url.port))
    logdir.mkdir(parents=True, exist_ok=False)
    trace = logdir / "events.jsonl"
    entry = "scripts/check_v2_lru.py" if config.get("audit_lru_selection") else "pd_server.py"
    if config.get("audit_send_done"):
        entry = "scripts/check_v2_send_done.py"
    if config.get("audit_prefill_choices"):
        entry = "scripts/check_v2_prefill_choices.py"
    cmd = [sys.executable, "-u", entry, "--devices", "0,1", "--host", url.hostname, "--port", str(url.port),
           "--model", config["model"], "--variant", variant, "--transport", "nccl",
           "--attention-backend", config.get("attention_backend", "triton"),
           "--kv-page-copy", matrix_page_copy(config), "--decode-execution", mode,
           "--prefill-chunk-tokens", "512", "--max-batched-tokens", "1024",
           "--max-num-seqs", "16", "--max-model-len", "16384", "--reserve-timing", "admission",
           "--trace", str(trace)]
    if "resume_kv_bytes" in config:
        cmd += ["--resume-kv-bytes", str(config["resume_kv_bytes"])]
    if "p_send_done_queue_size" in config:
        cmd += ["--p-send-done-queue-size", str(matrix_send_queue(config))]
    if "p_send_done_batch" in config:
        cmd += ["--p-send-done-batch", str(config["p_send_done_batch"])]
    if variant != "V1":
        cmd += ["--experiment-reset", "1", "--cache-event-batch", str(config.get("cache_event_batch", 1))]
        for name in KERNEL_FLAGS:
            if config.get(name):
                cmd += ["--" + name.replace("_", "-"), "1"]
        if overlap:
            cmd += ["--overlap-schedule", "1"]
        if history_pages > 1:
            cmd += ["--history-batch-pages", str(history_pages)]
    (logdir/"command.json").write_text(json.dumps(dict(command=cmd, devices=devices, decode_execution=mode)))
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
                verify_warmup(client, mode, logdir, overlap, history_pages)
            yield trace
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--devices", default="0,1", help="Physical GPU indices")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    config = read(args.config)
    decode_mode(config)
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
        if resume:
            for job in schedule:
                folder, done = next_attempt(location(args.root, job), True)
                if not done:
                    break
                check_launch_settings(config, read(folder / "reset.json")["config"], job["reset"])
            else:
                return
        directory = args.root / "servers" / str(time.time_ns())
        with server(config, args.devices, "V1" if v1 else "B0", directory) as trace:
            run(config, args.root, trace=trace, resume=resume)
        resume = True


if __name__ == "__main__":
    main()
