"""Run paired agentic suites against one already warmed, reset-enabled PD service."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import digest, encode
from pd.config import KERNEL_FLAGS, PDConfig


CHUNK_RECHECK = "prefill_chunk_recheck"


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(encode(obj) + b"\n")
    temporary.replace(path)


def matrix_overlap(config):
    """Whether any suite needs the overlap path prepared at launch."""
    suites = config.get("suites", [])
    if "overlap_schedule" in config or any("overlap_schedule" in s for s in suites):
        raise ValueError("Put overlap_schedule under settings or suite.settings")
    default = config.get("settings", {}).get("overlap_schedule", 0)
    flags = [s.get("settings", {}).get("overlap_schedule", default) for s in suites]
    if any(type(flag) is not int or flag not in (0, 1) for flag in [default, *flags]):
        raise ValueError("overlap_schedule must be 0 or 1")
    if any(flag and "V1" in s.get("variants", ()) for flag, s in zip(flags, suites)):
        raise ValueError("overlap_schedule requires V2 and cannot run on V1")
    enabled = any(flags) if suites else bool(default)
    # Standalone matrix runs can target a pre-existing graph server whose
    # execution mode is validated by the reset endpoint.
    if enabled and (("decode_execution" in config and config["decode_execution"] != "graph")
                    or config.get("attention_backend") == "torch"):
        raise ValueError("overlap_schedule requires graph decode and graph-compatible attention")
    return enabled


def matrix_history_pages(config):
    """Validate the per-suite transfer limit and warm up the largest requested group."""
    suites = config.get("suites", [])
    key = "history_batch_pages"
    if key in config or any(key in s for s in suites):
        raise ValueError("Put history_batch_pages under settings or suite.settings")
    default = config.get("settings", {}).get(key, 1)
    sizes = [s.get("settings", {}).get(key, default) for s in suites]
    if any(type(n) is not int or n < 1 for n in [default, *sizes]):
        raise ValueError("history_batch_pages must be a positive integer")
    if any(n > 1 and "V1" in s.get("variants", ()) for n, s in zip(sizes, suites)):
        raise ValueError("history_batch_pages > 1 requires V2 and cannot run on V1")
    return max(sizes, default=default)


def matrix_fused_kernels(config):
    """Validate launch-only kernels before any suite can reuse a warm graph."""
    suites = config.get("suites", [])
    flags = {name: config.get(name, 0) for name in KERNEL_FLAGS}
    for name, value in flags.items():
        if (type(value) is not int or value not in (0, 1) or name in config.get("settings", {})
                or any(name in s or name in s.get("settings", {}) for s in suites)):
            raise ValueError(f"Set {name}=0/1 at top level before graph capture")
        if value and (config.get("attention_backend") == "torch" or
                      any("V1" in s.get("variants", ()) for s in suites)):
            raise ValueError(f"{name} requires a V2 CUDA series")
    if flags["history_scatter4"]:
        default = config.get("settings", {}).get("history_batch_pages", 1)
        if (matrix_history_pages(config) != 4 or matrix_page_copy(config) not in ("triton", "triton_cached")
                or any(s.get("settings", {}).get("history_batch_pages", default) != 4 for s in suites)):
            raise ValueError("history_scatter4 requires four-page history batches and Triton page copies")
    if flags["prefill_tiles"] and config.get("attention_backend", "triton") not in ("triton", "triton_split_decode"):
        raise ValueError("prefill_tiles requires Triton paged attention")
    if flags["prefill_history_mask"] and not flags["prefill_tiles"]:
        raise ValueError("prefill_history_mask requires prefill_tiles")
    if flags["decode_tiles"] and config.get("attention_backend") != "triton_split_decode":
        raise ValueError("decode_tiles requires triton_split_decode")
    if flags["decode_qkv"] and (config.get("decode_execution") != "graph" or
                                config.get("attention_backend") != "triton_split_decode" or not flags["fused_rope"]):
        raise ValueError("decode_qkv requires graph decode, triton_split_decode and fused_rope")
    return flags


def check_fused_kernels(config, effective):
    # Archives from before each switch was added used the original kernel.
    for name, expected in matrix_fused_kernels(config).items():
        actual = effective.get(name, 0)
        if type(actual) is not int or actual != expected:
            raise ValueError(f"Server {name} differs from matrix. Restart with the requested kernel.")


def matrix_resume_bytes(config):
    """The resume threshold belongs to the service, never to a reset."""
    key = "resume_kv_bytes"
    suites = config.get("suites", [])
    for name in (key, "pending_kv_bytes"):
        if (name in config.get("settings", {})
                or any(name in s or name in s.get("settings", {}) for s in suites)):
            raise ValueError(f"{name} cannot be set per suite or reset")
    if "pending_kv_bytes" in config:
        raise ValueError("pending_kv_bytes is fixed at 256 MiB")
    value = config.get(key, PDConfig.resume_kv_bytes)
    if type(value) is not int or not 0 <= value < PDConfig.pending_kv_bytes:
        raise ValueError("Set integer 0 <= resume_kv_bytes < 256 MiB at matrix top level")
    return value


def matrix_send_queue(config):
    """P send completions carry metadata only. The D payload queue stays fixed."""
    key = "p_send_done_queue_size"
    value = config.get(key, PDConfig.p_send_done_queue_size)
    suites = config.get("suites", ())
    for field in (key, "p_send_done_batch"):
        if (field in config.get("settings", {}) or
                any(field in s or field in s.get("settings", {}) for s in suites)):
            raise ValueError(f"Set {field} at matrix top level")
    if type(value) is not int or value < 1:
        raise ValueError(f"Set positive integer {key} at matrix top level")
    batch = config.get("p_send_done_batch", 2)
    if (type(batch) is not int or batch not in (2, 32) or batch == 32 and
            (value < batch or any("V1" in s.get("variants", ()) for s in suites))):
        raise ValueError("Expected p_send_done_batch=2, or 32 for a V2 queue with at least 32 slots")
    return value


def matrix_page_copy(config):
    """Keep a single launch path through prewarm, measurement and resume."""
    suites = config.get("suites", ())
    key = "kv_page_copy"
    mode = config.get(key, "triton")
    if (mode not in ("triton", "triton_cached") or key in config.get("settings", {})
            or any(key in s or key in s.get("settings", {}) for s in suites)):
        raise ValueError("Set kv_page_copy=triton or triton_cached at matrix top level")
    if mode == "triton_cached" and any("V1" in s.get("variants", ()) for s in suites):
        raise ValueError("triton_cached requires a V2 series")
    return mode


def check_launch_settings(config, effective, reset=None):
    check_fused_kernels(config, effective)
    size = matrix_send_queue(config)
    actual = effective.get("p_send_done_queue_size", None if "p_send_done_queue_size" in config else 2)
    if type(actual) is not int or actual != size:
        raise ValueError("Server p_send_done_queue_size differs from matrix")
    batch = effective.get("p_send_done_batch", None if "p_send_done_batch" in config else 2)
    if type(batch) is not int or batch != config.get("p_send_done_batch", 2):
        raise ValueError("Server p_send_done_batch differs from matrix")
    # Older servers omit these resettable options. Never accept an enabled
    # state in a control, including A in a recheck-enabled matrix.
    if reset is not None:
        for key in ("reuse_staged_prefix", CHUNK_RECHECK):
            actual = effective.get(key, 0)
            if type(actual) is not int or actual != reset.get(key, 0):
                raise ValueError(f"Server {key} differs from the requested reset")
    if "kv_page_copy" in config and matrix_page_copy(config) != effective.get("kv_page_copy"):
        raise ValueError("Server kv_page_copy differs from matrix. Restart with the selected mode.")
    # Earlier matrices may target an independently launched service.
    if "resume_kv_bytes" in config:
        expected = {"resume_kv_bytes": matrix_resume_bytes(config),
                    "pending_kv_bytes": PDConfig.pending_kv_bytes}
        for key, value in expected.items():
            if type(effective.get(key)) is not int or effective[key] != value:
                raise ValueError(f"Server {key} differs from matrix. Restart with {key}={value}.")


def matrix_fused_rope(config):
    return matrix_fused_kernels(config)["fused_rope"]


def check_fused_rope(config, effective):
    # Compatibility for callers that only compare the RoPE switch.
    check_fused_kernels({"fused_rope": config.get("fused_rope", 0)},
                        {"fused_rope": effective.get("fused_rope", 0)})


def shared_settings(config, signatures, group):
    """For cross-version audits compare the reset flag among layered versions only."""
    settings = {k: v for k, v in config.items() if k != "variant"}
    enabled = settings.pop(CHUNK_RECHECK, 0)
    if config["variant"] == "A":
        if enabled:
            raise ValueError(f"A must always disable {CHUNK_RECHECK}")
    elif signatures.setdefault((CHUNK_RECHECK, group), enabled) != enabled:
        raise ValueError(f"Changed {CHUNK_RECHECK} across layered versions")
    return settings


def jobs(config):
    matrix_fused_kernels(config)
    matrix_resume_bytes(config)
    matrix_send_queue(config)
    matrix_page_copy(config)
    seen = set()
    overlap = matrix_overlap(config)
    history_pages = matrix_history_pages(config)
    for key in ("reuse_staged_prefix", CHUNK_RECHECK):
        for options in (config, *config["suites"]):
            if key in options:
                raise ValueError(f"Put {key} under settings or suite.settings")
            flag = options.get("settings", {}).get(key, 0)
            if type(flag) is not int or flag not in (0, 1):
                raise ValueError(f"{key} must be 0 or 1")
    for suite in config["suites"]:
        name = suite["name"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name in seen:
            raise ValueError(f"Unsafe or duplicate suite name: {name}")
        seen.add(name)
        variants = suite["variants"]
        seeds = suite.get("seeds", [0])
        if (not variants or not seeds or len(set(variants)) != len(variants)
                or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds)
                or set(variants) - {"V1", "A", "B0", "B", "C1", "C", "D"}):
            raise ValueError(f"Invalid variants or seeds in {name}")
        if suite.get("write_slo") and (variants != ["B0"] or len(seeds) != 1):
            raise ValueError("Fit one B0 calibration run per SLO file")
        settings = {**config.get("settings", {}), **suite.get("settings", {})}
        # Reset inherits launch defaults. Do not let a warmup with overlap
        # enabled turn it on in a paired suite that omitted the flag.
        if overlap and "V1" not in variants:
            settings.setdefault("overlap_schedule", 0)
        if history_pages > 1 and "V1" not in variants:
            settings.setdefault("history_batch_pages", 1)
        if "V1" in variants and (variants != ["V1"] or settings
                                 or not suite.get("first_turn_only", True)):
            raise ValueError("V1 requires a separate first-turn run with no reset settings")
        if "variant" in settings:
            raise ValueError("Set variants in the suite's variants list")
        for position, seed in enumerate(seeds):
            start = position % len(variants)
            for variant in variants[start:] + variants[:start]:
                reset = {"variant": variant, **settings}
                if variant == "A" and CHUNK_RECHECK in settings:
                    reset[CHUNK_RECHECK] = 0
                yield dict(suite=name, seed=seed, variant=variant, reset=reset, options=suite)
    if not seen:
        raise ValueError("Expected one or more suites")


def client_args(config, job, output):
    import bench_agentic

    suite = job["options"]
    params = {**config, **suite}
    args = ["--model", config["model"], "--url", config["url"],
            "--workload-file", params["workload_file"], "--seed", str(job["seed"]),
            "--output", str(output), "--no-warmup"]
    for key in ("timeout", "sessions", "roots_file", "rate", "wait_scale", "arrival_scale", "short_max_tokens",
                "fixed_arrivals"):
        if params.get(key) is not None:
            args += ["--" + key.replace("_", "-"), str(params[key])]
    if suite.get("write_slo"):
        args += ["--write-slo", suite["write_slo"]]
    elif params.get("slo_file"):
        args += ["--slo-file", params["slo_file"]]
    first_only = job["variant"] == "V1" or params.get("first_turn_only")
    if first_only:
        args += ["--first-turn-only"]
    if params.get("save_token_ids") or first_only:
        args += ["--save-token-ids"]
    bench_agentic.parse_args(args)  # fail before reset or starting earlier suites
    return args


def location(root, job):
    return root / job["suite"] / f"s{job['seed']}" / job["variant"]


def next_attempt(folder, resume):
    attempts = sorted(folder.glob("attempt_*"))
    if attempts and not resume:
        raise FileExistsError(f"Existing runs in {folder}, use --resume")
    for attempt in reversed(attempts):
        run = attempt / "run.json"
        if run.exists() and read(run)["status"] == "ok":
            return attempt, True
    index = 1 + max([0] + [int(path.name.split("_")[-1]) for path in attempts])
    return folder / f"attempt_{index:03d}", False


def idle(metrics, variant=None):
    workers = metrics.get("workers", {})
    return (metrics.get("inflight_requests") == 0
            and all(workers.get(role, {}).get("requests") == 0 for role in ("P", "D"))
            and (variant is None or metrics.get("variant") == variant))


def await_idle(client, timeout, variant=None):
    deadline = time.monotonic() + timeout
    while True:
        metrics = client.get("/metrics").raise_for_status().json()
        if idle(metrics, variant):
            return metrics
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Worker drain timed out: {metrics}")
        time.sleep(.1)


def copy_trace(source, start, stop, destination, config, when):
    if (start.st_dev, start.st_ino) != (stop.st_dev, stop.st_ino) or stop.st_size < start.st_size:
        raise RuntimeError("Trace was rotated or truncated during replay")
    size = stop.st_size - start.st_size
    with source.open("rb") as src, destination.open("xb") as dst:
        dst.write(encode({"kind": "config", "config": config, "time": when}) + b"\n")
        src.seek(start.st_size)
        remaining = size
        while remaining:
            chunk = src.read(min(remaining, 1024**2))
            if not chunk:
                raise RuntimeError("Short server trace")
            dst.write(chunk)
            remaining -= len(chunk)
        if not size or not chunk.endswith(b"\n"):
            raise RuntimeError("No complete trace interval, verify --trace matches the server")


def check_run(folder, job, align):
    report = read(folder / "results.summary.json")
    path = folder / "results.jsonl"
    plan = read(folder / "results.plan.json")
    ids = set()
    count = 0
    with path.open("rb") as stream:
        for count, line in enumerate(stream, 1):
            entry = json.loads(line)
            ids.add((entry["client_id"], entry["input_sha256"], entry["requested_output_tokens"]))
    expected = {(e["client_id"], e["input_sha256"], e["requested_output_tokens"]) for e in plan["entries"]}
    if (not report["plan_complete"] or ids != expected or len(ids) != report["requests"]
            or count != len(ids) or len(plan["entries"]) != count
            or not (folder / "events.jsonl").is_file()
            or digest(encode([plan["header"], plan["entries"]])) != report["plan_sha256"]):
        raise ValueError(f"Incomplete or changed replay in {folder}")
    suite = job["suite"]
    for key, signature in (
        ((suite,), [report["workload"]["data_sha256"], digest(encode(sorted(ids))), report["slo"]]),
        ((suite, job["seed"]), report["plan_sha256"]),
    ):
        if align.setdefault(key, signature) != signature:
            raise ValueError(f"Paired workload or arrival plan changed in {folder}")
    return report


def prepare_service(client, job, trace, timeout):
    state = await_idle(client, timeout)
    if job["variant"] == "V1":
        health = client.get("/health").raise_for_status().json()
        if state.get("variant") != "V1" or health.get("status") != "ok":
            raise RuntimeError("Start a healthy, fresh V1 service for this regression run")
        config = None
        with trace.open("rb") as stream:
            for line in stream:
                if b'"config"' in line:
                    item = json.loads(line)
                    if item.get("kind") == "config":
                        config = item["config"]
        if not config or config.get("variant") != "V1":
            raise RuntimeError("Trace does not belong to the current V1 service")
        return {"status": "ok", "config": config, "reset": False}
    response = client.post("/v2/reset", json=job["reset"])
    if not response.is_success:
        raise RuntimeError(f"Reset failed: HTTP {response.status_code} {response.text[:1024]}")
    return response.json()


def run_one(client, config, job, folder, tokenizer, trace, align):
    import bench_agentic

    folder.mkdir(parents=True)
    args = client_args(config, job, folder / "results.jsonl")
    target = None
    if "--write-slo" in args:
        at = args.index("--write-slo") + 1
        target = Path(args[at])
        args[at] = str(folder / "slo.json")
    record = {**job, "status": "running", "start_unix_ns": time.time_ns(), "args": args}
    marker = folder / "run.json"
    save(marker, record)
    timeout = config.get("drain_timeout", 120)
    try:
        reset = prepare_service(client, job, trace, timeout)
        save(folder / "reset.json", reset)
        if (reset.get("status") != "ok"
                or any(reset["config"].get(k) != v for k, v in job["reset"].items())):
            raise RuntimeError(f"Unexpected reset response: {reset}")
        check_launch_settings(config, reset["config"], job["reset"])
        when = time.monotonic()
        start = trace.stat()
        record["trace_start"] = start.st_size
        time.sleep(.35)
        before = await_idle(client, timeout, job["variant"])
        save(folder / "before_metrics.json", before)
        try:
            with (folder / "bench.log").open("x", encoding="utf-8") as log, redirect_stdout(log):
                options = bench_agentic.parse_args(args)
                asyncio.run(bench_agentic.benchmark(options, tokenizer))
        finally:
            try:
                time.sleep(.35)
                after = await_idle(client, timeout, job["variant"])
                save(folder / "after_metrics.json", after)
            finally:
                stop = trace.stat()
                record["trace_stop"] = stop.st_size
                copy_trace(trace, start, stop, folder / "events.jsonl", reset["config"], when)
        report = check_run(folder, job, align)
        if target:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write((folder / "slo.json").read_bytes())
        record.update(status="ok", plan_sha256=report["plan_sha256"], requests=report["requests"],
                      failed=report["failed"], duration_s=report["duration_s"])
    except BaseException as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        record["end_unix_ns"] = time.time_ns()
        save(marker, record)
    return record


def run(config, root, trace=None, dry_run=False, resume=False):
    schedule = list(jobs(config))
    variants = {job["variant"] for job in schedule}
    if "V1" in variants and len(variants) != 1:
        raise ValueError("Do not mix a standalone V1 service with V2 resets")
    for job in schedule:
        args = client_args(config, job, location(root, job) / "attempt_001" / "results.jsonl")
        if dry_run:
            print(json.dumps({"reset": None if job["variant"] == "V1" else job["reset"],
                              "client": ["bench_agentic.py", *args]}))
    if dry_run:
        return
    if trace is None or not trace.is_file():
        raise ValueError("Specify the active service's --trace file")
    root.mkdir(parents=True, exist_ok=True)
    frozen = root / "matrix.json"
    if frozen.exists():
        if not resume or read(frozen) != config:
            raise ValueError("Existing matrix. Resume with an identical plan or choose a fresh directory.")
    else:
        save(frozen, config)
    import httpx
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    alignment = {}
    with httpx.Client(base_url=config["url"], timeout=config.get("drain_timeout", 120), trust_env=False) as client:
        for n, job in enumerate(schedule, start=1):
            folder, done = next_attempt(location(root, job), resume)
            print(f"[{n}/{len(schedule)}] {'verified' if done else 'running'} {folder}", flush=True)
            if done:
                check_launch_settings(config, read(folder / "reset.json")["config"], job["reset"])
                check_run(folder, job, alignment)
                continue
            row = run_one(client, config, job, folder, tokenizer, trace, alignment)
            print(f"  {row['duration_s']:.2f}s, {row['failed']}/{row['requests']} failed", flush=True)
            if job["variant"] == "V1" and n < len(schedule):
                print("V1 has no reset. Restart V1 with an empty cache and repeat with --resume.")
                return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    run(read(args.config), args.root, args.trace, args.dry_run, args.resume)


if __name__ == "__main__":
    main()
