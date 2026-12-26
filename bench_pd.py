"""Client-observed TTFT and pooled token-interval P99 for PD or mixed replicas.

Uses a seeded open-loop Poisson arrival schedule. Every request's planned arrival,
actual send time, token receipt timestamps and failures are saved for auditing.
No speedup is inferred by this script; compare runs with equal GPU resources.
"""
import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer
from analyze_lengths import summarize_lengths
from pd.workloads import load_workload


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    at = (len(values) - 1) * p / 100
    lo = int(at)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (at - lo)


def summarize(rows, duration_s, target_output_tokens=None):
    successes = [r for r in rows if r["ok"]]
    ttft = [r["token_times_s"][0] * 1000 for r in successes]
    itl = [(b-a) * 1000 for r in successes for a,b in zip(r["token_times_s"], r["token_times_s"][1:])]
    first_gap = [(r["token_times_s"][1]-r["token_times_s"][0])*1000
                 for r in successes if len(r["token_times_s"]) > 1]
    return {"requests": len(rows), "succeeded": len(successes), "failed": len(rows)-len(successes),
            "failure_rate": (len(rows)-len(successes))/len(rows) if rows else 0,
            "ttft_ms": {f"p{p}": percentile(ttft, p) for p in (50,95,99)},
            "itl_ms": {f"p{p}": percentile(itl, p) for p in (50,95,99)},
            "first_to_second_token_ms_p99": percentile(first_gap,99),
            "measured_intervals": len(itl),
            "output_tokens_per_s": sum(len(r["token_times_s"]) for r in successes)/max(duration_s,1e-9),
            "client_dispatch_lag_ms_p99": percentile([r["dispatch_lag_s"]*1000 for r in rows],99),
            "lengths": summarize_lengths(rows, target_output_tokens)}


async def composition_snapshot(client, urls):
    """Read fresh, idle worker metrics on the same Linux host as the benchmark."""
    since = time.monotonic()

    async def read(url):
        url = url.rstrip("/")
        while time.monotonic() - since < 30:
            response = await client.get(url + "/metrics", timeout=5)
            response.raise_for_status()
            metrics = response.json()
            if "workers" not in metrics:
                raise ValueError(f"{url}: pass direct worker services via --warmup-urls")
            workers = metrics["workers"]
            expected = {"mixed"} if metrics.get("transport") == "local" else {"P", "D"}
            if (metrics["inflight_requests"] == 0 and set(workers) == expected and
                all(worker.get("time", worker.get("snapshot_time", 0)) >= since
                    and worker["requests"] == 0 for worker in workers.values())):
                if any("batch_composition" not in worker for worker in workers.values()):
                    raise ValueError(f"{url}: start workers with TINYSERVE_BATCH_COMPOSITION=1")
                return {f"{url}/{role}": worker["batch_composition"] for role, worker in workers.items()}
            await asyncio.sleep(.05)
        raise TimeoutError(f"No fresh idle batch composition snapshot at {url}")

    snapshots = await asyncio.gather(*(read(url) for url in dict.fromkeys(urls)))
    return {worker: counts for snapshot in snapshots for worker, counts in snapshot.items()}


async def run(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(args.seed)
    urls = args.urls.split(",")
    requests, arrivals, clock = [], [], 0.0
    targets, source_ids, workload = [], [], None
    if args.workload_file:
        samples, workload = load_workload(args.workload_file,tokenizer,args.requests)
        for sample in samples:
            requests.append(sample["prompt_token_ids"])
            targets.append(sample["output_tokens"])
            source_ids.append(sample["source_id"])
            arrivals.append(clock)
            clock += rng.expovariate(args.rate)
    else:
        base = tokenizer.encode("Discuss how attention reuses cached keys and values during language model inference. ")
        shared = (base * ((args.shared_prefix_tokens // len(base))+1))[:args.shared_prefix_tokens]
        for i in range(args.requests):
            length = args.short_tokens if rng.random() < args.short_fraction else args.long_tokens
            unique = tokenizer.encode(f"Request number {i}, seed {args.seed}: ")
            ids = (shared + unique + base * ((length // len(base))+1))[:length]
            requests.append(ids)
            targets.append(args.output_tokens)
            source_ids.append(None)
            arrivals.append(clock)
            clock += rng.expovariate(args.rate)
    backend_indices, assignment_sha = None, None
    if getattr(args, "assignment_plan", None):
        from scripts.frozen_assignments import read_json, validate_plan
        if not workload or len(urls) != 2 or len(set(urls)) != 2 or args.warmup_urls != args.urls:
            raise ValueError("Offline replay requires a frozen workload and the two direct replica URLs for warmup and measurement")
        plan = read_json(Path(args.assignment_plan))
        identities = [(source_ids[i], len(ids), targets[i]) for i, ids in enumerate(requests)]
        backend_indices = validate_plan(plan, identities, arrivals, args.seed, args.rate, workload["data_sha256"])
        assignment_sha = plan["assignment_sha256"]
    limits = httpx.Limits(max_connections=max(args.requests,4), max_keepalive_connections=max(args.requests,4))
    diagnostic = os.environ.get("TINYSERVE_BATCH_COMPOSITION") == "1"
    if diagnostic:
        from pd import batch_composition
    worker_urls = args.warmup_urls.split(",") if args.warmup_urls else urls
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits, trust_env=False) as client:
        # Warm each replica without using the measured prompts.
        for url in worker_urls:
            response = await client.post(url.rstrip("/")+"/v1/completions", json={
                "model":args.model,"prompt":"A brief warmup: ","max_tokens":8,"temperature":0,"ignore_eos":True})
            response.raise_for_status()
        if diagnostic:
            before = await composition_snapshot(client, worker_urls)
        epoch = time.perf_counter()

        async def one(i, ids, delay):
            await asyncio.sleep(max(0, epoch + delay - time.perf_counter()))
            start = time.perf_counter()
            target = targets[i]
            endpoint_index = i % len(urls) if backend_indices is None else backend_indices[i]
            row = {"index":i,"prompt_tokens":len(ids),"requested_output_tokens":target,
                   "workload_source_id":source_ids[i],
                   "planned_arrival_s":delay,
                   "actual_send_s":start-epoch,"dispatch_lag_s":start-epoch-delay,
                   "token_times_s":[],"ok":False,"error":None,"url":urls[endpoint_index]}
            if backend_indices is not None:
                row.update(backend_index=str(endpoint_index), assignment_sha256=assignment_sha)
            done = False
            try:
                async with client.stream("POST", row["url"].rstrip("/")+"/v1/completions", json={
                    "model":args.model,"prompt":ids,"max_tokens":target,
                    "temperature":0,"ignore_eos":True,"stream":True}) as response:
                    header_index = response.headers.get("x-tinyserve-backend-index")
                    if backend_indices is None:
                        row["backend_index"] = header_index
                    elif header_index is not None or "x-tinyserve-route-sequence" in response.headers:
                        raise RuntimeError("Expected direct replica, received router headers")
                    row["route_sequence"] = response.headers.get("x-tinyserve-route-sequence")
                    row["routing_free_kv_blocks"] = response.headers.get("x-tinyserve-free-kv-blocks")
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload = line[6:]
                        if payload == "[DONE]":
                            done = True
                            continue
                        message = json.loads(payload)
                        if "error" in message:
                            raise RuntimeError(str(message["error"]))
                        if message.get("choices"):
                            row.setdefault("request_id", message.get("id"))
                            row["token_times_s"].append(time.perf_counter()-start)
                if not done or len(row["token_times_s"]) != target:
                    raise RuntimeError(f"incomplete stream: {len(row['token_times_s'])}/{target} tokens")
                row["ok"] = True
            except Exception as exc:
                row["error"] = str(exc) or f"{type(exc).__name__}: {exc!r}"
            row["duration_s"] = time.perf_counter()-start
            return row

        rows = await asyncio.gather(*(one(i,ids,t) for i,(ids,t) in enumerate(zip(requests,arrivals))))
        duration = time.perf_counter()-epoch
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")
    config = vars(args).copy()
    if workload:
        for unused in ("short_tokens","long_tokens","short_fraction","shared_prefix_tokens","output_tokens"):
            config[unused] = None
    summary = {"config": config, "workload":workload, "duration_s":duration,
               **summarize(rows,duration,None if workload else args.output_tokens)}
    if backend_indices is not None:
        summary["offline_assignment_replay"] = {"source_jsonl_sha256": plan["source_jsonl_sha256"],
                                               "assignment_sha256": assignment_sha}
    output.with_suffix(".summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    if diagnostic:
        async with httpx.AsyncClient(trust_env=False) as client:
            after = await composition_snapshot(client, worker_urls)
        output.with_suffix(".batch_composition.json").write_text(json.dumps({
            "after_warmup": before, "after_measured": after,
            "measured": batch_composition.measurement_delta(before, after)}, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--urls", default="http://127.0.0.1:8000")
    p.add_argument("--warmup-urls", help="Optional direct replica URLs to warm each engine before measuring a router")
    p.add_argument("--model", required=True)
    p.add_argument("--workload-file", help="Frozen workload JSONL plus matching .meta.json; replaces synthetic input/output lengths")
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--rate", type=float, default=2)
    p.add_argument("--short-tokens", type=int, default=128)
    p.add_argument("--long-tokens", type=int, default=2048)
    p.add_argument("--short-fraction", type=float, default=.8)
    p.add_argument("--shared-prefix-tokens", type=int, default=0)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--assignment-plan", help="Validated offline request-to-replica plan (scripts/frozen_assignments.py)")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--output", default="artifacts/pd_bench.jsonl")
    args = p.parse_args()
    if min(args.requests,args.rate,args.short_tokens,args.long_tokens,args.output_tokens,args.timeout) <= 0:
        p.error("Counts, lengths, rate and timeout must be positive")
    if not 0 <= args.short_fraction <= 1 or not 0 <= args.shared_prefix_tokens < min(args.short_tokens,args.long_tokens):
        p.error("Invalid mixture or shared-prefix length")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
