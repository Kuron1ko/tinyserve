"""Replay fixed FreeInference conversation trees against one TinyServe HTTP endpoint."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import random
import time

from pd.agentic import digest, encode, read_workload, token_digest
from pd.agentic_metrics import calibrate, load_slo, set_outcome, summarize


def build_plan(roots, args, short_max):
    """Freeze exogenous arrivals and dependency edges, never measured completion times."""
    origin = min(root[0]["start_ms"] for root in roots)
    rng = random.Random(args.seed)
    arrival = 0.0
    entries, bodies = [], {}
    for i, turns in enumerate(roots):
        raw = (turns[0]["start_ms"] - origin) / 1000
        if args.rate is None:
            arrival = raw * args.arrival_scale
        elif i:
            arrival += rng.expovariate(args.rate)
        for turn in turns:
            client_id = turn["client_id"]
            prompt = turn["prompt_token_ids"]
            payload = {"prompt": prompt, "model": args.model, "max_tokens": turn["output_tokens"],
                       "temperature": 0, "ignore_eos": True, "stream": True,
                       "x_session_id": turn["session_id"], "x_turn": turn["turn"],
                       "x_request_id": client_id}
            bodies[client_id] = encode(payload)
            group = None if short_max is None else ("short" if len(prompt) <= short_max else "long")
            entry = {k: v for k, v in turn.items() if k != "prompt_token_ids"}
            entry.update(index=len(entries), prompt_tokens=len(prompt), requested_output_tokens=turn["output_tokens"],
                         request_sha256=digest(bodies[client_id]), length_group=group,
                         original_root_arrival_s=raw, root_arrival_s=arrival,
                         dependency_wait_s=turn["wait_ms"] * args.wait_scale / 1000)
            entries.append(entry)
    return entries, bodies


def fixed_plan(path, header, plan):
    """Use one successful closed-loop run's due times, without its dispatch lag."""
    path = Path(path)
    source = json.loads(path.with_suffix(".summary.json").read_bytes())
    base = digest(encode([header, plan]))
    if (source["plan_sha256"] != base or not source["plan_complete"]
            or source["succeeded"] != len(plan) or source["failed"]):
        raise ValueError("Fixed arrivals require a complete successful run of the same plan")
    with path.open("rb") as stream:
        rows = [json.loads(line) for line in stream]
    lookup = {r["client_id"]: r for r in rows}
    if len(rows) != len(plan) or set(lookup) != {e["client_id"] for e in plan}:
        raise ValueError("Missing or duplicate fixed-arrival sources")
    entries = []
    for entry in plan:
        row = lookup[entry["client_id"]]
        deps = [lookup[k]["completion_s"] for k in entry["depends_on"]]
        due = max([deps[0] + entry["dependency_wait_s"], *deps[1:]]) if deps else entry["root_arrival_s"]
        if (not row["ok"] or any(row[k] != v for k, v in entry.items())
                or not 0 <= due <= row["actual_send_s"] + 1e-5
                or not row["actual_send_s"] <= row["completion_s"] < math.inf
                or due != row["planned_arrival_s"]):
            raise ValueError(f"Source content or timing mismatch for {entry['client_id']}")
        entries.append(dict(entry, fixed_arrival_s=due))
    return dict(header, arrival_mode="fixed", source_plan_sha256=base), entries


class StreamFailure(Exception):
    def __init__(self, kind, reason):
        self.kind = kind
        super().__init__(reason)


async def receive(client, url, body, start, row, output_ids):
    done = False
    async with client.stream("POST", url, content=body, headers={"Content-Type": "application/json"}) as response:
        row["status_code"] = response.status_code
        if not response.is_success:
            detail = (await response.aread())[:1024].decode(errors="replace")
            raise StreamFailure("http_rejection", f"{response.status_code} {detail}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            received = time.perf_counter() - start
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            msg = json.loads(payload)
            if "error" in msg:
                reason = str(msg["error"])
                lower = reason.lower()
                kind = "server_timeout" if "timeout" in lower else (
                    "cancelled" if "cancel" in lower else "server_error")
                raise StreamFailure(kind, reason)
            if not msg.get("choices"):
                continue
            token = msg["x_token_id"]
            if type(token) is not int or not 0 <= token < 2**32:
                raise StreamFailure("invalid_stream", "Invalid token ID")
            if not msg.get("id") or row["request_id"] not in (None, msg["id"]):
                raise StreamFailure("invalid_stream", "Server request ID missing or changed")
            row["request_id"] = msg["id"]
            row["token_times_s"].append(received)
            output_ids.append(token)
            row["finish_reason"] = msg["choices"][0].get("finish_reason")
            if "usage" in msg:
                row["usage"] = msg["usage"]
    target = row["requested_output_tokens"]
    if not done or len(output_ids) != target or row["finish_reason"] not in ("length", "stop"):
        raise StreamFailure("incomplete_stream", f"{len(output_ids)}/{target} tokens, DONE={done}")


async def issue(client, url, entry, body, args, epoch, due, slo):
    import httpx

    row = dict(entry, request_id=None, planned_arrival_s=due, token_times_s=[],
               ok=False, error=None, failure_kind=None, finish_reason=None)
    output_ids = []
    start = time.perf_counter()
    row.update(actual_send_s=start - epoch, dispatch_lag_s=start - epoch - due)
    try:
        await asyncio.wait_for(receive(client, url, body, start, row, output_ids), timeout=args.timeout)
        row["ok"] = True
    except (asyncio.TimeoutError, httpx.TimeoutException):
        row.update(failure_kind="client_timeout", error=f"Deadline {args.timeout}s exceeded")
    except StreamFailure as exc:
        row.update(failure_kind=exc.kind, error=str(exc))
    except httpx.HTTPError as exc:
        row.update(failure_kind="transport_error", error=repr(exc))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        row.update(failure_kind="invalid_stream", error=repr(exc))
    end = time.perf_counter()
    row.update(duration_s=end - start, completion_s=end - epoch, output_sha256=token_digest(output_ids))
    if args.save_token_ids:
        row["output_token_ids"] = output_ids
    set_outcome(row, slo)
    return row


async def replay(client, args, plan, bodies, slo, stream):
    url = args.url.rstrip("/") + "/v1/completions"
    if not args.no_warmup:
        warm = await client.post(url, json={
            "model": args.model, "prompt": "A brief warmup: ", "max_tokens": 8,
            "temperature": 0, "ignore_eos": True, "x_request_id": "warmup", "x_session_id": "warmup",
        })
        warm.raise_for_status()
    tasks = {}
    epoch = time.perf_counter()
    wall_start_ns = time.time_ns()

    async def run(entry):
        deps = entry["depends_on"]
        due = entry["root_arrival_s"]
        if args.fixed_arrivals:
            due = entry["fixed_arrival_s"]
        elif deps:
            # The recorded tool gap already includes the time subagents took.
            # Only let slower dependencies push out the next parent step.
            previous = await tasks[deps[0]]
            due = previous["completion_s"] + entry["dependency_wait_s"]
            for child in deps[1:]:
                completed = await tasks[child]
                due = max(due, completed["completion_s"])
        delay = epoch + due - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        row = await issue(client, url, entry, bodies[entry["client_id"]], args, epoch, due, slo)
        stream.write(encode(row) + b"\n")
        stream.flush()
        return row

    for entry in plan:
        tasks[entry["client_id"]] = asyncio.create_task(run(entry))
    rows = await asyncio.gather(*tasks.values())
    return rows, max(row["completion_s"] for row in rows), epoch, wall_start_ns


async def benchmark(args, tokenizer, transport=None):
    import httpx

    roots, meta = read_workload(args.workload_file, tokenizer, args.sessions,
                                args.first_turn_only, args.roots_file)
    slo = load_slo(args.slo_file, meta) if args.slo_file else None
    if args.write_slo and meta["split"] != "calibration":
        raise ValueError("--write-slo requires the calibration split")
    short_max = slo["short_max_tokens"] if slo else args.short_max_tokens or meta["short_max_tokens"]
    if args.write_slo and short_max is None:
        raise ValueError("Missing short/long threshold")
    plan, bodies = build_plan(roots, args, short_max)
    header = {"data_sha256": meta["data_sha256"], "timeout": args.timeout,
              "short_max_tokens": short_max, "warmup": not args.no_warmup}
    if args.fixed_arrivals:
        header, plan = fixed_plan(args.fixed_arrivals, header, plan)
    plan_hash = digest(encode([header, plan]))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    plan_path = path.with_suffix(".plan.json")
    if path.exists() or path.with_suffix(".summary.json").exists():
        raise FileExistsError(f"Choose a fresh run path instead of overwriting {path}")
    if args.write_slo and Path(args.write_slo).exists():
        raise FileExistsError("Use a fresh SLO path to preserve the frozen calibration")
    manifest = dict(plan_sha256=plan_hash, header=header, sessions=len(roots), requests=len(plan),
                    root_arrival_span_s=max(r["root_arrival_s"] for r in plan))
    print(json.dumps(manifest), flush=True)
    plan_path.write_bytes(encode({**manifest, "entries": plan}) + b"\n")
    if args.plan_only:
        return manifest
    limits = httpx.Limits(max_connections=max(len(plan), 4), max_keepalive_connections=max(len(roots), 4))
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits, trust_env=False, transport=transport) as client:
        with path.open("xb") as stream:
            rows, duration, epoch, wall_start = await replay(client, args, plan, bodies, slo, stream)
    repeated = len(set(r["client_id"] for r in rows)) != len(rows)
    missing = set(bodies) - {r["client_id"] for r in rows}
    # A failed connection never reached the server. Keep every row for diagnosis.
    unsent = [r["client_id"] for r in rows if r["failure_kind"] == "transport_error"
              and "status_code" not in r]
    result = {"config": vars(args), "workload": meta, "plan_sha256": plan_hash,
              "plan_complete": not (missing or repeated or unsent), "unsent_or_unconfirmed": unsent,
              "epoch_perf_counter_s": epoch, "epoch_unix_ns": wall_start,
              "short_max_tokens": short_max, "slo": slo, **summarize(rows, duration, slo)}
    path.with_suffix(".summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("groups", "workload", "config")}, indent=2))
    if not result["plan_complete"]:
        raise RuntimeError("Incomplete dispatch, inspect retained rows and repeat with a fresh output path")
    if args.write_slo:
        frozen = calibrate(rows, short_max, meta, plan_hash)
        target = Path(args.write_slo)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as f:
            json.dump(frozen, f, indent=2)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--workload-file", required=True)
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--sessions", type=int, help="Take the first N frozen roots, no replacement")
    select.add_argument("--roots-file", help="Replay these IDs within the frozen split")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--rate", type=float, help="Override trace arrivals with Poisson roots per second")
    schedule.add_argument("--arrival-scale", type=float, default=1, help="Trace root interval multiplier")
    parser.add_argument("--wait-scale", type=float, default=1, help="Dependency gap multiplier")
    parser.add_argument("--seed", type=int, default=0, help="Poisson arrivals only")
    parser.add_argument("--fixed-arrivals", metavar="RESULTS_JSONL",
                        help="Diagnostic open-loop replay at a matching run's planned timestamps")
    parser.add_argument("--first-turn-only", action="store_true")
    parser.add_argument("--save-token-ids", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--timeout", type=float, default=120, help="Whole request deadline in seconds")
    parser.add_argument("--plan-only", action="store_true", help="Write plan without sending requests")
    parser.add_argument("--short-max-tokens", type=int, help="Override calibration median before freezing SLOs")
    thresholds = parser.add_mutually_exclusive_group()
    thresholds.add_argument("--write-slo", help="Fit P95 thresholds from a low-load B0 calibration run")
    thresholds.add_argument("--slo-file", help="Use frozen SLO thresholds")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if any(not 0 <= x < math.inf for x in (args.wait_scale, args.arrival_scale)):
        parser.error("Scales must be finite and nonnegative")
    if any(x is not None and not 0 < x < math.inf for x in (args.timeout, args.rate, args.short_max_tokens)):
        parser.error("Rate, deadline and length must be positive")
    if args.short_max_tokens and args.slo_file:
        parser.error("Cannot change a frozen threshold")
    return args


if __name__ == "__main__":
    from transformers import AutoTokenizer

    options = parse_args()
    asyncio.run(benchmark(options, AutoTokenizer.from_pretrained(options.model)))
