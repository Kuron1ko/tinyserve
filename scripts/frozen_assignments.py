"""Offline replay validation for a completed most_free_kv experiment."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def signature(rows):
    """Ordered request identity, offered arrival and selected backend."""
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def validate_plan(plan, identities, arrivals, seed, rate, workload_sha):
    check((plan["seed"], plan["rate"], plan["workload_sha256"]) == (seed, rate, workload_sha),
          "Source seed/rate/workload SHA differs from this replay")
    rows = plan["rows"]
    check(len(rows) == len(identities) == len(arrivals), "Source request count mismatch")
    for i, (row, ident, scheduled) in enumerate(zip(rows, identities, arrivals)):
        check(row[:-1] == [i, *ident, scheduled],
              f"Source index/identity/input/output/planned arrival mismatch at request {i}")
        check(type(row[-1]) is int and row[-1] in (0, 1), f"Missing or invalid backend at {i}")
    check(plan["assignment_sha256"] == signature(rows), "Assignment SHA mismatch")
    return [row[-1] for row in rows]


def load_source(path, workload, workload_sha, count, seed, rate):
    path = Path(path).resolve()
    folder = path.parent
    raw = path.read_bytes()
    rows = [json.loads(s) for s in raw.splitlines() if s.strip()]
    summary = read_json(path.with_suffix(".summary.json"))
    cfg = summary["config"]
    stats = [read_json(folder / n) for n in ("before_metrics.json", "after_metrics.json")]
    commands = read_json(folder / "commands.json")
    urls = stats[0]["router"]["backends"]
    check(len(urls) == 2 and len(set(urls)) == 2 and cfg["warmup_urls"].split(",") == urls,
          "Expected two directly warmed source replicas")
    check(len(cfg["urls"].split(",")) == 1 and cfg["urls"] not in urls, "Expected a routed source endpoint")
    check(all(s["router"]["policy"] == "most_free_kv" and s["router"]["backends"] == urls for s in stats),
          "Source router topology/policy mismatch")
    check(len(rows) == summary["requests"] == cfg["requests"] == count
          and summary["succeeded"] == sum(r["ok"] for r in rows)
          and summary["failed"] == sum(not r["ok"] for r in rows), "Source completion count mismatch")
    data = Path(workload).read_bytes()
    check(hashlib.sha256(data).hexdigest() == workload_sha, "Current workload content differs from pinned SHA")
    chosen = [json.loads(s) for s in data.splitlines() if s.strip()][:count]
    identities = [(r["source_id"], len(r["prompt_token_ids"]), r["output_tokens"]) for r in chosen]
    timeline, clock, rng = [], 0.0, random.Random(seed)
    for _ in chosen:
        timeline.append(clock)
        clock += rng.expovariate(rate)
    mapped = []
    seqs = set()
    for i, r in enumerate(rows):
        idx, sequence = r.get("backend_index"), r.get("route_sequence")
        check(idx in ("0", "1") and r["url"] == cfg["urls"], f"Invalid routed backend or URL at {i}")
        check(isinstance(sequence, str) and sequence.isdigit() and sequence not in seqs,
              f"Missing or duplicate route sequence at {i}")
        seqs.add(sequence)
        mapped.append([r["index"], r["workload_source_id"], r["prompt_tokens"], r["requested_output_tokens"],
                       r["planned_arrival_s"], int(idx)])
    plan = dict(format_version=1, seed=cfg["seed"], rate=cfg["rate"], workload_sha256=summary["workload"]["data_sha256"],
                source=str(path), source_jsonl_sha256=hashlib.sha256(raw).hexdigest(),
                assignment_sha256=signature(mapped), rows=mapped)
    assigned = Counter(validate_plan(plan, identities, timeline, seed, rate, workload_sha))
    first, last = [s["router"] for s in stats]
    check(last["arrivals"] - first["arrivals"] == count and
          [b-a for a,b in zip(first["assigned"],last["assigned"])] == [assigned[0], assigned[1]],
          "Source router counters do not match per-request assignments")
    return plan, commands, stats[0]["replicas"]


def engine_args(command):
    """Keep all replica CLI settings other than the local listen port."""
    args = command[command.index("baseline_server.py")+1:].copy()
    pos = args.index("--port")
    del args[pos:pos+2]
    return args


def check_engine_source(source, root):
    """Changing the measurement client is intentional. Keep the mixed engine frozen."""
    path = Path(source).resolve().parents[2] / "manifest.json"
    codes = read_json(path)["code_sha256"]
    used = ("baseline_server.py", "serve.py", "pd_server.py", "paged_attention.py", "pd/mixed.py")
    for name in used:
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        check(codes[name] == actual, f"Replica source differs for {name}; run from the original engine snapshot")
    return {k: codes[k] for k in used}


def check_replicas(original, current):
    keys = ("device", "model", "attention_backend", "decode_execution", "decode_graph_buckets",
            "max_model_len", "block_size", "total_kv_blocks")
    check(len(original) == len(current) == 2, "Expected two source and replay replicas")
    for i, (a, b) in enumerate(zip(original, current)):
        for k in keys:
            check(a[k] == b[k], f"Replica {i} source/replay {k} mismatch: {a[k]} vs {b[k]}")
