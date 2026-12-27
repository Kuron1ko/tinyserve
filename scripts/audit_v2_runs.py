"""Independent end-to-end checks over a completed V1 or V2 matrix, without CUDA."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct


def records(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def read(path):
    return json.loads(path.read_bytes())


class ResidualAudit:
    """Reconstruct the observable copy chain, independently of the allocator.

    A matching trace cannot prove what bytes were in GPU memory. The fixed
    batch model check covers that separately. This replay detects a missing
    writeback/eviction, changed L2 replica, or a new private allocation.
    """

    def __init__(self, counts, errors):
        self.counts, self.errors = counts, errors
        self.enabled = False
        self.host, self.mirrors, self.free = {}, {}, {}

    def observe(self, event):
        kind = event["kind"]
        if kind == "config":
            cfg = event["config"]
            self.enabled = cfg.get("reuse_evicted_pages") == 1 and cfg["variant"] != "A"
            return
        if event.get("role") != "D" or not self.enabled:
            if event.get("copy_elided"):
                self.errors.append("Unexpected skip outside the enabled Decode pool")
            return
        page, key = event.get("page"), event.get("key")
        if kind == "location" and event["level"] == 2:
            if event["present"]:
                self.host[key] = event["replica_version"]
            elif self.host.pop(key, None) != event["replica_version"]:
                self.errors.append("Stale CPU replica removal")
        elif kind == "cache_ref" and event["action"] == "allocate":
            self.free.pop(page, None)
            self.mirrors.pop(page, None)
        elif kind == "cache_evict" and event["level"] == 1:
            pair = (key, self.host.get(key))
            if self.mirrors.pop(page, None) == pair and key in self.host:
                self.free[page] = (pair, event["time"])
            else:
                self.free.pop(page, None)
        elif kind == "cache_move":
            pair = (key, self.host.get(key))
            prior, released = self.free.pop(page, (None, None))
            if event.get("copy_elided"):
                if (not page or prior != pair or key not in self.host or event["time"] < released
                        or event["direction"] != "L2->L1" or event["bytes"] != 0
                        or event.get("logical_bytes", 0) <= 0 or event["copy_submit_ms"] != 0):
                    self.errors.append(f"Unverified original page reuse {page}")
                    return
                self.counts["verified_reuse_events"] += 1
                self.counts["reuse_within_50ms"] += event["time"] - released <= .05
            elif event["bytes"] <= 0 or event["bytes"] != event.get("logical_bytes", event["bytes"]):
                self.errors.append("Invalid physical history transfer")
                return
            self.mirrors[page] = pair


def audit_arrivals(folder, rows, report, summary, errors):
    """Only explicit open-loop diagnostics may overlap dependency completions."""
    fixed = bool(report.get("config", {}).get("fixed_arrivals"))
    by_id = {r["client_id"]: r for r in rows}
    if fixed:
        plan = read(folder / "results.plan.json")
        header = plan["header"]
        entries = {e["client_id"]: e for e in plan["entries"]}

        def checksum(head, items):
            payload = json.dumps([head, items], sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False).encode()
            return hashlib.sha256(payload).hexdigest()

        base = {k: v for k, v in header.items() if k not in ("arrival_mode", "source_plan_sha256")}
        original = [{k: v for k, v in e.items() if k != "fixed_arrival_s"} for e in plan["entries"]]
        if (header.get("arrival_mode") != "fixed" or len(entries) != len(plan["entries"])
                or len(entries) != len(rows) or entries.keys() != by_id.keys()
                or header.get("source_plan_sha256") != checksum(base, original)
                or checksum(header, plan["entries"]) != report["plan_sha256"]):
            errors.append("Invalid fixed-arrival plan")
            return
    for r in rows:
        key = r["client_id"]
        parents = [by_id[k] for k in r["depends_on"]]
        overlap = any(r["actual_send_s"] + 1e-5 < p["completion_s"] for p in parents)
        if not fixed:
            if overlap or "fixed_arrival_s" in r:
                errors.append(f"Dependency violation {key}")
            continue
        due = entries[key]["fixed_arrival_s"]
        sent = r["actual_send_s"]
        if (not 0 <= due <= sent + 1e-5 or not math.isfinite(sent)
                or r["planned_arrival_s"] != due or r["fixed_arrival_s"] != due
                or r["depends_on"] != entries[key]["depends_on"]
                or not math.isclose(r["dispatch_lag_s"], sent - due, abs_tol=1e-8)):
            errors.append(f"Fixed arrival mismatch {key}")
        summary["fixed_arrivals"] += 1
        summary["overlapping_dependencies"] += int(overlap)
        summary["out_of_order_sends"] += int(any(sent < p["actual_send_s"] for p in parents))


def audit_round(folder):
    rows = list(records(folder/"results.jsonl"))
    report = read(folder/"results.summary.json")
    name = read(folder/"run.json")["variant"]
    summary = Counter(requests=len(rows), succeeded=sum(r["ok"] for r in rows),
                      failed=sum(not r["ok"] for r in rows))
    errors = []
    by_id = {r["client_id"]: r for r in rows}
    if len(by_id) != len(rows) or not report["plan_complete"]:
        errors.append("Replay incomplete or repeated")
    if any(summary[key] != report[key] for key in ("requests", "succeeded", "failed")):
        errors.append("Client totals disagree")
    audit_arrivals(folder, rows, report, summary, errors)
    states = read(folder/"after_metrics.json")
    if states["inflight_requests"]:
        errors.append("Active streams after drain")
    for role, worker in states["workers"].items():
        if worker["requests"]:
            errors.append(f"Live requests after drain at {role}")
        cache = worker.get("cache", {})
        if any(cache.get(k, 0) for k in ("kv_refs", "kv_host_claimed")):
            errors.append(f"Unreleased leases at {role}")
        if cache.get("kv_io", 0) or cache.get("kv_pending", 0):
            summary["worker_samples_with_background_io"] += 1
    if name == "V1":
        return summary, errors

    outputs, sent, received = defaultdict(list), defaultdict(list), defaultdict(list)
    references, reservations, ids, commits = {}, {}, {}, Counter()
    residual = ResidualAudit(summary, errors)
    for e in records(folder/"events.jsonl"):
        residual.observe(e)
        kind, rid, role = e["kind"], e.get("rid"), e.get("role")
        if kind == "request":
            ids[e["client_id"]] = rid
        elif kind == "cache_ref":
            key = role, e["page"], e["version"]
            count = references.get(key, 0) + (-1 if e["action"] == "release" else 1)
            if count < 0 or count != e["refs"]:
                errors.append(f"Inconsistent page ownership {key}")
            references[key] = count
        elif kind == "reserve_decision":
            reservations[rid] = e
        elif kind == "transfer":
            sent[rid].append((e["chunk_seq"], e["bytes"]))
        elif kind == "state" and role == "D":
            if e["state"] == "received_chunk":
                received[rid].append((e["chunk_seq"], e["received_tokens"]))
            if e["state"] == "commit":
                commits[rid] += 1
        elif kind == "token":
            if len(outputs[rid]) != e["index"]:
                errors.append(f"Non-monotonic output index {rid}")
            outputs[rid].append(e["token_id"])
        elif kind == "fatal":
            errors.append("Fatal worker error")
    if any(references.values()):
        errors.append("Trace ends with live page references")
    for row in rows:
        if not row["ok"]:
            continue
        rid = row["request_id"]
        if (ids.get(row["client_id"]) != rid or commits[rid] != 1 or rid not in reservations):
            errors.append(f"Request mapping / grant / commit mismatch {rid}")
            continue
        result = outputs[rid]
        digest = hashlib.sha256(struct.pack(f"<{len(result)}I", *result)).hexdigest()
        if (len(result) != row["requested_output_tokens"] or digest != row["output_sha256"]
                or len(row["token_times_s"]) != len(result)):
            errors.append(f"Client/server output disagreement {rid}")
        summary["verified_tokens"] += len(result)
        grant = reservations[rid]
        missing = row["prompt_tokens"] - grant["matched"]
        expected = ((missing + 255)//256)*grant["page_bytes"]
        packet = sent[rid]
        # Rebuild traffic has its own wire ID. Only check the original grant.
        chunks = received[rid][:len(packet)]
        seq = list(range(len(packet)))
        if (missing < 0 or grant["matched"] % 256 or sum(b for _, b in packet) != expected
                or [i for i, _ in packet] != seq or [i for i, _ in chunks] != seq
                or (missing and (not chunks or chunks[-1][1] != row["prompt_tokens"]))):
            errors.append(f"Missing or duplicate KV bytes {rid}")
        summary["wire_bytes"] += expected
        summary["avoided_bytes"] += grant["matched"]//256*grant["page_bytes"]
        summary["verified_grants"] += 1
    return summary, errors


def audit(root):
    findings, counts = {}, Counter()
    checked_plans = {}
    for path in sorted(root.glob("*/s*/*/attempt_*/run.json")):
        state = read(path)
        if state["status"] != "ok":
            counts["other_attempts"] += 1
            continue
        folder = path.parent
        metrics, errors = audit_round(folder)
        counts["rounds"] += 1
        counts.update(metrics)
        key = state["suite"], state["seed"]
        if checked_plans.setdefault(key, state["plan_sha256"]) != state["plan_sha256"]:
            errors.append("Arrival plans differ across variants")
        if errors:
            findings[str(folder.relative_to(root))] = errors
    return {"counts": dict(counts), "findings": findings}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    results = audit(args.root)
    (args.root/"audit.json").write_text(json.dumps(results, indent=2)+"\n")
    print(results["counts"], "rounds_with_findings", len(results["findings"]))
    if results["findings"] or not results["counts"].get("rounds"):
        raise SystemExit(1)
