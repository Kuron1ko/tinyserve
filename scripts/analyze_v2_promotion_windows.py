"""Recheck P's unpromoted prefix at original, successful chunk allocations.

python scripts/analyze_v2_promotion_windows.py --roots fixedVisit01 fixedVisit23 --output windows.json

Only the same L2 generation still present at allocation can count. The original
whole_chunks metric checks each chunk independently. The strict_*_upper fields
count only uninterrupted whole chunks starting immediately after admission
hits. Once an original chunk needs computation, no later one can qualify.
These bounds use the recorded schedule. Unobserved locks, in-flight transfers
and changed timing can prevent reuse. Neither bound measures hits or latency.
The OUTCOMES partition candidates (page occurrences). Watermark means no
slot before the strict high threshold. Drain means an active drain was
observed, uncertain means the trace cannot prove it stopped. First_chunk,
first_suffix and whole_chunk_pages are overlapping diagnostics. Counts in
requests aggregate the same plan index across rounds. Requires FIFO P
allocation, watermark-only L1 eviction and complete traces.
"""
import argparse
from collections import Counter, defaultdict, deque
import json
from math import ceil, floor
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_v2 import read_rows
from scripts.analyze_v2_prefix_lifetime import replay as lifetime
from scripts.compare_v2_latency import build as load_matrix
from scripts.run_v2_matrix import read


OUTCOMES = ("promotable", "watermark", "drain", "uncertain", "lost_replica",
            "already_gpu", "incoming", "broken_chain")


def window(suffix, chunk_pages, host, gpu, incoming, slots, drain, first):
    """Partition only this chunk. first_suffix is a separate, overlapping bound."""
    count = min(chunk_pages, len(suffix))
    result = Counter(dict.fromkeys(OUTCOMES, 0), candidates=count)
    continuous = True
    for i, (key, version) in enumerate(suffix):
        if i >= count and not first:
            break
        if version is None or key in gpu:
            state = "already_gpu"
        elif host.get(key) != version:
            state = "lost_replica"
        elif key in incoming:
            state = "incoming"
        elif not continuous:
            state = "broken_chain"
        elif i >= slots:
            state = "watermark"
        else:
            state = drain or "promotable"
        if state in ("lost_replica", "already_gpu", "incoming"):
            continuous = False
        if i < count:
            result[state] += 1
        if first and state == "promotable":
            result["first_suffix"] += 1
            result["first_chunk"] += i < count
    if result["promotable"] == chunk_pages:
        result.update(whole_chunks=1, whole_chunk_pages=chunk_pages)
    return result


def account_window(row, offset, result):
    """Advance the strict prefix only when this entire chunk abuts its end."""
    row.update(result)
    if result["whole_chunks"] and offset == row["strict_chunk_pages_upper"]:
        row["strict_chunks_upper"] += 1
        row["strict_chunk_pages_upper"] += result["whole_chunk_pages"]
        row["strict_requests_upper"] = 1


class Pool:
    """Reconstruct hidden prefetch reservations using P's physical FIFO."""

    def __init__(self, cfg, events):
        self.capacity = cfg["gpu_pages_p"]
        self.high = ceil(self.capacity * cfg["gpu_high"])
        self.low = floor(self.capacity * cfg["gpu_low"])
        if not 0 <= self.low < self.high <= self.capacity or cfg.get("reuse_evicted_pages"):
            raise ValueError("Need explicit watermarks and FIFO allocation")
        self.free = deque(range(1, self.capacity + 1))
        self.versions, self.refs = Counter(), Counter()
        self.gpu, self.host, self.pending = {}, {}, {}
        self.moves = defaultdict(deque)
        self.writers = defaultdict(dict)
        self.drain, self.reset = None, -1
        for e in events:
            if e["kind"] == "cache_move" and e["direction"] == "L2->L1":
                self.moves[e["page"]].append(e)

    def align(self, free, now):
        # A later allocation, hit or metrics count exposes destinations already
        # reserved by H2D but not yet published. Each must finish on that page.
        if not 0 <= free <= len(self.free):
            raise ValueError("Impossible P free page count")
        while len(self.free) > free:
            p = self.free.popleft()
            if not self.moves[p]:
                raise ValueError("Unexplained gap in P FIFO")
            move = self.moves[p].popleft()
            if (move["time"] - move["elapsed_ms"]/1000 > now + 1e-6
                    or self.capacity - len(self.free) >= self.high):
                raise ValueError("Impossible H2D reservation")
            self.versions[p] += 1
            self.pending[p] = move["key"]
            self.drain, self.reset = None, now

    def before_alloc(self, page, now):
        self.align(len(self.free) - self.free.index(page), now)
        used = self.capacity - len(self.free)
        if used <= self.low:
            self.drain, self.reset = None, now
        return max(0, self.high - 1 - used), self.drain

    def ref(self, e, key):
        p, action = e["page"], e["action"]
        if action == "allocate":
            if self.free.popleft() != p:
                raise ValueError("Unexpected P allocation")
            self.versions[p] += 1
            self.writers[key][p] = None
            # The controller starts a drain at poll, not inside allocate.
            if self.capacity - len(self.free) >= self.high and not self.drain:
                self.drain = "uncertain"
        elif action == "hit":
            if p in self.free:
                self.align(len(self.free) - self.free.index(p) - 1, e["time"])
            if self.gpu.get(key) != p and self.pending.get(p) != key:
                raise ValueError("P hit on wrong page")
        elif action == "release":
            self.writers[key].pop(p, None)
            if self.refs[p] == 1 and self.gpu.get(key) != p:
                self.free.append(p)
        else:
            raise ValueError("Unexpected P reference")
        self.refs[p] += -1 if action == "release" else 1
        if self.refs[p] != e["refs"] or self.versions[p] != e["version"]:
            raise ValueError("Stale P generation or reference count")

    def location(self, events, i):
        e = events[i]
        key = e["key"]
        if e["level"] == 2:
            if e["present"]:
                if key in self.host:
                    raise ValueError("Duplicate P host publication")
                self.host[key] = e["replica_version"]
            elif self.host.pop(key, None) != e["replica_version"]:
                raise ValueError("Stale P host removal")
        elif e["present"]:
            move = events[i+1] if i+1 < len(events) else {}
            if move.get("kind") == "cache_move" and move["direction"] == "L2->L1":
                p = move["page"]
                if p in self.free:
                    self.align(len(self.free) - self.free.index(p) - 1, move["time"])
                if self.pending.pop(p, None) != key or move["key"] != key:
                    raise ValueError("Wrong H2D destination")
            else:
                # One ordered P stream publishes the oldest active writer.
                if not self.writers[key]:
                    raise ValueError("No P writer for publication")
                p = next(iter(self.writers[key]))
            self.gpu[key] = p
        else:
            evict, prior = events[i-1], events[i-2]
            p = self.gpu.pop(key)
            if (evict["kind"] != "cache_evict" or evict["reason"] != "watermark"
                    or evict["page"] != p or evict["key"] != key or self.refs[p]):
                raise ValueError("Expected an idle P watermark eviction")
            self.free.append(p)
            # A backed eviction or a new writeback proves the drain started.
            # Ignore completions submitted before the previous low watermark.
            if (prior["kind"] != "cache_move" or prior["key"] != key
                    or prior["time"] - prior["elapsed_ms"]/1000 > self.reset):
                self.drain = "drain"


def replay(events, entries, results, cfg):
    block = cfg["block_size"]
    results, events = list(results), list(events)
    audit = lifetime(events, entries, results, block)["requests"]
    events = [e for e in events if e.get("role") == "P"]
    pool = Pool(cfg, events)
    lookups, chunks, pins, suffix = {}, {}, defaultdict(dict), {}
    requests = {}
    for r in results:
        req = audit[r["client_id"]]["counts"]
        requests[r["request_id"]] = Counter(
            dict.fromkeys(OUTCOMES, 0), eligible=req["total"], confirmed=req["confirmed"],
            candidates=0, first_chunk=0, first_suffix=0, whole_chunks=0, whole_chunk_pages=0,
            strict_chunks_upper=0, strict_chunk_pages_upper=0, strict_requests_upper=0, prefill_tokens=0)
    for e in events:
        rid = e.get("rid")
        if e["kind"] == "cache_lookup":
            lookups[rid] = e
        elif e["kind"] == "prefill_step":
            if e["start"] % block:
                raise ValueError("Expected whole-page chunk starts")
            chunks[rid, e["start"]//block] = ceil(e["tokens"]/block)
            requests[rid]["prefill_tokens"] += e["tokens"]

    for i, e in enumerate(events):
        kind, rid = e["kind"], e.get("rid")
        if kind == "location":
            pool.location(events, i)
        elif kind == "metrics":
            pool.align(e["free_kv_blocks"], e["time"])
        elif kind in ("cache_lookup", "cache_ref"):
            lookup = lookups[rid]
            keys, hit = lookup["keys"], len(lookup["levels"])
            row = requests[rid]
            j = len(pins[rid])
            if not j and (e.get("action") == "hit" or kind == "cache_lookup"):
                # First retained pin, not asynchronous lookup confirmation.
                suffix[rid] = []
                for key in keys[hit:row["eligible"]]:
                    if key not in pool.host and key not in pool.gpu:
                        break
                    suffix[rid].append((key, None if key in pool.gpu else pool.host[key]))
            if kind == "cache_lookup":
                continue
            p = e["page"]
            if e["action"] == "release":
                key = pins[rid].pop(p)
            else:
                if e["action"] == "allocate":
                    slots, drain = pool.before_alloc(p, e["time"])
                    size = chunks.get((rid, j))
                    if size and j - hit < len(suffix[rid]):
                        data = window(suffix[rid][j-hit:], size, pool.host, pool.gpu,
                                      pool.pending.values(), slots, drain, j == hit)
                        account_window(row, j - hit, data)
                key = pins[rid][p] = keys[j] if j < len(keys) else None
            pool.ref(e, key)
    if any(pins.values()) or pool.pending or any(pool.moves.values()):
        raise ValueError("Unfinished P leases or promotions")
    output = {}
    for r in results:
        row = requests[r["request_id"]]
        if (row["candidates"] != audit[r["client_id"]]["counts"]["partial_promotion"]
                or row["candidates"] != sum(row[k] for k in OUTCOMES)):
            raise ValueError("Incomplete chunk coverage")
        row["requests_with_candidates"] = int(row["candidates"] > 0)
        row["requests_with_promotable"] = int(row["promotable"] > 0)
        if r["index"] in output:
            raise ValueError("Repeated request index")
        output[r["index"]] = row
    return output


def build(roots, versions=("C", "D")):
    groups = defaultdict(list)
    for root in roots:
        groups[re.sub(r"(01|23)$", "", root.name) or root.name].append(root)
    report = {}
    for group, paths in groups.items():
        matrix = load_matrix(paths, list(versions))
        report[group] = {}
        for version in versions:
            total, rounds, by_request = Counter(), {}, defaultdict(Counter)
            candidates = {}
            plan = block = None
            for name, suite in matrix.items():
                for seed, runs in suite["runs"].items():
                    run = runs[version]
                    folder = Path(suite["root"]) / run["directory"]
                    events = read_rows(folder/"events.jsonl")
                    head = next(events)
                    cfg = head["config"]
                    plan = plan or run["plan_sha256"]
                    block = block or cfg["block_size"]
                    if (head["kind"] != "config" or cfg["variant"] != version
                            or cfg != read(folder/"reset.json")["config"]
                            or run["plan_sha256"] != plan or block != cfg["block_size"]):
                        raise ValueError(f"Trace or fixed plan changed in {folder}")
                    rows = replay(events, read(folder/"results.plan.json")["entries"],
                                  read_rows(folder/"results.jsonl"), cfg)
                    counts = Counter()
                    for index, row in rows.items():
                        by_request[index].update(row)
                        counts.update(row)
                    label = f"{name}/s{seed}"
                    rounds[label] = counts
                    candidates[label] = {i: r for i, r in sorted(rows.items()) if r["candidates"]}
                    total.update(counts)
            report[group][version] = dict(
                plan_sha256=plan, block_size=block, totals=total,
                promotable_prefill_pct=100 * total["promotable"] * block / total["prefill_tokens"],
                strict_prefill_pct_upper=100 * total["strict_chunk_pages_upper"] * block / total["prefill_tokens"],
                note="Recorded schedule only. Hidden locks, pending copies and changed timing can prevent reuse.",
                rounds=rounds, requests=dict(sorted(by_request.items())), candidates_by_round=candidates)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--versions", nargs="+", default=["C", "D"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build(args.roots, args.versions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for group, versions in report.items():
        for version, data in versions.items():
            print(group, version, f'per-page={data["promotable_prefill_pct"]:.3f}%',
                  f'strict-upper={data["strict_prefill_pct_upper"]:.3f}%', json.dumps(data["totals"]))


if __name__ == "__main__":
    main()
