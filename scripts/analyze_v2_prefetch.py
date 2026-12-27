"""Audit completed D prefetch pages and the critical path to the first token.

python scripts/analyze_v2_prefetch.py artifacts/lab/limited --suites gpu \
    --versions A B0 B C D --output artifacts/prefetch.json

One episode starts at a D prefetch completion and ends at the next eviction
of that L1 replica or at trace end. A temporary hit pin is not a grant. Count
one confirmation at most per episode, including recovery relocks. Unresolved
resident pages are right-censored. No estimate here measures DMA busy time.
Copy-elided promotions start the same logical lifecycle but add no physical
traffic to prefetch_bytes. Their page sizes contribute to prefetch_saved_bytes.
Staged L2 hits count in lookup_pages. They have no GPU hit pins and cannot
confirm a prefetch. A CPU landing promotes both borrowed and newly staged pages.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic_metrics import intervals_ms, quantiles
from scripts.compare_v2_latency import build as load_matrix

PHASES = ("to_d", "reserve_wait", "prefill_after_grant", "handoff",
          "promotion_wait", "promotion_to_commit", "emit")


class Prefetch:
    """Replay D's single-owner event order, including hits pinned before DMA completes."""

    def __init__(self):
        self.pins = defaultdict(dict)
        self.live = {}  # physical page -> [Radix key, confirmed]
        self.pages = {}  # Radix key -> physical page
        self.starts = []
        self.counts = Counter(prefetched=0, confirmed_lookup=0, confirmed_recovery=0,
                              evicted_unconfirmed=0, unresolved=0, hit_pins=0,
                              lookup_pages=0, staged_l2_pages=0, prefetch_bytes=0, prefetch_elided_pages=0,
                              prefetch_saved_bytes=0, evicted_capacity_unconfirmed=0,
                              promotion_pages=0, promotion_elided_pages=0,
                              promotion_bytes=0, promotion_saved_bytes=0)

    def confirm(self, page, source):
        entry = self.live.get(page)
        if entry is not None and not entry[1]:
            self.counts[source] += 1
            entry[1] = True

    def observe(self, e):
        if e.get("role") != "D":
            return
        kind, rid = e["kind"], e.get("rid")
        if kind == "cache_move" and e["direction"] == "L2->L1":
            elided = e.get("copy_elided", False)
            if elided and (e["bytes"] != 0 or e.get("logical_bytes", 0) <= 0):
                raise ValueError("Invalid copy-elided history promotion")
            if not elided and (e["bytes"] <= 0 or e.get("logical_bytes", e["bytes"]) != e["bytes"]):
                raise ValueError("Invalid physical history promotion")
            self.counts["promotion_pages"] += 1
            self.counts["promotion_bytes"] += e["bytes"]
            if elided:
                self.counts["promotion_elided_pages"] += 1
                self.counts["promotion_saved_bytes"] += e["logical_bytes"]
            if e["reason"] != "prefetch":
                return
            page, key = e["page"], e["key"]
            if page in self.live or key in self.pages:
                raise ValueError("Prefetch overlaps a live L1 replica")
            # A synchronous promotion may only have a completion timestamp.
            elapsed = e.get("elapsed_ms", 0) if elided else e["elapsed_ms"]
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid prefetch duration")
            self.starts.append(e["time"] - elapsed / 1000)
            self.live[page] = [key, False]
            self.pages[key] = page
            self.counts["prefetched"] += 1
            self.counts["prefetch_bytes"] += e["bytes"]
            if elided:
                self.counts["prefetch_elided_pages"] += 1
                self.counts["prefetch_saved_bytes"] += e["logical_bytes"]
        elif kind == "cache_ref":
            # The physical allocation version here is NOT the replica
            # version on cache_evict. Keep pin order within each request.
            pins, page = self.pins[rid], e["page"]
            action = e["action"]
            if action == "release":
                old = pins.pop(page, None)
                if old is None or old[0] != e["version"]:
                    raise ValueError(f"Invalid lease release for {rid}")
            else:
                if action not in ("allocate", "hit") or page in pins:
                    raise ValueError(f"Invalid lease for {rid}")
                pins[page] = (e["version"], action)
                self.counts["hit_pins"] += action == "hit"
        elif kind in ("cache_lookup", "recover"):
            hits = [page for page, (_, action) in self.pins[rid].items() if action == "hit"]
            if kind == "recover":
                # A successful relock has no cache_lookup. Failed attempts
                # release their pins before this event and count nothing.
                for page in hits:
                    self.confirm(page, "confirmed_recovery")
                return
            n = e["l1_pages"] + e["l2_pages"]
            staged = e.get("staged_l2_pages", 0)
            if (type(staged) is not int or not 0 <= staged <= e["l2_pages"]
                    or len(hits) != n - staged or len(e["keys"]) < n or len(e["levels"]) != n
                    or any(x != 2 for x in e["levels"][n-staged:])
                    or any(e["levels"].count(i) != e[f"l{i}_pages"] for i in (1, 2))):
                raise ValueError(f"Confirmed prefix disagrees with lease for {rid}")
            self.counts["lookup_pages"] += n
            self.counts["staged_l2_pages"] += staged
            # keys also contains the unmatched suffix. A level-2 hit can
            # have joined an already running speculative copy.
            for key, page in zip(e["keys"][:n-staged], hits):
                if self.pages.get(key) != page and (key in self.pages or page in self.live):
                    raise ValueError(f"Wrong physical prefix for {rid}")
                self.confirm(page, "confirmed_lookup")
        elif kind == "cache_evict" and e["level"] == 1:
            key, page = e["key"], e["page"]
            if key in self.pages or page in self.live:
                if self.pages.pop(key, None) != page:
                    raise ValueError("Mismatched L1 eviction")
                _, confirmed = self.live.pop(page)
                if not confirmed:
                    self.counts["evicted_unconfirmed"] += 1
                    self.counts["evicted_capacity_unconfirmed"] += e["reason"] == "capacity"

    def finish(self, waits):
        counts = self.counts.copy()
        counts["unresolved"] = sum(not confirmed for _, confirmed in self.live.values())
        counts["confirmed"] = counts["confirmed_lookup"] + counts["confirmed_recovery"]
        left = sorted(a for a, b in waits)
        right = sorted(b for a, b in waits)
        counts["started_during_stage_wait"] = sum(
            bisect_right(left, t) > bisect_right(right, t) for t in self.starts)
        if counts["prefetched"] != sum(counts[k] for k in ("confirmed", "evicted_unconfirmed", "unresolved")):
            raise ValueError("Prefetch lifecycle counts do not balance")
        return counts


def describe(values):
    xs = list(values)
    return dict(quantiles(xs), mean=fmean(xs) if xs else None, max=max(xs, default=None))


def ttft_tail(rows):
    """Attribute the client quantile to the same interpolated requests, including direct landings."""
    ordered = sorted(rows, key=lambda r: (r["ttft_ms"], r["client_id"]))
    lo, rem = divmod(99 * (len(ordered) - 1), 100)
    endpoints = [(ordered[lo], (100 - rem) / 100)]
    if rem:
        endpoints.append((ordered[lo + 1], rem / 100))
    p99 = sum(w * r["ttft_ms"] for r, w in endpoints)
    phases = {k: sum(w * r["phases_ms"][k] for r, w in endpoints) for k in PHASES}
    # Client and server clocks need not be aligned. This residual also
    # includes work outside the server's request -> first D token span.
    phases["client_residual"] = p99 - sum(phases.values())
    return dict(p99_ms=p99, phases_ms=phases,
                endpoints=[dict(client_id=r["client_id"], weight=w, ttft_ms=r["ttft_ms"])
                           for r, w in endpoints])


def analyze(events, clients):
    """Use the original request wire only. Rebuilds must not extend TTFT."""
    if not clients:
        raise ValueError("Expected at least one request")
    tracker, stamps, tokens = Prefetch(), defaultdict(dict), Counter()
    for e in events:
        kind, role, rid, t = e["kind"], e.get("role"), e.get("rid"), e["time"]
        if not math.isfinite(t) or kind in ("fatal", "reset", "config"):
            raise ValueError("Invalid or mixed trace")
        tracker.observe(e)
        if rid not in clients:
            if kind == "request" or (role == "D" and kind in (
                    "token", "cache_ref", "cache_lookup", "recover", "reserve_decision")):
                raise ValueError(f"Unknown request {rid}")
            continue
        times = stamps[rid]
        if kind == "request":
            if e["client_id"] != clients[rid]["client_id"] or "request" in times:
                raise ValueError("Wrong request mapping")
            times["request"] = t
        elif role == "P" and kind == "prefill_step":
            times["prefill"] = t
        elif role == "D":
            if kind == "state" and e["state"] in ("wait_reserve", "reserved", "wait_promote", "commit"):
                if e["state"] in times:
                    raise ValueError(f"Repeated request stage for {rid}")
                times[e["state"]] = t
            elif kind == "reserve_decision":
                times["cpu_pages"] = e["cpu_pages"]
                times["staged_l2_pages"] = e.get("staged_l2_pages", 0)
            elif kind == "cache_lookup":
                if "lookup" in times:
                    raise ValueError(f"Repeated grant lookup for {rid}")
                times["lookup"] = t
                times["lookup_staged"] = e.get("staged_l2_pages", 0)
            elif kind == "occupancy" and e["reason"] == "promotion":
                times["promoting"] = t
            elif kind == "token":
                if e["index"] != tokens[rid]:
                    raise ValueError(f"Wrong token order for {rid}")
                if not tokens[rid]:
                    times["first"] = t
                tokens[rid] += 1

    waits, rows = [], []
    for rid, r in clients.items():
        t = stamps[rid]
        required = {"request", "wait_reserve", "lookup", "reserved", "prefill", "commit", "first", "cpu_pages"}
        if not required <= t.keys() or tokens[rid] != len(r["token_times_s"]):
            raise ValueError(f"Incomplete trace for {rid}")
        ready = max(t["reserved"], t["prefill"])
        stage, promoting = t.get("wait_promote", t["commit"]), t.get("promoting", t["commit"])
        if t["staged_l2_pages"] != t["lookup_staged"]:
            raise ValueError(f"Staged L2 grants disagree with lookup for {rid}")
        staged = t["cpu_pages"] + t["staged_l2_pages"] > 0
        if any((k in t) != staged for k in ("wait_promote", "promoting")):
            raise ValueError(f"Inconsistent CPU landing for {rid}")
        if staged:
            waits.append((stage, promoting))
        # P runs concurrently with the reservation. Count only its remaining
        # time after D's grant. Stage intervals exclude the initial D2H.
        points = [t["request"], t["wait_reserve"], t["reserved"], ready, stage,
                  promoting, t["commit"], t["first"]]
        phases = {k: (b-a)*1000 for k, a, b in zip(PHASES, points, points[1:])}
        if min(phases.values()) < 0:
            raise ValueError(f"Out-of-order request stages for {rid}")
        gaps = intervals_ms(r)
        rows.append(dict(client_id=r["client_id"], cpu_pages=t["cpu_pages"], staged_l2_pages=t["staged_l2_pages"],
                         ttft_ms=r["token_times_s"][0]*1000, tpot_ms=fmean(gaps) if gaps else None,
                         max_gap_ms=max(gaps, default=None), phases_ms=phases))
    counts = tracker.finish(waits)
    counts.update(requests=len(rows), staged_requests=len(waits),
                  staged_pages=sum(r["cpu_pages"] + r["staged_l2_pages"] for r in rows))
    # Promotion statistics are conditional on staging. Do not inject zeros
    # from the direct path into the queueing or copy distributions.
    phases = {k: describe(r["phases_ms"][k] for r in rows if r["cpu_pages"] or r["staged_l2_pages"] or
                          k not in ("promotion_wait", "promotion_to_commit")) for k in PHASES}
    return dict(counts=dict(counts), phases_ms=phases, requests=rows, ttft_tail=ttft_tail(rows))


def build(roots, versions=None, suites=None, seeds=None):
    out = {}
    for root in roots:
        by_suite = out[str(root)] = {}
        config = json.loads((root / "matrix.json").read_bytes())
        for suite in config["suites"]:
            name = suite["name"]
            if suites and name not in suites:
                continue
            group = load_matrix([root], versions or suite["variants"], [name], seeds)[name]
            by_version = by_suite[name] = {}
            for version in group["versions"]:
                runs, totals = {}, Counter()
                for seed, variants in group["runs"].items():
                    item = variants[version]
                    folder = root / item["directory"]
                    with (folder/"results.jsonl").open("rb") as f:
                        clients = {r["request_id"]: r for r in map(json.loads, f)}
                    if (version == "V1" or item["success_rate"] != 1 or
                            len(clients) != item["requests"] or not all(clients)):
                        raise ValueError(f"Expected complete successful V2 requests in {folder}")
                    with (folder/"events.jsonl").open("rb") as f:
                        header = json.loads(next(f))
                        if header["kind"] != "config" or header["config"]["variant"] != version:
                            raise ValueError(f"Wrong trace in {folder}")
                        runs[seed] = analyze(map(json.loads, f), clients)
                    runs[seed].update(directory=item["directory"], plan_sha256=item["plan_sha256"])
                    totals.update(runs[seed]["counts"])
                by_version[version] = dict(totals=dict(totals), seeds=runs)
        if not by_suite or set(suites or []) - by_suite.keys():
            raise ValueError(f"Missing requested suite in {root}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--suites", nargs="+")
    p.add_argument("--versions", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    payload = dict(unit="D L2->L1 prefetch completion, confirmed at most once",
                   unresolved="Resident and unconfirmed at trace end, not a known loss",
                   phases_ms="Server events. Promotion phases only for CPU landings. Not DMA busy time.",
                   ttft_tail="Phases of the client P99 endpoints, weighted by their interpolation weights.",
                   roots=build(args.roots, args.versions, args.suites, args.seeds))
    result = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result+"\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
