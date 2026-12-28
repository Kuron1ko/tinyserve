"""Measure one TinyServe V2 replay from worker events and client results.

Workers share a host monotonic clock. Client latency comes from client rows
only. Use one replay per event log, optionally preceded by warmup requests.
Zero counts are observations. A missing sample or zero denominator is null.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


GIB = 1 << 30
MIB = 1 << 20


def ratio(n, d):
    return n / d if d else None


def distribution(values):
    xs = sorted(x for x in values if x is not None)

    def percentile(q):
        if not xs:
            return None
        index = q * (len(xs) - 1)
        lo = int(index)
        return xs[lo] + (index - lo) * (xs[min(lo+1, len(xs)-1)] - xs[lo])

    return dict(n=len(xs), mean=ratio(sum(xs), len(xs)), p50=percentile(.50),
                p95=percentile(.95), p99=percentile(.99), max=xs[-1] if xs else None)


def durations(events):
    """Sum elapsed times and separately report the union of their intervals."""
    spans = sorted((e["time"] - e["elapsed_ms"] / 1000, e["time"]) for e in events
                   if e.get("elapsed_ms") is not None)
    union = 0
    right = -math.inf
    for a, b in spans:
        union += max(0, b - max(right, a))
        right = max(b, right)
    samples = [e["elapsed_ms"] for e in events if e.get("elapsed_ms") is not None]
    return dict(**distribution(samples), sum=sum(samples), union=1000*union)


def _bind(events, results):
    """Join even requests that failed before their first SSE frame."""
    clients = {row["client_id"]: row for row in results}
    if len(clients) != len(results):
        raise ValueError("Duplicate client_id in results")
    by_rid = {row["request_id"]: row for row in results if row.get("request_id")}
    data = []
    last_token = {}
    for e in events:
        if e["kind"] == "config":
            continue
        rid = e.get("rid")
        if isinstance(rid, str) and rid.startswith("rebuild:"):
            rid = rid[len("rebuild:"):].rsplit(":", 1)[0]
            e = dict(e, rid=rid, recovery=True)
        if e["kind"] == "request" and e.get("client_id") in clients:
            row = clients[e["client_id"]]
            if row.get("request_id") and row["request_id"] != rid:
                raise ValueError(f"Mismatched request ID for {row['client_id']}")
            by_rid[rid] = row
        if e["kind"] == "token":
            # Only the end of the observation window needs token events.
            last_token[rid] = max(e["time"], last_token.get(rid, -math.inf))
        elif e["kind"] == "cache_ref" and e["role"] == "D":
            data.append(e)
        elif e["kind"] not in ("cache_ref", "location", "decode_step", "metrics", "phase"):
            data.append(e)
    data.sort(key=lambda e: e["time"])
    observed = {e["rid"] for e in data if e.get("rid") in by_rid}
    if not observed:
        raise ValueError("No server requests match the client results")
    start = next(e["time"] for e in data if e.get("rid") in observed)
    measured = []
    initial = {}
    for e in data:
        if e["time"] < start:
            if e["kind"] == "cache_idle":
                initial[e["role"], e["level"]] = dict(e, time=start)
            continue
        if e.get("rid") is None or e["rid"] in observed:
            measured.append(e)
    # Idle metrics after the last request must not artificially extend the
    # eviction observation window when the server is left running.
    last = next(e["time"] for e in reversed(measured) if e.get("rid") in observed)
    end = max([last] + [last_token[r] for r in observed if r in last_token])
    measured = [e for e in measured if e["time"] <= end]
    return [*initial.values(), *measured], {r: by_rid[r] for r in observed}, start, end


def _stalls(events, n, end):
    pauses = Counter()
    outcomes = Counter()
    resumed = set()
    protected = set()
    over = set()
    closed = []
    unfinished = []
    pending = {}
    reasons = {e["rid"]: str(e.get("error")) for e in events if e["kind"] == "error"}
    for e in events:
        if e["kind"] != "stall":
            continue
        rid, event = e["rid"], e["stall_event"]
        if e["over_threshold"]:
            over.add(rid)
        if e["was_protected"]:
            protected.add(rid)
        if e.get("resume_result"):
            outcomes[e["resume_result"]] += 1
            resumed.discard(rid)
        if event == "resume":
            resumed.add(rid)
        if event == "pause":
            pauses[rid] += 1
            pending.setdefault(rid, e["stall_since"])
        elif event in ("progress", "finish"):
            pending.pop(rid, None)
            if event == "progress":
                closed.append(e["stall_ms"])
            else:
                unfinished.append(dict(rid=rid, reason=reasons.get(rid, "terminated"),
                                       stall_ms=e["stall_ms"]))
    for rid, since in pending.items():
        if end - since > 5:
            over.add(rid)
        unfinished.append(dict(rid=rid, reason="end_of_log", stall_ms=1000*(end-since)))
    repeated = sum(count >= 2 for count in pauses.values())
    resolved = outcomes["progress"] + outcomes["preempted"]
    return dict(pauses=sum(pauses.values()), preempted_requests=len(pauses),
                preempted_fraction=ratio(len(pauses), n), repeated_requests=repeated,
                repeat_rate=ratio(repeated, len(pauses)), closed_stall_ms=distribution(closed),
                unfinished_stalls=unfinished, protected_requests=len(protected),
                over_threshold_requests=len(over), over_threshold_fraction=ratio(len(over), n),
                over_threshold_preempted_fraction=ratio(len(over), len(pauses)),
                resolved_resumes=resolved, unfinished_resumes=outcomes["unfinished"] + len(resumed),
                no_progress_resumes=outcomes["preempted"],
                no_progress_rate=ratio(outcomes["preempted"], resolved))


def _preemption(events):
    # Keep forecasts apart from confirmed completions. Plans without completions
    # contribute to decision latency, never to actual release or write counts.
    plans, done, recovery = [], [], []
    by_id = {}
    for e in events:
        if e["kind"] == "preempt_plan":
            plans.append(e)
            by_id[e.get("decision_id")] = e
        elif e["kind"] == "preempt_done":
            plan = by_id.pop(e.get("decision_id"), {})
            done.append(dict(e, deficit=e.get("deficit", plan.get("deficit")),
                             cancelled_need=e.get("cancelled_need", plan.get("cancelled_need", 0))))
        elif e["kind"] == "recover":
            recovery.append(e)

    def summarize(chosen, confirmed):
        p = sum(len(e["victims"]) for e in confirmed)
        r = sum(e["release_pages"] for e in confirmed)
        w = sum(e["writeback_pages"] for e in confirmed)
        gaps = [max(0, e["deficit"] - e["cancelled_need"]) for e in confirmed]
        diffs = [e["release_pages"] - gap for e, gap in zip(confirmed, gaps)]
        return dict(decisions=len(chosen), completed=len(confirmed), pauses=p,
                    joint_decisions=sum(any(len(g) > 1 for g in e["groups"]) for e in chosen),
                    release_pages=r, writeback_pages=w, bytes=sum(e["bytes"] for e in confirmed),
                    recompute_requests=sum(len(e.get("recompute", [])) for e in confirmed),
                    cancelled_need=sum(e["cancelled_need"] for e in confirmed),
                    pauses_per_released_page=ratio(p, r), writes_per_released_page=ratio(w, r),
                    pauses_per_completed_event=ratio(p, len(confirmed)), released_per_pause=ratio(r, p),
                    excess_pages=sum(max(0, diff) for diff in diffs),
                    zero_release_events=sum(e["release_pages"] == 0 for e in confirmed),
                    unresolved_events=sum(diff < 0 for diff in diffs),
                    fallbacks=dict(Counter(e["fallback"] for e in chosen if e.get("fallback"))),
                    paths=dict(Counter(e["path"] for e in chosen)),
                    decision_ms=distribution(e["decision_ms"] for e in chosen),
                    preemption_ms=durations(confirmed))

    report = dict(all=summarize(plans, done), recovery_ms=durations(recovery),
                  recovery_bytes=sum(e.get("bytes", 0) for e in recovery),
                  recovery_sources=dict(Counter(e["source"] for e in recovery)))
    for name, single in (("single", True), ("multi", False)):
        report[name] = summarize([e for e in plans if (e["deficit"] == 1) == single],
                                 [e for e in done if (e["deficit"] == 1) == single])
    return report


def _waits(events):
    starts = {"wait_reserve": "reserved", "wait_promote": "promoted",
              "wait_expand": "expanded", "first_kv": "first_decode"}
    pending, elapsed = {}, defaultdict(list)
    received = set()
    for e in events:
        if e["role"] != "D" or e["kind"] != "state":
            continue
        state, rid, now = e["state"], e["rid"], e["time"]
        if state == "first_kv":
            if rid in received:
                continue
            received.add(rid)
        if state in starts:
            pending.setdefault((rid, starts[state]), now)
        elif (rid, state) in pending:
            elapsed[state].append((now - pending.pop((rid, state))) * 1000)
    return {f"{a}_to_{b}_ms": dict(**distribution(elapsed[b]),
                                   incomplete=sum(key[1] == b for key in pending))
            for a, b in starts.items()}


def _client_latency(rows):
    successes = [r for r in rows if r["ok"]]
    times = [r["token_times_s"] for r in successes if r.get("token_times_s")]
    return dict(requests=len(rows), succeeded=len(successes), success_rate=ratio(len(successes), len(rows)),
                ttft_ms=distribution(t[0]*1000 for t in times),
                first_to_second_ms=distribution((t[1]-t[0])*1000 for t in times if len(t) > 1))


def _physical_usage(refs, grants, first_decode, end):
    """Charge a shared page once, in equal shares across all live references.

    The primitive of 1/refcount for one physical page lets a grant and a
    release settle just that request's share. An unrelated reader joining
    the page does not require walking all its existing owners.
    """
    times = defaultdict(float)
    cumulative = defaultdict(float)
    counts = Counter()
    leases = defaultdict(dict)
    active = set()
    first_pin = {}
    area = defaultdict(float)
    held = defaultdict(float)

    def accrue(page, now):
        if counts[page]:
            cumulative[page] += (now-times[page]) / counts[page]
        times[page] = now
        return cumulative[page]

    def close(rid, now):
        active.discard(rid)
        if leases[rid]:
            held[rid] += now-first_pin[rid]
        for page, since in leases[rid].items():
            area[rid] += accrue(page, now) - since

    timeline = list(refs) + list(grants.values()) + list(first_decode.values())
    for e in sorted(timeline, key=lambda x: x["time"]):
        rid, now = e["rid"], e["time"]
        if e["kind"] == "reserve_decision":
            active.add(rid)
            if leases[rid]:
                first_pin[rid] = now
            for page in leases[rid]:
                leases[rid][page] = accrue(page, now)
            continue
        if e["kind"] == "state":
            if rid in active:
                close(rid, now)
            continue
        page = e["page"], e["version"]
        current = accrue(page, now)
        if e["action"] == "release":
            since = leases[rid].pop(page)
            counts[page] -= 1
            if rid in active:
                area[rid] += current - since
                if not leases[rid]:
                    held[rid] += now-first_pin.pop(rid)
        else:
            if rid in active and not leases[rid]:
                first_pin[rid] = now
            leases[rid][page] = current
            counts[page] += 1
        if counts[page] != e["refs"]:
            raise ValueError(f"Unbalanced D cache references for page {page}")
    for rid in list(active):
        close(rid, end)
    return area, held


def _reservation(events, clients, results, end, pauses):
    grants = {}
    pages = defaultdict(float)
    prev, area, held = {}, defaultdict(float), defaultdict(float)
    started = {}
    refs = []
    batches, copies = [], []
    stage = peak_stage = 0
    failures = Counter()

    def integrate(rid, now):
        if rid in grants and rid not in started:
            dt = now - prev[rid]
            if pages[rid] > 0:
                area[rid] += dt * pages[rid]
                held[rid] += dt
            prev[rid] = now

    for e in events:
        if e["role"] != "D":
            continue
        rid, kind, now = e.get("rid"), e["kind"], e["time"]
        if kind == "cache_ref":
            refs.append(e)
        elif kind == "reserve_decision" and rid not in grants:
            grants[rid] = e
            prev[rid] = now
        elif kind == "occupancy" and rid not in started:
            integrate(rid, now)
            pages[rid] += e["delta"]
            if pages[rid] < 0:
                raise ValueError(f"Negative GPU occupancy for {rid}")
        elif kind == "state" and e["state"] == "first_decode":
            integrate(rid, now)
            started.setdefault(rid, e)
        elif kind == "stage_pages":
            stage += e["delta"]
            if stage < 0:
                raise ValueError("Negative CPU staging occupancy")
            peak_stage = max(peak_stage, stage)
        elif kind == "stage_copy":
            copies.append(e)
        elif kind == "decode_batch" and e["batch"] > 0:
            batches.append(e["batch"])
        elif kind == "error":
            failures[str(e["error"])] += 1
    for rid in grants:
        integrate(rid, end)
    exclusive = sum(area[rid]*e["page_bytes"]/GIB for rid, e in grants.items())
    if refs:
        area, held = _physical_usage(refs, grants, started, end)
    # Include refusals and requests that never consumed a GPU page as zero.
    areas = {rid: area[rid]*e["page_bytes"]/GIB for rid, e in grants.items()}
    total = sum(areas.values())
    successful = sum(x for rid, x in areas.items() if clients[rid]["ok"])
    by_path = {}
    for layer in ("cpu", "gpu"):
        rids = [r for r in grants if grants[r]["layer"] == layer]
        by_path[layer] = dict(**_client_latency([clients[r] for r in rids]),
                              occupancy_gib_s=distribution(areas[r] for r in rids),
                              held_ms=distribution(held[r]*1000 for r in rids))
    return dict(grants=len(grants), paths=by_path,
                stage_fraction=ratio(by_path["cpu"]["requests"], len(grants)),
                stage_peak_pages=peak_stage, stage_final_pages=stage,
                stage_bytes=sum(e["bytes"] for e in copies), stage_copy_ms=durations(copies),
                locked_pages=sum(e["locked_pages"] for e in grants.values()),
                gpu_page_ms=sum(area.values())*1000, occupancy_gib_s=total,
                exclusive_occupancy_gib_s=exclusive,
                occupancy_source="physical_refcounts" if refs else "exclusive_deltas",
                occupancy_gib_s_per_request=ratio(total, len(results)),
                occupancy_gib_s_per_success=ratio(successful, sum(r["ok"] for r in results)),
                held_ms=distribution([1000*held[r] for r in grants] + [0]*(len(results)-len(grants))),
                still_held=sum(pages[r] > 0 for r in grants if r not in started),
                waits=_waits(events), effective_batch=distribution(batches),
                pauses_per_1000_decode_steps=ratio(1000*pauses, len(batches)), errors=dict(failures))


def _transfers(events, n):
    totals = Counter({"L1->L2": 0, "L2->L1": 0, "P->D": 0})
    for e in events:
        if e["kind"] == "transfer" and e["role"] == "P":
            totals["P->D"] += e["bytes"]
        elif e["kind"] in ("cache_move", "stage_copy"):
            totals[e["direction"]] += e["bytes"]
        elif e["kind"] == "preempt_done":
            totals["L1->L2"] += e["bytes"]
        elif e["kind"] == "recover" and e["source"] == "host":
            totals["L2->L1"] += e["bytes"]
    return {k: dict(bytes=v, gib=v/GIB, mib_per_request=ratio(v/MIB, n))
            for k, v in totals.items()}


def _cache(events, clients, results):
    # Chain keys include all ancestors, so a historical hit on a page means
    # the same bytes occurred at the same position in its prefix. Only count
    # pages whose computation or successful lookup was already observed.
    known = set()
    sessions = defaultdict(set)
    requests = {}
    hits = {}
    queue = []
    first_step = set()
    global_history = session_history = recovery_tokens = 0
    total = l1 = l2 = possible = saved = saved_gpu = 0
    reusable_requests = 0
    prefix_groups = defaultdict(list)
    for e in events:
        kind, rid = e["kind"], e.get("rid")
        if kind == "request":
            requests.setdefault(rid, e)
        if e["role"] != "P" or rid not in clients:
            continue
        row = clients[rid]
        local = sessions[row["session_id"]]
        if kind == "cache_lookup" and e.get("reason", "demand") == "demand" and rid not in hits:
            keys = e["keys"]
            block = requests.get(rid, {}).get("block_size", 256)
            limit = min(len(keys), e.get("limit", len(keys)))
            levels = e["levels"]
            if len(levels) > limit or e["matched_tokens"] != len(levels)*block:
                raise ValueError(f"Inconsistent cache lookup counts for {rid}")
            def historical(seen):
                return next((i for i in range(limit) if keys[i] not in seen), limit) * block
            reusable = historical(local) if row["turn"] else 0
            prior = historical(known)
            matched = len(levels)*block
            total += row["prompt_tokens"]
            l1 += block*levels.count(1)
            l2 += block*levels.count(2)
            possible += reusable
            saved += min(matched, reusable)
            saved_gpu += block*levels[:reusable//block].count(1)
            reusable_requests += bool(reusable)
            if row["turn"]:
                prefix_groups[reusable].append(row)
            hits[rid] = keys, block, matched, prior, reusable
            local.update(keys[:len(levels)])
            known.update(keys[:len(levels)])
        elif kind == "prefill_reuse":
            keys, block, matched, prior, reusable = hits[rid]
            stop = matched + e["tokens"]
            if e["start"] != matched or stop <= matched or stop % block or stop >= row["prompt_tokens"]:
                raise ValueError(f"Invalid P reuse span for {rid}")
            l2 += e["tokens"]
            saved += min(stop, reusable) - min(matched, reusable)
            local.update(keys[matched//block:stop//block])
            known.update(keys[matched//block:stop//block])
            hits[rid] = keys, block, stop, prior, reusable
        elif kind == "prefill_step":
            if e.get("recovery"):
                recovery_tokens += e["tokens"]
                continue
            if rid not in first_step:
                first_step.add(rid)
                if rid in requests:
                    queue.append((e.get("start_s", e["time"]) - requests[rid]["time"]) * 1000)
            if rid not in hits:
                continue
            keys, block, matched, prior, reusable = hits[rid]
            start = e["start"]
            stop = start + e["tokens"]
            # A partially executed request earns credit only for spans
            # actually forwarded, even if its theoretical miss is longer.
            global_history += max(0, min(stop, prior) - max(matched, start))
            session_history += max(0, min(stop, reusable) - max(matched, start))
            completed_pages = keys[start//block:stop//block]
            local.update(completed_pages)
            known.update(completed_pages)

    management = defaultdict(list)
    for e in events:
        if e["kind"] == "management":
            management[e["operation"]].append(e)
    n = len(results)
    base = dict(lookups=len(hits), without_lookup=n-len(hits),
                failed_before_lookup=sum(not r["ok"] for r in results)
                                     - sum(not clients[r]["ok"] for r in hits),
                prompt_tokens=total, l1_tokens=l1, l2_tokens=l2,
                hit_rate=ratio(l1+l2, total), gpu_hit_rate=ratio(l1, total),
                cpu_conditional_hit_rate=ratio(l2, total-l1),
                history_recomputed_tokens=global_history,
                history_recomputed_per_request=ratio(global_history, n),
                recovery_recomputed_tokens=recovery_tokens,
                transfers=_transfers(events, n), queue_to_first_prefill_ms=distribution(queue),
                management_ms={k: dict(**durations(rows), cpu_per_request=ratio(
                    sum(e["cpu_ms"] for e in rows), n)) for k, rows in management.items()})
    continuation = [r for r in results if r["turn"] > 0]
    revisit = dict(continuation=_client_latency(continuation), reusable_requests=reusable_requests,
                   by_reusable_tokens={str(k): _client_latency(rows) for k, rows in prefix_groups.items()},
                   reusable_tokens=possible, saved_tokens=saved, saved_l1_tokens=saved_gpu,
                   hit_rate=ratio(saved, possible), l1_hit_rate=ratio(saved_gpu, possible),
                   recomputed_tokens=session_history,
                   recomputed_per_continuation=ratio(session_history, len(continuation)))
    return base, revisit


# A host-saturated fallback drops a recomputable idle L1 leaf. Its next
# demand is observable just like any other eviction under capacity pressure.
HISTORY_EVICTION_REASONS = ("watermark", "capacity", "host_saturated")


def _evictions(events, end, window_s, base):
    """Score completed evictions, excluding right-censored windows.

    A miss still counts as an access. Demand on P and D is kept separate
    because the replicas are local and their retention policies independent.
    """
    demand = defaultdict(list)
    last = {}
    integral = Counter()
    for e in events:
        role, now = e["role"], e["time"]
        if e["kind"] == "cache_lookup" and e.get("reason", "demand") == "demand":
            for key in e["keys"][:e.get("limit")]:
                demand[role, key].append(now)
        elif e["kind"] == "cache_idle":
            k = (role, e["level"])
            since, size = last.get(k, (now, 0))
            integral[k] += size * (now - since)
            last[k] = now, e["pages"] * e["page_bytes"]
    for key, (since, size) in last.items():
        integral[key] += size * (end - since)

    observed, wrong, censored = Counter(), Counter(), Counter()
    reload_bytes = Counter()
    for e in events:
        role, now = e["role"], e["time"]
        if e["kind"] == "cache_move" and e["direction"] == "L2->L1":
            reload_bytes[role] += e["bytes"]
        if e["kind"] != "cache_evict" or e["reason"] not in HISTORY_EVICTION_REASONS:
            continue
        key = role, e["level"]
        if now + window_s > end:
            censored[key] += 1
            continue
        observed[key] += 1
        uses = demand[role, e["key"]]
        i = bisect_right(uses, now)
        if i < len(uses) and uses[i] <= now + window_s:
            wrong[key] += 1

    def counts(keys):
        n = sum(observed[k] for k in keys)
        misses = sum(wrong[k] for k in keys)
        return dict(observed=n, wrong=misses, wrong_eviction_rate=ratio(misses, n),
                    censored=sum(censored[k] for k in keys))

    levels = {}
    for level in (1, 2):
        by_worker = {role: counts([(role, level)]) for role in ("P", "D")}
        # Only P can skip Prefill work. Do not attribute P's savings to D's
        # capacity, or double-count pages backed on both tiers.
        occupancy = integral["P", level] / GIB
        levels[f"L{level}"] = dict(**counts([("P", level), ("D", level)]), by_worker=by_worker,
                                   p_idle_gib_s=occupancy, d_idle_gib_s=integral["D", level]/GIB,
                                   p_saved_tokens_per_gib_s=ratio(base[f"l{level}_tokens"], occupancy))
    return dict(window_s=window_s, layers=levels, history_eviction_reasons=list(HISTORY_EVICTION_REASONS),
                reload_bytes={role: reload_bytes[role] for role in ("P", "D")})


def _gap_groups(results, window_s):
    groups = defaultdict(list)
    previous = {}
    for row in sorted(results, key=lambda r: (r["session_id"], r["turn"])):
        sid = row["session_id"]
        prev = previous.get(sid)
        if row["turn"] and prev and "actual_send_s" in row and "actual_send_s" in prev:
            gap = row["actual_send_s"] - prev["actual_send_s"] - prev["duration_s"]
            groups["within_window" if gap <= window_s else "after_window"].append(row)
        previous[sid] = row
    return {k: _client_latency(rows) for k, rows in groups.items()}


def analyze(events, results, window_s=30.0):
    """Analyze one replay given iterables of decoded JSON objects."""
    if not math.isfinite(window_s) or window_s <= 0:
        raise ValueError("Expected a finite, positive eviction window in seconds")
    results = list(results)
    events, clients, start, end = _bind(events, results)
    n = len(results)
    base, revisit = _cache(events, clients, results)
    revisit.update(_evictions(events, end, window_s, base))
    revisit["by_return_gap"] = _gap_groups(results, window_s)
    stalls = _stalls(events, n, end)
    return dict(requests=n, matched_requests=len(clients), duration_s=end-start,
                v2_0=base, v2_1=_reservation(events, clients, results, end, stalls["pauses"]),
                v2_2a=stalls, v2_2b=_preemption(events), v2_3=revisit)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path} line {line_no}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--window-s", type=float, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = analyze(read_rows(args.events), read_rows(args.results), args.window_s)
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(data + "\n", encoding="utf-8")
    print(f"{report['matched_requests']}/{report['requests']} requests matched. Wrote {args.output}")


if __name__ == "__main__":
    main()
