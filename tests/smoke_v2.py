"""Exercise a running V2 pair via HTTP, then reconcile the worker trace.

python tests/smoke_v2.py --trace artifacts/v2/events.jsonl --output artifacts/v2/smoke.json

Run on the server host with a dedicated, quiescent V2 instance, reset enabled.
A slow or missing worker, missing event, truncated response, or leaked page is a
test failure. Resets clear cache state. The final group stays on the server.
"""
import argparse
import json
import random
import time
from collections import Counter
from math import ceil
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def one(items, description):
    check(len(items) == 1, f"Expected exactly one {description}, got {len(items)}")
    return items[0]


def tokens(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(100, 2000) for _ in range(n)]


class Smoke:
    def __init__(self, args, report):
        self.args, self.report = args, report
        self.http = build_opener(ProxyHandler({}))
        self.trace_offset = args.trace.stat().st_size
        self.url = args.url.rstrip("/")

    def open(self, path, body=None, url=None):
        data = json.dumps(body).encode() if body is not None else None
        request = Request((url or self.url).rstrip("/") + path, data=data,
                          headers={"Content-Type": "application/json"})
        try:
            return self.http.open(request, timeout=self.args.timeout)
        except HTTPError as exc:
            raise RuntimeError(f"{path}: HTTP {exc.code} {exc.read().decode()}") from exc

    def json(self, path, body=None):
        with self.open(path, body) as response:
            return json.load(response)

    def reset(self, label, variant, **overrides):
        changes = dict(variant=variant, gpu_pages_p=0, gpu_pages_d=0, cpu_pages=16,
                       gpu_high=.95, gpu_low=.8, cpu_high=.95, cpu_low=.8,
                       pressure_factor=1.5, headroom_tokens=0, efloor_blocks=1, prefetch_k=0)
        changes.update(overrides)
        reset = self.json("/v2/reset", changes)
        cfg = reset["config"]
        check(reset["status"] == "ok" and all(cfg[k] == v for k, v in changes.items()),
              f"Reset rejected or changed settings for {label}: {reset}")
        self.block = cfg["block_size"]
        self.chunk = cfg["prefill_chunk_tokens"]
        self.limit = cfg["max_model_len"]
        self.group = dict(label=label, generation=reset["generation"], settings=changes, requests=[])
        self.report["groups"].append(self.group)
        self.report.update(block_size=self.block, chunk=self.chunk, model=cfg["model"])
        print(f"[{label}] {variant}, generation {reset['generation']}", flush=True)

    def stream(self, name, ids, count, url=None):
        check(len(ids) + count <= self.limit,
              f"Context too short for {name}, need {len(ids) + count} tokens")
        return self.open("/v1/completions", dict(prompt=ids, max_tokens=count, temperature=0.,
                         stream=True, ignore_eos=True, return_token_ids=True,
                         x_request_id=name, x_session_id=self.group["label"]), url)

    def chunks(self, response):
        deadline = time.monotonic() + self.args.timeout
        for line in response:
            if time.monotonic() > deadline:
                raise TimeoutError("SSE exceeded the smoke deadline")
            line = line.strip()
            if not line:
                continue
            check(line.startswith(b"data:"), f"Unexpected SSE line: {line[:256]}")
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            item = json.loads(data)
            check("error" not in item, f"Server error: {item}")
            yield item
        raise RuntimeError("Incomplete stream, missing [DONE]")

    def complete(self, name, ids, count=4, url=None):
        with self.stream(name, ids, count, url) as response:
            frames = list(self.chunks(response))
        check(len(frames) == count, f"{name}: got {len(frames)}/{count} tokens")
        rid = frames[0]["id"]
        output = [item["x_token_id"] for item in frames]
        check(all(item["id"] == rid for item in frames), f"{name}: mixed streams")
        check(frames[-1]["choices"][0]["finish_reason"] == "length"
              and frames[-1]["token_ids"] == output
              and frames[-1]["usage"]["completion_tokens"] == count
              and frames[-1]["usage"]["prompt_tokens"] == len(ids), f"{name}: truncated generation")
        return rid, output

    def idle(self):
        # Compare monotonic timestamps on this loopback host. A cached idle
        # sample taken before we sent the request is not proof of cleanup.
        after = time.monotonic()
        while time.monotonic() - after < self.args.timeout:
            result = self.json("/metrics")
            workers = result["workers"]
            if not result["inflight_requests"] and all(
                workers.get(role, {}).get("time", 0) > after
                and not any(workers[role].get(k, 0) for k in (
                    "requests", "waiting_admission", "pending_imports", "pending_kv_bytes",
                    "forward_inflight", "wait_reserve", "wait_promote", "wait_expand", "retracted"))
                and not any(workers[role]["cache"][k] for k in (
                    "kv_refs", "kv_io", "kv_pending", "kv_evicting", "kv_host_claimed"))
                for role in ("P", "D")
            ):
                for role in ("P", "D"):
                    worker, cache = workers[role], workers[role]["cache"]
                    check(cache["kv_gpu_available"] == worker["total_kv_blocks"]
                          == worker["free_kv_blocks"] + cache["kv_gpu_idle"],
                          f"{role}: orphan GPU page: {worker}")
                    check(cache["kv_host_free"] + cache["kv_host_history"]
                          == self.group["settings"]["cpu_pages"], f"{role}: orphan host page: {worker}")
                self.group["idle"] = {role: workers[role]["cache"] for role in ("P", "D")}
                return workers
            time.sleep(.05)
        raise TimeoutError(f"Waiting for fresh idle metrics: {result}")

    def collect(self):
        workers = self.idle()
        # /metrics is updated after the trace write. Diagnostic file writes
        # may be buffered; wait until both fresh metrics appear on disk.
        started = time.monotonic()
        while time.monotonic() - started < self.args.timeout:
            with self.args.trace.open("rb") as trace:
                trace.seek(self.trace_offset)
                payload = trace.read()
            payload = payload[:payload.rfind(b"\n")+1]
            events = [json.loads(line) for line in payload.splitlines() if line.strip()]
            if all(any(e.get("role") == role and e["kind"] == "metrics"
                       and e["time"] >= workers[role]["time"] for e in events) for role in ("P", "D")):
                self.trace_offset += len(payload)
                return events
            time.sleep(.1)
        raise TimeoutError("No fresh worker metrics on disk. Check --trace points at this server's trace.")

    def verify(self, events, name, rid, prompt, output, expected_p, expected_d,
               *, layer="gpu", cancel=False, expand=False):
        records = [e for e in events if e.get("rid") == rid]

        def select(role, kind, state=None):
            return [e for e in records if e["role"] == role and e["kind"] == kind
                    and (state is None or e["state"] == state)]

        def unique(role, kind, state=None):
            return one(select(role, kind, state), f"{name}/{role}/{kind}/{state}")

        check(not any(e["kind"] == "error" for e in records), f"{name}: server error")
        check(unique("global", "request")["client_id"] == name, f"{name}: trace ID mismatch")
        p = unique("P", "cache_lookup")
        d = unique("D", "cache_lookup")
        grant = unique("D", "reserve_decision")
        check(p["matched_tokens"] == expected_p and d["matched_tokens"] == expected_d,
              f"{name}: P/D hits {p['matched_tokens']}/{d['matched_tokens']}, expected {expected_p}/{expected_d}")
        check(grant["matched"] == expected_d and grant["layer"] == layer,
              f"{name}: unexpected grant {grant}")
        steps = select("P", "prefill_step")
        cursor = expected_p
        for step in steps:
            check(step["start"] == cursor and step["tokens"] > 0, f"{name}: gap in P work")
            cursor += step["tokens"]
        check(cursor == len(prompt), f"{name}: incomplete Prefill")
        sent = select("P", "transfer")
        received = select("D", "state", "received_chunk")
        n = len(sent)
        seq = list(range(n))
        check([e["chunk_seq"] for e in sent] == [e["chunk_seq"] for e in received] == seq,
              f"{name}: transfer and receive sequences differ")
        cursor = expected_d
        for send, recv in zip(sent, received):
            length = recv["received_tokens"] - cursor
            check(0 < length <= self.chunk and send["bytes"] == ceil(length/self.block)*grant["page_bytes"],
                  f"{name}: bad chunk size {length} or byte count {send}")
            cursor += length
        pages = ceil((len(prompt) - expected_d)/self.block)
        check(cursor == len(prompt) and sum(e["bytes"] for e in sent) == pages * grant["page_bytes"],
              f"{name}: data sent did not equal D misses")
        commit = unique("D", "state", "commit")
        generated = select("D", "token")
        check(generated and commit["time"] <= generated[0]["time"]
              and (not received or received[-1]["time"] <= commit["time"]),
              f"{name}: first token/commit order violated")
        check([e["index"] for e in generated] == list(range(len(generated)))
              and [e["token_id"] for e in generated[:len(output)]] == output,
              f"{name}: token sequence differs between server and client")
        if cancel:
            unique("D", "state", "cancelled")
            check(not generated[-1]["finished"], f"{name}: request finished before cancellation")
        else:
            unique("D", "state", "done")
            check(len(generated) == len(output) and generated[-1]["finished"], f"{name}: token count mismatch")
        unique("P", "state", "done")
        for role in ("P", "D"):
            balance = Counter()
            refs = select(role, "cache_ref")
            for e in refs:
                key = e["page"], e["version"]
                balance[key] += -1 if e["action"] == "release" else 1
                check(balance[key] >= 0, f"{name}/{role}: premature release")
            check(refs and all(v == 0 for v in balance.values()), f"{name}/{role}: unbalanced refs {balance}")
        if expand:
            check(select("D", "state", "expanded"), f"{name}: did not cross a Decode page")
        if layer == "cpu":
            for direction in ("L1->L2", "L2->L1"):
                size = sum(e["bytes"] for e in select("D", "stage_copy") if e["direction"] == direction)
                check(size == pages*grant["page_bytes"], f"{name}: missing {direction} stage bytes")
            check(sum(e["delta"] for e in select("D", "stage_pages")) == 0, f"{name}: host reservation leak")
        self.group["requests"].append(dict(name=name, rid=rid, prompt_tokens=len(prompt), output=output,
            matched_p=expected_p, matched_d=expected_d, layer=layer, l2_hits=[p["l2_pages"], d["l2_pages"]],
            chunks=n, transfer_pages=pages, commits=1, cancelled=cancel,
            expansions=len(select("D", "state", "expanded"))))
        print(f"  {name}: P/D hits={expected_p}/{expected_d}, transferred={pages} pages, {layer}", flush=True)
        return p, d

    def case(self, name, prompt, expected_p=0, expected_d=0, *, count=4, **kwargs):
        rid, output = self.complete(name, prompt, count)
        hits = self.verify(self.collect(), name, rid, prompt, output, expected_p, expected_d, **kwargs)
        return output, hits

    def run(self):
        check(self.json("/health")["status"] == "ok", "V2 is unhealthy")
        self.reset("incremental", "A")
        b, chunk = self.block, self.chunk
        check(chunk >= 2*b, "Set --prefill-chunk-tokens to at least two pages for cross-chunk grants")
        initial = tokens(2*chunk, 1)
        cold, _ = self.case("cold", initial, expand=True)
        full, _ = self.case("full", initial, len(initial)-b, len(initial), expand=True)
        check(full == cold, f"Full-hit output differs: {full} vs {cold}")

        # Reuse a full transfer chunk and only the first page of the next
        # chunk. One rewritten token invalidates its entire page and suffix.
        matched = chunk + b
        changed = initial.copy()
        changed[matched+1] += 1
        partial, _ = self.case("rewrite", changed, matched, matched)
        self.reset("rewrite-cold", "A")
        rebuilt, _ = self.case("recomputed", changed)
        check(partial == rebuilt, f"Rewritten-prefix output differs: {partial} vs {rebuilt}")
        if self.args.v1_url:
            for name, prompt, expected in (("initial", initial, cold), ("rewrite", changed, partial)):
                _, baseline = self.complete("v1-" + name, prompt, url=self.args.v1_url)
                check(expected == baseline, f"V1/{name} output differs: {expected} vs {baseline}")
            self.report["v1_regression"] = "passed"

        # Four prompt pages reach high water. Retain two in L1 and bring
        # one back on demand: further promotion would restart high-water drain.
        self.reset("history", "B0", gpu_pages_p=8, gpu_pages_d=8, gpu_high=.5, gpu_low=.25)
        history = tokens(4*b, 2)
        original, _ = self.case("park", history)
        restored, hits = self.case("promote", history, 3*b, 3*b)
        check(all(h["levels"] == [1, 1, 2] for h in hits), "Unexpected promotion source")
        check(original == restored, f"Reloaded prefix output differs: {restored} vs {original}")

        self.reset("staging", "B", gpu_pages_d=8, pressure_factor=10.)
        staged, _ = self.case("stage", history, layer="cpu", expand=True)
        check(staged == original, f"CPU landing output differs: {staged} vs {original}")

        self.reset("sharing", "D", gpu_pages_d=16)
        first = tokens(2*b + 1, 3)
        second = first.copy()
        second[-1] += 1
        # Wait for commit to establish immutable pages, then send a second
        # request while the first is still decoding. Disconnect the long one.
        with self.stream("cancel", first, 2*b) as slow:
            frame = next(self.chunks(slow))
            rid = frame["id"]
            shared_id, shared = self.complete("shared", second)
        events = self.collect()
        self.verify(events, "cancel", rid, first, [frame["x_token_id"]], 0, 0, cancel=True)
        self.verify(events, "shared", shared_id, second, shared, 2*b, 2*b)
        refs = [e for e in events if e.get("role") == "D" and e["kind"] == "cache_ref"]
        original_pages = {(e["page"], e["version"]) for e in refs
                          if e["rid"] == rid and e["action"] == "allocate"}
        shared_pages = {(e["page"], e["version"]) for e in refs
                        if e["rid"] == shared_id and e["action"] == "hit" and e["refs"] >= 2}
        check(len(shared_pages & original_pages) == 2, "The two Decode requests did not share two physical pages")
        self.group["concurrent_shared_pages"] = 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v1-url")
    parser.add_argument("--timeout", type=float, default=60.)
    args = parser.parse_args()
    if args.timeout <= 0 or args.trace.resolve() == args.output.resolve():
        parser.error("Use a positive timeout and separate trace/output paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(ok=False, groups=[], v1_regression="not requested")
    try:
        Smoke(args, report).run()
        report["ok"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Smoke {'passed' if report['ok'] else 'failed'}: {args.output}", flush=True)


if __name__ == "__main__":
    main()
