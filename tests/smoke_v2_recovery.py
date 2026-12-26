"""Real 1P1D recovery, comparing every delivered token to an unconstrained run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic, sleep

import httpx


def recovery_prompt(index, length):
    """Qwen's single-token capital letters and newline, e.g. A\nB\nC\n.

    Give each request a distinct repeating pattern. A constant arbitrary token
    can lead to a near tie even between two unconstrained BF16 runs, hiding
    whether a mismatch actually started at the recovery boundary.
    """
    motif = [token for j in range(3) for token in (32 + (3*index+j) % 26, 198)]
    return (motif * ((length + len(motif) - 1) // len(motif)))[:length]


def run(args):
    with httpx.Client(base_url=args.url, timeout=150, trust_env=False) as client:
        def idle():
            since = monotonic()
            while monotonic() < since + 10:
                workers = client.get("/metrics").raise_for_status().json()["workers"]
                if all(workers.get(role, {}).get("time", 0) > since and not workers[role]["requests"]
                       and not any(workers[role]["cache"][k] for k in
                                   ("kv_refs", "kv_host_claimed", "kv_pending", "kv_io"))
                       for role in ("P", "D")):
                    return
                sleep(.1)
            raise RuntimeError(f"Workers did not release recovery leases: {workers}")

        def generate(i):
            body = dict(prompt=recovery_prompt(i, args.length), ignore_eos=True, max_tokens=args.tokens,
                        temperature=0., return_token_ids=True, x_request_id=f"req{i}", stream=True)
            ids = []
            with client.stream("POST", "/v1/completions", json=body) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line == "data: [DONE]":
                        break
                    if line.startswith("data: "):
                        result = json.loads(line[6:])
                        if "error" in result:
                            raise RuntimeError(str(result["error"]))
                        ids.append(result["x_token_id"])
                else:
                    raise RuntimeError("Missing stream terminator")
            if (len(ids) != args.tokens or ids != result.get("token_ids")
                    or result["choices"][0]["finish_reason"] != "length"):
                raise AssertionError("Output duplicated or truncated")
            return ids

        def trial(variant, gpu, cpu):
            idle()
            client.post("/v2/reset", json=dict(variant=variant, headroom_tokens=0, efloor_blocks=0,
                        gpu_pages_d=gpu, cpu_pages=cpu, pressure_factor=1., prefetch_k=0)).raise_for_status()
            with args.trace.open("rb") as trace:
                trace.seek(0, 2)
                with ThreadPoolExecutor(args.concurrency) as pool:
                    outputs = list(pool.map(generate, range(args.concurrency)))
                idle()
                events = [json.loads(line) for line in trace if line.strip()]
            if any(e["kind"] in ("error", "fatal") for e in events):
                raise AssertionError("Unexpected worker error")
            for rid in {e["rid"] for e in events if e["kind"] == "token"}:
                assert [e["index"] for e in events if e["kind"] == "token" and e["rid"] == rid] == list(range(args.tokens))
            return outputs, events

        reference, baseline = trial("A", 0, 64)
        assert not any(e["kind"] == "preempt_plan" for e in baseline)
        report = []
        for variant, cpu, source in (("A", 64, "host"), ("C", 64, "host"), ("C", 0, "prefill")):
            actual, records = trial(variant, args.pages, cpu)
            plans = [e for e in records if e["kind"] == "preempt_plan"]
            recover = [e for e in records if e["kind"] == "recover"]
            item = dict(variant=variant, cpu=cpu, pages=args.pages, decisions=len(plans),
                        paths=[e["path"] for e in plans], recovered=[e["source"] for e in recover],
                        protected_requests=len({e["rid"] for e in records
                                                if e["kind"] == "stall" and e.get("was_protected")}),
                        output_matches=[a == b for a, b in zip(actual, reference)],
                        tokens=sum(map(len, actual)))
            report.append(item)
            args.output.write_text(json.dumps(report, indent=2))
            print(item, flush=True)
            if not plans or source not in item["recovered"]:
                raise AssertionError(f"Did not exercise {source} recovery")
            if not all(item["output_matches"]):
                raise AssertionError("Recovered tokens differ from unconstrained execution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--length", type=int, default=225)
    parser.add_argument("--tokens", type=int, default=80)
    parser.add_argument("--pages", type=int, default=4)
    run(parser.parse_args())
