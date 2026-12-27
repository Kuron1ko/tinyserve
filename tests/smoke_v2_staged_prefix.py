"""Exercise a dedicated loopback V2 instance with --experiment-reset 1 and a fresh trace.

python tests/smoke_v2_staged_prefix.py --trace artifacts/stage/events.jsonl --output artifacts/stage/report.json

Use 512-token transfer chunks, at least 128 physical P pages and 16 D pages.
Resets discard cache contents. The last group remains active after the test.
"""
import argparse
import json
from math import ceil
from pathlib import Path

if __package__:
    from .smoke_v2 import Smoke, check, one, tokens
else:
    from smoke_v2 import Smoke, check, one, tokens


HISTORY = 5


class StagedPrefixSmoke(Smoke):
    def probe(self, prompt, partial, enabled):
        name = self.group["label"] + "-probe"
        rid, output = self.complete(name, prompt, count=8)
        events = self.collect()
        rows = [e for e in events if e.get("rid") == rid]

        def select(role, kind, state=None):
            return [e for e in rows if e["role"] == role and e["kind"] == kind
                    and (state is None or e["state"] == state)]

        def state(role, label):
            return one(select(role, "state", label), f"{name}/{role}/{label}")

        # The partial case retains one L1 page and admits one ordinary L2
        # promotion. The full case can neither retain nor promote any page.
        ordinary = 2 if partial else 0
        reused = HISTORY - ordinary if enabled else 0
        matched = ordinary + reused
        pending = ceil(len(prompt)/self.block) - ordinary
        fresh = pending - reused
        p = one(select("P", "cache_lookup"), "P lookup")
        d = one(select("D", "cache_lookup"), "D lookup")
        grant = one(select("D", "reserve_decision"), "D grant")
        check(p["matched_tokens"] == (HISTORY - int(not partial))*self.block,
              f"{name}: unexpected P lookup {p['matched_tokens']}")
        check(grant["layer"] == "cpu" and grant["headroom_tokens"] == self.block
              and grant["locked_pages"] == grant["restored_pages"] == int(partial)
              and grant["staged_l2_pages"] == d.get("staged_l2_pages", 0) == reused
              and grant["matched"] == d["matched_tokens"] == matched*self.block
              and d["levels"] == ([1, 2] if partial else []) + [2]*reused
              and grant["cpu_pages"] == fresh, f"{name}: incorrect prefix sources or CPU slots {grant}")

        sent = select("P", "transfer")
        recv = select("D", "state", "received_chunk")
        seq = list(range(len(sent)))
        check([e["chunk_seq"] for e in sent] == [e["chunk_seq"] for e in recv] == seq
              and len(select("P", "state", "transferring")) == len(sent)
              and (not partial or len(sent) >= 2), f"{name}: inconsistent transfer sequence")
        page_bytes, cursor = grant["page_bytes"], grant["matched"]
        for send, ack in zip(sent, recv):
            end = ack["received_tokens"]
            check(0 < end-cursor <= self.chunk and (end == len(prompt) or end % self.block == 0)
                  and send["bytes"] == ceil((end-cursor)/self.block)*page_bytes, f"{name}: invalid wire chunk")
            cursor = end
        check(cursor == len(prompt) and sum(e["bytes"] for e in sent) == fresh*page_bytes,
              f"{name}: incomplete or redundant KV transfer")
        # D2H covers only the transported suffix. H2D also restores the pinned
        # L2 prefix, even when the wire carries final and no data packets.
        copies = select("D", "stage_copy")
        out = [e["bytes"] for e in copies if e["direction"] == "L1->L2"]
        back = one([e for e in copies if e["direction"] == "L2->L1"], "promotion")
        check(out == [e["bytes"] for e in sent] and back["bytes"] == pending*page_bytes
              and [e["delta"] for e in select("D", "stage_pages")] == ([fresh, -fresh] if fresh else []),
              f"{name}: wrong staged bytes or leaked reservation")

        state("P", "wait_commit")  # P sent final. D can only enter wait_promote after receiving it.
        state("P", "done")
        wait, promoted, commit, done = (state("D", k)["time"] for k in ("wait_promote", "promoted", "commit", "done"))
        emitted = select("D", "token")
        check(wait <= back["time"] <= promoted <= commit <= emitted[0]["time"] <= done
              and [e["index"] for e in emitted] == list(range(len(output)))
              and [e["token_id"] for e in emitted] == output and emitted[-1]["finished"],
              f"{name}: missing final, wrong commit order or truncated generation")
        cache = self.group["idle"]["D"]
        check(cache["kv_cpu_idle"] == cache["kv_host_history"], f"{name}: retained L2 pins")
        self.group["requests"].append(dict(name=name, output=output, matched=grant["matched"],
            locked_pages=grant["locked_pages"], restored_pages=grant["restored_pages"],
            staged_l2_pages=reused, cpu_pages=fresh, chunks=len(sent), d2h_bytes=sum(out), h2d_bytes=back["bytes"]))
        print(f"  {name}: staged L2={reused}, wire={fresh} pages in {len(sent)} chunks", flush=True)
        return output

    def run(self):
        check(self.json("/health")["status"] == "ok", "V2 is unhealthy")
        for variant in self.args.variants:
            for partial in (True, False):
                case = "partial" if partial else "full"
                baseline = None
                for enabled in (0, 1):
                    label = f"{variant}-{case}-{enabled}"
                    self.reset(label, variant, gpu_pages_p=128, gpu_pages_d=16, cpu_pages=32,
                               gpu_high=(3 if partial else 1)/16, gpu_low=int(partial)/16,
                               pressure_factor=20., headroom_tokens=256, cap_headroom=0,
                               retain_warm_pages=self.args.retain_warm_pages, history_warmup_pages=0,
                               reuse_staged_prefix=enabled, l2_lru=0, l2_recency=0)
                    check(self.block == 256 and self.chunk == 2*self.block,
                          "Set --prefill-chunk-tokens 512 for the cross-chunk test")
                    history = tokens(HISTORY*self.block, 71)
                    cold, _ = self.case(label+"-cold", history, count=8, layer="cpu")
                    cache = self.group["idle"]["D"]
                    check(cache["kv_gpu_idle"] == int(partial)
                          and cache["kv_cpu_idle"] == HISTORY-int(partial),
                          f"{label}: history did not drain to expected tiers: {cache}")
                    prompt = history + (tokens(2*self.block+17, 113) if partial else [])
                    warm = self.probe(prompt, partial, enabled)
                    if not enabled:
                        baseline = cold, warm
                    else:
                        check((cold, warm) == baseline, f"{label}: greedy tokens changed with staged L2 reuse")
                    self.group["ok"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=("B", "C", "D"), default=["B", "C", "D"])
    parser.add_argument("--retain-warm-pages", type=int, choices=(0, 1), default=1)
    parser.add_argument("--timeout", type=float, default=90.)
    args = parser.parse_args()
    if args.timeout <= 0 or args.trace.resolve() == args.output.resolve():
        parser.error("Use a positive timeout and separate trace/output paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(ok=False, groups=[])
    try:
        StagedPrefixSmoke(args, report).run()
        report["ok"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(f"Smoke {'passed' if report['ok'] else 'failed'}: {args.output}", flush=True)


if __name__ == "__main__":
    main()
