"""Audit the physical origins of P pages from saved V2 events, without a GPU.

python scripts/analyze_v2_recheck_lineage.py path/to/matrix_01 path/to/matrix_23 --output lineage.json

A match requires the *same original computation* for every earlier page,
including earlier pages of this chunk. A mismatch identifies different
computations, not a measured difference in KV bytes. A digest alone is
insufficient. Only completed prefill_reuse events enter the totals.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


CLASSES = ("proven", "mismatch", "unproven")


def classification(statuses):
    statuses = set(statuses)
    if "mismatch" in statuses:
        return "mismatch"
    return "proven" if statuses == {"proven"} else "unproven"


def counts(statuses):
    totals = Counter(statuses)
    return {k: totals[k] for k in CLASSES}


class Lineage:
    def __init__(self, block):
        self.block = block
        self.refs = defaultdict(list)
        self.live = set()
        self.allocations = {}
        self.admission = {}
        self.pins = set()
        self.moves = {}
        self.sources = {}
        self.parents = {}
        self.generation = Counter()
        self.gpu = {}
        self.host = {}
        self.chunks = []
        self.stats = Counter()

    def origin(self, rid, i):
        if i >= len(self.refs[rid]):
            return None
        slot = self.refs[rid][i]
        if (rid, slot) not in self.live or self.generation[slot[0]] != slot[1]:
            return None
        return self.gpu.get(slot[0])

    def ref(self, e):
        p, rid = e["page"], e["rid"]
        slot = p, e["version"]
        if e["action"] == "release":
            self.live.discard((rid, slot))
            return
        if e["action"] == "allocate":
            self.generation[p] = slot[1]
            self.gpu.pop(p, None)
            self.allocations[slot] = rid, len(self.refs[rid])
        elif e.get("recheck"):
            self.pins.add((rid, slot))
        self.refs[rid].append(slot)
        self.live.add((rid, slot))

    def forward(self, e):
        rid = e["rid"]
        start = e["start"] // self.block
        end = (e["start"] + e["tokens"]) // self.block
        # Multiple publishers of the same digest can use distinct physical
        # pages. Snapshot the producer's actual inputs before its lease ends.
        for i in range(start, min(end, len(self.refs[rid]))):
            slot = self.refs[rid][i]
            p, gen = slot
            if (self.allocations.get(slot) != (rid, i) or self.generation[p] != gen or
                    (rid, slot) not in self.live):
                continue
            key = self.admission.get((rid, i), (None, None))[0]
            self.sources[slot] = dict(rid=rid, index=i, page=p, version=gen, key=key,
                                      start=e["start"], tokens=e["tokens"])
            self.parents[slot] = tuple(self.origin(rid, j) for j in range(i))
            self.gpu[p] = slot

    def move(self, e):
        key, p = e["key"], e["page"]
        version, source = self.host.get(key, (None, None))
        if e["direction"] == "L1->L2":
            # location(level=2,present=True) precedes cache_move in poll().
            source = self.gpu.get(p)
            if version is not None:
                self.host[key] = version, source
        elif e["direction"] == "L2->L1":
            # Every successful P promotion calls _take once. cache_move does
            # not include this counter. Its full trace starts from an empty
            # pool. Include prefetches, even ones that had no cache_ref.
            self.generation[p] += 1
            self.gpu[p] = source
            if e["reason"] == "chunk_recheck":
                self.moves[p, self.generation[p]] = key, version
        else:
            raise ValueError(f"Unexpected copy direction {e['direction']}")
        self.stats["copies"] += 1
        if source is None or version is None:
            self.stats["unresolved_copies"] += 1

    def verify_page(self, rid, i):
        source = self.origin(rid, i)
        slot = self.refs[rid][i] if i < len(self.refs[rid]) else None
        result = dict(index=i, source=self.sources.get(source), status="unproven")
        expected = self.admission.get((rid, i))
        transfer = self.moves.get(slot)
        if ((rid, slot) not in self.pins or not transfer or not expected
                or None in transfer or None in expected):
            return dict(result, reason="missing_pin_lookup_or_copy")
        result.update(key=transfer[0], l2_version=transfer[1])
        if expected != transfer:
            return dict(result, status="mismatch", reason="different_admission_replica")
        if source is None:
            return dict(result, reason="missing_source_forward")
        if self.sources[source]["index"] != i:
            return dict(result, status="mismatch", reason="different_page_index")
        if self.sources[source]["key"] not in (None, transfer[0]):
            return dict(result, status="mismatch", reason="different_producer_key")
        unknown = []
        for j, old in enumerate(self.parents[source]):
            current = self.origin(rid, j)
            if current is None or old is None:
                unknown.append(j)
            elif current != old:
                return dict(result, status="mismatch", reason="different_prefix_origin",
                            prefix_index=j, original_prefix=self.sources[old],
                            current_prefix=self.sources[current])
        if unknown:
            return dict(result, reason="missing_prefix_origin", prefix_indices=unknown)
        return dict(result, status="proven")

    def event(self, e):
        if e.get("role") != "P":
            return
        kind, rid = e["kind"], e.get("rid")
        if kind == "cache_ref":
            self.ref(e)
        elif kind == "cache_lookup" and e.get("reason", "demand") == "demand":
            for i, key in enumerate(e["keys"]):
                self.admission[rid, i] = key, self.host.get(key, (None, None))[0]
        elif kind == "prefill_step":
            self.forward(e)
        elif kind == "location" and e["level"] == 2:
            if e["present"]:
                self.host[e["key"]] = e["replica_version"], None
            else:
                self.host.pop(e["key"], None)
        elif kind == "cache_evict" and e["level"] == 1:
            self.gpu.pop(e["page"], None)
        elif kind == "cache_move":
            self.move(e)
        elif kind == "prefill_reuse":
            start, tokens = e["start"], e["tokens"]
            if start < 0 or tokens <= 0 or start % self.block or tokens % self.block:
                raise ValueError("Expected complete P pages")
            pages = [self.verify_page(rid, i)
                     for i in range(start // self.block, (start + tokens) // self.block)]
            self.chunks.append(dict(rid=rid, start=start, tokens=tokens, pages=pages,
                                    status=classification(p["status"] for p in pages)))

    def result(self):
        return dict(counts=totals(self.chunks), chunks=self.chunks, full_forward_pages=len(self.sources),
                    copies=self.stats["copies"], unresolved_copies=self.stats["unresolved_copies"])


def totals(chunks):
    return dict(chunks=counts(c["status"] for c in chunks),
                pages=counts(p["status"] for c in chunks for p in c["pages"]))


def analyze(path):
    with path.open("rb", buffering=1024 * 1024) as stream:
        header = json.loads(next(stream))
        cfg = header["config"]
        audit = Lineage(cfg["block_size"])
        # Skip D token streams and profiling payloads without decoding them.
        for line in stream:
            if b'"P"' in line:
                audit.event(json.loads(line))
    return dict(trace=str(path), variant=cfg.get("variant"), **audit.result())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Run trees or individual events.jsonl files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    files = sorted({file.resolve() for path in args.paths
                    for file in ([path] if path.is_file() else path.rglob("events.jsonl"))})
    if not files:
        parser.error("No events.jsonl files found")
    runs = [analyze(path) for path in files]
    report = dict(counts=totals([c for run in runs for c in run["chunks"]]), runs=runs)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["counts"]))
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
