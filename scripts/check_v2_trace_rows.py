"""Single-GPU replay of numerical discrepancies in the inputs, headroom or recency traces.

Use audited input IDs and the real P row shapes. For D steps use
the recorded graph bucket, row order and context lengths. Peers are independent
fillers, without transport, scheduler races or physical page migration.

Pass the two run directories directly or append --export-plan plan.json to
save just the shapes and input digests. Run --plan plan.json
with the same frozen inputs and a local Qwen2.5-1.5B directory on the test host.
Use --headroom with cap01 and cap23 for all mismatches through their first
different token. Reject cases with an unproven first-turn source or D hit.
Use --recency with one recency directory for an isolated shape experiment:
for D hits, substitute the full reconstructed P prefix and flag this in the
report. This does not validate the bytes of D's resident copies.
Use --prefill-tiles --plan shapes.json --output replay.json for paired P
kernel plans exported by prepare_v2_rope_rows.py --prefill-tiles.
"""
import argparse
from collections import Counter, defaultdict
import contextlib
import hashlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import token_digest


PAGE = 256


def _first_turn_sources(target, hits, origins):
    """Resolve a first-turn prefix even when concurrent publishers won different pages."""
    order, positions, sources, visiting = [], {}, {}, set()

    def visit(rid):
        if rid in positions:
            return positions[rid]
        if rid in visiting or len(origins[rid]) != hits.get((rid, "P")):
            raise ValueError("Cannot prove physical prefix source")
        visiting.add(rid)
        pages = []
        for index, owner in enumerate(origins[rid]):
            # Allocations are numbered relative to the producer's own uncached suffix.
            if owner is None or hits.get((owner[0], "P")) != index - owner[1]:
                raise ValueError("Cannot prove physical prefix source")
            pages.append(visit(owner[0]))
        visiting.remove(rid)
        positions[rid] = len(order)
        order.append(rid)
        if pages:
            sources[rid] = pages
        return positions[rid]

    visit(target)
    return order, sources


def trace(directory, prefix, turn, steps, *, shared_source=False, substitute_prefix=False):
    rows = {r["request_id"]: r for r in map(json.loads, (directory / "results.jsonl").read_bytes().splitlines())}
    chain = sorted((rid for rid, r in rows.items() if r["client_id"].startswith(prefix)
                    and r["turn"] <= turn), key=lambda rid: rows[rid]["turn"])
    if [rows[r]["turn"] for r in chain] != list(range(turn + 1)):
        raise ValueError("Ambiguous or incomplete session")
    target = chain[-1]
    batches, hits, decode, submitted = defaultdict(list), {}, [], Counter()
    previous, restarts, published, batch_id = [], [], None, 0
    target_bytes = target.encode()
    # A first turn can reuse a page produced by a different session.
    # Track that page's original allocation, not merely a matching digest.
    owners, origins, allocated = {}, defaultdict(list), Counter()
    tags = (b'"prefill_step"', b'"decode_batch"', b'"cache_lookup"', b'"prefill_reuse"')
    if shared_source:
        tags += (b'"cache_ref"',)
    with (directory / "events.jsonl").open("rb", buffering=1024 * 1024) as stream:
        for line in stream:
            if not any(k in line for k in tags) and not (
                    len(decode) < steps and b'"token"' in line and target_bytes in line):
                continue
            e = json.loads(line)
            rid = e["rid"]
            if e["kind"] == "token" and e.get("role") == "D" and rid == target:
                published = e["index"], e["token_id"]
            elif e["kind"] == "cache_ref" and e["role"] == "P":
                key = e["page"], e["version"]
                if e["action"] == "allocate":
                    owners[key] = rid, allocated[rid]
                    allocated[rid] += 1
                elif e["action"] == "hit":
                    origins[rid].append(owners.get(key))
            elif e["kind"] == "cache_lookup":
                hits[rid, e["role"]] = e["l1_pages"] + e["l2_pages"]
            elif e["kind"] == "prefill_reuse":
                if (hits[rid, "P"] * PAGE != e["start"] or e["tokens"] <= 0
                        or e["tokens"] % PAGE):
                    raise ValueError("Invalid P recheck extent")
                hits[rid, "P"] += e["tokens"] // PAGE
            elif e["kind"] == "prefill_step":
                batches[e["start_s"]].append((rid, e["start"], e["tokens"]))
            elif e["kind"] == "decode_batch" and len(decode) < steps:
                ids = e["rids"]
                batch_id += 1
                if (not ids or len(set(ids)) != len(ids) or e.get("batch", len(ids)) != len(ids)
                        or e.get("batch_id", batch_id) != batch_id or type(e.get("lookahead")) is not bool):
                    raise ValueError("Missing or invalid decode batch")
                # OverlapSchedule only borrows rows from the pending launch.
                # After the queue drains, even recurring rows are host IDs.
                sources = {r: i for i, r in enumerate(previous)} if e["lookahead"] else {}
                futures = sum(r in sources for r in ids)
                if (e["lookahead"] and not previous) or e.get("future_rows", futures) != futures:
                    raise ValueError("Inconsistent decode future rows")
                if target in ids:
                    if decode and target not in previous:
                        raise ValueError("Expected consecutive target decode batches")
                    if decode and not e["lookahead"]:
                        index = len(decode)
                        if published != (index, rows[target]["output_token_ids"][index]):
                            raise ValueError("Missing published token before decode restart")
                        restarts.append(index)
                    decode.append([(r == target, rows[r]["input_tokens"] + submitted[r], sources.get(r))
                                   for r in ids])
                previous = ids
                submitted.update(ids)
    resident = hits[target, "D"] if steps else 0
    if len(decode) != steps or (resident and not substitute_prefix):
        raise ValueError("D replay requires a complete transfer and complete batch trace")
    sources = {}
    if shared_source and hits[chain[0], "P"]:
        order, sources = _first_turn_sources(chain[0], hits, origins)
        if set(order).intersection(chain[1:]):
            raise ValueError("Cannot prove physical prefix source")
        chain = order + chain[1:]
    turns = []
    for rid in chain:
        r = rows[rid]
        plan = [[(k == rid, start, count, rows[k]["input_tokens"]) for k, start, count in batch]
                for batch in batches.values() if any(k == rid for k, _, _ in batch)]
        turns.append(dict(digest=r["input_sha256"], cached=hits[rid, "P"] * PAGE, batches=plan))
        if rid in sources:
            turns[-1]["source_turns"] = sources[rid]
    case = dict(turns=turns, decode=decode, expected=rows[target]["output_token_ids"][:steps+1])
    if restarts:
        case["decode_restarts"] = restarts
    if resident:
        case["substituted_d_pages"] = resident
    return case


def prompts(path, cases):
    needed = {t["digest"] for case in cases.values() for t in case["turns"]}
    found = {}
    with path.open("rb", buffering=1024 * 1024) as stream:
        for line in stream:
            for row in json.loads(line)["turns"]:
                digest = row["input_sha256"]
                if digest in needed:
                    ids = row["prompt_token_ids"]
                    if token_digest(ids) != digest:
                        raise ValueError("Frozen input hash mismatch")
                    found[digest] = ids
    if found.keys() != needed:
        raise ValueError("Missing frozen input")
    return found


def validate(case, inputs):
    old = []
    for i, t in enumerate(case["turns"]):
        ids = inputs[t["digest"]]
        pos = t["cached"]
        if "source_turns" in t:
            if len(t["source_turns"]) * PAGE != pos:
                raise ValueError("Incomplete page sources")
            for page, src in enumerate(t["source_turns"]):
                if type(src) is not int or not 0 <= src < i:
                    raise ValueError("Invalid source turn")
                producer = case["turns"][src]
                end = (page + 1) * PAGE
                history = inputs[producer["digest"]]
                if producer["cached"] >= end or end > len(history) or ids[:end] != history[:end]:
                    raise ValueError("Cached pages do not match producer prefix")
        elif pos % PAGE or pos > len(old) or ids[:pos] != old[:pos]:
            raise ValueError("Cached pages cannot be reconstructed from the previous turn")
        for batch in t["batches"]:
            (start, count, length), = [(s, n, l) for active, s, n, l in batch if active]
            if pos != start or length != len(ids) or count <= 0:
                raise ValueError("Invalid prefill cursor")
            pos += count
        if pos != len(ids):
            raise ValueError("Incomplete prefill")
        old = ids
    seen = set()
    for page, source in case.get("decode_sources", ()):
        if (type(page) is not int or not 0 <= page < case.get("substituted_d_pages", 0)
                or page in seen or type(source) is not int or not 0 <= source < len(case["turns"])-1
                or not case["decode"]):
            raise ValueError("Invalid resident D source")
        seen.add(page)
        producer = case["turns"][source]
        end = (page + 1) * PAGE
        if (producer["cached"] >= end or end > len(old)
                or inputs[producer["digest"]][:end] != old[:end]):
            raise ValueError("D page does not match the producer's computed prefix")
    restarts = case.get("decode_restarts", [])
    if (any(type(i) is not int or not 0 < i < len(case["decode"]) for i in restarts)
            or restarts != sorted(set(restarts))):
        raise ValueError("Invalid decode restart indices")
    for i, batch in enumerate(case["decode"]):
        (start, source), = [(s, prev) for active, s, prev in batch if active]
        if i in restarts and any(prev is not None for _, _, prev in batch):
            raise ValueError("Decode restart cannot reference pending rows")
        if i:
            for active, _, prev in batch:
                if prev is not None and (type(prev) is not int or not 0 <= prev < len(case["decode"][i-1])
                                         or case["decode"][i-1][prev][0] != active):
                    raise ValueError("Invalid decode predecessor")
        if start != len(old) + i or (source is None) != (i == 0 or i in restarts):
            raise ValueError("Invalid decode cursor or predecessor")


def _decode_inputs(rows, latest, prior):
    # Recompute the host token locally. Never feed recorded outputs into replay.
    ids = tuple(-prev-1 if prior is not None and prev is not None else latest if active else 1
                for active, _, prev in rows)
    return ids, prior if any(x < 0 for x in ids) else None


def _run_prefill(runner, batch, prefill_tiles):
    if prefill_tiles is None:
        return runner.run(batch)
    # This single runner stands in for both workers. Never change D's config.
    previous = runner.cfg.prefill_tiles
    runner.cfg.prefill_tiles = prefill_tiles
    try:
        return runner.run(batch)
    finally:
        runner.cfg.prefill_tiles = previous


def replay(runner, inputs, case, mode, *, prefill_tiles=None):
    import numpy as np
    import torch
    from serve import Request, SamplingParams, ScheduledRequest

    runner.packed_prefill = mode in ("both", "prefill")
    runner.persistent_decode = mode in ("both", "decode")
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    params = SamplingParams(temperature=0, ignore_eos=True)
    for c in caches:
        c[:, :65].zero_()

    def row(active, start, count, length, free):
        # The first 64 pages are exclusively the target's, across turns.
        req = current if active else Request("peer", [1] * length, params)
        base = 1 if active else free
        end = base + (start + count + PAGE - 1) // PAGE
        req.block_ids = list(range(base, end))
        req.num_computed_tokens = start + count
        return ScheduledRequest(req, start, count), max(end, free)

    def digest(data):
        return hashlib.sha256(data.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()

    def kv(n):
        pages = (n + PAGE - 1) // PAGE
        return digest(torch.stack([c[:, 1:pages+1].flatten(1, 2)[:, :n] for c in caches]))

    def prepare(batch):
        free, result = 65, []
        for item in batch:
            step, free = row(*item, free)
            result.append(step)
        if free > caches[0].shape[1]:
            raise RuntimeError("Insufficient scratch pages")
        for c in caches:
            c[:, 65:free].zero_()
        return result

    # Snapshot just the published pages needed by later rows. A concurrent
    # producer can recompute overlapping positions without publishing them.
    needed = defaultdict(set)
    for turn in case["turns"]:
        for page, src in enumerate(turn.get("source_turns", ())):
            needed[src].add(page)
    for page, src in case.get("decode_sources", ()):
        needed[src].add(page)
    saved = {}
    for i, turn in enumerate(case["turns"]):
        current = Request("current", inputs[turn["digest"]], params)
        current.num_cached_tokens = turn["cached"]
        for page, src in enumerate(turn.get("source_turns", ())):
            for cache, data in zip(caches, saved[src, page]):
                cache[:, page+1].copy_(data)
        for batch in turn["batches"]:
            samples, scores = _run_prefill(runner, prepare(batch), prefill_tiles)
        for page in needed[i]:
            saved[i, page] = [c[:, page+1].clone() for c in caches]
        finished = [active for active, s, n, length in batch if s+n == length]
        index = finished.index(True)
    tokens, logits = [samples[index]], [scores[index]]
    prompt_digest = kv(current.prompt_len)
    # A concurrent publisher can win on D only. Never substitute its page
    # before the final prefill, which consumed P's own copy.
    for page, src in case.get("decode_sources", ()):
        for cache, data in zip(caches, saved[src, page]):
            cache[:, page+1].copy_(data)
    prior = None
    for rows in case["decode"]:
        # New filler peers do not have GPU predecessors. Give them token 1.
        batch = prepare([(active, s, 1, 1) for active, s, _ in rows])
        src, previous = _decode_inputs(rows, tokens[-1], prior)
        prior, scores = runner.run(batch, overlap_ids=src, previous_tokens=previous)
        idx, = [i for i, r in enumerate(rows) if r[0]]
        tokens.append(int(prior[idx]))
        logits.append(scores[idx])
    logits = torch.stack(logits)
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Non-finite logits")
    final = logits[-1].cpu().numpy()
    return dict(tokens=tokens, top2=[[int(i), float(final[i])] for i in np.argsort(-final, kind="stable")[:2]],
                p_kv=prompt_digest, d_kv=kv(current.prompt_len + len(case["decode"])) if prior is not None else None,
                logits=digest(logits))


def collect(roots):
    cases = {}
    for root in roots:
        for file in sorted(root.glob("inputs*/s*/B/attempt_001/results.jsonl")):
            suite = file.parents[3].name
            cases["f46fa5-3/" + suite] = trace(file.parent, "f46fa5", 3, 0)
            if suite.startswith("inputs1"):
                cases["76d82b-1/" + suite] = trace(file.parent, "76d82b", 1, 3)
    if not cases:
        raise ValueError("No inputs01/23 records found")
    a, b = ("76d82b-1/inputs1" + tag for tag in ("legacy", "prefill"))
    if a in cases and b in cases:
        for p, d, label in ((a, b, "legacyP-alternateD"), (b, a, "alternateP-legacyD")):
            cases["cross/" + label] = dict(cases[p], decode=cases[d]["decode"], expected=None)
    return cases


def headroom_cases(roots, *, recency=False):
    """Replay both arms through the first divergence, including the common prefix."""
    cases = {}
    for root in roots:
        pattern = "recency" if recency else "cap"
        for off in sorted(root.glob(pattern + "*off/s*/*/attempt_001/results.jsonl")):
            suite = off.parents[3].name
            on = root / (suite[:-3] + "on") / off.relative_to(off.parents[3])
            left, right = (list(map(json.loads, f.read_bytes().splitlines())) for f in (off, on))
            if not left or len(left) != len(right):
                raise ValueError("Incomplete headroom pair")
            for a, b in zip(sorted(left, key=lambda r: r["index"]), sorted(right, key=lambda r: r["index"])):
                keys = ("index", "client_id", "turn", "input_sha256", "request_sha256")
                if not (a["ok"] and b["ok"]) or any(a[k] != b[k] for k in keys):
                    raise ValueError("Incompatible headroom runs")
                old, new = a["output_token_ids"], b["output_token_ids"]
                if not old or len(old) != len(new):
                    raise ValueError("Missing or unequal token sequences")
                if old == new:
                    continue
                steps = next(i for i, (u, v) in enumerate(zip(old, new)) if u != v)
                prefix, turn = a["client_id"].rsplit("-", 1)[0], a["turn"]
                for file in (off, on):
                    key = f"{prefix[:6]}-{turn}/{file.parents[3].name}/{file.parents[1].name}"
                    if key in cases:
                        raise ValueError(f"Duplicate headroom case {key}")
                    cases[key] = trace(file.parent, prefix, turn, steps, shared_source=True,
                                       substitute_prefix=recency)
    return cases


def export_plan(path, cases):
    shapes = {name: {k: c[k] for k in ("turns", "decode", "substituted_d_pages", "decode_sources",
                                       "decode_restarts") if k in c}
              for name, c in cases.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(shapes, separators=(",", ":")), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--export-plan", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headroom", action="store_true")
    mode.add_argument("--recency", action="store_true", help="Replay D off/on with full P prefixes")
    mode.add_argument("--prefill-tiles", action="store_true", help="Replay a paired prefill_tiles plan")
    parser.add_argument("--export-expected", type=Path, help="Write original token samples separately")
    parser.add_argument("--workload", type=Path, default=Path("artifacts/frozen/evaluation.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prefill_tiles:
        if not args.plan or not args.output or args.roots or args.export_plan or args.export_expected:
            parser.error("Use --prefill-tiles with --plan and --output from a paired matrix export")
        from scripts.prepare_v2_rope_rows import main as paired_main
        return paired_main()
    if bool(args.roots) == bool(args.plan):
        parser.error("Provide either the input run directories or --plan")
    if args.plan and (args.headroom or args.recency or args.export_expected):
        parser.error("Export samples or select headroom only from original run directories")
    loader = headroom_cases if args.headroom else collect
    if args.recency:
        if len(args.roots) != 1:
            parser.error("Use one recency directory at a time")
        cases = headroom_cases(args.roots, recency=True)
    else:
        cases = json.loads(args.plan.read_bytes()) if args.plan else loader(args.roots)
    if not cases:
        parser.error("Empty plan")
    if any(k.startswith("prefill_tiles/") for k in cases):
        parser.error("Use --prefill-tiles to replay this paired kernel plan")
    if args.export_expected:
        args.export_expected.parent.mkdir(parents=True, exist_ok=True)
        args.export_expected.write_text(json.dumps({k: v["expected"] for k, v in cases.items()},
                                                   indent=2) + "\n", encoding="utf-8")
    if args.export_plan:
        export_plan(args.export_plan, cases)
        return
    ids = prompts(args.workload, cases)
    for case in cases.values():
        validate(case, ids)
    if not args.model.is_dir():
        parser.error("Supply a local Qwen2.5-1.5B directory")
    import torch
    from serve import Config, ModelRunner

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    report = {}
    with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
        runner = ModelRunner(Config(model=str(args.model), attention_backend="triton_split_decode",
                                    block_size=PAGE, max_model_len=16384, max_num_seqs=16,
                                    max_num_batched_tokens=1024, gpu_memory_utilization=.8))
        runner.allocate_kv_cache()
        if any(case["decode"] for case in cases.values()):
            runner.capture_cuda_graphs()
        for name, case in cases.items():
            modes = ["legacy", "both"]
            if case["decode"]:
                modes += ["prefill", "decode"]
            outputs = {mode: replay(runner, ids, case, mode) for mode in modes}
            match = all(o == outputs["legacy"] for o in outputs.values())
            report[name] = dict(outputs=outputs, implementations_match=match, **case)
            print(name, case.get("expected"), outputs["legacy"]["tokens"], outputs["legacy"]["top2"], match)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        data = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cases=report)
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if not all(c["implementations_match"] for c in report.values()):
        raise SystemExit("Fixed shapes diverged across input implementations")


if __name__ == "__main__":
    main()
