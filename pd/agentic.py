"""FreeInference trace v1 -> fixed synthetic sessions. No model or GPU imports."""
from __future__ import annotations

import hashlib
import io
import json
import re
import struct
from array import array
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

DATASET = "harvardMadsys/freeinference_agentic_trace"
REVISION = "f65ece8f88f53e3d4e86766b565b8bc3f79344b1"
BLOCK = 16
PAGE = 256
FORMAT = "tinyserve-agentic-v1"


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def vocab_digest(tokenizer):
    return digest(json.dumps(tokenizer.get_vocab(), sort_keys=True, ensure_ascii=False).encode())


def token_digest(ids):
    return digest(struct.pack(f"<{len(ids)}I", *ids))


def split_for(root_id, seed, calibration_fraction):
    # Split *before* filtering. Changing a length cap must not move a branch.
    unit = int(digest(encode(["split", seed, root_id]))[:13], 16) / 2**52
    return "calibration" if unit < calibration_fraction else "evaluation"


def read_ids(path):
    result = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            result.add(json.loads(line)["root_id"] if line.startswith("{") else line)
    if not result:
        raise ValueError("Empty root selection")
    return result


@contextmanager
def open_trace(path):
    if path.suffix != ".zst":
        with path.open("rb") as f:
            yield f
        return
    try:
        import zstandard
    except ImportError:
        import pyarrow
        stream = pyarrow.CompressedInputStream(pyarrow.OSFile(str(path), "r"), "zstd")
    else:
        stream = zstandard.ZstdDecompressor().stream_reader(path.open("rb"), read_across_frames=True)
    with io.BufferedReader(stream, buffer_size=1024**2) as f:
        yield f


def trace_files(source):
    """Return one copy per day, matching the release manifest's uncompressed paths."""
    paths = [source] if source.is_file() else sorted(source.rglob("traces/*.jsonl*"))
    by_day = {}
    for path in paths:
        if path.name.endswith((".jsonl", ".jsonl.zst")):
            by_day.setdefault(str(path).removesuffix(".zst"), path)
    if not by_day:
        raise ValueError(f"No release/<week>/traces/*.jsonl[.zst] under {source}")
    return list(by_day.values())


def read_trace(path, provenance):
    folder = path.parent.parent
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if (manifest["format_version"], manifest["tokenizer"], manifest["block_tokens"]) != (1, "o200k_base", BLOCK):
        raise ValueError(f"Unsupported trace format in {folder}")
    filename = "traces/" + path.name.removesuffix(".zst")
    expected = manifest["files"][filename]
    h = hashlib.sha256()
    count = size = 0
    with open_trace(path) as f:
        for line in f:
            count += 1
            size += len(line)
            h.update(line)
            root = parse_root(line)
            if root["week"] != manifest["week"]:
                raise ValueError(f"Mismatched week in {path}, line {count}")
            yield root, line
    actual = {"sha256": h.hexdigest(), "bytes": size, "lines": count}
    if actual != {key: expected[key] for key in actual}:
        raise ValueError(f"Trace differs from release manifest: {path}")
    provenance.append({"week": manifest["week"], "file": filename, **actual})


_BLOCKS = re.compile(rb'"block_ids"\s*:\s*\[')


def parse_root(line):
    """Skip materializing billions of Python ints in excluded roots.

    Official JSONL contains integer-only block arrays. Decode their actual IDs
    only for the sampled roots. Offsets are local to the original UTF-8 line.
    """
    chunk = bytearray()
    cursor = 0
    while match := _BLOCKS.search(line, cursor):
        start = match.end()
        end = line.index(b"]", start)
        count = line.count(b",", start, end) + int(end > start)
        chunk.extend(line[cursor:start])
        chunk.extend(f"{start},{end},{count}".encode())
        cursor = end
    chunk.extend(line[cursor:])
    return json.loads(chunk)


def flatten(root):
    """Topological order. Spawn siblings concurrently, join before the next parent step."""
    week, root_id = root["week"], root["session_id"]
    turns = []

    def walk(session, spawner=None):
        sid = session["session_id"]
        previous = spawner
        children = []
        for i, req in enumerate(session["requests"]):
            if req["step"] != i:
                raise ValueError(f"Missing or unordered step in {sid}")
            start, end = req["start_ms"], req["end_ms"]
            providers = req["provider_tokens"]
            tokens = sum(req["role_tokens"].values())
            left, right, blocks = req["block_ids"]
            wait = start - previous["end_ms"] if previous else 0
            deps = [previous["client_id"], *children] if previous else []
            turn = dict(
                root_id=root_id, week=week, session_id=sid, turn=i, user_turn=req["turn_index"],
                client_id=f"{sid}-{i}", depends_on=deps,
                start_ms=start, end_ms=end, trace_wait_ms=wait, wait_ms=max(0, wait),
                trigger=req["step_trigger"], mutation=(req["mutation"] or {}).get("transition"),
                tool_calls=len(req["tool_calls"]), blocks=blocks, block_range=(left, right),
                input_tokens=tokens, provider_prompt=providers["prompt"],
                output_tokens=providers["completion"],
            )
            turns.append(turn)
            previous = turn
            children = []
            for call in req["tool_calls"]:
                if call.get("subagent"):
                    children.extend(walk(call["subagent"], turn))
        if previous is spawner:
            raise ValueError(f"Empty session {sid}")
        return [previous["client_id"], *children]

    walk(root)
    return turns


def inspect_root(turns):
    first = turns[0]
    lengths = [t["input_tokens"] for t in turns]
    outputs = [t["output_tokens"] or 0 for t in turns]
    start = first["start_ms"]
    return dict(
        root_id=first["root_id"], week=first["week"], start_ms=start,
        natural_seconds=(max(t["end_ms"] for t in turns) - start) / 1000,
        branches=sum(t["turn"] == 0 for t in turns) - 1,
        turns=len(turns), root_turns=sum(t["session_id"] == first["root_id"] for t in turns),
        total_input=sum(lengths), total_output=sum(outputs), max_input=max(lengths),
        max_output=max(outputs), max_context=max(x + y for x, y in zip(lengths, outputs)),
        max_wait_seconds=max(t["wait_ms"] for t in turns) / 1000,
        sum_wait_seconds=sum(t["wait_ms"] for t in turns) / 1000,
        overlap_steps=sum(t["trace_wait_ms"] < 0 for t in turns),
        invalid_output=sum(type(y) is not int or y <= 0 for y in outputs),
        invalid_input=sum(x <= 0 or not 0 <= x - BLOCK * t["blocks"] < BLOCK
                          for x, t in zip(lengths, turns)),
        invalid_timing=sum(t["start_ms"] > t["end_ms"] for t in turns),
        mutations=sum(t["turn"] > 0 and t["mutation"] not in (None, "append") for t in turns),
    )


def exclusions(stats, args):
    reasons = [k for k in ("invalid_input", "invalid_output", "invalid_timing") if stats[k]]
    if stats["root_turns"] < args.min_turns:
        reasons.append("min_turns")
    for key, option in (("max_context", "max_model_len"), ("turns", "max_turns"),
                        ("max_output", "max_output_tokens"), ("natural_seconds", "max_session_seconds"),
                        ("max_wait_seconds", "max_wait_seconds")):
        limit = getattr(args, option)
        if limit is not None and stats[key] > limit:
            reasons.append(option)
    return reasons


def make_mapper(tokenizer):
    allowed = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
    if not allowed or allowed[0] < 0 or allowed[-1] >= len(tokenizer):
        raise ValueError("Tokenizer has no suitable vocabulary for synthetic requests")

    @lru_cache(maxsize=131072)
    def synthesize(week, key):
        raw = hashlib.shake_256(f"{FORMAT}/{week}/{key}".encode()).digest(BLOCK * 4)
        return tuple(allowed[n % len(allowed)] for n in struct.unpack("<16I", raw))

    return synthesize


def materialize(turns, line):
    """Copy the selected block arrays, without retaining each root's original JSON."""
    for t in turns:
        left, right = t.pop("block_range")
        ids = json.loads(line[left - 1:right + 1])
        if len(ids) != t["blocks"] or any(type(b) is not int for b in ids):
            raise ValueError("Malformed block list")
        t["block_ids"] = array("Q", ids)


def freeze(turns, mapper):
    """Compare synthesized vs. trace prefix sharing against all prior turns of each branch."""
    history = {}
    for turn in turns:
        seen, synth_seen = history.setdefault(turn["session_id"], (set(), set()))
        blocks = turn.pop("block_ids")
        tokens = []
        prefix = realized = 0
        chain = hashlib.sha256()
        for i, block_id in enumerate(blocks):
            mapped = mapper(turn["week"], block_id)
            tokens.extend(mapped)
            # Release block identifiers already include all preceding blocks.
            chain.update(struct.pack("<16I", *mapped))
            fingerprint = chain.digest()
            if prefix == i and block_id in seen:
                prefix += 1
            if realized == i and fingerprint in synth_seen:
                realized += 1
            seen.add(block_id)
            synth_seen.add(fingerprint)
        tail = turn["input_tokens"] - len(tokens)
        if tail:
            tokens.extend(mapper(turn["week"], "tail/" + turn["client_id"])[:tail])
        if prefix != realized or len(tokens) != turn["input_tokens"]:
            raise ValueError(f"Prefix or length changed for {turn['client_id']}")
        turn.update(prompt_token_ids=tokens, input_sha256=token_digest(tokens),
                    trace_prefix_tokens=prefix * BLOCK, synthetic_prefix_tokens=realized * BLOCK,
                    reusable_pages=realized * BLOCK // PAGE, synthetic_tail_tokens=tail)
    return turns


def read_workload(path, tokenizer, sessions=None, first_turn_only=False, roots_file=None):
    path = Path(path)
    meta = json.loads(path.with_suffix(".meta.json").read_bytes())
    if meta.get("format") != FORMAT or meta.get("tokenizer_vocab_sha256") != vocab_digest(tokenizer):
        raise ValueError("Synthetic workload format or tokenizer mismatch")
    if sessions is not None and not 0 < sessions <= meta["sessions"]:
        raise ValueError(f"Select 1..{meta['sessions']} sessions without replacement")
    h = hashlib.sha256()
    roots = []
    selected = read_ids(roots_file) if roots_file else None
    vocab_size = len(tokenizer)
    seen = set()
    lines = 0
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            lines += 1
            if sessions is not None and lines > sessions:
                continue
            root = json.loads(line)
            if selected is not None and root["root_id"] not in selected:
                continue
            turns = root["turns"]
            if first_turn_only:
                turns = turns[:1]
            local = set()
            if not turns or turns[0]["session_id"] != root["root_id"] or turns[0]["turn"] != 0:
                raise ValueError(f"Missing initial step at line {lines}")
            for turn in turns:
                ids, target = turn["prompt_token_ids"], turn["output_tokens"]
                if (turn["root_id"] != root["root_id"] or turn["client_id"] in seen
                        or not set(turn["depends_on"]).issubset(local)
                        or not ids or len(ids) != turn["input_tokens"]
                        or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)
                        or token_digest(ids) != turn["input_sha256"]
                        or type(target) is not int or target <= 0
                        or len(ids) + target > meta["max_model_len"]):
                    raise ValueError(f"Invalid turn at line {lines}")
                seen.add(turn["client_id"])
                local.add(turn["client_id"])
            roots.append(turns)
    if h.hexdigest() != meta["data_sha256"] or lines != meta["sessions"]:
        raise ValueError("Workload differs from the frozen manifest")
    if selected is not None and selected != {r[0]["root_id"] for r in roots}:
        raise ValueError("Selected root IDs absent from frozen workload")
    if not roots:
        raise ValueError("Empty workload, check coverage.json and selection limits")
    return roots, meta
