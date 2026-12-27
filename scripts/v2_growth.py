"""Rebuild the five frozen V2 expansion groups without reading any run results."""
import argparse
from collections import defaultdict
import hashlib
from itertools import takewhile
import json
from pathlib import Path


PAGE = 256


def pages(turn):
    return (turn["input_tokens"] + PAGE - 1) // PAGE


def growth(turn):
    # The final generated token never becomes an input to another step.
    return (turn["input_tokens"] + turn["output_tokens"] + PAGE - 2) // PAGE - pages(turn)


def select(frozen):
    data = (frozen / "evaluation.jsonl").read_bytes()
    meta = json.loads((frozen / "evaluation.meta.json").read_bytes())
    if meta["page_tokens"] != PAGE or hashlib.sha256(data).hexdigest() != meta["data_sha256"]:
        raise ValueError("Wrong page size or frozen workload digest")
    excluded = {rid for f in ("original.roots", "evaluation.roots")
                for rid in (frozen / f).read_text().splitlines()}
    roots = {row["root_id"]: row["turns"][0] for row in map(json.loads, data.splitlines())}
    if len(roots) != meta["sessions"] or not excluded <= roots.keys():
        raise ValueError("Incomplete session or exclusion list")
    prefixes = defaultdict(list)
    for rid, turn in roots.items():
        if rid not in excluded and growth(turn) >= 2:
            prefixes[tuple(turn["prompt_token_ids"][:PAGE])].append(turn)
    pairs = [g for g in prefixes.values() if len(g) > 1]
    solo = sorted((g[0] for g in prefixes.values() if len(g) == 1),
                  key=lambda t: (t["input_tokens"], t["root_id"]))
    if len(pairs) != 2 or any(len(g) != 2 for g in pairs) or len(solo) != 9:
        raise ValueError("Expected the two shared pairs and nine independent roots of this cohort")
    for pair in pairs:
        a, b = sorted(pair, key=lambda t: t["start_ms"])
        common = takewhile(lambda p: p[0] == p[1], zip(a["prompt_token_ids"], b["prompt_token_ids"]))
        shared = sum(1 for _ in common) // PAGE
        gap = pages(a) * 32
        cap = pages(a) + 6 * (pages(b) - shared) // 5 + 1
        yield (f"shared{shared}_gap{gap}", [a, b], cap,
               dict(arrival_scale=gap / (b["start_ms"] - a["start_ms"])))
    for k in range(3):
        group = solo[k::3]
        yield f"disjoint{k}", group, sum(map(pages, group)) + 1, dict(rate=30)


def plans(frozen):
    base = dict(model="models/Qwen2.5-1.5B", url="http://127.0.0.1:8111", timeout=120,
                workload_file="artifacts/frozen/evaluation.jsonl", slo_file="artifacts/lab/thresholds.json",
                settings=dict(pressure_factor=1.2, headroom_tokens=0, efloor_blocks=0,
                              cpu_pages=192, gpu_pages_p=192),
                save_token_ids=True, decode_execution="graph", attention_backend="triton_split_decode")
    files, suites = {}, []
    for name, group, cap, arrival in select(frozen):
        if any(pages(t) + growth(t) > cap for t in group):
            raise ValueError(f"Individual request too large for {name}")
        roots = f"artifacts/opt/diag/{name}.roots"
        files[roots] = "".join(t["root_id"] + "\n" for t in group)
        suites.append(dict(name=name, variants=["B", "C1", "C"], seeds=[0], first_turn_only=True,
                           roots_file=roots, settings=dict(gpu_pages_d=cap), **arrival))
    files["artifacts/plans/hold23.json"] = dict(base, suites=suites)
    # Relock the 27-page common prefix under pressure. Repeat both the
    # independent and subtree selectors on the same GPU pair and graph.
    shared = next(s for s in suites if s["name"].startswith("shared27_"))
    files["artifacts/plans/relock01.json"] = dict(
        base, url="http://127.0.0.1:19001", cache_event_batch=32,
        settings=dict(base["settings"], overlap_schedule=1, retain_warm_pages=1,
                      history_warmup_pages=192, async_history=0, reuse_evicted_pages=0),
        suites=[dict(shared, variants=["B", "C"], seeds=list(range(5)))])
    relock = files["artifacts/plans/relock01.json"]
    files["artifacts/plans/stageRelock01.json"] = dict(
        relock, url="http://127.0.0.1:19801",
        settings=dict(relock["settings"], input_staging="prefill", reuse_staging_refusal=1))
    # Complete the four remaining expansion groups on the same execution path.
    # stageRelock01 already supplies shared27 for all five seeds.
    other = [suite for suite in suites if suite is not shared]
    for suffix, groups in (("01", other[1::2]), ("23", other[::2])):
        files[f"artifacts/plans/stageGrowth{suffix}.json"] = dict(
            files["artifacts/plans/stageRelock01.json"], url=f"http://127.0.0.1:200{suffix}",
            suites=[dict(s, variants=["B", "C"], seeds=list(range(5))) for s in groups])
        # Repeat the frozen groups with fused RoPE on the same GPU pairs.
        trial = files[f"artifacts/plans/stageGrowth{suffix}.json"]
        relock_group = relock["suites"] if suffix == "01" else []
        files[f"artifacts/plans/ropeGrowth{suffix}.json"] = dict(
            trial, url=f"http://127.0.0.1:204{suffix}", fused_rope=1,
            suites=relock_group + trial["suites"])
        files[f"artifacts/plans/rmsGrowth{suffix}.json"] = dict(
            files[f"artifacts/plans/ropeGrowth{suffix}.json"], url=f"http://127.0.0.1:210{suffix}",
            fused_rms=1)
        files[f"artifacts/plans/tilesGrowth{suffix}.json"] = dict(
            files[f"artifacts/plans/rmsGrowth{suffix}.json"], url=f"http://127.0.0.1:215{suffix}",
            prefill_tiles=1)
    for label, port, indices in (("confirm01", 8110, (0, 1, 4)), ("confirm23", 8111, (2, 3))):
        more = [dict(suites[i], variants=["C", "B"], seeds=[1, 2, 3, 4]) for i in indices]
        files[f"artifacts/plans/{label}.json"] = dict(base, url=f"http://127.0.0.1:{port}", suites=more)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/frozen"))
    args = parser.parse_args()
    for filename, value in plans(args.frozen).items():
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = path.read_text() if isinstance(value, str) else json.loads(path.read_bytes())
            if old != value:
                raise ValueError(f"Refusing to overwrite {path}")
            continue
        text = value if isinstance(value, str) else json.dumps(value, indent=2) + "\n"
        path.write_bytes(text.encode())
        print(path)


if __name__ == "__main__":
    main()
