"""Rebuild the V2.3 history-edit diagnostic from the frozen evaluation split.

Select by trace labels and whole-root budgets before inspecting q. This is an
enriched diagnostic, not an estimate of the frequency of edits in production.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import inspect_root
from scripts.v2_cohorts import balanced, original
from scripts.v2_growth import PAGE, growth
from scripts.v2_revisit import DATA_SHA256, eligible as revisit_eligible


EXCLUDED_SHA256 = "5018849bbc6918097542198011679b988c4095ef110a2770ff4f4cd4d9b07ddc"
ROOTS_SHA256 = "f3aad492a475ef9e95605f6fb393e05a3a6c40b5a623edc382e6f6b0a3c9de5b"


def eligible(turns):
    """Require one observable transition after a noninitial, nonfinal edit."""
    rid = turns[0]["root_id"]
    return (len(turns) >= 3 and sum(t["output_tokens"] for t in turns) <= 2048
            and sum(t["wait_ms"] for t in turns) <= 120_000
            and all(t["root_id"] == t["session_id"] == rid and t["turn"] == i
                    and t["trace_wait_ms"] >= 0
                    and t["depends_on"] == ([turns[i-1]["client_id"]] if i else [])
                    for i, t in enumerate(turns))
            and any(t["mutation"] in ("mutation", "switch") for t in turns[1:-1]))


def prior_roots(pool, revisit, expansion, shared):
    """Rebuild all previous evaluation groups. The early expansion used calibration."""
    # v2_cohorts main and original arrival pair overlap by one root (13 unique).
    base = {r["root_id"] for r in balanced(pool) + original(pool)}
    # v2_growth used every remaining first turn growing by at least two pages.
    # shared_multiturn then took every group sharing its first full prompt page.
    excluded = base | expansion
    for ids in shared.values():
        group = ids - base - expansion
        if len(group) > 1:
            excluded.update(group)
    # v2_revisit retained all 17 eligible roots outside the main/original groups.
    return excluded | revisit


def prompt_stats(groups):
    """P-side potential reuse under serial dependencies, independent of residency.

    Match adjacent prompts, never the best prefix among all past turns. D also
    publishes generated pages and needs actual outputs and completion ordering.
    Each session's q accumulates matched pages / previous complete pages. Only
    q < 1 observations with a successor contribute to the next_* metrics.
    Those count lost pages over previous complete pages at the NEXT transition.
    """
    transitions = losses = reused = previous = below = verifiable = 0
    next_losses = next_lost_pages = next_pages = contributing = largest = 0
    for turns in groups:
        matched = total = opportunities = 0
        for old, new in zip(turns, turns[1:]):
            a, b = old["prompt_token_ids"], new["prompt_token_ids"]
            pages = len(a) // PAGE
            common = 0
            for start in range(0, min(len(a), len(b)) // PAGE * PAGE, PAGE):
                if a[start:start+PAGE] != b[start:start+PAGE]:
                    break
                common += 1
            # Score this transition only against q known BEFORE it occurred.
            if matched < total:
                opportunities += 1
                next_losses += common < pages
                next_lost_pages += pages - common
                next_pages += pages
            matched += common
            total += pages
            transitions += 1
            losses += common < pages
            below += matched < total
        reused += matched
        previous += total
        verifiable += opportunities
        contributing += opportunities > 0
        largest = max(largest, opportunities)
    return dict(transitions=transitions, transitions_losing_pages=losses,
                matched_pages=reused, previous_full_pages=previous,
                cumulative_q_below_one=below, with_next_transition=verifiable,
                roots_with_next_transition=contributing, max_from_one_root=largest,
                next_transitions_losing_pages=next_losses, next_pages_lost=next_lost_pages,
                next_previous_full_pages=next_pages)


def select(frozen):
    meta = json.loads((frozen / "evaluation.meta.json").read_bytes())
    digest = hashlib.sha256()
    pool, candidates = [], {}
    revisit, expansion, shared = set(), set(), defaultdict(set)
    with (frozen / "evaluation.jsonl").open("rb") as rows:
        for line in rows:
            digest.update(line)
            row = json.loads(line)
            rid, turns = row["root_id"], row["turns"]
            stats = inspect_root(turns)
            pool.append(stats)
            if revisit_eligible(turns):
                revisit.add(rid)
            if growth(turns[0]) >= 2:
                expansion.add(rid)
            elif (stats["sum_wait_seconds"] <= 60 and any(growth(t) >= 3 for t in turns)
                  and turns[0]["input_tokens"] >= PAGE):
                shared[tuple(turns[0]["prompt_token_ids"][:PAGE])].add(rid)
            if eligible(turns):
                candidates[rid] = turns
    if (meta["page_tokens"] != PAGE or meta["sessions"] != len(pool)
            or digest.hexdigest() != DATA_SHA256 or meta["data_sha256"] != DATA_SHA256):
        raise ValueError("Expected the frozen V2 evaluation workload")
    excluded = prior_roots(pool, revisit, expansion, shared)
    previous = "".join(rid + "\n" for rid in sorted(excluded)).encode()
    if hashlib.sha256(previous).hexdigest() != EXCLUDED_SHA256:
        raise ValueError("Unexpected prior cohort digest")
    # File order controls assignment of inter-root arrival times.
    groups = [ts for rid, ts in candidates.items() if rid not in excluded]
    roots = "".join(ts[0]["root_id"] + "\n" for ts in groups).encode()
    if hashlib.sha256(roots).hexdigest() != ROOTS_SHA256:
        raise ValueError("Unexpected mutation holdout digest")
    requests = [t for ts in groups for t in ts]
    summary = dict(data_sha256=DATA_SHA256, roots_sha256=ROOTS_SHA256,
                   excluded_roots=len(excluded), roots=len(groups), requests=len(requests),
                   input_tokens=sum(t["input_tokens"] for t in requests),
                   output_tokens=sum(t["output_tokens"] for t in requests),
                   max_context=max(t["input_tokens"] + t["output_tokens"] for t in requests),
                   max_root_wait_ms=max(sum(t["wait_ms"] for t in ts) for ts in groups),
                   prefill_serial=prompt_stats(groups))
    return roots, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/frozen"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/plans/mutation_holdout.roots"))
    args = parser.parse_args(argv)
    roots, summary = select(args.frozen)
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != roots:
            raise ValueError(f"Refusing to overwrite {path}")
    else:
        path.write_bytes(roots)
    print(json.dumps(dict(output=str(path), **summary), indent=2))


if __name__ == "__main__":
    main()
