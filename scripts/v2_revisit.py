"""Rebuild the V2.3 whole-session holdout solely from the frozen evaluation trace."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import inspect_root
from scripts.v2_cohorts import balanced, original
from scripts.v2_growth import PAGE, growth


DATA_SHA256 = "40511976d73d5733a4290f6f6c677c7473dd95579bd73ae90e4064a988906939"
ROOTS_SHA256 = "f20b9ac8ffa2757a1788776c237c14987d731d607bf4287fa921e72da350607b"


def eligible(turns):
    """Apply the budgets to complete, linear sessions. Never truncate a root."""
    rid = turns[0]["root_id"]
    return (len(turns) >= 4 and sum(t["output_tokens"] for t in turns) <= 512
            and sum(t["wait_ms"] for t in turns) <= 30_000
            and all(t["session_id"] == rid and t["turn"] == i and
                    t["depends_on"] == ([turns[i-1]["client_id"]] if i else [])
                    for i, t in enumerate(turns)))


def select(frozen):
    meta = json.loads((frozen / "evaluation.meta.json").read_bytes())
    pool, candidates = [], []
    digest = hashlib.sha256()
    with (frozen / "evaluation.jsonl").open("rb") as rows:
        for line in rows:
            digest.update(line)
            turns = json.loads(line)["turns"]
            pool.append(inspect_root(turns))
            if eligible(turns):
                # The five growth suites require first-turn growth >= 2.
                # The shared_multiturn diagnostic requires some growth >= 3.
                # Neither intersects the output-bounded candidates in this trace.
                if growth(turns[0]) >= 2 or any(growth(t) >= 3 for t in turns):
                    raise ValueError("Recheck overlap with earlier expansion suites")
                candidates.append(turns[0]["root_id"])
    if (meta["page_tokens"] != PAGE or meta["sessions"] != len(pool)
            or digest.hexdigest() != DATA_SHA256 or meta["data_sha256"] != DATA_SHA256):
        raise ValueError("Expected the frozen V2 evaluation workload")

    excluded = set()
    for name, cohort in (("evaluation", balanced(pool)), ("original", original(pool))):
        ids = {r["root_id"] for r in cohort}
        path = frozen / f"{name}.roots"
        if path.exists() and set(path.read_text().splitlines()) != ids:
            raise ValueError(f"Exclusion list differs from the frozen cohort: {path}")
        excluded.update(ids)
    # Preserve file order: the client assigns Poisson arrival times in this order.
    result = "".join(rid + "\n" for rid in candidates if rid not in excluded).encode()
    if hashlib.sha256(result).hexdigest() != ROOTS_SHA256:
        raise ValueError("Unexpected revisit holdout digest")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/frozen"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/plans/revisit_holdout.roots"))
    args = parser.parse_args(argv)
    roots = select(args.frozen)
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != roots:
            raise ValueError(f"Refusing to overwrite {path}")
    else:
        path.write_bytes(roots)
    print(f"{path}  {len(roots.splitlines())} roots  sha256={ROOTS_SHA256}")


if __name__ == "__main__":
    main()
