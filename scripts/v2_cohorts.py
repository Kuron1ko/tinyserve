"""Select whole roots, using trace attributes only, before benchmarking."""
import argparse
from pathlib import Path
import json
from statistics import median


def balanced(candidates, n=12):
    # Equal-mass bins, choose the midpoint of each bin. No timing feedback.
    data = sorted((r for r in candidates if r["sum_wait_seconds"] <= 11 and r["total_output"] <= 800),
                  key=lambda r: (r["total_output"], r["root_id"]))
    if len(data) < n:
        raise ValueError("Not enough eligible sessions. Check the trace revision and filters.")
    return [data[int((i+.5)*len(data)/n)] for i in range(n)]


def original(candidates):
    eligible = sorted((r for r in candidates if r["sum_wait_seconds"] < 25),
                      key=lambda r: (r["start_ms"], r["root_id"]))
    # A real adjacent arrival pair, retaining the original inter-root gap.
    return list(min(((a,b) for a,b in zip(eligible, eligible[1:]) if a["week"] == b["week"]),
                    key=lambda pair: pair[1]["start_ms"]-pair[0]["start_ms"]))


def cohorts(folder):
    records = [json.loads(line) for line in (folder / "sessions.jsonl").read_bytes().splitlines()]
    groups = {}
    for name in ("calibration", "evaluation"):
        pool = [r for r in records if r["split"] == name and not r["exclusions"]]
        groups[name] = balanced(pool)
        if name == "evaluation":
            groups["original"] = original(pool)
        # A fixed historical edit case for correctness, outside performance suites.
        if name == "calibration":
            groups["rewrite"] = [min((r for r in pool if r["mutations"]),
                                      key=lambda r: (r["sum_wait_seconds"], r["root_id"]))]
    summary = {}
    for name, rows in groups.items():
        if not all(r["selected"] for r in rows):
            raise ValueError("Regenerate with --per-split 300 before selecting roots")
        ids = [r["root_id"] for r in rows]
        (folder / (name+".roots")).write_text("".join(rid+"\n" for rid in ids))
        summary[name] = dict(sessions=len(rows), requests=sum(r["turns"] for r in rows),
            total_input=sum(r["total_input"] for r in rows), total_output=sum(r["total_output"] for r in rows),
            max_context=max(r["max_context"] for r in rows), branches=sum(r["branches"] for r in rows),
            edits=sum(r["mutations"] for r in rows),
            root_span_s=(max(r["start_ms"] for r in rows)-min(r["start_ms"] for r in rows))/1000,
            median_wait_s=median(r["sum_wait_seconds"] for r in rows))
    (folder / "cohorts.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(cohorts(parser.parse_args().folder), indent=2))
