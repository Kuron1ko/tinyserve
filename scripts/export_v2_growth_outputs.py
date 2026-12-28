"""Export fixed B (off) vs C (on) shapes through the first greedy divergence.

python scripts/export_v2_growth_outputs.py fixedGrowth01 fixedGrowth23 \
    --frozen artifacts/v2_remote/frozen --output g2Base.plan.json
python scripts/check_v2_fixed_outputs.py --plan g2Base.plan.json --output replay.json

Use --decode-tiles for an expansion matrix with tiled D on both arms.
Only shapes and digests leave the audited folders. The GPU check does not
reproduce the scheduler or physical KV movement.
"""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import digest, encode
from scripts import check_v2_trace_rows as rows
from scripts.check_v2_fixed_outputs import ARMS, MODE, check_plan, mismatches
from scripts.prepare_v2_rope_rows import save
from scripts.run_v2_matrix import next_attempt, read
from scripts.v2_fixed_growth import report


def collect(roots, frozen, *, decode_tiles=False, decode_qkv=False, p_send_done_queue_size=None):
    audit = report(roots, frozen, decode_tiles=decode_tiles, decode_qkv=decode_qkv,
                   p_send_done_queue_size=p_send_done_queue_size)
    groups = audit["groups"]
    cases = {}
    for root in roots:
        for suite in read(root / "matrix.json")["suites"]:
            label = suite["name"]
            number, cohort = label.split("_", 1)
            # B is always the baseline, regardless of measured execution order.
            folders = [next_attempt(root / label / "s0" / v, True)[0] for v in ("B", "C")]
            pairs = list(mismatches(folders))
            if len(pairs) != groups[cohort]["runs"][number]["output_mismatches"]:
                raise ValueError("Incomplete per-round growth mismatch export")
            for i, pair in enumerate(pairs):
                for arm in ARMS:
                    if pair[arm]["decode_tiles"] != int(decode_tiles):
                        raise ValueError("Unexpected decode_tiles setting")
                    if pair[arm]["decode_qkv"] != int(decode_qkv):
                        raise ValueError("Unexpected decode_qkv setting")
                    cases[f"{label}/{i}/{arm}"] = pair[arm]
    total = groups["all"]
    if len(cases) != 2 * (total["totals"]["B"]["requests"] - total["greedy_matches"]):
        raise ValueError("Incomplete growth comparison")
    hashes = audit["plan_sha256"]
    plan = dict(mode=MODE, switch="growth_preemption", plan_sha256=digest(encode(hashes)),
                cohort_plan_sha256=hashes, cases=cases)
    check_plan(plan)
    if cases:
        inputs = rows.prompts(frozen / "evaluation.jsonl", cases)
        for case in cases.values():
            rows.validate(case, inputs)
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs=2, type=Path)
    p.add_argument("--frozen", type=Path, default=Path("artifacts/v2_remote/frozen"))
    p.add_argument("--decode-tiles", action="store_true")
    p.add_argument("--decode-qkv", action="store_true")
    p.add_argument("--p-send-done-queue-size", type=int, choices=(2, 32))
    p.add_argument("--output", "--export-plan", type=Path, required=True)
    args = p.parse_args(argv)
    plan = collect(args.roots, args.frozen, decode_tiles=args.decode_tiles, decode_qkv=args.decode_qkv,
                   p_send_done_queue_size=args.p_send_done_queue_size)
    save(args.output, plan)
    print("pairs", len(plan["cases"]) // 2, "shapes", len(plan["cases"]))


if __name__ == "__main__":
    main()
