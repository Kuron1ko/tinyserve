"""Regenerate the paired evaluation design. All inputs stay in local artifacts/."""
import argparse
import json
from pathlib import Path

VARIANTS = ["A", "B0", "B", "C1", "C", "D"]
SEEDS = list(range(5))


def plans(model, frozen, slo):
    common = dict(model=model, url="http://127.0.0.1:8000", timeout=120,
                  workload_file=str(frozen/"evaluation.jsonl"),
                  roots_file=str(frozen/"evaluation.roots"), slo_file=slo)
    first = dict(name="first", rate=.35, seeds=SEEDS, first_turn_only=True)
    policy = dict(pressure_factor=1.2, cpu_pages=192)
    # A matched pair always runs on the very same physical GPUs. Variants
    # within a seed are rotated in run_v2_matrix.jobs().
    def suite(name, rate=None, **kwargs):
        result = dict(name=name, variants=VARIANTS, seeds=SEEDS, **kwargs)
        if rate is not None:
            result["rate"] = rate
        return result

    return {
        "v1": dict(common, suites=[dict(first, variants=["V1"])]),
        "main": dict(common, settings=policy, suites=[
            dict(first, variants=["A"]),
            suite("original", roots_file=str(frozen/"original.roots")),
            suite("low", .35), suite("near", 1.5), suite("burst", 30)]),
        "limited": dict(common, url="http://127.0.0.1:8001",
                        settings=dict(policy, gpu_pages_p=192, gpu_pages_d=96), suites=[
            suite("unrestricted", 30, settings=dict(gpu_pages_p=0, gpu_pages_d=0)),
            suite("gpu", 30), suite("cpu", 30, settings=dict(cpu_pages=72)),
            suite("headroom", 30, settings=dict(headroom_tokens=0))])
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen2.5-1.5B")
    parser.add_argument("--frozen", type=Path, default=Path("artifacts/frozen"))
    parser.add_argument("--slo", default="artifacts/lab/thresholds.json")
    parser.add_argument("--out", type=Path, default=Path("artifacts/plans"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, plan in plans(args.model, args.frozen, args.slo).items():
        path = args.out/(name+".json")
        if path.exists() and json.loads(path.read_bytes()) != plan:
            raise ValueError(f"Refusing to replace an existing design at {path}")
        path.write_text(json.dumps(plan, indent=2)+"\n")
        print(path)


if __name__ == "__main__":
    main()
