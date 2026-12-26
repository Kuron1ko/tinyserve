"""Run a paired mixed-length PD/replicas comparison on two otherwise idle GPUs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("fifo", "fifo_wait_cost", "fifo_slack", "replicas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefill-cost-model", type=Path, default=ROOT / "calibrations/qwen25_15b_4090_xsum.json")
    parser.add_argument("--rates", type=int, nargs="+", default=[20, 30])
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12])
    parser.add_argument("--include-ablations", action="store_true",
                        help="Also compare two eager attention paths with FIFO at the last rate")
    args = parser.parse_args()
    if not args.prefill_cost_model.is_file():
        parser.error("Missing prefill cost model")
    if min(args.rates) <= 0 or len(set(args.rates)) != len(args.rates) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive rates and distinct rates and seeds")
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    planned = []
    for rate_index, rate in enumerate(args.rates):
        for seed_index, seed in enumerate(args.seeds):
            shift = (rate_index * len(args.seeds) + seed_index) % len(POLICIES)
            modes = list(POLICIES[shift:] + POLICIES[:shift])
            if args.include_ablations and rate_index == len(args.rates) - 1:
                eager = ["eager", "eager_split"]
                modes.extend(eager if seed_index % 2 == 0 else reversed(eager))
            for mode in modes:
                name = f"delivery_r{rate}_s{seed}_{mode}"
                out = directory / name
                if mode == "replicas":
                    command = ["scripts/bench_replicas.py", "--port", "18900", "--decode-execution", "graph"]
                else:
                    graph = mode not in ("eager", "eager_split")
                    policy = mode if graph else "fifo"
                    command = ["scripts/bench_prefill_policies.py", "--port", "18421", "--policies", policy,
                               "--kv-page-copy", "triton", "--decode-execution", "graph" if graph else "eager",
                               "--attention-backend", "triton_split_decode" if mode == "eager_split" else "triton"]
                    if policy == "fifo_wait_cost":
                        command.extend(["--prefill-cost-model", str(args.prefill_cost_model.resolve())])
                command.extend(["--requests", "300", "--rate", str(rate), "--seeds", str(seed), "--output-dir", str(out)])
                planned.append(dict(cell=name, args=command))
    plan = directory / "delivery_plan.json"
    if plan.exists() and json.loads(plan.read_text()) != planned:
        raise SystemExit(f"Output directory contains a different plan: {plan}")
    plan.write_text(json.dumps(planned, indent=2) + "\n")
    for job in planned:
        out = directory / job["cell"]
        result = out / "comparison.json"
        if result.exists() and json.loads(result.read_text()).get("complete"):
            continue
        print(f"Running {job['cell']}", flush=True)
        subprocess.run([sys.executable, "-u", *job["args"]], cwd=ROOT, check=True)
        if not json.loads(result.read_text()).get("complete"):
            raise RuntimeError(f"Incomplete result: {out}")


if __name__ == "__main__":
    main()
