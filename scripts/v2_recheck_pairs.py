"""Pair P chunk recheck off/on consecutively on the same resettable service.

Use one process per physical pair and an existing fixed-arrival control matrix.
Each output is a normal matrix readable by compare_v2_fixed[_io].py.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v2_matrix import CHUNK_RECHECK, jobs, location, read, run_one, save
from scripts.v2_series import server


def design(config):
    if (not config.get("fixed_arrivals") or config.get("settings", {}).get(CHUNK_RECHECK)
            or any(CHUNK_RECHECK in s.get("settings", {}) for s in config["suites"])):
        raise ValueError("Expected a fixed control with recheck disabled and no suite override")
    on = deepcopy(config)
    on.setdefault("settings", {})[CHUNK_RECHECK] = 1
    controls, treatments = list(jobs(config)), list(jobs(on))
    pairs = []
    for off, enabled in zip(controls, treatments, strict=True):
        if (off["variant"] not in ("A", "B0", "B", "C", "D")
                or not off["suite"].startswith("fixed") or off["seed"] != 0):
            raise ValueError("Expected seed-zero fixed version suites")
        # Across fixed01..fixed10 every version runs five times in each order.
        order = [(0, off), (1, enabled)]
        if int(off["suite"][5:]) % 2 == 0:
            order.reverse()
        pairs.append(order)
    return (config, on), pairs


def run(config, roots, devices):
    import httpx
    from transformers import AutoTokenizer

    matrices, pairs = design(config)
    if roots[0].resolve() == roots[1].resolve() or any(p.exists() for p in roots):
        raise ValueError("Use two distinct fresh output paths")
    stamp = str(time.time_ns())
    logs = [root / "servers" / stamp for root in roots]
    for root, matrix in zip(roots, matrices):
        root.mkdir(parents=True)
        save(root / "matrix.json", matrix)
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    alignment = {}
    with server(config, devices, "B0", logs[0]) as trace:
        # Both arms use this exact server, GPU pair, warmup and append-only
        # event stream. Each attempt saves its own reset and bounded trace.
        logs[1].mkdir(parents=True)
        for file in ("command.json", "warmup_metrics.json"):
            shutil.copyfile(logs[0]/file, logs[1]/file)
        with httpx.Client(base_url=config["url"], timeout=config.get("drain_timeout", 120),
                          trust_env=False) as client:
            for n, pair in enumerate(pairs, 1):
                for arm, job in pair:
                    folder = location(roots[arm], job) / "attempt_001"
                    print(f"[{n}/{len(pairs)}] {folder}", flush=True)
                    row = run_one(client, matrices[arm], job, folder, tokenizer, trace, alignment)
                    print(f"  {row['duration_s']:.2f}s, {row['failed']}/{row['requests']} failed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--devices", required=True, choices=("0,1", "2,3"))
    args = parser.parse_args()
    run(read(args.config), (args.off, args.on), args.devices)
