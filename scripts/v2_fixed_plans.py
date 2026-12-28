r"""Generate ten seed-0, fixed-arrival rounds on two warm 1P1D services.

Run in the same working directory as v2_series.py. Example:
    python scripts/v2_fixed_plans.py --matrix ../out/alignedOn01/matrix.json \
        --fixed-arrivals ../out/aaB01/aa01/s0/B/attempt_001/results.jsonl --out ../plans
"""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_agentic import fixed_plan
from pd.agentic import encode
from scripts.run_v2_matrix import CHUNK_RECHECK, jobs, read

IO_SWITCHES = ("reuse_evicted_pages", "prefill_history_progress")
DECODE_SWITCHES = ("decode_tiles", "decode_qkv")
HISTORY_MASK = "prefill_history_mask"
HISTORY_PAGES = "history_batch_pages"
HISTORY_SCATTER = "history_scatter4"
SEND_QUEUE = "p_send_done_queue_size"
SEND_BATCH = "p_send_done_batch"
FIXED_SWITCHES = (*IO_SWITCHES, *DECODE_SWITCHES, HISTORY_MASK, "reuse_staged_prefix", HISTORY_PAGES,
                  HISTORY_SCATTER, CHUNK_RECHECK, SEND_QUEUE, SEND_BATCH)


def plans(matrix, fixed_arrivals, io_switch=None, *, decode_tiles=False, decode_qkv=False,
          reuse_staged_prefix=False, history_batch_pages=1, history_scatter4=False, prefill_history_mask=False,
          prefill_chunk_recheck=False, p_send_done_queue_size=None, p_send_done_batch=None):
    versions = ["A", "B0", "B", "C", "D"]
    if p_send_done_queue_size is not None:
        if type(p_send_done_queue_size) is not int or p_send_done_queue_size not in (2, 32):
            raise ValueError("Expected 2 or 32 P send receipts for the fixed comparison")
        matrix = dict(matrix, p_send_done_queue_size=p_send_done_queue_size)
    if p_send_done_batch is not None:
        matrix = dict(matrix, p_send_done_batch=p_send_done_batch)
    suites = matrix["suites"]
    if (matrix["url"] != "http://127.0.0.1:21301" or len(suites) != 1
            or suites[0]["name"] != "gpu" or suites[0]["variants"] != versions
            or 0 not in suites[0]["seeds"] or "fixed_arrivals" in suites[0]):
        raise ValueError("Expected the original five-version GPU matrix on port 21301 with seed 0")
    suite = suites[0]
    for name, enabled in (("decode_tiles", decode_tiles), ("decode_qkv", decode_qkv),
                          (HISTORY_MASK, prefill_history_mask)):
        if enabled:
            if matrix.get(name, 0):
                raise ValueError(f"Start from a control matrix with {name} disabled")
            matrix = dict(matrix, **{name: 1})
    if io_switch is not None:
        settings = matrix.get("settings", {})
        if (io_switch not in IO_SWITCHES or any(settings.get(k, 0) for k in IO_SWITCHES)
                or any(k in suite.get("settings", {}) for k in IO_SWITCHES)):
            raise ValueError("Start from a control matrix with both I/O switches disabled")
        matrix = dict(matrix, settings={**settings, io_switch: 1})
    for name, enabled in (("reuse_staged_prefix", reuse_staged_prefix), (CHUNK_RECHECK, prefill_chunk_recheck)):
        if enabled:
            settings = matrix.get("settings", {})
            if settings.get(name, 0) or name in suite.get("settings", {}):
                raise ValueError(f"Start with {name} disabled and no suite override")
            matrix = dict(matrix, settings={**settings, name: 1})
    if type(history_batch_pages) is not int or history_batch_pages not in (1, 4):
        raise ValueError("Fixed comparisons require history_batch_pages=1 or 4")
    if history_batch_pages == 4:
        if HISTORY_PAGES in suite.get("settings", {}):
            raise ValueError("Set history_batch_pages once outside the suite")
        matrix = dict(matrix, settings=dict(matrix.get("settings", {}), history_batch_pages=4))
    if history_scatter4:
        if history_batch_pages != 4 or matrix.get(HISTORY_SCATTER, 0):
            raise ValueError("Use --history-batch-pages 4 and a control with history_scatter4 disabled")
        matrix = dict(matrix, history_scatter4=1)
    source = Path(fixed_arrivals)
    if not source.is_file() or not source.stat().st_size:
        raise ValueError(f"Missing or empty fixed-arrival source: {source}")
    summary = read(source.with_suffix(".summary.json"))
    cfg = summary["config"]
    if (cfg["seed"] != 0 or cfg["rate"] != suite["rate"] or cfg.get("fixed_arrivals")
            or not summary["plan_complete"] or not summary["succeeded"] or summary["failed"]):
        raise ValueError("Expected a successful closed-loop seed-0 source at the matrix rate")
    # Archived rounds carry the original plan. Reuse the benchmark's checks
    # for content, dependency times and completion times before writing either file.
    original = source.with_suffix(".plan.json")
    if original.is_file():
        recorded = read(original)
        fixed_plan(source, recorded["header"], recorded["entries"])

    result = {}
    for suffix, start in (("01", 1), ("23", 6)):
        rounds = []
        for i in range(len(versions)):
            order = versions[i:] + versions[:i]
            if suffix == "23":
                order.reverse()
            rounds.append(dict(suite, name=f"fixed{start+i:02d}", seeds=[0], variants=order))
        design = dict(matrix, url=f"http://127.0.0.1:213{suffix}",
                      fixed_arrivals=str(fixed_arrivals), suites=rounds)
        list(jobs(design))  # Validate launch settings and reset options as the series runner will.
        result[f"fixedAll{suffix}.json"] = design
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--fixed-arrivals", required=True, help="Closed-loop results.jsonl with its summary")
    parser.add_argument("--io-switch", choices=IO_SWITCHES, help="Enable one implementation switch for all rounds")
    parser.add_argument("--decode-tiles", action="store_true", help="Capture page-aligned split Decode on D")
    parser.add_argument("--decode-qkv", action="store_true", help="Pack Qwen2 QKV in 2/4-row D graphs")
    parser.add_argument("--prefill-history-mask", action="store_true",
                        help="Skip masks on fully visible tiles with prefill_tiles enabled")
    parser.add_argument("--prefill-chunk-recheck", action="store_true",
                        help="Recheck whole chunks on P for B0 through D. A stays a disabled control.")
    parser.add_argument("--p-send-done-queue-size", type=int, choices=(2, 32),
                        help="P completion metadata capacity. Does not resize the D payload queue.")
    parser.add_argument("--p-send-done-batch", type=int, choices=(2, 32),
                        help="Maximum ready P send receipts processed in one nonblocking poll")
    parser.add_argument("--history-batch-pages", type=int, choices=(1, 4), default=1,
                        help="Maximum number of D history pages per transfer task")
    parser.add_argument("--history-scatter4", action="store_true",
                        help="Use the fused H2D scatter with --history-batch-pages 4")
    parser.add_argument("--reuse-staged-prefix", nargs="?", type=int, choices=(0, 1), const=1, default=0,
                        help="Enable D staged prefix reuse alongside the chosen I/O and kernel settings")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    designs = plans(read(args.matrix), args.fixed_arrivals, args.io_switch, decode_tiles=args.decode_tiles,
                    decode_qkv=args.decode_qkv, reuse_staged_prefix=args.reuse_staged_prefix,
                    prefill_history_mask=args.prefill_history_mask,
                    prefill_chunk_recheck=args.prefill_chunk_recheck,
                    p_send_done_queue_size=args.p_send_done_queue_size,
                    p_send_done_batch=args.p_send_done_batch,
                    history_batch_pages=args.history_batch_pages, history_scatter4=args.history_scatter4)
    args.out.mkdir(parents=True, exist_ok=True)
    pending = {}
    for name, design in designs.items():
        path = args.out / name
        if not path.exists():
            pending[path] = json.dumps(design, indent=2, allow_nan=False) + "\n"
        elif encode(read(path)) != encode(design):
            raise ValueError(f"Refusing to replace an existing design at {path}")
    for path, text in pending.items():
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    for name in designs:
        print(args.out / name)


if __name__ == "__main__":
    main()
