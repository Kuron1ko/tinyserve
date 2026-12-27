"""Single-GPU P-only replay of auditBudget01 seed 1. No server or D scheduling.

Run from the repository root with --legacy-only on runners without packed
prefill. By default compare both implementations and fail on any same-shape
KV or logit mismatch. A different cross-shape outcome is diagnostic only.
"""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pd.agentic import token_digest


PAGE = 256
PREFIX = 27 * PAGE
INPUTS = {
    0: ("1f5d85912fe6bcebc4bd5f9734531687a7c62d666eb104c514a169a451440bd6", 7033),
    2: ("4044625221b3ecfc9ab468589566f9bfda9c82551aa4d99a560c9414e3510bdd", 8018),
}
# P prefill_step rows grouped in emission order by start_s. An integer is
# the target row's length. Peers are (start, length, original prompt length).
COMMON = (
    ((1024, 512, 3914), 512),
    ((1536, 512, 3914), 512),
    (512, (0, 512, 2211)),
    ((1024, 15, 1039), 512, (512, 256, 2211)),
    ((3584, 330, 3914), 512),
    ((1024, 183, 1207), (0, 512, 2859), 256),
    (512, (2048, 512, 3918)),
    (512, (2560, 512, 3918)),
    (512, (3072, 512, 3918)),
    ((2048, 163, 2211), (2048, 512, 2859), 256),
    (512, (512, 512, 12002)),
    ((1024, 512, 2613), 512),
)
SHAPES = {
    "budget1off": COMMON + (
        (512, (1536, 512, 12002)),
        ((2560, 53, 2613), 512, (1024, 256, 1518)),
        (377, (2560, 512, 12002)),
    ),
    "budget1on": COMMON + (
        ((1536, 512, 2613), 512),
        ((2048, 512, 2613), 512),
        (377, (1792, 512, 4490)),
    ),
}
EXPECTED = {"budget1off": 220, "budget1on": 82}


def load_inputs(path):
    with path.open("rb") as stream:
        for line in stream:
            if INPUTS[2][0].encode() not in line:
                continue
            turns = {t["turn"]: t for t in json.loads(line)["turns"]}
            if turns.get(2, {}).get("input_sha256") != INPUTS[2][0]:
                continue
            ids = {}
            for i, (digest, length) in INPUTS.items():
                ids[i] = turns[i]["prompt_token_ids"]
                if len(ids[i]) != length or token_digest(ids[i]) != digest:
                    raise ValueError(f"Frozen input mismatch at turn {i}")
            if ids[0][:PREFIX] != ids[2][:PREFIX]:
                raise ValueError("The two prompts do not share the required full pages")
            return ids
    raise ValueError("Missing audited prompts in the frozen evaluation file")


def replay(runner, ids, shape, packed, *, swap_from=None):
    import torch
    from serve import Request, SamplingParams, ScheduledRequest

    if packed is not None:
        runner.packed_prefill = packed
    caches = [layer.self_attn.kv_cache for layer in runner.model.layers]
    for cache in caches:
        cache[:, :193].zero_()
    params = SamplingParams(temperature=0, ignore_eos=True)
    history = Request("history", ids[0], params)
    cursor, free = 0, 34
    for number, rows in enumerate(SHAPES[shape], 1):
        if number == 14 and swap_from:
            rows = SHAPES[swap_from][13]
        batch = []
        for row in rows:
            if isinstance(row, int):
                req, start, count = history, cursor, row
                cursor += count
                req.block_ids = list(range(1, 1 + (cursor + PAGE - 1) // PAGE))
            else:
                start, count, prompt = row
                req = Request(f"peer-{free}", [1] * prompt, params)
                pages = (start + count + PAGE - 1) // PAGE
                req.block_ids = list(range(free, free + pages))
                free += pages
            req.num_computed_tokens = start + count
            batch.append(ScheduledRequest(req, start, count))
        if free > 193 or free > caches[0].shape[1]:
            raise RuntimeError("Not enough isolated filler pages")
        runner.run(batch)
    if cursor != len(ids[0]):
        raise ValueError("Incomplete history")

    # Only pages 1..27 are shared. Page 28 has a private tail from turn 0.
    # Turn 1 published no further complete pages. Turn 2 uses fresh pages 29..33.
    def capture(start, end, valid):
        data = torch.stack([cache[:, start:end] for cache in caches])
        return data.view(torch.uint8).reshape(len(caches), 2, (end-start)*PAGE, -1)[:, :, :valid].contiguous()

    prefix = capture(1, 28, PREFIX)
    target = Request("target", ids[2], params)
    target.num_cached_tokens = PREFIX
    target.block_ids = list(range(1, 28))
    for start, count in ((PREFIX, 1024), (7936, 82)):
        target.num_computed_tokens = start + count
        last = 29 + (start - PREFIX + count + PAGE - 1) // PAGE
        target.block_ids.extend(range(29 + (start - PREFIX) // PAGE, last))
        tokens, logits = runner.run([ScheduledRequest(target, start, count)])
    if not torch.equal(prefix, capture(1, 28, PREFIX)):
        raise RuntimeError("Replaying the suffix mutated shared KV")
    suffix = capture(29, 34, len(ids[2])-PREFIX)
    if len(tokens) != 1 or not torch.isfinite(logits).all().item():
        raise RuntimeError("Expected one finite logit vector")
    return dict(prefix=prefix.cpu().numpy(), suffix=suffix.cpu().numpy(),
                logits=logits[0].cpu().numpy(), token=tokens[0])


def describe(run):
    import numpy as np
    logits = run["logits"]
    # Match argmax's first-index tie rule, even when two BF16 logits tie.
    best = np.argsort(-logits, kind="stable")[:2]
    if run["token"] != int(best[0]):
        raise ValueError("Sampler disagrees with greedy argmax")
    return dict(token=run["token"], top2=[[int(i), float(logits[i])] for i in best],
                margin=float(logits[best[0]] - logits[best[1]]),
                logits_82_220=[float(logits[i]) for i in (82, 220)],
                sha256={k: hashlib.sha256(run[k]).hexdigest() for k in ("prefix", "suffix", "logits")})


def compare(a, b):
    import numpy as np
    diff = a["prefix"] != b["prefix"]
    per_page = diff.reshape(*diff.shape[:2], PREFIX // PAGE, -1).sum(axis=(0, 1, 3))
    return dict(prefix_bytes=diff.size, changed_prefix_bytes=int(per_page.sum()),
                changed_prefix_bytes_by_page=per_page.tolist(),
                changed_suffix_bytes=int(np.count_nonzero(a["suffix"] != b["suffix"])),
                changed_logit_bytes=int(np.count_nonzero(a["logits"].view(np.uint8) != b["logits"].view(np.uint8))),
                max_abs_logit_delta=float(np.max(np.abs(a["logits"] - b["logits"]))),
                same_token=a["token"] == b["token"])


def diagnose(runner, inputs, legacy_only, swap_batch14=False):
    if not legacy_only and not hasattr(runner, "packed_prefill"):
        raise RuntimeError("Runner lacks packed_prefill. Use --legacy-only to test shapes alone.")
    modes = {"legacy": False if hasattr(runner, "packed_prefill") else None}
    if not legacy_only:
        modes["packed"] = True
    report = dict(source="auditBudget01/s1/C", inputs=INPUTS, expected=EXPECTED,
                  note="P only. Frozen turns 0 and 2, isolated filler peers with zero prior KV. "
                       "Shape names are trace labels. No D guard or transport runs.",
                  modes={}, same_shape={}, implementations_match=None)
    previous = {}
    for mode, packed in modes.items():
        runs = {name: replay(runner, inputs, name, packed) for name in SHAPES}
        desc = {name: describe(run) for name, run in runs.items()}
        report["modes"][mode] = dict(runs=desc, cross_shape=compare(*runs.values()),
                                    reproduced=all(desc[k]["token"] == v for k, v in EXPECTED.items()))
        if previous:
            report["same_shape"] = {k: compare(previous[k], runs[k]) for k in SHAPES}
            report["implementations_match"] = all(
                desc[k] == report["modes"]["legacy"]["runs"][k] for k in SHAPES)
        previous = runs
    if swap_batch14:
        # Cross only the start=6144 batch of turn 0. All other rows, including
        # the two batches that produce the reported logits, stay fixed.
        swaps = report["legacy_swap_batch14"] = {}
        for base, donor in zip(SHAPES, reversed(SHAPES)):
            hybrid = describe(replay(runner, inputs, base, modes["legacy"], swap_from=donor))
            swaps[base] = dict(donor=donor, run=hybrid,
                               matches_donor=hybrid == report["modes"]["legacy"]["runs"][donor])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, default=Path("artifacts/frozen/evaluation.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/Qwen2.5-1.5B"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--legacy-only", action="store_true")
    parser.add_argument("--swap-batch14", action="store_true",
                        help="Repeat old-path runs with the 14th history batch swapped between shapes.")
    args = parser.parse_args()
    inputs = load_inputs(args.workload)
    if not args.model.is_dir():
        parser.error("Expected a local Qwen2.5-1.5B model directory")
    import torch
    from serve import Config, ModelRunner

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
        runner = ModelRunner(Config(model=str(args.model), attention_backend="triton_split_decode",
                                    block_size=PAGE, max_model_len=16384, max_num_seqs=16,
                                    max_num_batched_tokens=1024, gpu_memory_utilization=.8,
                                    use_cuda_graphs=False))
        runner.allocate_kv_cache()
        report = diagnose(runner, inputs, args.legacy_only, args.swap_batch14)
    report.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data + "\n", encoding="utf-8")
    print(data)
    if report["implementations_match"] is False:
        raise SystemExit("Same-shape KV, logits or greedy tokens differ")


if __name__ == "__main__":
    main()
