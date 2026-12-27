"""Reproduce pointer-based Triton compilation after an aligned warmup.

Use a fresh process for each run. The only difference between both attention
calls is the layout of the three input views. Packet construction is untimed.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace


def run(directory):
    import numpy as np
    import torch
    import triton
    from paged_attention import paged_attention
    from pd.prefill_inputs import PrefillInputs

    def binaries():
        return {p for p in directory.rglob("*.cubin") if "_paged_prefill" in p.name}

    def launch(flag, inputs):
        qsl, cuk, bt = inputs
        meta = SimpleNamespace(query_start_loc=qsl, cu_seqlens_k=cuk, block_table=bt,
                               num_seqs=bt.shape[0], max_query_len=512, max_seq_len=512, prefill_tiles=flag)
        before = binaries()
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = paged_attention(q, k, v, meta, 128**-.5, split_decode=True)
        torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - start)
        return out, dict(ms=ms, alignment=[w.data_ptr() % 16 for w in inputs],
                         new_binaries=len(binaries() - before))

    torch.manual_seed(42)
    device = "cuda"
    k, v = torch.randn((2, 9, 256, 2, 128), device=device, dtype=torch.bfloat16)
    q = torch.randn((2048, 12, 128), device=device, dtype=torch.bfloat16)
    pool = PrefillInputs(torch.zeros((4, 64), dtype=torch.int32, device=device), 2048)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  cuda=torch.version.cuda, cases={})
    for flag in (False, True):
        rows = []
        # 1, 2 and 3 requests, with and without a final row, realize all
        # six possible combinations of 16-byte aligned QSL, CUK and BT.
        for b in (3, 1, 2):
            n = b*512
            boundaries = np.arange(b+1)*512
            table = np.zeros((b, 64), dtype=np.int32)
            table[:, :2] = np.arange(1, 2*b+1).reshape(b, 2)
            for finals in ([], [511]):
                seq = np.arange(n)
                _, _, _, (_, *aligned) = pool.upload(seq, seq, seq, boundaries, [512]*b, table, finals)
                # Rebuild the old offsets, copying only the live metadata.
                idx = 6*n + 2*len(finals)
                buf = torch.empty(idx + 2*(b+1) + table.size, dtype=torch.int32, device=device)
                old = []
                for x in aligned:
                    old.append(buf[idx:idx+x.numel()].view_as(x).copy_(x))
                    idx += x.numel()
                if not rows:
                    _, warm = launch(flag, aligned)
                    if not warm["new_binaries"]:
                        raise RuntimeError("Expected a fresh Triton CUDA cache containing _paged_prefill")
                y, new_log = launch(flag, aligned)
                z, old_log = launch(flag, old)
                if any(new_log["alignment"]) or new_log["new_binaries"]:
                    raise AssertionError("Aligned view forced an unexpected specialization")
                if not torch.equal(y[:n].view(torch.int16), z[:n].view(torch.int16)):
                    raise AssertionError("Attention changed for equal metadata values")
                rows.append(dict(batch=b, final=len(finals), aligned=new_log, packed=old_log))
        report["cases"]["wide" if flag else "standard"] = dict(warmup=warm, probes=rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with TemporaryDirectory(prefix="tinyserve-check-") as tmp:
        os.environ["TRITON_CACHE_DIR"] = tmp
        result = run(Path(tmp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for mode, case in result["cases"].items():
        for layout in ("packed", "aligned"):
            probes = [p[layout] for p in case["probes"]]
            print(mode, layout, "new binaries", sum(p["new_binaries"] for p in probes),
                  "max wall ms", round(max(p["ms"] for p in probes), 3))
