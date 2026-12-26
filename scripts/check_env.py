"""Check project imports, CUDA, BF16 kernels and backend availability; no model download."""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-gpus", type=int, default=2)
    parser.add_argument("--expected-cuda", help="Require this torch CUDA build, e.g. 12.4")
    parser.add_argument("--transport", choices=["nccl", "gloo"], default="nccl")
    parser.add_argument("--attention-backend", choices=["triton", "torch", "flash_attn"], default="triton")
    parser.add_argument("--with-data-tools", action="store_true",
                        help="Also import pandas/datasets used by standalone data/reporting tools")
    args = parser.parse_args()
    if args.min_gpus < 1:
        parser.error("--min-gpus must be positive")
    if sys.platform != "linux":
        parser.exit(1, "Use Linux or WSL for P/D services.\n")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        for module in ("torch", "transformers", "huggingface_hub", "safetensors",
                       "numpy", "fastapi", "uvicorn", "httpx", "serve", "pd.worker"):
            importlib.import_module(module)
        if args.with_data_tools:
            for module in ("pandas", "datasets"):
                importlib.import_module(module)
        import torch
        import torch.distributed as dist
        if args.expected_cuda and torch.version.cuda != args.expected_cuda:
            raise RuntimeError(f"Expected CUDA {args.expected_cuda}, got torch {torch.__version__} "
                               f"with CUDA {torch.version.cuda} in {sys.executable}")
        from serve import Config, ATTENTION_BACKENDS
        Config(model="environment-check", attention_backend=args.attention_backend, block_size=256)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: check NVIDIA driver and the installed torch wheel")
        if torch.cuda.device_count() < args.min_gpus:
            raise RuntimeError(f"Need {args.min_gpus} visible GPUs, found {torch.cuda.device_count()}")
        available = dist.is_nccl_available() if args.transport == "nccl" else dist.is_gloo_available()
        if not available:
            raise RuntimeError(f"torch.distributed backend {args.transport} is unavailable")
        devices = []
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError(f"cuda:{index} does not support BF16")
                x = torch.ones((32, 32), device=f"cuda:{index}", dtype=torch.bfloat16)
                y = x @ x
                torch.cuda.synchronize(index)
                if y[0, 0].item() != 32:
                    raise RuntimeError(f"cuda:{index} BF16 kernel check failed")
                # Execute a real batched paged attention call, not just import it.
                # Uniform V makes the expected result exact for either path.
                from types import SimpleNamespace
                q = torch.zeros((2, 4, 64), device=x.device, dtype=torch.bfloat16)
                k = torch.zeros((2, 256, 2, 64), device=x.device, dtype=q.dtype)
                v = torch.ones_like(k)
                meta = SimpleNamespace(num_seqs=2, max_query_len=1, max_seq_len=256,
                    query_start_loc=torch.tensor([0, 1, 2], device=x.device, dtype=torch.int32),
                    cu_seqlens_k=torch.tensor([0, 255, 511], device=x.device, dtype=torch.int32),
                    block_table=torch.tensor([[0], [1]], device=x.device, dtype=torch.int32),
                    query_start_loc_cpu=[0, 1, 2], seq_lens_cpu=[255, 256])
                attention = ATTENTION_BACKENDS[args.attention_backend]
                result = attention(q, k, v, meta, .125)
                if not torch.allclose(result, torch.ones_like(result), atol=.01):
                    raise RuntimeError(f"cuda:{index} batched decode kernel check failed")
                if args.attention_backend == "triton":
                    # Compile both paths on the installed driver, including the
                    # pointer-table kernel used for cross-layer KV transfers.
                    from pd.page_copy import LayerPageCopier
                    meta.max_query_len = 2
                    meta.query_start_loc_cpu = [0, 2, 4]
                    meta.query_start_loc = torch.tensor(meta.query_start_loc_cpu, device=x.device,
                                                        dtype=torch.int32)
                    result = attention(q.repeat(2, 1, 1), k, v, meta, .125)
                    if not torch.allclose(result, torch.ones_like(result), atol=.01):
                        raise RuntimeError(f"cuda:{index} batched prefill kernel check failed")
                    caches = [torch.stack((k, v)), torch.stack((v, k))]
                    copier = LayerPageCopier(caches)
                    wire = copier.pack([0])
                    for cache in caches:
                        cache[:, 1].zero_()
                    copier.unpack([1], wire)
                    if not all(torch.equal(cache[:, 0], cache[:, 1]) for cache in caches):
                        raise RuntimeError(f"cuda:{index} local KV page copy check failed")
                devices.append({"index": index, "name": torch.cuda.get_device_name(index),
                                "memory_gib": round(torch.cuda.get_device_properties(index).total_memory / 2**30, 1)})
        packages = ["torch", "triton", "transformers", "tokenizers", "huggingface-hub", "safetensors",
                    "numpy", "fastapi", "uvicorn", "httpx"]
        if args.with_data_tools:
            packages += ["pandas", "datasets"]
        print(json.dumps({"ok": True, "python": platform.python_version(), "executable": sys.executable,
                          "cuda_runtime": torch.version.cuda, "backend": args.transport,
                          "attention_backend": args.attention_backend,
                          "data_tools_checked": args.with_data_tools,
                          "packages": {name: importlib.metadata.version(name) for name in packages},
                          "devices": devices}, indent=2))
        print("Serving environment check passed. This does not test cross-GPU KV communication; run smoke_launchers.py next.")
        if not args.with_data_tools:
            print("Optional pandas/datasets imports were not checked; use --with-data-tools to include them.")
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        parser.exit(1, f"Environment check failed: {exc}\n")


if __name__ == "__main__":
    main()
