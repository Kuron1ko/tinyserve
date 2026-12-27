"""Pointwise RMSNorm fusion with the original PyTorch FP32 reduction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _square(X, SQUARES, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    x = tl.load(X + i).to(tl.float32)
    tl.store(SQUARES + i, x * x)


@triton.jit
def _normalize(X, W, MEAN, Y, EPS: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    x = tl.load(X + i).to(tl.float32)
    w = tl.load(W + i % WIDTH).to(tl.float32)
    ms = tl.load(MEAN + i // WIDTH)
    tl.store(Y + i, x * tl.rsqrt(ms + EPS) * w)


def rms_norm(x, weight, eps):
    """Dense inference rows only. Preserve the mean kernel's order and FP32 intermediates."""
    tile = 256
    if (not x.is_cuda or x.ndim != 2 or not x.numel() or x.shape[1] % tile
            or weight.shape != (x.shape[1],) or weight.device != x.device
            or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("Expected nonempty dense CUDA BF16 rows of width divisible by 256 and matching weights")
    grid = (x.numel() // tile,)
    squares = torch.empty_like(x, dtype=torch.float32)
    y = torch.empty_like(x)
    _square[grid](x, squares, tile, num_warps=1)
    # A Triton row reduction can perturb near-tied greedy predictions. Keep
    # the same FP32 reduction shape as the unfused model, including the last dimension.
    mean = squares.mean(-1, keepdim=True)
    _normalize[grid](x, weight, mean, y, eps, x.shape[1], tile, num_warps=1, enable_fp_fusion=False)
    return y
