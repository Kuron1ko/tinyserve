"""Inference-only BF16 SwiGLU for a freshly allocated prefill gate projection."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _prefill_swiglu(GATE, UP, N, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < N
    gate = tl.load(GATE + i, valid, 0.).to(tl.float32)
    up = tl.load(UP + i, valid, 0.).to(tl.float32)
    # CUDA SiLU uses opmath float for BF16. Match its expf and division,
    # including the BF16 store that separates SiLU from eager multiplication.
    # Triton 3.2 emits div.rn.ftz.f32 for tl.div_rn. Keep subnormal
    # inputs and results, as PyTorch does when denormals are enabled.
    silu = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", constraints="=f,f,f",
        args=[gate, 1.0 + libdevice.exp(-gate)], dtype=tl.float32, is_pure=True, pack=1)
    rounded = silu.to(tl.bfloat16, fp_downcast_rounding="rtne")
    product = rounded.to(tl.float32) * up
    tl.store(GATE + i, product.to(tl.bfloat16, fp_downcast_rounding="rtne"), valid)


def prefill_swiglu(gate, up):
    """Return F.silu(gate) * up in gate's storage. The caller owns gate exclusively."""
    if (torch.is_grad_enabled() or gate.requires_grad or up.requires_grad
            or not gate.is_cuda or gate.device != up.device
            or gate.dtype != torch.bfloat16 or up.dtype != gate.dtype
            or gate.ndim != 2 or gate.shape != up.shape or not gate.numel()
            or gate.numel() >= 2**31 or not gate.is_contiguous() or not up.is_contiguous()
            or gate.is_neg() or up.is_neg()):
        raise ValueError("Expected matching nonempty contiguous CUDA BF16 matrices in inference mode")
    # Contiguous operands have equal byte spans. Offset views can overlap
    # even when the two data pointers differ.
    if abs(gate.data_ptr() - up.data_ptr()) < gate.numel() * gate.element_size():
        raise ValueError("Gate and up projection storage must not overlap")
    tile = 1024
    grid = (triton.cdiv(gate.numel(), tile),)
    if gate.device.index == torch.cuda.current_device():
        _prefill_swiglu[grid](gate, up, gate.numel(), tile, num_warps=4)
    else:
        with torch.cuda.device(gate.device):
            _prefill_swiglu[grid](gate, up, gate.numel(), tile, num_warps=4)
    return gate
