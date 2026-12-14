"""Educational Triton operators with configurable launch parameters.

RMSNorm reduces the last dimension. SwiGLU fuses SiLU and multiplication.
Inputs are contiguous CUDA tensors with the same dtype and device.
The formulas use FP32 arithmetic and round the outputs back to input dtype.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _rms_forward(X, W, Y, R, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + row * H + columns, columns < H, other=0).to(tl.float32)
    weights = tl.load(W + columns, columns < H, other=0).to(tl.float32)
    inverse_rms = tl.rsqrt(tl.sum(values * values, axis=0) / H + EPS)
    tl.store(Y + row * H + columns, values * inverse_rms * weights, columns < H)
    tl.store(R + row, inverse_rms)


@triton.jit
def _rms_grad_x(X, W, R, DY, DX, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    offsets = row * H + columns
    values = tl.load(X + offsets, columns < H, other=0).to(tl.float32)
    weights = tl.load(W + columns, columns < H, other=0).to(tl.float32)
    grad = tl.load(DY + offsets, columns < H, other=0).to(tl.float32)
    inverse_rms = tl.load(R + row)
    weighted_grad = grad * weights
    correction = tl.sum(weighted_grad * values, axis=0) / H
    grad_x = inverse_rms * (weighted_grad - values * inverse_rms * inverse_rms * correction)
    tl.store(DX + offsets, grad_x, columns < H)


@triton.jit
def _rms_grad_weight_partial(
    X, R, DY, PARTIAL, M: tl.constexpr, H: tl.constexpr,
    ROW_TILE: tl.constexpr, COL_TILE: tl.constexpr,
):
    # Reduce 32 token rows at a time. Independent partial sums avoid atomics.
    group = tl.program_id(0)
    rows = group * ROW_TILE + tl.arange(0, ROW_TILE)
    columns = tl.program_id(1) * COL_TILE + tl.arange(0, COL_TILE)
    offsets = rows[:, None] * H + columns[None, :]
    mask = (rows[:, None] < M) & (columns[None, :] < H)
    values = tl.load(X + offsets, mask, other=0).to(tl.float32)
    grad = tl.load(DY + offsets, mask, other=0).to(tl.float32)
    inverse_rms = tl.load(R + rows, rows < M, other=0)
    partial = tl.sum(grad * values * inverse_rms[:, None], axis=0)
    tl.store(PARTIAL + group * H + columns, partial, columns < H)


@triton.jit
def _swiglu_forward(GATE, UP, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(GATE + offsets, offsets < N, other=0).to(tl.float32)
    up = tl.load(UP + offsets, offsets < N, other=0).to(tl.float32)
    result = gate * tl.sigmoid(gate) * up
    tl.store(Y + offsets, result, offsets < N)


@triton.jit
def _swiglu_backward(GATE, UP, DY, DGATE, DUP, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(GATE + offsets, offsets < N, other=0).to(tl.float32)
    up = tl.load(UP + offsets, offsets < N, other=0).to(tl.float32)
    grad = tl.load(DY + offsets, offsets < N, other=0).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    grad_gate = grad * up * (sigmoid + silu * (1 - sigmoid))
    grad_up = grad * silu
    tl.store(DGATE + offsets, grad_gate, offsets < N)
    tl.store(DUP + offsets, grad_up, offsets < N)


def _check_tensors(first, second):
    if not first.is_cuda or first.device != second.device:
        raise ValueError("Both inputs must be on the same CUDA device.")
    if first.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Supported dtypes are float32, float16 and bfloat16.")
    if first.dtype != second.dtype:
        raise ValueError("Both inputs must have the same dtype.")
    if first.dtype == torch.bfloat16 and torch.cuda.get_device_capability(first.device)[0] < 8:
        raise ValueError("BF16 experiments require an Ampere or newer GPU.")
    if not first.is_contiguous() or not second.is_contiguous():
        raise ValueError("Call .contiguous() before these educational operators.")
    if first.numel() == 0 or second.numel() == 0:
        raise ValueError("Empty inputs are outside this experiment's scope.")


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, num_warps):
        hidden = x.shape[-1]
        rows = x.numel() // hidden
        y = torch.empty_like(x)
        inverse_rms = torch.empty(rows, device=x.device, dtype=torch.float32)
        block = triton.next_power_of_2(hidden)
        with torch.cuda.device(x.device):
            _rms_forward[(rows,)](x, weight, y, inverse_rms, hidden, eps, block, num_warps=num_warps)
        ctx.num_warps = num_warps
        ctx.save_for_backward(x, weight, inverse_rms)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight, inverse_rms = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        hidden = x.shape[-1]
        rows = x.numel() // hidden
        grad_x = torch.empty_like(x)
        groups = triton.cdiv(rows, 32)
        partial = torch.empty((groups, hidden), device=x.device, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _rms_grad_x[(rows,)](
                x, weight, inverse_rms, grad_output, grad_x, hidden,
                triton.next_power_of_2(hidden), num_warps=ctx.num_warps,
            )
            _rms_grad_weight_partial[(groups, triton.cdiv(hidden, 128))](
                x, inverse_rms, grad_output, partial, rows, hidden, 32, 128, num_warps=ctx.num_warps,
            )
            # Final reduction uses PyTorch's existing CUDA implementation.
            grad_weight = partial.sum(dim=0).to(weight.dtype)
        return grad_x, grad_weight, None, None


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, block_size, num_warps):
        y = torch.empty_like(gate)
        with torch.cuda.device(gate.device):
            _swiglu_forward[(triton.cdiv(gate.numel(), block_size),)](
                gate, up, y, gate.numel(), block_size, num_warps=num_warps,
            )
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        ctx.save_for_backward(gate, up)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        gate, up = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_gate = torch.empty_like(gate)
        grad_up = torch.empty_like(up)
        with torch.cuda.device(gate.device):
            _swiglu_backward[(triton.cdiv(gate.numel(), ctx.block_size),)](
                gate, up, grad_output, grad_gate, grad_up, gate.numel(), ctx.block_size, num_warps=ctx.num_warps,
            )
        return grad_gate, grad_up, None, None


def rmsnorm(x, weight, eps=1e-6, *, num_warps=4):
    _check_tensors(x, weight)
    if x.ndim < 1 or weight.shape != (x.shape[-1],):
        raise ValueError("weight must have shape (x.shape[-1],).")
    if x.shape[-1] > 8192:
        raise ValueError("This baseline supports hidden dimensions up to 8192.")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")
    if num_warps not in (4, 8):
        raise ValueError("This experiment supports num_warps=4 or 8.")
    return _RMSNorm.apply(x, weight, eps, num_warps)


def swiglu(gate, up, *, block_size=256, num_warps=4):
    _check_tensors(gate, up)
    if gate.shape != up.shape:
        raise ValueError("gate and up must have identical shapes.")
    if block_size not in (128, 256, 512, 1024) or num_warps not in (4, 8):
        raise ValueError("Use block_size in (128, 256, 512, 1024) and num_warps in (4, 8).")
    return _SwiGLU.apply(gate, up, block_size, num_warps)
