"""Remaining Liger-paper operators, independently implemented for teaching.

GEMMs and final small reductions use PyTorch CUDA. Custom kernels implement
LayerNorm, paired RoPE, GeGLU and online CE, with a chunked linear/CE pipeline.
All autograd functions support first-order derivatives.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from kernels import _check_tensors

try:
    from triton.language.extra.libdevice import tanh
except ImportError:
    from triton.language.extra.cuda.libdevice import tanh


@triton.jit
def _ln_forward(X, W, B, Y, MEAN, INV, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * H + cols, cols < H, other=0).to(tl.float32)
    mean = tl.sum(x, 0) / H
    centered = tl.where(cols < H, x - mean, 0.)
    inv = tl.rsqrt(tl.sum(centered * centered, 0) / H + EPS)
    w = tl.load(W + cols, cols < H, other=0).to(tl.float32)
    b = tl.load(B + cols, cols < H, other=0).to(tl.float32)
    tl.store(Y + row * H + cols, centered * inv * w + b, cols < H)
    tl.store(MEAN + row, mean)
    tl.store(INV + row, inv)


@triton.jit
def _ln_dx(X, W, MEAN, INV, DY, DX, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * H + cols, cols < H, other=0).to(tl.float32)
    dy = tl.load(DY + row * H + cols, cols < H, other=0).to(tl.float32)
    w = tl.load(W + cols, cols < H, other=0).to(tl.float32)
    inv = tl.load(INV + row)
    norm = tl.where(cols < H, (x - tl.load(MEAN + row)) * inv, 0.)
    weighted = dy * w
    dx = inv * (weighted - tl.sum(weighted, 0) / H - norm * tl.sum(weighted * norm, 0) / H)
    tl.store(DX + row * H + cols, dx, cols < H)


@triton.jit
def _ln_affine_grad(X, MEAN, INV, DY, DW, DB, M: tl.constexpr, H: tl.constexpr,
                    ROWS: tl.constexpr, COLS: tl.constexpr):
    group = tl.program_id(0)
    rows = group * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    positions = rows[:, None].to(tl.int64) * H + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < H)
    x = tl.load(X + positions, mask, other=0).to(tl.float32)
    dy = tl.load(DY + positions, mask, other=0).to(tl.float32)
    mean = tl.load(MEAN + rows, rows < M, other=0)
    inv = tl.load(INV + rows, rows < M, other=0)
    norm = (x - mean[:, None]) * inv[:, None]
    tl.store(DW + group * H + cols, tl.sum(dy * norm, 0), cols < H)
    tl.store(DB + group * H + cols, tl.sum(dy, 0), cols < H)


class _LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps, num_warps):
        hidden = x.shape[-1]
        rows = x.numel() // hidden
        output = torch.empty_like(x)
        mean = torch.empty(rows, device=x.device, dtype=torch.float32)
        inv = torch.empty_like(mean)
        with torch.cuda.device(x.device):
            _ln_forward[(rows,)](x, weight, bias, output, mean, inv, hidden, eps,
                                  triton.next_power_of_2(hidden), num_warps=num_warps)
        ctx.save_for_backward(x, weight, mean, inv)
        ctx.num_warps = num_warps
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight, mean, inv = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        hidden = x.shape[-1]
        rows = x.numel() // hidden
        dx = torch.empty_like(x)
        dw = torch.empty((triton.cdiv(rows, 32), hidden), device=x.device, dtype=torch.float32)
        db = torch.empty_like(dw)
        with torch.cuda.device(x.device):
            _ln_dx[(rows,)](x, weight, mean, inv, grad_output, dx, hidden,
                             triton.next_power_of_2(hidden), num_warps=ctx.num_warps)
            _ln_affine_grad[(triton.cdiv(rows, 32), triton.cdiv(hidden, 128))](
                x, mean, inv, grad_output, dw, db, rows, hidden, 32, 128, num_warps=ctx.num_warps)
        return dx, dw.sum(0).to(weight.dtype), db.sum(0).to(weight.dtype), None, None


def layernorm(x, weight, bias, eps=1e-6, *, num_warps=4):
    _check_tensors(x, weight)
    _check_tensors(x, bias)
    if x.ndim < 1 or weight.shape != (x.shape[-1],) or bias.shape != weight.shape:
        raise ValueError("Expected affine weights of shape (H,).")
    if x.shape[-1] > 8192 or num_warps not in (4, 8) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Use H<=8192, num_warps=4/8 and positive finite eps.")
    return _LayerNorm.apply(x, weight, bias, eps, num_warps)


@triton.jit
def _geglu(GATE, UP, OUT, DY, DGATE, DUP, N: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    positions = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(GATE + positions, positions < N, other=0).to(tl.float32)
    b = tl.load(UP + positions, positions < N, other=0).to(tl.float32)
    t = tanh(0.7978845608028654 * (a + 0.044715 * a * a * a))
    gelu = 0.5 * a * (1 + t)
    if BACKWARD:
        grad = tl.load(DY + positions, positions < N, other=0).to(tl.float32)
        derivative = 0.5 * (1 + t) + 0.5 * a * (1 - t * t) * 0.7978845608028654 * (1 + 0.134145 * a * a)
        tl.store(DGATE + positions, grad * b * derivative, positions < N)
        tl.store(DUP + positions, grad * gelu, positions < N)
    else:
        tl.store(OUT + positions, gelu * b, positions < N)


class _GeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, block_size, num_warps):
        output = torch.empty_like(gate)
        with torch.cuda.device(gate.device):
            _geglu[(triton.cdiv(gate.numel(), block_size),)](gate, up, output, output, output, output,
                    gate.numel(), block_size, False, num_warps=num_warps)
        ctx.save_for_backward(gate, up)
        ctx.config = (block_size, num_warps)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        gate, up = ctx.saved_tensors
        block, warps = ctx.config
        da, db = torch.empty_like(gate), torch.empty_like(up)
        with torch.cuda.device(gate.device):
            _geglu[(triton.cdiv(gate.numel(), block),)](gate, up, da, grad_output.contiguous(), da, db,
                    gate.numel(), block, True, num_warps=warps)
        return da, db, None, None


def geglu(gate, up, *, block_size=256, num_warps=4):
    _check_tensors(gate, up)
    if gate.shape != up.shape or block_size not in (128, 256, 512, 1024) or num_warps not in (4, 8):
        raise ValueError("Use equal shapes, BLOCK=128/256/512/1024, warps=4/8.")
    return _GeGLU.apply(gate, up, block_size, num_warps)


@triton.jit
def _rope(Q, K, COS, SIN, YQ, YK, S: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
          D: tl.constexpr, COS_BATCH: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    heads: tl.constexpr = HQ if HQ > HK else HK
    position = row % S
    head = (row // S) % heads
    batch = row // (S * heads)
    columns = tl.arange(0, BLOCK)
    mask = columns < D // 2
    angle_batch = tl.where(COS_BATCH == 1, 0, batch)
    angle_offsets = (angle_batch * S + position) * D + columns
    cosine = tl.load(COS + angle_offsets, mask, other=0).to(tl.float32)
    sine = tl.load(SIN + angle_offsets, mask, other=0).to(tl.float32)
    if BACKWARD:
        sine = -sine
    q_offsets = ((batch * HQ + head) * S + position) * D + columns
    k_offsets = ((batch * HK + head) * S + position) * D + columns
    q1 = tl.load(Q + q_offsets, mask & (head < HQ), other=0).to(tl.float32)
    q2 = tl.load(Q + q_offsets + D // 2, mask & (head < HQ), other=0).to(tl.float32)
    k1 = tl.load(K + k_offsets, mask & (head < HK), other=0).to(tl.float32)
    k2 = tl.load(K + k_offsets + D // 2, mask & (head < HK), other=0).to(tl.float32)
    tl.store(YQ + q_offsets, q1 * cosine - q2 * sine, mask & (head < HQ))
    tl.store(YQ + q_offsets + D // 2, q2 * cosine + q1 * sine, mask & (head < HQ))
    tl.store(YK + k_offsets, k1 * cosine - k2 * sine, mask & (head < HK))
    tl.store(YK + k_offsets + D // 2, k2 * cosine + k1 * sine, mask & (head < HK))


def _rotate(query, key, cosine, sine, num_warps, backward):
    q_out, k_out = torch.empty_like(query), torch.empty_like(key)
    batch, q_heads, seq, dim = query.shape
    k_heads = key.shape[1]
    with torch.cuda.device(query.device):
        _rope[(batch * max(q_heads, k_heads) * seq,)](
            query, key, cosine, sine, q_out, k_out, seq, q_heads, k_heads, dim,
            cosine.shape[0], triton.next_power_of_2(dim // 2), backward, num_warps=num_warps)
    return q_out, k_out


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, cosine, sine, num_warps):
        ctx.save_for_backward(cosine, sine)
        ctx.shapes = (query.shape, key.shape)
        ctx.dtype, ctx.device, ctx.num_warps = query.dtype, query.device, num_warps
        return _rotate(query, key, cosine, sine, num_warps, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_query, grad_key):
        cosine, sine = ctx.saved_tensors
        if grad_query is None:
            grad_query = torch.zeros(ctx.shapes[0], device=ctx.device, dtype=ctx.dtype)
        if grad_key is None:
            grad_key = torch.zeros(ctx.shapes[1], device=ctx.device, dtype=ctx.dtype)
        dq, dk = _rotate(grad_query.contiguous(), grad_key.contiguous(), cosine, sine, ctx.num_warps, True)
        return dq, dk, None, None, None


def rope(query, key, cosine, sine, *, num_warps=4):
    _check_tensors(query, key)
    if query.ndim != 4 or key.ndim != 4 or query.shape[0] != key.shape[0] or query.shape[2:] != key.shape[2:]:
        raise ValueError("RoPE expects [B, heads, S, D] queries/keys with common B,S,D.")
    batch, _, seq, dim = query.shape
    if dim % 2 or dim > 256 or num_warps not in (4, 8):
        raise ValueError("Use even D<=256 and warps=4/8.")
    if cosine.shape != sine.shape or cosine.shape not in ((1, seq, dim), (batch, seq, dim)):
        raise ValueError("cos/sin must have shape [1 or B,S,D], with duplicated half-angles.")
    for angles in (cosine, sine):
        if angles.device != query.device or angles.dtype != torch.float32 or not angles.is_contiguous() or angles.requires_grad:
            raise ValueError("Angles must be fixed contiguous FP32 CUDA tensors.")
    return _RoPE.apply(query, key, cosine, sine, num_warps)


@triton.jit
def _ce_rows(LOGITS, TARGET, LOSS, GRAD, COUNT, V: tl.constexpr,
             IGNORE: tl.constexpr, MEAN_GRAD: tl.constexpr, STORE_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    local_cols = tl.arange(0, BLOCK)
    maximum = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0., tl.float32)
    # Online log-sum-exp bounds register use even for large vocabularies.
    for start in range(0, V, BLOCK):
        cols = start + local_cols
        values = tl.load(LOGITS + row * V + cols, cols < V, other=-float("inf")).to(tl.float32)
        new_maximum = tl.maximum(maximum, tl.max(values, 0))
        total = total * tl.exp(maximum - new_maximum) + tl.sum(tl.exp(values - new_maximum), 0)
        maximum = new_maximum
    log_sum = maximum + tl.log(total)
    label = tl.load(TARGET + row)
    valid = (label >= 0) & (label < V)
    ignored = label == IGNORE
    target_value = tl.load(LOGITS + row * V + label, valid, other=0).to(tl.float32)
    loss = tl.where(ignored, 0., tl.where(valid, log_sum - target_value, float("nan")))
    tl.store(LOSS + row, loss)
    if STORE_GRAD:
        scale = 1.
        if MEAN_GRAD:
            scale = 1. / tl.maximum(tl.load(COUNT), 1)
        for start in range(0, V, BLOCK):
            cols = start + local_cols
            values = tl.load(LOGITS + row * V + cols, cols < V, other=-float("inf")).to(tl.float32)
            grad = (tl.exp(values - log_sum) - (cols == label).to(tl.float32)) * scale
            grad = tl.where(ignored, 0., tl.where(valid, grad, float("nan")))
            tl.store(GRAD + row * V + cols, grad, cols < V)


def _ce_forward(logits, targets, count, ignore_index, mean_grad, block_size, num_warps, *, inplace=False, need_grad=True):
    losses = torch.empty(logits.shape[0], device=logits.device, dtype=torch.float32)
    gradient = logits if inplace or not need_grad else torch.empty_like(logits)
    block = min(triton.next_power_of_2(logits.shape[1]), block_size)
    with torch.cuda.device(logits.device):
        _ce_rows[(logits.shape[0],)](logits, targets, losses, gradient, count, logits.shape[1],
                                     ignore_index, mean_grad, need_grad, block, num_warps=num_warps)
    return losses, gradient


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, ignore_index, reduction, block_size, num_warps, inplace):
        count = (targets != ignore_index).sum()
        need_grad = ctx.needs_input_grad[0]
        losses, gradient = _ce_forward(logits, targets, count, ignore_index, reduction == "mean",
                                      block_size, num_warps, inplace=inplace, need_grad=need_grad)
        ctx.reduction = reduction
        if need_grad:
            ctx.save_for_backward(gradient)
        if reduction == "none":
            return losses
        total = losses.sum()
        return total / count if reduction == "mean" else total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (gradient,) = ctx.saved_tensors
        if ctx.reduction == "none":
            grad_output = grad_output[:, None]
        return (gradient * grad_output).to(gradient.dtype), None, None, None, None, None, None


def _check_loss_inputs(values, targets, vocabulary, block_size, num_warps):
    if not values.is_cuda or values.ndim != 2 or not values.is_contiguous() or values.numel() == 0:
        raise ValueError("Expected a nonempty contiguous CUDA matrix.")
    if values.dtype not in (torch.float32, torch.float16):
        raise ValueError("Expanded loss experiments support FP32/FP16.")
    if targets.device != values.device or targets.dtype != torch.long or targets.shape != (values.shape[0],) or not targets.is_contiguous():
        raise ValueError("targets must be a contiguous int64 vector on the same device.")
    if vocabulary < 1 or block_size not in (1024, 2048, 4096) or num_warps not in (4, 8):
        raise ValueError("Use positive vocabulary, BLOCK=1024/2048/4096 and warps=4/8.")


def cross_entropy(logits, targets, ignore_index=-100, reduction="mean", *, block_size=4096, num_warps=4, inplace=False):
    """With inplace=True, consume logits to store their gradient, as in Liger.

    Only use the consuming form when logits have no other live consumers.
    The benchmark gives every provider independent copies for each trial.
    """
    _check_loss_inputs(logits, targets, logits.shape[-1], block_size, num_warps)
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("reduction must be mean, sum or none.")
    return _CrossEntropy.apply(logits, targets, ignore_index, reduction, block_size, num_warps, inplace)


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_size, ignore_index, block_size, num_warps):
        count = (targets != ignore_index).sum()
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        grad_hidden = torch.empty_like(hidden) if need_grad else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_grad else None
        # Avoid materializing [all tokens, vocabulary]. Internal logits can be
        # overwritten once their loss has been computed.
        for start in range(0, hidden.shape[0], chunk_size):
            chunk = hidden[start:start + chunk_size]
            logits = chunk @ weight.t()
            losses, grad_logits = _ce_forward(logits, targets[start:start + chunk_size], count,
                                              ignore_index, True, block_size, num_warps,
                                              inplace=True, need_grad=need_grad)
            total += losses.sum()
            if need_grad:
                grad_hidden[start:start + chunk_size] = grad_logits @ weight
                # FP32 accumulation across chunks, including FP16 experiments.
                grad_weight.addmm_(grad_logits.float().t(), chunk.float())
        if need_grad:
            ctx.save_for_backward(grad_hidden, grad_weight.to(weight.dtype))
        return total / count

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        grad_hidden, grad_weight = ctx.saved_tensors
        return ((grad_hidden * grad_output).to(grad_hidden.dtype),
                (grad_weight * grad_output).to(grad_weight.dtype), None, None, None, None, None)


def linear_ce(hidden, weight, targets, ignore_index=-100, *, chunk_size=128, block_size=4096, num_warps=4):
    _check_tensors(hidden, weight)
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1]:
        raise ValueError("Expected hidden [tokens,H] and weight [V,H].")
    _check_loss_inputs(hidden, targets, weight.shape[0], block_size, num_warps)
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    return _LinearCE.apply(hidden, weight, targets, chunk_size, ignore_index, block_size, num_warps)
