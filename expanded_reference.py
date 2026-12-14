"""Reference semantics for the seven operators in Liger section 3.2."""

import torch
import torch.nn.functional as F

from reference import rmsnorm_reference, swiglu_reference


def compute_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def layernorm_reference(x, weight, bias, eps=1e-6):
    # Use the already optimized native LayerNorm as the performance baseline.
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def layernorm_math_reference(x, weight, bias, eps=1e-6):
    """Independent high-precision oracle; never used as the timing baseline."""
    values = x.double()
    centered = values - values.mean(dim=-1, keepdim=True)
    inverse_std = torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
    return (centered * inverse_std * weight.double() + bias.double()).to(x.dtype)


def geglu_reference(gate, up):
    values = gate.to(compute_dtype(gate))
    return (F.gelu(values, approximate="tanh") * up.to(values.dtype)).to(gate.dtype)


def rope_reference(query, key, cosine, sine):
    """Llama-style split-half rotation; positions are already in cos/sin."""
    def rotate(values):
        values_fp = values.to(compute_dtype(values))
        half = values.shape[-1] // 2
        cos = cosine[..., :half].to(values_fp.dtype).unsqueeze(1)
        sin = sine[..., :half].to(values_fp.dtype).unsqueeze(1)
        first, second = values_fp[..., :half], values_fp[..., half:]
        return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1).to(values.dtype)
    return rotate(query), rotate(key)


def cross_entropy_reference(logits, targets, ignore_index=-100, reduction="mean"):
    return F.cross_entropy(logits.to(compute_dtype(logits)), targets, ignore_index=ignore_index, reduction=reduction)


def linear_ce_reference(hidden, weight, targets, ignore_index=-100):
    logits = F.linear(hidden, weight)
    return cross_entropy_reference(logits, targets, ignore_index)


class _ChunkedLinearCE(torch.autograd.Function):
    """Memory-bounded PyTorch version used to verify the FLCE algorithm on CPU.

    CUDA uses the same chunking with a fused Triton loss/gradient kernel.
    First-order derivatives are computed in forward, as in the paper.
    """
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_size, ignore_index):
        valid_count = (targets != ignore_index).sum()
        total_loss = torch.zeros((), dtype=compute_dtype(hidden), device=hidden.device)
        grad_hidden = torch.empty_like(hidden)
        grad_weight = torch.zeros_like(weight, dtype=compute_dtype(weight))
        for start in range(0, hidden.shape[0], chunk_size):
            chunk = hidden[start:start + chunk_size]
            labels = targets[start:start + chunk_size]
            logits = F.linear(chunk, weight).to(compute_dtype(hidden))
            log_probs = F.log_softmax(logits, dim=-1)
            valid = labels != ignore_index
            safe_labels = labels.masked_fill(~valid, 0)
            row_ids = torch.arange(labels.numel(), device=labels.device)
            total_loss += (-log_probs[row_ids, safe_labels]).masked_fill(~valid, 0).sum()
            grad_logits = log_probs.exp()
            grad_logits[row_ids, safe_labels] -= 1
            grad_logits *= valid[:, None].to(grad_logits.dtype) / valid_count.clamp_min(1)
            grad_logits = grad_logits.to(hidden.dtype)
            grad_hidden[start:start + chunk_size] = grad_logits @ weight
            grad_weight += grad_logits.to(grad_weight.dtype).t() @ chunk.to(grad_weight.dtype)
        ctx.save_for_backward(grad_hidden, grad_weight.to(weight.dtype))
        return total_loss / valid_count

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        grad_hidden, grad_weight = ctx.saved_tensors
        return grad_hidden * grad_output, grad_weight * grad_output, None, None, None


def chunked_linear_ce_reference(hidden, weight, targets, chunk_size=128, ignore_index=-100):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return _ChunkedLinearCE.apply(hidden, weight, targets, chunk_size, ignore_index)


REFERENCE = {
    "rmsnorm": rmsnorm_reference,
    "swiglu": swiglu_reference,
    "layernorm": layernorm_reference,
    "geglu": geglu_reference,
    "rope": rope_reference,
    "cross_entropy": cross_entropy_reference,
    "linear_ce": linear_ce_reference,
}

CORRECTNESS_REFERENCE = {**REFERENCE, "layernorm": layernorm_math_reference}
