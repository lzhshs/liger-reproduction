"""Readable PyTorch formulas. CPU and CUDA share these reference functions."""

import torch


def rmsnorm_reference(x, weight, eps=1e-6):
    # FP32 accumulation avoids squaring FP16 values in FP16.
    # Keep FP64 for CPU finite-difference checks.
    compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    values = x.to(compute_dtype)
    inverse_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    return (values * inverse_rms * weight.to(compute_dtype)).to(x.dtype)


def swiglu_reference(gate, up):
    # The gate and up linear projections have already been computed.
    compute_dtype = torch.float64 if gate.dtype == torch.float64 else torch.float32
    values = gate.to(compute_dtype)
    return (values * torch.sigmoid(values) * up.to(compute_dtype)).to(gate.dtype)


def rmsnorm_grad_formula(x, weight, grad_output, eps=1e-6):
    """Analytical derivatives used to check the kernel's mathematics on CPU."""
    inverse_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    weighted_grad = grad_output * weight
    correction = (weighted_grad * x).mean(dim=-1, keepdim=True)
    grad_x = inverse_rms * (weighted_grad - x * inverse_rms.square() * correction)
    grad_weight = (grad_output * x * inverse_rms).reshape(-1, x.shape[-1]).sum(dim=0)
    return grad_x, grad_weight


def swiglu_grad_formula(gate, up, grad_output):
    sigmoid = torch.sigmoid(gate)
    silu = gate * sigmoid
    grad_gate = grad_output * up * (sigmoid + silu * (1 - sigmoid))
    grad_up = grad_output * silu
    return grad_gate, grad_up
