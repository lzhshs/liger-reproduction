"""Shared operator contracts for microbenchmarks and the language model."""

import math
from functools import partial

import torch

from expanded_reference import REFERENCE


OPERATORS = tuple(REFERENCE)
DIFFERENTIABLE = {"rmsnorm": (0, 1), "swiglu": (0, 1), "layernorm": (0, 1, 2),
                  "geglu": (0, 1), "rope": (0, 1), "cross_entropy": (0,), "linear_ce": (0, 1)}
LOSS_OPERATORS = ("cross_entropy", "linear_ce")


def paper_chunk_size(tokens, hidden, vocabulary):
    groups = math.ceil(vocabulary / hidden)
    rows = math.ceil(tokens / groups)
    return 1 << (rows - 1).bit_length()


def default_config(op, inputs):
    if op in ("rmsnorm", "layernorm", "rope"):
        return {"num_warps": 4}
    if op in ("swiglu", "geglu"):
        return {"block_size": 256, "num_warps": 4}
    if op == "cross_entropy":
        width = 1 << (inputs[0].shape[-1] - 1).bit_length()
        return {"block_size": min(4096, max(1024, width)), "num_warps": 4, "inplace": True}
    if op == "linear_ce":
        hidden, weight = inputs[:2]
        return {"chunk_size": min(hidden.shape[0], paper_chunk_size(hidden.shape[0], hidden.shape[1], weight.shape[0])),
                "block_size": 4096, "num_warps": 4}
    raise ValueError(op)


def candidates(op, inputs, logits_budget_mib=64):
    baseline = default_config(op, inputs)
    if op in ("rmsnorm", "layernorm", "rope"):
        return [{"num_warps": value} for value in (4, 8)]
    if op in ("swiglu", "geglu"):
        return [{"block_size": block, "num_warps": warps}
                for block in (128, 256, 512, 1024) for warps in (4, 8)]
    if op == "cross_entropy":
        return [{**baseline, "block_size": block, "num_warps": warps}
                for block in (1024, 2048, 4096) if block <= baseline["block_size"] for warps in (4, 8)]
    hidden, weight = inputs[:2]
    maximum_rows = max(1, int(logits_budget_mib * 2**20) // (weight.shape[0] * hidden.element_size()))
    sizes = {baseline["chunk_size"]}
    sizes.update(min(value, hidden.shape[0], maximum_rows) for value in (32, 128, 512))
    return [{"chunk_size": rows, "block_size": 4096, "num_warps": warps}
            for rows in sorted(sizes) for warps in (4, 8)]


def custom_functions():
    from kernels import rmsnorm, swiglu
    from expanded_kernels import layernorm, geglu, rope, cross_entropy, linear_ce
    return dict(rmsnorm=rmsnorm, swiglu=swiglu, layernorm=layernorm, geglu=geglu,
                rope=rope, cross_entropy=cross_entropy, linear_ce=linear_ce)


def configured(op, config):
    return partial(custom_functions()[op], **config)


def official_functions():
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    from liger_kernel.ops.layer_norm import LigerLayerNormFunction
    from liger_kernel.ops.geglu import LigerGELUMulFunction
    from liger_kernel.ops.rope import LigerRopeFunction
    from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction
    from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction

    def rmsnorm(x, weight):
        return LigerRMSNormFunction.apply(x, weight, 1e-6, 0., "gemma", False)

    def layernorm(x, weight, bias):
        return LigerLayerNormFunction.apply(x, weight, bias, 1e-6)

    def rope(query, key, cosine, sine):
        # Preserve caller tensors, including degenerate H=1 / S=1 layouts.
        query_buffer = query.transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2)
        key_buffer = key.transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2)
        return LigerRopeFunction.apply(query_buffer, key_buffer, cosine, sine, None, 1)

    def cross_entropy(logits, targets):
        return LigerCrossEntropyFunction.apply(logits, targets, None, -100, 0., 0., "mean", None, False)[0].float()

    def linear_ce(hidden, weight, targets):
        return LigerFusedLinearCrossEntropyFunction.apply(hidden, weight, targets, None, None,
                                                         -100, 0., 0., "mean", None, False)[0].float()

    return dict(rmsnorm=rmsnorm, swiglu=LigerSiLUMulFunction.apply, layernorm=layernorm,
                geglu=LigerGELUMulFunction.apply, rope=rope,
                cross_entropy=cross_entropy, linear_ce=linear_ce)


def make_case(op, shape, dtype, device="cuda", *, ignore_some=True):
    def random(size):
        return torch.randn(size, device=device, dtype=dtype)
    if op == "rmsnorm":
        return random(shape), random((shape[-1],))
    if op == "layernorm":
        return random(shape), random((shape[-1],)), random((shape[-1],))
    if op in ("swiglu", "geglu"):
        return random(shape), random(shape)
    if op == "rope":
        batch, seq, q_heads, k_heads, dim = shape
        angles = torch.randn((1, seq, dim // 2), device=device, dtype=torch.float32)
        angles = torch.cat((angles, angles), dim=-1)
        return random((batch, q_heads, seq, dim)), random((batch, k_heads, seq, dim)), angles.cos(), angles.sin()
    vocabulary = shape[-1]
    targets = torch.randint(vocabulary, (shape[0],), device=device)
    if ignore_some and targets.numel() > 1:
        targets[::7] = -100
    targets[-1] = vocabulary - 1
    if op == "cross_entropy":
        return random(shape), targets
    if op == "linear_ce":
        rows, hidden, vocabulary = shape
        return random((rows, hidden)), random((vocabulary, hidden)) / math.sqrt(hidden), targets
    raise ValueError(op)


def as_tuple(value):
    return value if isinstance(value, tuple) else (value,)


def evaluate(op, fn, inputs, gradients=None):
    leaves = tuple(value.detach().clone().requires_grad_(True) if index in DIFFERENTIABLE[op]
                   else value for index, value in enumerate(inputs))
    output = as_tuple(fn(*leaves))
    if gradients is None:
        gradients = tuple(torch.ones_like(value) * 0.37 for value in output)
    if op == "rope":
        gradients = tuple(value.clone() for value in gradients)
    targets = tuple(leaves[index] for index in DIFFERENTIABLE[op])
    grads = torch.autograd.grad(output, targets, gradients)
    return tuple(value.detach() for value in output + grads)


def operation(op, fn, inputs, mode):
    if mode == "forward":
        def run():
            with torch.no_grad():
                return fn(*inputs)
    elif mode == "forward_backward":
        with torch.no_grad():
            output = as_tuple(REFERENCE[op](*inputs))
            gradients = tuple(torch.full_like(value, 0.37) for value in output)
        def run():
            return evaluate(op, fn, inputs, gradients)
    else:
        raise ValueError(mode)
    return run


def case_shapes(op, suite):
    if op == "rope":
        return [(1, 32, 4, 2, 64)] if suite == "smoke" else [(2, seq, 8, 2, dim) for seq in (128, 512) for dim in (64, 128)]
    if op == "cross_entropy":
        return [(32, 1024)] if suite == "smoke" else [(256, v) for v in (40960, 81920, 122880, 163840)]
    if op == "linear_ce":
        return [(32, 64, 1024)] if suite == "smoke" else [(512, 256, v) for v in (8192, 32768, 65536)]
    return [(128, 512)] if suite == "smoke" else [(m, h) for m in (128, 1024) for h in (512, 2048, 4096)]


def correctness_shapes(op):
    if op == "rope":
        return [(1, 1, 1, 1, 6), (2, 7, 6, 2, 32), (1, 17, 4, 2, 64)]
    if op == "cross_entropy":
        return [(3, 7), (19, 1031), (5, 4097)]
    if op == "linear_ce":
        return [(3, 7, 11), (19, 33, 257), (35, 64, 1031)]
    return [(3, 7), (2, 3, 129), (33, 769)]
