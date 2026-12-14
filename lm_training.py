"""Small real-text decoder LM: complete forward/backward/AdamW comparisons."""

import argparse
import copy
import gc
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from expanded_suite import OperatorSet, context_metadata
from experiment import require_cuda, write_csv
from tuning import ConfigCache


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    width: int = 384
    intermediate: int = 1024
    layers: int = 6
    heads: int = 6
    kv_heads: int = 3
    norm: str = "rmsnorm"
    activation: str = "swiglu"


class Normalization(torch.nn.Module):
    def __init__(self, config, operators):
        super().__init__()
        self.op = config.norm
        self.operators = operators
        self.weight = torch.nn.Parameter(torch.ones(config.width))
        self.bias = torch.nn.Parameter(torch.zeros(config.width)) if self.op == "layernorm" else None

    def forward(self, x):
        if self.bias is None:
            return self.operators[self.op](x.contiguous(), self.weight)
        return self.operators[self.op](x.contiguous(), self.weight, self.bias)


class DecoderBlock(torch.nn.Module):
    def __init__(self, config, operators):
        super().__init__()
        self.config, self.operators = config, operators
        self.norm1 = Normalization(config, operators)
        self.norm2 = Normalization(config, operators)
        self.query = torch.nn.Linear(config.width, config.width, bias=False)
        key_width = config.kv_heads * (config.width // config.heads)
        self.key = torch.nn.Linear(config.width, key_width, bias=False)
        self.value = torch.nn.Linear(config.width, key_width, bias=False)
        self.attention_output = torch.nn.Linear(config.width, config.width, bias=False)
        self.gate = torch.nn.Linear(config.width, config.intermediate, bias=False)
        self.up = torch.nn.Linear(config.width, config.intermediate, bias=False)
        self.down = torch.nn.Linear(config.intermediate, config.width, bias=False)

    def forward(self, x, cosine, sine):
        batch, seq, _ = x.shape
        config = self.config
        dim = config.width // config.heads
        normalized = self.norm1(x)
        query = self.query(normalized).view(batch, seq, config.heads, dim).transpose(1, 2).contiguous()
        key = self.key(normalized).view(batch, seq, config.kv_heads, dim).transpose(1, 2).contiguous()
        value = self.value(normalized).view(batch, seq, config.kv_heads, dim).transpose(1, 2)
        query, key = self.operators["rope"](query, key, cosine, sine)
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)
        attention = attention.transpose(1, 2).reshape(batch, seq, config.width)
        x = x + self.attention_output(attention)
        normalized = self.norm2(x)
        activated = self.operators[config.activation](self.gate(normalized), self.up(normalized))
        return x + self.down(activated)


class SmallLanguageModel(torch.nn.Module):
    def __init__(self, config, operators, loss_mode="linear_ce"):
        super().__init__()
        if config.width % config.heads or config.heads % config.kv_heads or (config.width // config.heads) % 2:
            raise ValueError("Use an even head dimension and heads divisible by kv_heads.")
        self.config, self.operators, self.loss_mode = config, operators, loss_mode
        self.embedding = torch.nn.Embedding(config.vocab_size, config.width)
        self.blocks = torch.nn.ModuleList([DecoderBlock(config, operators) for _ in range(config.layers)])
        self.final_norm = Normalization(config, operators)
        self.lm_head = torch.nn.Linear(config.width, config.vocab_size, bias=False)
        dim = config.width // config.heads
        self.register_buffer("inverse_frequency", 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)))

    def forward(self, tokens, targets):
        positions = torch.arange(tokens.shape[1], device=tokens.device, dtype=torch.float32)
        angles = positions[:, None] * self.inverse_frequency[None, :]
        angles = torch.cat((angles, angles), dim=-1)[None]
        cosine, sine = angles.cos().contiguous(), angles.sin().contiguous()
        x = self.embedding(tokens)
        for block in self.blocks:
            x = block(x, cosine, sine)
        hidden = self.final_norm(x).reshape(-1, self.config.width)
        labels = targets.reshape(-1)
        if self.loss_mode == "cross_entropy":
            return self.operators["cross_entropy"](self.lm_head(hidden), labels)
        return self.operators["linear_ce"](hidden, self.lm_head.weight, labels)


def batches_from_tokens(tokens, *, count, batch_size, seq_len, seed, device):
    generator = torch.Generator().manual_seed(seed)
    available = len(tokens) - seq_len
    if available < 1:
        raise ValueError("Text is too short for the selected sequence length.")
    starts = torch.randint(available, (count, batch_size), generator=generator)
    batches = []
    for row in starts:
        x = torch.stack([tokens[int(start):int(start) + seq_len] for start in row]).to(device)
        y = torch.stack([tokens[int(start) + 1:int(start) + seq_len + 1] for start in row]).to(device)
        batches.append((x, y))
    return batches


def new_model(config, operators, initial, device):
    model = SmallLanguageModel(config, operators, loss_mode="cross_entropy" if operators.provider == "triton_ce" else "linear_ce")
    model.load_state_dict(initial)
    return model.to(device)


def train_variant(config, provider, initial, batches, validation, cache, context):
    operators = OperatorSet(provider, cache, context)
    model = new_model(config, operators, initial, "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    # Warm first-use tuning and Adam state allocation, then restore identical
    # weights and reset optimizer moments before collecting training steps.
    for x, target in batches[:3]:
        optimizer.zero_grad(set_to_none=True)
        model(x, target).backward()
        optimizer.step()
    model.load_state_dict(initial)
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                value.zero_()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    losses, times = [], []
    for x, target in batches:
        torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = model(x, target)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - started) * 1000)
        losses.append(loss.item())
        if not math.isfinite(losses[-1]):
            raise RuntimeError(f"Non-finite training loss for {provider}")
    peak = torch.cuda.max_memory_allocated()
    with torch.no_grad():
        validation_loss = statistics.mean(model(x, y).item() for x, y in validation)
    final_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    metrics = {"provider": provider, "parameters": sum(p.numel() for p in model.parameters()),
               "median_step_ms": statistics.median(times), "mean_step_ms": statistics.mean(times),
               "tokens_per_second": batches[0][0].numel() / (statistics.mean(times) / 1000),
               "peak_allocated_mib": peak / 2**20, "incremental_peak_mib": (peak - start_allocated) / 2**20,
               "first_loss": losses[0], "last_loss": losses[-1], "validation_loss": validation_loss,
               "validation_perplexity": math.exp(validation_loss)}
    return metrics, losses, times, final_state, operators.records


def probe_memory(config, initial, tokens, batch_size, seq_len):
    """Probe the full-logit reference; use one common batch size for all variants."""
    while batch_size >= 1:
        try:
            operators = OperatorSet("pytorch")
            model = new_model(config, operators, initial, "cuda")
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            probe = batches_from_tokens(tokens, count=1, batch_size=batch_size, seq_len=seq_len, seed=5, device="cuda")
            model(*probe[0]).backward()
            optimizer.step()
            torch.cuda.synchronize()
            del model, optimizer, probe
            gc.collect()
            torch.cuda.empty_cache()
            return batch_size
        except torch.cuda.OutOfMemoryError:
            # Release locals from this failed probe before trying a smaller batch.
            model = optimizer = probe = None
            gc.collect()
            torch.cuda.empty_cache()
            batch_size //= 2
    raise RuntimeError("Even batch_size=1 exceeded free GPU memory for this model profile.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--data", type=Path, default=Path("data/lm_text"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("results/expanded_tuning_cache.json"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--no-autotune", action="store_true")
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (6 if args.suite == "smoke" else 60)
    if steps < 3:
        raise ValueError("Use at least 3 steps.")
    require_cuda()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose a new output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data / "manifest.json").read_text())
    arrays = np.load(args.data / "tokens.npz")
    train_tokens = torch.from_numpy(arrays["train"].copy())
    valid_tokens = torch.from_numpy(arrays["valid"].copy())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    metadata = context_metadata()
    metadata.update(status="running", suite=args.suite, dataset=manifest, precision="float32", autotune=not args.no_autotune,
                    scope="real-text small decoder LM trained from random initialization",
                    timing="synchronized wall time includes forward, backward and AdamW; data already on GPU",
                    attention="PyTorch math SDPA shared by all implementations", profiles=[])
    env_path = args.out / "environment.json"
    env_path.write_text(json.dumps(metadata, indent=2))
    (args.out / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    cache = ConfigCache(args.cache)
    all_metrics, curve, tune_records = [], [], []
    providers = ["pytorch", "triton", "triton_ce", "liger"]
    if not args.no_autotune:
        providers.append("autotuned")
    try:
        for architecture, norm, activation in (("rms_swiglu", "rmsnorm", "swiglu"),
                                                ("ln_geglu", "layernorm", "geglu")):
            torch.manual_seed(2026)
            random.seed(2026)
            config = ModelConfig(vocab_size=manifest["vocab_size"], norm=norm, activation=activation)
            if args.suite == "smoke":
                config.width, config.intermediate, config.layers, config.heads, config.kv_heads = 128, 256, 2, 4, 2
            template = SmallLanguageModel(config, OperatorSet("pytorch"))
            initial = copy.deepcopy(template.state_dict())
            del template
            seq = 64 if args.suite == "smoke" else 256
            batch = 2 if args.suite == "smoke" else 4
            with sdpa_kernel(SDPBackend.MATH):
                batch = probe_memory(config, initial, train_tokens, batch, seq)
                metadata["profiles"].append({"name": architecture, **asdict(config), "batch": batch, "sequence": seq, "steps": steps})
                env_path.write_text(json.dumps(metadata, indent=2))
                batches = batches_from_tokens(train_tokens, count=steps, batch_size=batch, seq_len=seq, seed=11, device="cuda")
                validation = batches_from_tokens(valid_tokens, count=3, batch_size=batch, seq_len=seq, seed=12, device="cuda")
                reference_losses = reference_state = None
                for provider in providers:
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(f"Training {architecture} / {provider}, B={batch}, S={seq}, steps={steps}", flush=True)
                    metrics, losses, times, state, records = train_variant(
                        config, provider, initial, batches, validation, cache, metadata)
                    if reference_state is None:
                        reference_losses, reference_state = losses, state
                    metrics["architecture"] = architecture
                    metrics["max_loss_difference"] = max(abs(a - b) for a, b in zip(losses, reference_losses))
                    metrics["max_parameter_difference"] = max((state[name] - reference_state[name]).abs().max().item() for name in state)
                    metrics["verification_passed"] = False
                    all_metrics.append(metrics)
                    curve.extend({"architecture": architecture, "provider": provider, "step": i,
                                  "loss": loss, "step_ms": elapsed} for i, (loss, elapsed) in enumerate(zip(losses, times)))
                    tune_records.extend({"architecture": architecture, **record} for record in records)
                    write_csv(args.out / "training_summary.csv", all_metrics)
                    write_csv(args.out / "training_curve.csv", curve)
                    (args.out / "model_tuning.json").write_text(json.dumps(tune_records, indent=2))
                    torch.testing.assert_close(torch.tensor(losses), torch.tensor(reference_losses), rtol=1e-3, atol=2e-4)
                    for name in state:
                        torch.testing.assert_close(state[name], reference_state[name], rtol=3e-3, atol=3e-4,
                                                   msg=lambda detail: f"{architecture}/{provider}/{name}\n{detail}")
                    metrics["verification_passed"] = True
                    write_csv(args.out / "training_summary.csv", all_metrics)
                    print(metrics, flush=True)
                    del state
                del batches, validation, reference_state, initial
        metadata["status"] = "passed"
        if args.cache.exists():
            (args.out / "tuning_cache.json").write_bytes(args.cache.read_bytes())
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        env_path.write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
