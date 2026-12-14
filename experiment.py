"""CUDA correctness and benchmark runner. No CPU performance substitution."""

import argparse
import copy
import csv
import gc
import importlib.metadata
import json
import math
import platform
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from reference import rmsnorm_reference, swiglu_reference


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("需要 NVIDIA GPU。请在 Colab/Kaggle 启用 GPU，然后重跑；Mac 可运行 verify_expanded.py。")
    capability = torch.cuda.get_device_capability()
    if capability[0] < 7:
        raise RuntimeError("本项目采用现代 Triton，选 T4 或更新 GPU。P100 不在支持范围内。")


def providers(include_compile=False):
    from kernels import rmsnorm, swiglu
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction

    def liger_rms(x, weight):
        # FP32 intermediates, zero weight offset, preserve upstream gradients.
        return LigerRMSNormFunction.apply(x, weight, 1e-6, 0., "gemma", False)

    versions = {
        "pytorch": {"rmsnorm": rmsnorm_reference, "swiglu": swiglu_reference},
        "triton": {"rmsnorm": rmsnorm, "swiglu": swiglu},
        "liger": {"rmsnorm": liger_rms, "swiglu": LigerSiLUMulFunction.apply},
    }
    if include_compile:
        # The correctness matrix includes several ranks, dtypes and grad modes.
        # Keep their compiled variants instead of exhausting the default cache.
        torch._dynamo.config.cache_size_limit = 64
        versions["torch_compile"] = {
            "rmsnorm": torch.compile(rmsnorm_reference, dynamic=True),
            "swiglu": torch.compile(swiglu_reference, dynamic=True),
        }
    return versions


def make_inputs(op, shape, dtype, pattern="random"):
    x = torch.randn(shape, device="cuda", dtype=dtype)
    second_shape = (shape[-1],) if op == "rmsnorm" else shape
    second = torch.randn(second_shape, device="cuda", dtype=dtype)
    if pattern == "zero":
        x.zero_()
    elif pattern == "large":
        x.mul_(100)
    return x, second


def evaluate(fn, inputs, grad_output):
    # Official Liger SwiGLU overwrites its saved inputs during backward.
    # Every provider receives independent leaf tensors for every trial.
    leaves = tuple(value.detach().clone().requires_grad_(True) for value in inputs)
    output = fn(*leaves)
    gradients = torch.autograd.grad(output, leaves, grad_output)
    return (output.detach(), *(value.detach() for value in gradients))


def errors(actual, expected):
    delta = actual.double() - expected.double()
    return {
        "max_abs": delta.abs().max().item(),
        "mean_abs": delta.abs().mean().item(),
        "relative_l2": (delta.norm() / expected.double().norm().clamp_min(1e-12)).item(),
    }


def tolerances(dtype):
    # atol + rtol * |reference|, including reductions and near-zero values.
    return {
        torch.float32: (3e-4, 5e-5),
        torch.float16: (2e-2, 2e-3),
        torch.bfloat16: (5e-2, 2e-2),
    }[dtype]


def correctness(all_providers, dtypes):
    records = []
    cases = [((1, 1), "random"), ((7,), "random"), ((3, 7), "zero"), ((2, 3, 129), "random"),
             ((33, 769), "random"), ((8, 2048), "large"), ((2, 4096), "random"), ((2, 8192), "random")]
    for op in ("rmsnorm", "swiglu"):
        for dtype in dtypes:
            rtol, atol = tolerances(dtype)
            for shape, pattern in cases:
                inputs = make_inputs(op, shape, dtype, pattern)
                grad_output = torch.randn_like(inputs[0])
                expected = evaluate(all_providers["pytorch"][op], inputs, grad_output)
                for name, functions in all_providers.items():
                    actual = evaluate(functions[op], inputs, grad_output)
                    for component, value, reference in zip(("output", "grad_input_1", "grad_input_2"), actual, expected):
                        torch.testing.assert_close(
                            value, reference, rtol=rtol, atol=atol,
                            msg=lambda detail: f"{op}/{name}/{shape}/{dtype}/{pattern}/{component}\n{detail}",
                        )
                        records.append({"op": op, "provider": name, "shape": str(shape),
                                        "dtype": str(dtype), "pattern": pattern, "component": component,
                                        "rtol": rtol, "atol": atol, "passed": True, **errors(value, reference)})
    return records


def check_custom_contract():
    """Cover masking, gradient layouts, preservation and repeated backward."""
    from kernels import rmsnorm, swiglu

    for op, fn in (("rmsnorm", rmsnorm), ("swiglu", swiglu)):
        inputs = tuple(t.requires_grad_(True) for t in make_inputs(op, (5, 129), torch.float32))
        originals = tuple(t.detach().clone() for t in inputs)
        # Expanded gradient has a zero stride and must be made contiguous.
        grad = torch.randn(5, 1, device="cuda").expand(5, 129)
        output = fn(*inputs)
        first = torch.autograd.grad(output, inputs, grad, retain_graph=True)
        second = torch.autograd.grad(output, inputs, grad)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)
        for a, b in zip(inputs, originals):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        expected = evaluate({"rmsnorm": rmsnorm_reference, "swiglu": swiglu_reference}[op], originals, grad)
        for a, b in zip(first, expected[1:]):
            torch.testing.assert_close(a, b, rtol=3e-4, atol=5e-5)


class SmallFeedForward(torch.nn.Module):
    """A trainable RMSNorm + gated feed-forward block with real linear layers."""
    def __init__(self, functions):
        super().__init__()
        self.functions = functions
        self.weight = torch.nn.Parameter(torch.ones(64))
        self.gate = torch.nn.Linear(64, 128, bias=False)
        self.up = torch.nn.Linear(64, 128, bias=False)
        self.down = torch.nn.Linear(128, 64, bias=False)

    def forward(self, x):
        normalized = self.functions["rmsnorm"](x, self.weight)
        activated = self.functions["swiglu"](self.gate(normalized), self.up(normalized))
        return self.down(activated)


def training_check(all_providers):
    torch.manual_seed(123)
    template = SmallFeedForward(all_providers["pytorch"]).cuda()
    initial = copy.deepcopy(template.state_dict())
    inputs = torch.randn(32, 64, device="cuda")
    targets = torch.randn_like(inputs)
    records = []
    expected = None
    for name, functions in all_providers.items():
        model = SmallFeedForward(functions).cuda()
        model.load_state_dict(initial)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        losses = []
        for step in range(10):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(inputs) - targets).square().mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            records.append({"provider": name, "step": step, "loss": loss.item()})
        state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if expected is None:
            expected = (losses, state)
        else:
            torch.testing.assert_close(torch.tensor(losses), torch.tensor(expected[0]), rtol=1e-4, atol=1e-5)
            for key in state:
                torch.testing.assert_close(state[key], expected[1][key], rtol=2e-4, atol=2e-5)
    return records


def operation(fn, inputs, grad_output, mode):
    if mode == "forward":
        def run():
            with torch.no_grad():
                return fn(*inputs)
    else:
        def run():
            return evaluate(fn, inputs, grad_output)
    return run


def time_operation(run, samples=15, repeat=5, timing="events"):
    if timing not in ("events", "cudagraph"):
        raise ValueError(f"Unknown timing method {timing}")
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    graph = None
    captured_output = None
    replays_per_sample = 1
    warmup_elapsed_ms = 0.0
    if timing == "cudagraph":
        expected_output = run()
        # Record a batch so one replay excludes Python gaps between operators.
        # Each training call clones inputs inside the graph, including Liger's
        # mutable saved tensors, so replays start from the same original data.
        repeat = 32
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(repeat):
                captured_output = run()
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured_output, expected_output)
        del expected_output
        # A few short replays can finish before GPU operating state settles.
        # Use sustained device work, then make every sample about 5 ms long.
        pilot_start = torch.cuda.Event(enable_timing=True)
        pilot_end = torch.cuda.Event(enable_timing=True)
        pilot_start.record()
        graph.replay()
        pilot_end.record()
        pilot_end.synchronize()
        graph_ms = max(pilot_start.elapsed_time(pilot_end), 0.001)
        warmup_batch = max(1, min(64, math.ceil(10.0 / graph_ms)))
        warmup_start = torch.cuda.Event(enable_timing=True)
        warmup_end = torch.cuda.Event(enable_timing=True)
        warmup_start.record()
        while warmup_elapsed_ms < 200.0:
            for _ in range(warmup_batch):
                graph.replay()
            warmup_end.record()
            warmup_end.synchronize()
            warmup_elapsed_ms = warmup_start.elapsed_time(warmup_end)
        pilot_start.record()
        for _ in range(3):
            graph.replay()
        pilot_end.record()
        pilot_end.synchronize()
        graph_ms = max(pilot_start.elapsed_time(pilot_end) / 3, 0.001)
        replays_per_sample = max(1, math.ceil(5.0 / graph_ms))
    times = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        if graph is None:
            for _ in range(repeat):
                run()
        else:
            for _ in range(replays_per_sample):
                graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / (repeat * replays_per_sample))
    quartiles = statistics.quantiles(times, n=4, method="inclusive")
    # Keep graph outputs alive until replay completes, then release the pool
    # before the separate ordinary-execution memory measurement.
    del captured_output, graph
    return {"median_ms": statistics.median(times), "p25_ms": quartiles[0],
            "p75_ms": quartiles[2], "samples_ms": times,
            "calls_per_sample": repeat * replays_per_sample, "warmup_elapsed_ms": warmup_elapsed_ms}


def measure(run, samples=15, repeat=5, timing="events"):
    timing_result = time_operation(run, samples, repeat, timing=timing)
    gc.collect()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = run()
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - baseline
    del output
    return {**timing_result, "peak_extra_mib": peak_extra / (1024 ** 2)}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def environment():
    properties = torch.cuda.get_device_properties(0)
    packages = {name: importlib.metadata.version(name) for name in ("torch", "triton", "liger-kernel")}
    return {"utc_time": datetime.now(timezone.utc).isoformat(), "python": sys.version,
            "platform": platform.platform(), "packages": packages, "cuda": torch.version.cuda,
            "gpu": properties.name, "capability": torch.cuda.get_device_capability(),
            "memory_bytes": properties.total_memory, "seed": 42,
            "rmsnorm_semantics": "FP32 arithmetic, eps=1e-6, offset=0, Liger gemma casting",
            "training_timing": "forward + backward + fresh input clones for every provider",
            "memory_metric": "peak allocated bytes minus live bytes before one invocation, after warmup"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--include-compile", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path("results/tuning_cache.json"))
    parser.add_argument("--timing", choices=("events", "cudagraph"), default="events")
    parser.add_argument("--out", type=Path, default=Path("results/gpu"))
    args = parser.parse_args()
    require_cuda()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"{args.out} 已有结果。请换一个 --out 目录，以保留原始记录。")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = environment()
    metadata.update({"suite": args.suite, "include_compile": args.include_compile,
                     "autotune": args.autotune, "timing": args.timing, "status": "running"})
    metadata["timing_scope"] = (
        "CUDA Graph replay of 32 calls; at least 200 ms active warmup and approximately 5 ms per sample; compilation and capture excluded."
        if args.timing == "cudagraph" else "CUDA events around Python-submitted calls; host launch gaps included."
    )
    metadata["memory_scope"] = "Ordinary execution peak allocation, measured separately from CUDA Graph replay."
    metadata["identical_config_policy"] = "Identical custom configurations share a measurement; a separate fixed-config repeat diagnoses stability."
    metadata_path = args.out / "environment.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (args.out / "requirements-resolved.txt").write_text(freeze, encoding="utf-8")
    try:
        torch.manual_seed(42)
        random.seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        all_providers = providers(args.include_compile)
        dtypes = [torch.float32, torch.float16]
        if args.bf16:
            if torch.cuda.get_device_capability()[0] < 8:
                raise RuntimeError("此 GPU 缺少原生 BF16 支持。T4 请使用默认 FP32/FP16。")
            dtypes.append(torch.bfloat16)
        print("Checking outputs and gradients ...", flush=True)
        write_csv(args.out / "correctness.csv", correctness(all_providers, dtypes))
        check_custom_contract()
        write_csv(args.out / "training_check.csv", training_check(all_providers))
        print("Correctness passed. Benchmarking ...", flush=True)
        shapes = [(128, 512), (1024, 2048)]
        if args.suite == "full":
            shapes = [(m, h) for h in (512, 2048, 4096) for m in (128, 1024, 4096)]
        tuning_records, global_configs = {}, {}
        if args.autotune:
            from tuning import ConfigCache, configured, default_config, measurement_sources, select_global, tune, tuning_context

            cache = ConfigCache(args.cache)
            context = tuning_context(metadata)
            metadata["tuning_context"] = context
            metadata["tuning_method"] = "Calibration selects configs; independent input tensors and timing samples evaluate them."
            calibration_rows = []
            for op in ("rmsnorm", "swiglu"):
                for dtype in dtypes:
                    for mode in ("forward", "forward_backward"):
                        group = []
                        for shape in shapes:
                            inputs = make_inputs(op, shape, dtype)
                            entry = tune(op, inputs, torch.randn_like(inputs[0]), mode, cache, context, timing=args.timing)
                            tuning_records[(op, dtype, shape, mode)] = entry
                            group.append(entry)
                            calibration_rows.append({"op": op, "dtype": str(dtype), "shape": shape, "mode": mode, **entry})
                            (args.out / "calibration.json").write_text(json.dumps(calibration_rows, indent=2), encoding="utf-8")
                            state = "cache hit" if entry["cache_hit"] else "searched"
                            print(f"Tuning {op} {dtype} {shape} {mode}: {entry['best']} ({state})", flush=True)
                        global_configs[(op, dtype, mode)] = select_global(group)
            write_csv(args.out / "global_configs.csv", [
                {"op": key[0], "dtype": str(key[1]), "mode": key[2], "config": json.dumps(value)}
                for key, value in global_configs.items()
            ])
        rows, raw, repeat_checks = [], [], []
        for op in ("rmsnorm", "swiglu"):
            for dtype in dtypes:
                for shape in shapes:
                    inputs = make_inputs(op, shape, dtype)
                    grad_output = torch.randn_like(inputs[0])
                    for mode in ("forward", "forward_backward"):
                        functions = {name: operators[op] for name, operators in all_providers.items()}
                        sources = {name: name for name in functions}
                        configurations = {name: None for name in functions}
                        if args.autotune:
                            entry = tuning_records[(op, dtype, shape, mode)]
                            functions["autotuned"] = configured(op, entry["best"])
                            functions["global_config"] = configured(op, global_configs[(op, dtype, mode)])
                            configurations.update({"triton": default_config(op), "autotuned": entry["best"],
                                                   "global_config": global_configs[(op, dtype, mode)]})
                            sources = measurement_sources(configurations)
                        names = list(dict.fromkeys(sources.values()))
                        random.shuffle(names)
                        measured = {}
                        for source_name in names:
                            run = operation(functions[source_name], inputs, grad_output, mode)
                            metrics = measure(run, timing=args.timing)
                            measured[source_name] = dict(metrics)
                            sample_times = metrics.pop("samples_ms")
                            for name in functions:
                                if sources[name] != source_name:
                                    continue
                                record = {"op": op, "provider": name, "dtype": str(dtype), "rows": shape[0],
                                          "hidden": shape[1], "mode": mode, "measurement_source": source_name,
                                          "config": json.dumps(configurations[name]), **metrics,
                                          "elements_per_second": inputs[0].numel() / (metrics["median_ms"] / 1000)}
                                rows.append(record)
                                raw.append({**record, "samples_ms": sample_times})
                            write_csv(args.out / "benchmark.csv", rows)
                            (args.out / "timing_samples.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
                            print(f"{op} {source_name} {dtype} {shape} {mode} {metrics['median_ms']:.4f} ms", flush=True)
                        if args.autotune:
                            repeated = time_operation(operation(functions["triton"], inputs, grad_output, mode),
                                                      samples=9, timing=args.timing)
                            first = measured["triton"]
                            repeat_checks.append({"op": op, "dtype": str(dtype), "rows": shape[0], "hidden": shape[1],
                                                  "mode": mode, "first_ms": first["median_ms"],
                                                  "repeated_ms": repeated["median_ms"],
                                                  "repeat_ratio": repeated["median_ms"] / first["median_ms"],
                                                  "first_samples_ms": json.dumps(first["samples_ms"]),
                                                  "repeated_samples_ms": json.dumps(repeated["samples_ms"])})
                            write_csv(args.out / "repeatability.csv", repeat_checks)
        if args.autotune:
            comparisons = []
            for key, entry in tuning_records.items():
                op, dtype, shape, mode = key
                matching = {row["provider"]: row for row in rows if
                            (row["op"], row["dtype"], row["rows"], row["hidden"], row["mode"]) ==
                            (op, str(dtype), shape[0], shape[1], mode)}
                fixed = matching["triton"]["median_ms"]
                adaptive = matching["autotuned"]["median_ms"]
                saving = fixed - adaptive
                same_config = entry["best"] == default_config(op)
                separated_iqr = matching["autotuned"]["p75_ms"] < matching["triton"]["p25_ms"]
                comparisons.append({"op": op, "dtype": str(dtype), "rows": shape[0], "hidden": shape[1],
                                    "mode": mode, "best": json.dumps(entry["best"]), "cache_hit": entry["cache_hit"],
                                    "selection_reason": entry["selection_reason"], "same_config_as_fixed": same_config,
                                    "gain_supported_by_iqr": separated_iqr,
                                    "speedup_vs_fixed": fixed / adaptive,
                                    "speedup_vs_global": matching["global_config"]["median_ms"] / adaptive,
                                    "search_wall_ms": entry["search_wall_ms"],
                                    "prepare_wall_ms": entry["prepare_wall_ms"],
                                    "break_even_calls": math.ceil(entry["search_wall_ms"] / saving)
                                    if saving > 0 and separated_iqr and not same_config else "no_clear_saving"})
            write_csv(args.out / "tuning_comparison.csv", comparisons)
            (args.out / "tuning_cache.json").write_text(args.cache.read_text(encoding="utf-8"), encoding="utf-8")
        metadata["status"] = "passed"
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
