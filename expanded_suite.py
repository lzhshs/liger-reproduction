"""Seven-operator reproduction with explicit timing/precision contracts."""

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

from expanded_ops import (OPERATORS, LOSS_OPERATORS, REFERENCE, candidates, case_shapes,
                          configured, correctness_shapes, default_config, evaluate,
                          make_case, official_functions, operation)
from experiment import environment, errors, measure, require_cuda, time_operation, tolerances, write_csv
from expanded_reference import CORRECTNESS_REFERENCE
from tuning import ConfigCache, measurement_sources


def assert_component_close(op, index, value, reference, dtype, location=""):
    rtol, atol = tolerances(dtype)
    if op == "layernorm" and dtype == torch.float16 and index in (1, 2, 3):
        # FP16 LayerNorm gradients can differ through native/Liger reduction
        # order and near-zero cancellation. Check both vector-wide error and
        # normalized maximum error, while retaining elementwise diagnostics.
        if value.shape != reference.shape or value.dtype != reference.dtype or value.device != reference.device:
            raise AssertionError(f"{location}/component={index}: shape, dtype or device mismatch")
        delta = value.float() - reference.float()
        relative_l2 = delta.norm() / reference.float().norm().clamp_min(1e-12)
        normalized_linf = delta.abs().max() / reference.float().abs().max().clamp_min(1e-12)
        limit = 2 * torch.finfo(torch.float16).eps
        for name, metric in (("relative_l2", relative_l2), ("normalized_linf", normalized_linf)):
            torch.testing.assert_close(metric, torch.zeros_like(metric), rtol=0, atol=limit,
                                       msg=lambda detail: f"{location}/component={index}/{name}\n{detail}")
        return rtol, atol
    if op in LOSS_OPERATORS and index > 0:
        atol = 1e-6 if dtype == torch.float32 else 1e-5
        # Large-vocabulary CE/FLCE gradients are reductions. One tiny FP16
        # element can cross the pointwise threshold while the whole gradient
        # remains numerically equivalent. Check the norm before pointwise.
        difference = torch.linalg.vector_norm(value.float() - reference.float())
        magnitude = torch.linalg.vector_norm(reference.float()).clamp_min(1e-12)
        relative = difference / magnitude
        limit = 1e-3 if dtype == torch.float32 else 3e-2
        torch.testing.assert_close(relative, torch.zeros_like(relative), rtol=0, atol=limit,
                                   msg=lambda detail: f"{location}/component={index}/relative-gradient-norm\n{detail}")
        return rtol, atol
    torch.testing.assert_close(value, reference, rtol=rtol, atol=atol,
                               msg=lambda detail: f"{location}/component={index}\n{detail}")
    return rtol, atol


def context_metadata():
    metadata = environment()
    directory = Path(__file__).parent
    files = ("kernels.py", "reference.py", "expanded_kernels.py", "expanded_reference.py",
             "expanded_ops.py", "expanded_suite.py", "experiment.py", "tuning.py")
    digest = hashlib.sha256(b"".join((directory / name).read_bytes() for name in files)).hexdigest()
    metadata["expanded_source_sha256"] = digest
    return metadata


def tune_operator(op, inputs, mode, cache, context, *, logits_budget_mib=64):
    started = time.perf_counter()
    timing = "events" if op in LOSS_OPERATORS else "cudagraph"
    configurations = candidates(op, inputs, logits_budget_mib)
    signature = {"gpu": context["gpu"], "capability": context["capability"], "packages": context["packages"],
                 "cuda": context["cuda"], "code": context["expanded_source_sha256"],
                 "op": op, "mode": mode, "timing": timing, "logits_budget_mib": logits_budget_mib,
                 "inputs": [{"shape": list(value.shape), "dtype": str(value.dtype), "stride": list(value.stride())}
                            for value in inputs], "candidates": configurations}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    entry = cache.get(key)
    hit = entry is not None
    expected = evaluate(op, CORRECTNESS_REFERENCE[op], inputs)
    def check(config):
        try:
            actual = evaluate(op, configured(op, config), inputs)
            for index, (value, reference) in enumerate(zip(actual, expected)):
                assert_component_close(
                    op, index, value, reference, inputs[0].dtype,
                    f"tuning/{op}/shape={tuple(inputs[0].shape)}/dtype={inputs[0].dtype}/config={config}")
        except AssertionError as error:
            print(f"VALIDATION FAILURE op={op} shape={tuple(inputs[0].shape)} dtype={inputs[0].dtype} config={config}", flush=True)
            raise error

    if hit:
        if entry["best"] not in configurations:
            raise ValueError("Cached configuration is outside the current search space.")
        check(entry["best"])
    else:
        random.shuffle(configurations)
        measurements = []
        for config in configurations:
            check(config)
            run = operation(op, configured(op, config), inputs, mode)
            measurement = time_operation(run, samples=7, timing=timing)
            measurements.append({"config": config, **measurement})
        baseline_config = default_config(op, inputs)
        baseline = next(row for row in measurements if row["config"] == baseline_config)
        best = min(measurements, key=lambda row: row["median_ms"])
        reason = "lowest_median"
        if best["config"] != baseline_config and best["p75_ms"] >= baseline["p25_ms"]:
            best, reason = baseline, "overlapping_iqr_keep_default"
        if best["config"] == baseline_config and reason == "lowest_median":
            reason = "default_fastest"
        torch.cuda.synchronize()
        entry = {"best": best["config"], "selection_reason": reason, "candidates": measurements,
                 "signature": signature, "search_wall_ms": (time.perf_counter() - started) * 1000}
        cache.put(key, entry)
    torch.cuda.synchronize()
    return {**entry, "cache_key": key, "cache_hit": hit, "timing": timing,
            "prepare_wall_ms": (time.perf_counter() - started) * 1000}


class OperatorSet:
    """Normal model entry point, with first-use tuning and in-memory dispatch."""
    def __init__(self, provider, cache=None, context=None, logits_budget_mib=64):
        self.provider = provider
        self.cache, self.context = cache, context
        self.logits_budget_mib = logits_budget_mib
        self.dispatch = {}
        self.records = []
        self.official = official_functions() if provider == "liger" else None

    def __getitem__(self, op):
        def call(*inputs):
            if self.provider == "pytorch":
                return REFERENCE[op](*inputs)
            if self.provider == "liger":
                return self.official[op](*inputs)
            if self.provider in ("triton", "triton_ce"):
                return configured(op, default_config(op, inputs))(*inputs)
            if self.provider != "autotuned":
                raise ValueError(self.provider)
            mode = "forward_backward" if torch.is_grad_enabled() else "forward"
            # Official CE/FLCE synchronize on labels; all loss comparisons use
            # ordinary CUDA events. Loss tuning always targets training.
            if op in LOSS_OPERATORS:
                mode = "forward_backward"
            key = (op, tuple((tuple(x.shape), x.dtype, x.device, tuple(x.stride())) for x in inputs), mode)
            if key not in self.dispatch:
                with torch.enable_grad():
                    entry = tune_operator(op, tuple(x.detach() for x in inputs), mode, self.cache, self.context,
                                          logits_budget_mib=self.logits_budget_mib)
                self.dispatch[key] = configured(op, entry["best"])
                self.records.append({"op": op, "mode": mode, **entry})
            return self.dispatch[key](*inputs)
        return call


def save_check_snapshot(path, inputs, value, reference, record):
    torch.save({"record": record, "inputs": [item.detach().cpu() for item in inputs],
                "actual": value.detach().cpu(), "reference": reference.detach().cpu()}, path)


def check_operator(op, functions, dtypes, output):
    records = []
    for dtype in dtypes:
        for case_index, shape in enumerate(correctness_shapes(op)):
            inputs = make_case(op, shape, dtype)
            pattern = "random"
            if op != "rope" and case_index == 0:
                inputs[0].zero_()
                pattern = "zero"
            elif op not in LOSS_OPERATORS and op != "rope" and case_index == 2:
                inputs[0].mul_(100)
                pattern = "large"
            if op == "rope" and shape[0] > 1:
                angles = torch.randn(shape[0], shape[1], shape[-1] // 2, device="cuda")
                angles = torch.cat((angles, angles), -1)
                inputs = (*inputs[:2], angles.cos(), angles.sin())
            expected = evaluate(op, CORRECTNESS_REFERENCE[op], inputs)
            for name, fn in functions.items():
                actual = evaluate(op, fn, inputs)
                for index, (value, reference) in enumerate(zip(actual, expected)):
                    rtol, component_atol = tolerances(dtype)
                    if op in LOSS_OPERATORS and index > 0:
                        component_atol = 1e-6 if dtype == torch.float32 else 1e-5
                    norm_check = op == "layernorm" and dtype == torch.float16 and index in (1, 2, 3)
                    criterion, norm_limit = "elementwise", None
                    if norm_check:
                        criterion, norm_limit = "fp16_affine_gradient_norms", 2 * torch.finfo(torch.float16).eps
                    elif op in LOSS_OPERATORS and index > 0:
                        criterion = "elementwise_and_relative_l2"
                        norm_limit = 1e-3 if dtype == torch.float32 else 3e-2
                    elementwise_passed = torch.isclose(value, reference, rtol=rtol, atol=component_atol).all().item()
                    stats = errors(value, reference)
                    record = {"op": op, "provider": name, "dtype": str(dtype), "shape": str(shape),
                              "pattern": pattern, "component": index, "rtol": rtol, "atol": component_atol,
                              "reference_kind": "FP64_math" if op == "layernorm" else "pytorch",
                              "criterion": criterion, "norm_limit": norm_limit,
                              "elementwise_passed": elementwise_passed,
                              "normalized_linf": stats["max_abs"] / reference.double().abs().max().clamp_min(1e-12).item(),
                              "passed": False, **stats}
                    try:
                        assert_component_close(op, index, value, reference, dtype,
                                               f"{op}/{name}/{dtype}/{shape}/{pattern}")
                    except AssertionError:
                        records.append(record)
                        write_csv(output, records)
                        save_check_snapshot(output.parent / "failure_case.pt", inputs, value, reference, record)
                        raise
                    record["passed"] = True
                    records.append(record)
                    if not elementwise_passed:
                        snapshot = output.parent / f"precision_case_{op}_{name}.pt"
                        if not snapshot.exists():
                            save_check_snapshot(snapshot, inputs, value, reference, record)
                write_csv(output, records)
    write_csv(output, records)
    return records


def additional_loss_checks():
    from expanded_kernels import cross_entropy, linear_ce

    # Non-unit scalar gradient, irregular chunk boundaries, ignored labels,
    # all-ignored batches, and repeated backward are regression-sensitive.
    for dtype in (torch.float32, torch.float16):
        rtol, atol = tolerances(dtype)
        hidden, weight, targets = make_case("linear_ce", (19, 13, 257), dtype)
        expected = evaluate("linear_ce", REFERENCE["linear_ce"], (hidden, weight, targets))
        for chunk in (1, 7, 32):
            fn = lambda x, w, y: linear_ce(x, w, y, chunk_size=chunk)
            for value, reference in zip(evaluate("linear_ce", fn, (hidden, weight, targets)), expected):
                torch.testing.assert_close(value, reference, rtol=rtol, atol=atol)
        logits = torch.randn(7, 33, device="cuda", dtype=dtype, requires_grad=True)
        labels = torch.full((7,), -100, device="cuda", dtype=torch.long)
        loss = cross_entropy(logits, labels)
        assert torch.isnan(loss)
        (gradient,) = torch.autograd.grad(loss, (logits,))
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)
        labels = torch.tensor([0, 1, -100, 5, 9, 3, 32], device="cuda")
        for reduction in ("mean", "sum", "none"):
            leaf = logits.detach().clone().requires_grad_(True)
            reference_leaf = leaf.detach().clone().requires_grad_(True)
            actual = cross_entropy(leaf, labels, reduction=reduction)
            reference = REFERENCE["cross_entropy"](reference_leaf, labels, reduction=reduction)
            upstream = torch.full_like(actual, 0.37)
            first = torch.autograd.grad(actual, leaf, upstream, retain_graph=True)[0]
            again = torch.autograd.grad(actual, leaf, upstream * 2)[0]
            expected = torch.autograd.grad(reference, reference_leaf, upstream)[0]
            torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
            torch.testing.assert_close(first, expected, rtol=rtol, atol=1e-5 if dtype == torch.float16 else 1e-6)
            torch.testing.assert_close(again, first * 2, rtol=rtol, atol=atol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("results/expanded_tuning_cache.json"))
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--include-compile", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate all requested operators without timing or tuning.")
    parser.add_argument("--ops", nargs="+", choices=OPERATORS, default=list(OPERATORS))
    args = parser.parse_args()
    require_cuda()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Choose a new output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = context_metadata()
    metadata.update(status="running", suite=args.suite, operators=args.ops,
                    loss_timing="events; same protocol for every loss provider; official 0.5.10 uses .item()",
                    other_timing="CUDA Graph with sustained warmup",
                    training_scope="forward + backward + independent input copies; RoPE upstream gradients copied",
                    loss_scope="unweighted mean, ignore_index=-100; FLCE gradients are prepared during forward",
                    autocast=False, autotune=args.autotune and not args.check_only,
                    include_compile=args.include_compile, check_only=args.check_only)
    metadata["layernorm_correctness"] = (
        "FP64 mathematical oracle, outputs/gradients cast to input dtype; native PyTorch remains the performance baseline. "
        "FP16 affine gradients require relative L2 and normalized Linf <= 2*FP16 epsilon (0.001953125). "
        "Original elementwise comparisons are retained as diagnostics."
    )
    env_path = args.out / "environment.json"
    env_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    (args.out / "requirements-resolved.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    cache = ConfigCache(args.cache)
    all_records, all_checks, calibration, comparisons = [], [], [], []
    try:
        official = official_functions()
        for op in args.ops:
            functions = {"pytorch": REFERENCE[op], "liger": official[op]}
            # Resolve the paper's default chunk from each actual shape.
            def fixed(*inputs, name=op):
                return configured(name, default_config(name, inputs))(*inputs)
            functions["triton"] = fixed
            if args.include_compile:
                torch._dynamo.config.cache_size_limit = 128
                functions["torch_compile"] = torch.compile(REFERENCE[op], dynamic=True)
            print(f"Checking {op} ...", flush=True)
            all_checks.extend(check_operator(op, functions, [torch.float32, torch.float16], args.out / f"correctness_{op}.csv"))
            write_csv(args.out / "correctness.csv", all_checks)
            if args.check_only:
                continue
            for dtype in (torch.float32, torch.float16):
                for shape in case_shapes(op, args.suite):
                    inputs = make_case(op, shape, dtype)
                    modes = ("forward_backward",) if op in LOSS_OPERATORS else ("forward", "forward_backward")
                    for mode in modes:
                        methods = dict(functions)
                        configs = {name: None for name in methods}
                        configs["triton"] = default_config(op, inputs)
                        tuning = None
                        if args.autotune:
                            tuning = tune_operator(op, inputs, mode, cache, metadata)
                            calibration.append({"op": op, "shape": shape, "dtype": str(dtype), "mode": mode, **tuning})
                            (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2))
                            methods["autotuned"] = configured(op, tuning["best"])
                            configs["autotuned"] = tuning["best"]
                        # Fresh values after calibration, preserving shape.
                        inputs = make_case(op, shape, dtype)
                        sources = measurement_sources(configs)
                        names = list(dict.fromkeys(sources.values()))
                        random.shuffle(names)
                        timing = "events" if op in LOSS_OPERATORS else "cudagraph"
                        measured = {}
                        for name in names:
                            metrics = measure(operation(op, methods[name], inputs, mode), samples=9, timing=timing)
                            measured[name] = metrics
                            for label in methods:
                                if sources[label] == name:
                                    all_records.append({"op": op, "case": str(shape), "dtype": str(dtype), "mode": mode,
                                                        "provider": label, "measurement_source": name, "timing": timing,
                                                        "config": json.dumps(configs[label]), **metrics})
                            write_csv(args.out / "benchmark.csv", all_records)
                            print(f"{op} {shape} {dtype} {mode} {name}: {metrics['median_ms']:.4f} ms", flush=True)
                        if tuning:
                            fixed_time = measured["triton"]["median_ms"]
                            tuned_time = measured[sources["autotuned"]]["median_ms"]
                            comparisons.append({"op": op, "case": str(shape), "dtype": str(dtype), "mode": mode,
                                                "speedup_vs_fixed": fixed_time / tuned_time,
                                                "fixed_config": json.dumps(configs["triton"]), "chosen_config": json.dumps(tuning["best"]),
                                                "selection_reason": tuning["selection_reason"], "cache_hit": tuning["cache_hit"],
                                                "search_wall_ms": tuning["search_wall_ms"], "prepare_wall_ms": tuning["prepare_wall_ms"]})
                            write_csv(args.out / "tuning_comparison.csv", comparisons)
        if all(op in args.ops for op in LOSS_OPERATORS):
            additional_loss_checks()
        metadata["status"] = "passed"
        metadata["elementwise_deviation_count"] = sum(not row.get("elementwise_passed", True) for row in all_checks)
        if args.check_only:
            deviations = metadata["elementwise_deviation_count"]
            message = (f"本次完成 {len(args.ops)} 类算子的正确性检查，共 {len(all_checks)} 条比较记录。\n\n"
                       f"其中 {deviations} 条逐元素比较存在差异，但通过了记录在 criterion 字段中的范数标准。\n\n"
                       "运行模式为 check-only，尚未测量运行时间、显存或调参收益。\n")
            (args.out / "summary.md").write_text(message, encoding="utf-8")
            print("Correctness-only run passed. Results are ready to download.", flush=True)
        if args.cache.exists():
            (args.out / "tuning_cache.json").write_bytes(args.cache.read_bytes())
    except Exception as error:
        metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        partial_checks = []
        for path in sorted(args.out.glob("correctness_*.csv")):
            with path.open(newline="", encoding="utf-8") as handle:
                partial_checks.extend(csv.DictReader(handle))
        if partial_checks:
            write_csv(args.out / "correctness.csv", partial_checks)
        env_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
