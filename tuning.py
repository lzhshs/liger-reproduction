"""Correctness-gated configuration search with a versioned, persistent cache."""

import fcntl
import hashlib
import json
import math
import os
import random
import tempfile
import time
from functools import partial
from pathlib import Path

import torch


def candidates(op):
    if op == "rmsnorm":
        return [{"num_warps": warps} for warps in (4, 8)]
    if op == "swiglu":
        return [{"block_size": block, "num_warps": warps}
                for block in (128, 256, 512, 1024) for warps in (4, 8)]
    raise ValueError(f"Unknown operator {op}")


def configured(op, config):
    from kernels import rmsnorm, swiglu

    if config not in candidates(op):
        raise ValueError(f"Unsupported configuration {config} for {op}")
    return partial({"rmsnorm": rmsnorm, "swiglu": swiglu}[op], **config)


def default_config(op):
    if op == "rmsnorm":
        return {"num_warps": 4}
    if op == "swiglu":
        return {"block_size": 256, "num_warps": 4}
    raise ValueError(f"Unknown operator {op}")


def measurement_sources(configs):
    """Share measurements only for explicitly identical custom kernel configs."""
    seen = {}
    sources = {}
    for name, config in configs.items():
        if config is None:
            sources[name] = name
        else:
            key = tuple(sorted(config.items()))
            sources[name] = seen.setdefault(key, name)
    return sources


def choose_candidate(op, measurements):
    """Use an IQR overlap heuristic to retain the default for ambiguous gains."""
    best = min(measurements, key=lambda item: item["median_ms"])
    baseline = next(item for item in measurements if item["config"] == default_config(op))
    if best["config"] == baseline["config"]:
        return best["config"], "default_fastest"
    if best["p75_ms"] >= baseline["p25_ms"]:
        return baseline["config"], "overlapping_iqr_keep_default"
    return best["config"], "lower_median_and_separated_iqr"


def cache_key(context, op, inputs, mode):
    signature = {
        "context": context, "op": op, "mode": mode, "rms_eps": 1e-6,
        "inputs": [{"shape": list(t.shape), "stride": list(t.stride()),
                    "dtype": str(t.dtype), "device": str(t.device)} for t in inputs],
        "candidates": candidates(op),
    }
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()


class ConfigCache:
    def __init__(self, path):
        self.path = Path(path)

    def _read(self):
        if not self.path.exists():
            return {"schema": 1, "entries": {}}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("schema") != 1 or not isinstance(data.get("entries"), dict):
            raise ValueError("Unsupported tuning cache format. Choose a new --cache path.")
        return data

    def get(self, key):
        return self._read()["entries"].get(key)

    def put(self, key, entry):
        # Merge under a lock and atomically replace, preserving concurrent jobs.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self._read()
            data["entries"][key] = entry
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False, encoding="utf-8") as handle:
                    temporary = Path(handle.name)
                    json.dump(data, handle, indent=2, allow_nan=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, self.path)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()


def tuning_context(metadata):
    directory = Path(__file__).parent
    source = (directory / "kernels.py").read_bytes() + Path(__file__).read_bytes()
    source += (directory / "experiment.py").read_bytes()
    return {"gpu": metadata["gpu"], "capability": metadata["capability"],
            "memory_bytes": metadata["memory_bytes"], "packages": metadata["packages"],
            "cuda": metadata["cuda"], "timing": metadata.get("timing", "events"),
            "code_sha256": hashlib.sha256(source).hexdigest()}


def select_global(entries):
    """One configuration across shapes, minimizing geometric mean latency."""
    if not entries:
        raise ValueError("At least one calibration entry is required.")
    scores = []
    for candidate in entries[0]["candidates"]:
        config = candidate["config"]
        times = [next(item["median_ms"] for item in entry["candidates"] if item["config"] == config)
                 for entry in entries]
        scores.append((sum(math.log(value) for value in times) / len(times), config))
    return min(scores, key=lambda item: item[0])[1]


def tune(op, inputs, grad_output, mode, cache, context, timing="events"):
    from experiment import evaluate, operation, time_operation, tolerances
    from reference import rmsnorm_reference, swiglu_reference

    started = time.perf_counter()
    key = cache_key({**context, "timing": timing}, op, inputs, mode)
    entry = cache.get(key)
    hit = entry is not None
    expected = evaluate({"rmsnorm": rmsnorm_reference, "swiglu": swiglu_reference}[op], inputs, grad_output)
    rtol, atol = tolerances(inputs[0].dtype)

    def validate(config):
        actual = evaluate(configured(op, config), inputs, grad_output)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=rtol, atol=atol)

    if hit:
        valid_configs = candidates(op)
        if entry["best"] not in valid_configs or len(entry["candidates"]) != len(valid_configs):
            raise ValueError("Cache candidate list does not match this experiment.")
        stored = [item["config"] for item in entry["candidates"]]
        if any(config not in stored for config in valid_configs):
            raise ValueError("Cache is missing candidate configurations.")
        if any(not math.isfinite(item["median_ms"]) or item["median_ms"] <= 0 for item in entry["candidates"]):
            raise ValueError("Cache contains invalid timing measurements.")
        validate(entry["best"])
    else:
        configurations = candidates(op)
        random.shuffle(configurations)
        measurements = []
        for config in configurations:
            validate(config)
            result = time_operation(operation(configured(op, config), inputs, grad_output, mode), samples=9, timing=timing)
            measurements.append({"config": config, **result})
        best, reason = choose_candidate(op, measurements)
        torch.cuda.synchronize()
        entry = {"best": best, "selection_reason": reason, "candidates": measurements,
                 "search_wall_ms": (time.perf_counter() - started) * 1000}
        cache.put(key, entry)
    torch.cuda.synchronize()
    return {**entry, "cache_key": key, "cache_hit": hit,
            "prepare_wall_ms": (time.perf_counter() - started) * 1000}
