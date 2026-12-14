"""Render seven-operator and decoder-training results from measured CSV files."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from expanded_ops import OPERATORS


COLORS = {"pytorch": "#64748b", "triton": "#087f8c", "triton_ce": "#7c3aed",
          "liger": "#d97706", "autotuned": "#15803d", "torch_compile": "#b45379"}


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def operator_plots(directory):
    metadata = json.loads((directory / "environment.json").read_text())
    if metadata["status"] != "passed":
        raise RuntimeError("Operator run has not passed; inspect environment.json and the traceback.")
    data = rows(directory / "benchmark.csv")
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    summary = [f"设备为 {metadata['gpu']}，以下为算子前向加反向（含独立输入复制）的实测结果。", "",
               "| 算子 | 精度 | 实现 | 相对 PyTorch 的几何平均加速比 |",
               "|---|---|---|---|"]
    names = [name for name in COLORS if any(row["provider"] == name for row in data)]
    for dtype in ("torch.float32", "torch.float16"):
        for metric, ylabel in (("median_ms", "Time (ms)"), ("peak_extra_mib", "Extra peak allocation (MiB)")):
            fig, axes = plt.subplots(4, 2, figsize=(14, 15), layout="constrained")
            for ax, op in zip(axes.flat, OPERATORS):
                subset = [row for row in data if row["op"] == op and row["dtype"] == dtype and row["mode"] == "forward_backward"]
                if not subset:
                    ax.set_visible(False)
                    continue
                cases = list(dict.fromkeys(row["case"] for row in subset))
                index = {(row["case"], row["provider"]): row for row in subset}
                for name in names:
                    if any((case, name) not in index for case in cases):
                        continue
                    values = [float(index[(case, name)][metric]) for case in cases]
                    if metric == "median_ms":
                        lower = [max(0., value - float(index[(case, name)]["p25_ms"])) for case, value in zip(cases, values)]
                        upper = [max(0., float(index[(case, name)]["p75_ms"]) - value) for case, value in zip(cases, values)]
                        ax.errorbar(range(len(cases)), values, yerr=[lower, upper], marker="o",
                                    color=COLORS[name], label=name, capsize=3)
                        speedups = [float(index[(case, "pytorch")][metric]) / value for case, value in zip(cases, values)]
                        mean = math.exp(statistics.mean(math.log(value) for value in speedups))
                        summary.append(f"| {op} | {dtype} | {name} | {mean:.3f}× |")
                    else:
                        ax.plot(values, marker="o", color=COLORS[name], label=name)
                ax.set_title(f"{op} / {subset[0]['timing']}")
                ax.set_xticks(range(len(cases)), [case.replace(", ", "\n").strip("()") for case in cases])
                ax.set_ylabel(ylabel)
                ax.set_yscale("log")
                ax.grid(axis="y", alpha=.2)
            axes.flat[-1].set_visible(False)
            legend_axis = next(ax for ax in axes.flat if ax.get_visible() and ax.lines)
            handles, labels = legend_axis.get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=len(names))
            fig.suptitle(f"{metadata['gpu']} | {dtype} | forward + backward + input copies")
            fig.savefig(output / f"{metric}_{dtype.split('.')[-1]}.png", dpi=150)
            plt.close(fig)
    tuning_path = directory / "tuning_comparison.csv"
    if tuning_path.exists():
        tuning = rows(tuning_path)
        summary += ["", "| 算子 | 精度 | 阶段 | 相对固定配置的几何平均加速比 |", "|---|---|---|---|"]
        for op in OPERATORS:
            for dtype in ("torch.float32", "torch.float16"):
                for mode in ("forward", "forward_backward"):
                    values = [float(row["speedup_vs_fixed"]) for row in tuning
                              if (row["op"], row["dtype"], row["mode"]) == (op, dtype, mode)]
                    if values:
                        mean = math.exp(statistics.mean(math.log(value) for value in values))
                        summary.append(f"| {op} | {dtype} | {mode} | {mean:.3f}× |")
    summary += ["", "CE/FLCE 的官方版本读取标签统计，使用普通 CUDA Event 计时；其余算子使用 CUDA Graph。每个算子内部的各实现采用同一协议。",
                "", "FLCE 的默认 chunk 使用论文公式，自动搜索在给定的临时 logits 预算内尝试更多 chunk。需结合时间与显存判断取舍。",
                "", "数值正确性、候选记录和实际配置分别保存在 correctness.csv、calibration.json 和 benchmark.csv。"]
    (directory / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def model_plots(directory):
    metadata = json.loads((directory / "environment.json").read_text())
    if metadata["status"] != "passed":
        raise RuntimeError("Model run has not passed; inspect environment.json and the traceback.")
    curves = rows(directory / "training_curve.csv")
    metrics = rows(directory / "training_summary.csv")
    architectures = list(dict.fromkeys(row["architecture"] for row in metrics))
    names = list(dict.fromkeys(row["provider"] for row in metrics))
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(architectures), figsize=(14, 4), squeeze=False, layout="constrained")
    for ax, architecture in zip(axes.flat, architectures):
        for name in names:
            subset = [row for row in curves if row["architecture"] == architecture and row["provider"] == name]
            ax.plot([int(row["step"]) for row in subset], [float(row["loss"]) for row in subset],
                    label=name, color=COLORS[name], alpha=.8)
        ax.set(title=architecture, xlabel="Training step", ylabel="Next-token cross-entropy loss")
        ax.legend()
    fig.suptitle(f"{metadata['gpu']} | FP32 | next-token training")
    fig.savefig(output / "language_model_loss.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(len(architectures), 2, figsize=(14, 4 * len(architectures)), squeeze=False, layout="constrained")
    summary = ["真实文本、小型解码器语言模型、随机初始化、FP32、AdamW。", "",
               "| 架构 | 实现 | 参数数 | tokens/s | 峰值显存 MiB | 验证损失 | 相对 PyTorch 步耗时加速比 |",
               "|---|---|---|---|---|---|---|"]
    for index, architecture in enumerate(architectures):
        subset = {row["provider"]: row for row in metrics if row["architecture"] == architecture}
        baseline = float(subset["pytorch"]["mean_step_ms"])
        for ax, metric, label in ((axes[index, 0], "tokens_per_second", "Tokens / second"),
                                  (axes[index, 1], "peak_allocated_mib", "Peak allocated memory (MiB)")):
            ax.bar(names, [float(subset[name][metric]) for name in names], color=[COLORS[name] for name in names])
            ax.set_title(architecture)
            ax.set_ylabel(label)
            ax.tick_params(axis="x", rotation=20)
        for name in names:
            row = subset[name]
            summary.append(f"| {architecture} | {name} | {row['parameters']} | {float(row['tokens_per_second']):.1f} | {float(row['peak_allocated_mib']):.1f} | {float(row['validation_loss']):.4f} | {baseline/float(row['mean_step_ms']):.3f}× |")
    fig.suptitle(f"{metadata['gpu']} | complete training steps including AdamW")
    fig.savefig(output / "language_model_performance.png", dpi=160)
    plt.close(fig)
    summary += ["", "训练时间包括前向、反向、AdamW 更新及主机提交，数据已预先放在 GPU。预热和首次调参排除于逐步计时。",
                "", "triton_ce 使用完整输出 logits 加独立 CE；triton 使用分块 FLCE；autotuned 在相同自写算子上按实际模型形状选择配置。",
                "", "小模型、短程真实文本训练用于端到端正确性和效率验证。论文中的多 A100、7B/8B 微调数值需要按原设置另行复现。"]
    (directory / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--kind", choices=("operators", "model"), required=True)
    args = parser.parse_args()
    if args.kind == "operators":
        operator_plots(args.directory)
    else:
        model_plots(args.directory)
    print("Saved figures and summary to", args.directory)
