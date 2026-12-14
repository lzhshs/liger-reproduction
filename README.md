# Liger Kernel 七类算子复现与自动调参

代码仓库：https://github.com/lzhshs/liger-reproduction

本项目复现 Liger Kernel 论文第 3.2 节列出的七类核心算子，并在 Kaggle Tesla T4 上完成正确性、性能、显存、自动调参和小型语言模型端到端训练实验。

论文算子包括 RMSNorm、LayerNorm、RoPE、SwiGLU、GeGLU、CrossEntropy 和 Fused Linear CrossEntropy。实现采用 Triton，并与 PyTorch、官方 Liger 0.5.10 和自动调参配置对照。

最终 full 结果见 [results/final_full](results/final_full)，当前结果口径和七算子范围以 [results/final_full/review_zh.md](results/final_full/review_zh.md) 与 [docs/extended_reproduction.md](docs/extended_reproduction.md) 为准。

## 运行入口

优先使用 [Kaggle_七算子与模型.ipynb](Kaggle_七算子与模型.ipynb)。Kaggle 需要开启 Internet 和 NVIDIA GPU。Notebook 默认先做七类算子正确性检查，避免在 GPU 额度受限时直接进入长时间调参。

```python
SUITE = "smoke"
CHECK_ONLY = True
AUTOTUNE = False
INCLUDE_COMPILE = False
RUN_MODELS = False
```

正确性通过后，设置 `CHECK_ONLY=False`、`AUTOTUNE=True`、`RUN_MODELS=True` 运行 smoke。需要完整结果时再把 `SUITE` 改为 `full`。Notebook 会将结果 ZIP 放到 Kaggle 的 `/kaggle/working`，从 Output / Files 面板下载。

完整 full 运行的配置已记录在 [results/final_full/run_manifest.json](results/final_full/run_manifest.json)，其中 `suite=full`、`autotune=true`、`run_models=true` 且状态为 `passed`。最终运行设备为 Kaggle Tesla T4；软件版本和设备信息见各结果目录中的 `environment.json`。

## 目录结构

```text
Kaggle_七算子与模型.ipynb   最终云端入口
*.py                        算子、调参、模型和结果绘图源码
verify_expanded.py          本机数学、分块损失和模型更新检查
verify_packaging.py         Notebook 结果打包检查
data/lm_text/               固定文本、分词器和 token 数据
sources/                    参考链接、版本信息和来源说明
docs/                       实验说明、结果解读和相关工作
results/final_full/         最终 full 运行结果
```

## 本机检查

Mac 没有 CUDA，只能运行数学和集成检查。

```bash
python3 verify_expanded.py
python3 verify_packaging.py
```

GPU 依赖见 [requirements-expanded.txt](requirements-expanded.txt)。不要在 Kaggle 中强制降级预装 Transformers 依赖，Notebook 会读取当前环境的 tokenizers 约束。

## 可复现步骤

1. 在 Kaggle Code 中导入 `Kaggle_七算子与模型.ipynb`，开启 Internet 和 NVIDIA GPU。
2. 首次运行保持 `CHECK_ONLY=True`，确认七类算子正确性检查通过。
3. 再设置 `CHECK_ONLY=False`、`AUTOTUNE=True`、`RUN_MODELS=True`，先运行 `smoke`。
4. 需要复核最终规模时，将 `SUITE` 改为 `full`；完整运行可能需要较长 GPU 时间。
5. 从 Kaggle 输出目录下载 ZIP，并检查其中的 `run_manifest.json`、`kernels/`、`language_models/` 和 `data/`。

## 结果范围

最终 full 实验使用 Tesla T4、FP32/FP16、多个输入形状和两个随机初始化的小型 decoder。它验证了七类算子覆盖和缩规模端到端训练。论文原始的多张 A100、7B/8B 模型微调实验需要不同硬件和数据规模，本项目没有声称逐项复现那些数字。当前 full 结果也没有启用 `torch.compile`，因此不应在外部材料中声称包含编译基线。

## 参考资料与工作归属

论文、官方代码、相关项目和数据来源统一列于 [参考资料清单](sources/README.md)。本项目是基于已有方法的课程复现与实验分析；官方对照使用安装的 Liger 0.5.10，查阅用第三方内容副本不包含在当前提交中。
