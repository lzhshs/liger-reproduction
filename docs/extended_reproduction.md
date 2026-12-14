# 七类算子完整复现与实验说明

本项目已完成论文第 3.2 节全部七类核心算子的实现、官方对照，以及 Kaggle Tesla T4 上的小型语言模型端到端验证。最终实验数据位于 `results/final_full/`。

论文 v1（2024-10-14）与 v3（2025-01-24）均列出 RMSNorm、LayerNorm、RoPE、SwiGLU、GeGLU、CrossEntropy 和 FusedLinearCrossEntropy。论文及固定版本官方源码链接见 [参考资料清单](../sources/README.md)。[论文第 3.2 节](https://arxiv.org/html/2410.10989v1#S3.SS2)

**覆盖范围**

| 算子 | 本项目实现 | 前向与反向 | 主要验证点 |
|---|---|---|---|
| RMSNorm | 复用已完成的自写实现 | 已通过 T4 full 验证 | 行归约、权重梯度、warp 配置 |
| SwiGLU | 复用已完成的融合实现 | 已通过 T4 full 验证 | 激活与乘法融合、反向重算 |
| LayerNorm | 新增均值/方差归约与仿射梯度分组求和 | 已通过 T4 full 验证 | 与原生 PyTorch LayerNorm 对照 |
| RoPE | 新增 Q/K 联合旋转 kernel | 已通过 T4 full 验证 | Llama 式半维旋转、GQA、广播与按批位置表 |
| GeGLU | 新增 tanh 近似 GELU 与乘法融合 | 已通过 T4 full 验证 | 近似公式、反向重算、分块大小 |
| CrossEntropy | 新增在线 log-sum-exp、原地 logits 梯度存储与反向 | 已通过 T4 full 验证 | 大词表、忽略标签、mean/sum/none、非单位上游梯度 |
| FusedLinearCrossEntropy | 新增分块输出层与 CE 流程，提前计算梯度 | 已通过 T4 full 验证 | 分块尾部、全局归一化、输入和权重梯度、显存峰值 |

CE 提供消费 logits 的 inplace 模式，算子对照和 triton_ce 模型分支采用该模式。调用时 logits 必须没有其他后续用途，计时框架会为每次对照创建独立输入。

FLCE 的矩阵乘法使用 PyTorch CUDA GEMM，损失与 logits 梯度使用自写 Triton kernel，分块 logits 在读完后原地改写为梯度。该实现沿用论文的组织方式。LayerNorm 和 RMSNorm 的局部权重梯度合并也使用 PyTorch CUDA sum。

数值语义采用论文基本形式。RoPE 的位置表固定，训练梯度回传到 Q/K；GeGLU 使用 tanh 近似；CE 为无类别权重、ignore_index=-100 的基本形式；FLCE 为无 bias、无类别权重的 mean 损失。代码支持一阶反向。论文后的附加损失选项需要另外实现。

**新的改进实验**

已有自动调参机制扩展到全部算子，候选先做输出与梯度检查，再比较计时。相同配置共享主测量。耗时区间重叠时保留默认配置，并记录选择原因。

- 归一化和 RoPE 比较 4/8 warps。
- SwiGLU、GeGLU 比较 BLOCK 为 128/256/512/1024、warp 为 4/8。
- CE 比较在线归约块大小和 warp 数，小词表会去掉执行上重复的候选。
- FLCE 的基础 chunk 使用论文公式。优化版在其基础上搜索 chunk 大小，并将候选临时 logits 的预算设为 64 MiB。记录实际峰值显存，以观察速度和显存的取舍。

最终算子实验对比 PyTorch、自写固定版、官方 Liger、自写调优版。最终 full 运行未启用 torch.compile；所有结论使用本轮相同计时口径的数据。

官方 Liger 0.5.10 的 CE/FLCE 会读取 GPU 标签统计并同步到主机，无法直接捕获到 CUDA Graph。损失算子统一以普通 CUDA Event 测量前向加反向，所有对照使用相同方式。其余算子沿用持续预热后的 CUDA Graph。训练调用包含独立输入复制；RoPE 还保护上游梯度，避免官方原地操作污染下一次调用。官方 RoPE 的适配层分配独立布局缓冲，使调用者输入得到保护，其成本包含在测量里。

**端到端语言模型**

数据为公开 Tiny Shakespeare 文本，按字符位置划分前 90% 为训练、后 10% 为验证。BPE 分词器只用训练部分构建，词表为 8192。已记录原文、分词器和数据集来源及摘要。模型预测下一个 token，使用真实文本、AdamW 和固定数据批次。

提供两种解码器结构，均含嵌入层、因果分组查询注意力、RoPE、残差连接、前馈网络和输出层。

| 结构 | 归一化 | 激活 |
|---|---|---|
| rms_swiglu | RMSNorm | SwiGLU |
| ln_geglu | LayerNorm | GeGLU |

这两种组合用于覆盖论文的不同算子。模型从随机参数开始，属于缩小规模的方法验证。原论文的主模型实验使用 4 张 80 GB A100，对 7B/8B 等模型进行微调；本项目记录单卡 T4 的小模型结果。

| 入口 | 层数 | 隐藏宽度 | 序列长度 | 初始 batch | 每种实现训练步数 |
|---|---|---|---|---|---|
| smoke | 2 | 128 | 64 | 2 | 6 |
| full | 6 | 384 | 256 | 4 | 60 |

RMSNorm/SwiGLU 结构的参数量约为 239 万和 1603 万。full 的 FP32 参数、梯度和 Adam 状态合计约 245 MiB，运行时还需要激活和临时缓冲。脚本先用完整 logits 的 PyTorch 版本探测显存，若发生 OOM，会为所有对照统一降低 batch。实际选定值会写入 environment.json。

模型对照包括以下五项。

| 标签 | 使用方式 | 作用 |
|---|---|---|
| pytorch | 参考算子＋完整 logits＋PyTorch CE | 原始训练基线 |
| triton | 自写固定配置＋分块 FLCE | 验证论文方法的整体效果 |
| triton_ce | 自写算子＋完整 logits＋独立 CE | 观察 FLCE 分块的贡献 |
| liger | 官方 Liger 算子＋官方 FLCE | 官方实现对照 |
| autotuned | 自写算子＋按实际模型形状选择配置 | 验证配置优化能否传递到训练步骤 |

同一结构的各实现从相同权重开始，使用相同训练批次。预热后恢复初始权重并清空优化器矩状态，再开始记录。比较逐步损失和最终参数，记录包含前向、反向、AdamW 更新的实际步耗时、tokens/s 和 GPU 峰值显存。验证集损失与困惑度会另外记录。

**验证状态**

- 本机数学、分块梯度、有限差分、忽略标签、重复反向和解码器更新检查已通过。
- T4 full 运行的七类算子共 396 条输出与梯度比较通过；具体判定标准和逐元素诊断见原始 CSV。
- 两种小型语言模型的损失和参数更新一致性检查通过，性能与显存数据见 `results/final_full/language_models/`。
- 真实文本分词后训练部分为 283970 个 token，验证部分为 35005 个 token。

**运行方式**

Kaggle 当前推荐使用 `Kaggle_七算子与模型.ipynb`。它包含所有源码。为减少首次排错的 GPU 占用，当前默认先检查七类算子的正确性，完成后打包检查记录和实际源码。

首次建议保留以下参数。

```python
SUITE = "smoke"
CHECK_ONLY = True
AUTOTUNE = False
INCLUDE_COMPILE = False
RUN_MODELS = False
```

正确性通过后，设置 CHECK_ONLY=False、AUTOTUNE=True、RUN_MODELS=True，先运行 smoke 的性能与模型实验。通过后将 SUITE 改为 full，保持 INCLUDE_COMPILE=False，以复核最终完整实验的配置。完整算子实验的 CE 使用论文中的四个词表大小 40960、81920、122880、163840，并缩小 token 行数以适应 T4。其余输入规模按免费显存和运行时间缩小。

结果包内的 kernels/ 目录包含七类算子的正确性、候选搜索、耗时和显存数据。language_models/ 目录包含模型结构、损失曲线、训练速度、显存、验证损失和参数一致性结果。data/ 保存本次实际使用的 tokenizer、token 数组和数据清单。

Notebook 在实验报错时也会保存已有结果和源码。可以直接运行最后的下载单元格取得部分结果，用于定位问题。

本项目定位为“论文七类核心算子覆盖复现＋T4 上的缩规模端到端验证＋配置与 chunk 优化”。对性能提升、显存收益及回退情况，应使用实际结果进行陈述。


**Colab 额度不足时使用 Kaggle**

1. 在 Kaggle Code 中新建 Notebook，通过 Import Notebook 上传本项目的 ipynb 文件。
2. 在右侧 Settings 中开启 Internet，将 Accelerator 设为 GPU T4×2 或页面提供的更新 NVIDIA GPU。本项目使用 cuda:0 单卡。
3. 从头运行全部单元格，确认首个单元格显示 CUDA True 和 GPU 名称。
4. 保持上述 CHECK_ONLY=True 默认设置，先完成七类算子正确性检查。
5. 下载输出 ZIP。Kaggle 可以从 Files 面板找到打印的 ZIP 路径，正常位于 /kaggle/working/liger_expanded_reproduction 下。

Kaggle 的设备和剩余额度以账户页面实际显示为准。

Notebook 会读取预装 Transformers 对 tokenizers 的版本约束，并保留已经兼容的版本。项目要求 tokenizers>=0.22.0，实际训练时的版本和分词器文件会写入数据清单与结果包。


**识别运行范围与下载结果**

七算子入口启动时会打印“实验入口为七类算子扩展版”和七个算子名称。它执行 expanded_suite.py，结果包通常以 expanded_smoke_ 或 expanded_full_ 开头，并检查返回的 operators 列表是否包含七类。`experiment.py` 中的共享计时与数值检查函数仍被完整入口引用，因此保留该源码文件。

Kaggle 下载时会将 ZIP 复制到 /kaggle/working 根目录，并提示从 Output / Files 面板下载。平台判断优先识别 Kaggle 工作目录，避免因安装了 google.colab 包而误用 Colab 专用下载接口。


**LayerNorm 半精度归约校验**

LayerNorm 的正确性使用独立 FP64 数学参照，输出和梯度再转回输入精度；速度基线仍使用原生 PyTorch LayerNorm。FP16 的权重与偏置梯度是跨行求和，可能发生相互抵消，采用两项范数标准，相对 L2 误差与归一化最大误差都需不超过 2×FP16 epsilon（0.001953125）。这个条件同时约束整体偏差和局部较大的偏差。

逐元素比较仍完整记录在 elementwise_passed、rtol、atol、max_abs 字段，criterion 和 norm_limit 标明真正的判断标准。存在精度差异时保存 precision_case_*.pt，数值检查失败时保存 failure_case.pt（输入、实际值、参照值及上下文）。这些诊断文件会随 ZIP 打包，避免缺少可重放的输入。

这项更正针对已观察到的官方 Liger 0.5.10 FP16 LayerNorm 权重梯度差异。模型实验使用 FP32，FP32 校验继续使用逐元素标准。该修正已纳入最终 full 结果。七类算子 396 条比较全部通过，最终结果与训练记录见 `results/final_full/`。


**最终 full 结果**

最终提交结果位于 `results/final_full/`，包含七类算子的正确性、性能、显存、自动调参，以及两个小型语言模型的训练结果。运行清单记录为 `suite=full`、`autotune=true`、`run_models=true` 且状态为 `passed`。
