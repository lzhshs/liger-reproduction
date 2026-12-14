# 七类算子与语言模型 full 结果

本次 full 实验已通过，运行设备为 Kaggle Tesla T4。软件为 PyTorch 2.11.0+cu130、Triton 3.6.0、Liger 0.5.10。原始 ZIP 完整性通过。

## 正确性

七类算子共完成 396 条输出和梯度比较，全部通过。算子包括 RMSNorm、SwiGLU、LayerNorm、GeGLU、RoPE、CrossEntropy 和 Fused Linear CrossEntropy。

LayerNorm FP16 的 1 条逐元素诊断差异通过了独立 FP64 数学参照和整体梯度范数标准。FLCE FP16 官方 Liger 的小量权重梯度差异也通过了梯度范数标准。逐元素差异保留在 CSV 和 precision_case 文件中。

## Full 算子规模

- RMSNorm、SwiGLU、LayerNorm、GeGLU：M 为 128、1024，H 为 512、2048、4096。
- RoPE：batch 2，序列长度 128/512，head dimension 64/128，Q heads=8、KV heads=2。
- CrossEntropy：256 行，词表 40960、81920、122880、163840。
- FLCE：512 行、hidden=256，词表 8192、32768、65536。

所有算子都使用自写固定版、官方 Liger 和自动调参版，PyTorch 作为参考基线。损失算子使用 CUDA Event，其余算子使用 CUDA Graph。前向加反向测量包括独立输入复制。

## 算子性能结论

下列是自写 Triton 相对 PyTorch eager 的几何平均加速比，已经覆盖 full 的所有形状。

| 算子 | FP32 前向 | FP32 前向＋反向 | FP16 前向 | FP16 前向＋反向 |
|---|---:|---:|---:|---:|
| RMSNorm | 4.261× | 3.473× | 12.113× | 6.387× |
| SwiGLU | 2.706× | 2.367× | 9.949× | 6.154× |
| LayerNorm | 1.459× | 0.969× | 1.684× | 0.798× |
| GeGLU | 1.788× | 1.494× | 6.881× | 4.094× |
| RoPE | 4.659× | 3.656× | 7.840× | 6.117× |
| CrossEntropy | — | 1.515× | — | 3.010× |
| Fused Linear CE | — | 0.124× | — | 0.061× |

LayerNorm 的前向较快，但反向仍有优化空间。FLCE 以完整 PyTorch logits 作为基线时在 full 测试中仍较慢，因为本项目的 FLCE 使用 PyTorch GEMM 加自写 Triton CE，且 chunk 拆分会带来多次小矩阵乘法。它的主要价值是显存控制，不应只用当前速度判断。

官方 Liger 与自写 Triton 的差距也随算子变化。RoPE 和部分归一化算子中官方实现更快，说明 kernel 的布局、内存访问和调用接口仍有优化空间。

## 自动调参结果

自动调参对不同算子有不同效果。

- RMSNorm：在较宽 H 或较大 M 的前向中，warps=8 通常带来约 1–4% 收益。反向多数保留默认配置。
- SwiGLU：不同 M、H、dtype 下 BLOCK=128/256/512/1024 会改变程序数量和资源使用，full 中多数形状获得约 1–13% 的前向或训练阶段收益。
- GeGLU：FP16 full 中一些形状获得约 7–12% 的前向收益。
- CrossEntropy：FP32 词表 full 中选择更小 block 和更多 warps，约 1.0–1.3% 的收益。FP16 收益约 0–2%。
- FLCE：chunk 是最重要的配置。full 中默认 chunk 从 16、4、2 变为 512、512、256 等，FP32 加速约 3.75–16.72×，FP16 约 9.73–28.48×，相对固定 FLCE 版本。这个收益来自减少过小 chunk 带来的重复 GEMM 和 kernel 调用。

FLCE 自动调参的速度仍需和显存一起看。它的比较是“自写固定 chunk”与“自写调优 chunk”，不是直接证明自写 FLCE 已经超过成熟的 PyTorch GEMM 或官方 Liger。

## 小型语言模型 full 训练

数据为 Tiny Shakespeare，BPE 词表 8192，从随机初始化开始。两个模型都使用 FP32、AdamW 和真实文本的 next-token 训练。

| 结构 | 实现 | tokens/s | 峰值显存 MiB | 验证损失 | 相对 PyTorch 步耗时 |
|---|---|---:|---:|---:|---:|
| RMSNorm+SwiGLU | PyTorch | 24445 | 559.8 | 5.8690 | 1.000× |
| RMSNorm+SwiGLU | Triton 固定 | 25049 | 417.8 | 5.8690 | 1.026× |
| RMSNorm+SwiGLU | Triton CE | 27135 | 456.3 | 5.8690 | 1.097× |
| RMSNorm+SwiGLU | Liger | 24833 | 414.9 | 5.8690 | 1.018× |
| RMSNorm+SwiGLU | 自动调参 | 25518 | 437.9 | 5.8690 | 1.029× |
| LayerNorm+GeGLU | PyTorch | 24254 | 516.0 | 5.8540 | 1.000× |
| LayerNorm+GeGLU | Triton 固定 | 22942 | 418.0 | 5.8540 | 0.946× |
| LayerNorm+GeGLU | Triton CE | 24985 | 456.5 | 5.8540 | 1.030× |
| LayerNorm+GeGLU | Liger | 23500 | 415.0 | 5.8540 | 0.969× |
| LayerNorm+GeGLU | 自动调参 | 26516 | 438.0 | 5.8540 | 1.093× |

模型训练的损失和参数更新全部通过一致性检查。RMSNorm+SwiGLU 自动调参相对 PyTorch 约快 2.9%，LayerNorm+GeGLU 约快 9.3%。自动调参版的峰值显存低于 PyTorch，但略高于固定 Triton/Liger，这反映速度、临时缓冲和配置之间的取舍。

模型的收益比算子单独收益小，因为注意力、嵌入、线性层和 AdamW 占用了总训练时间。这个结果直接说明算子级加速不能简单相乘得到端到端收益。

## 主要结论

1. 论文七类核心算子已经在 T4 上完成输出、梯度、性能和显存层面的缩规模复现。
2. RMSNorm、SwiGLU、GeGLU、RoPE 的 Triton 实现在 full 形状上通常快于 PyTorch，LayerNorm 反向和 FLCE 仍有工程优化空间。
3. 自动调参最有价值的场景是 FLCE chunk 选择和部分 SwiGLU/GeGLU 大形状。FLCE 的收益来自减少过小 chunk 的重复计算。
4. 两种真实文本小语言模型的 full 训练通过了损失和参数更新一致性，自动调参版分别带来约 2.9% 和 9.3% 的端到端步耗时改善。
5. 论文原始 A100、多 GPU、7B/8B 模型训练结果没有被逐项复现。当前结果是七类算子覆盖和 T4 缩规模端到端验证。
