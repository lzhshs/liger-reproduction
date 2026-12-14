本次核对日期为 2026-12-12。

- 论文标题为 Liger Kernel: Efficient Triton Kernels for LLM Training。arXiv 摘要页列出的初次提交日期为 2024-10-14，当前页面有 v3。摘要中的约 20% 吞吐提升与约 60% 显存节省来自作者的整模型实验。[arXiv](https://arxiv.org/abs/2410.10989)
- 官方库固定到 0.5.10。RMSNorm 的 `LigerRMSNormFunction.apply` 参数包括 eps、offset、casting_mode、in_place。这里使用 1e-6、0、gemma、False，匹配全 FP32 中间计算的参考语义。[RMSNorm 源码](https://github.com/linkedin/Liger-Kernel/blob/v0.5.10/src/liger_kernel/ops/rms_norm.py)
- SwiGLU 的 `LigerSiLUMulFunction.apply(gate, up)` 前向融合 SiLU 与乘法，反向覆盖保存的 gate 和 up。实验为每次训练调用重新创建输入，且所有对照统一计入复制成本。[SwiGLU 源码](https://github.com/linkedin/Liger-Kernel/blob/v0.5.10/src/liger_kernel/ops/swiglu.py)

自写 `kernels.py` 按数学公式实现，代码组织与基础配置服务于教学复现。官方源码通过安装固定版本包调用。
