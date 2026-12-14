# 参考资料与来源说明

本目录只保存参考链接、版本信息和来源核对说明，不包含下载的第三方代码、论文全文、网页全文或 API 响应。运行实验不依赖本目录；官方对照通过安装 `liger-kernel==0.5.10` 调用。

## 核心参考

| 资料 | 版本与来源 | 本项目用途 |
|---|---|---|
| Liger Kernel: Efficient Triton Kernels for LLM Training | [论文 v1](https://arxiv.org/abs/2410.10989v1)、[v3](https://arxiv.org/abs/2410.10989v3) | 七类算子、融合与分块思路 |
| Liger Kernel 官方实现 | [仓库 v0.5.10](https://github.com/linkedin/Liger-Kernel/tree/v0.5.10)；[算子源码](https://github.com/linkedin/Liger-Kernel/tree/v0.5.10/src/liger_kernel/ops) | 官方对照与接口核对 |
| Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations | [DOI: 10.1145/3315508.3329973](https://doi.org/10.1145/3315508.3329973) | GPU 分块编程背景 |
| Triton 自动调参 | [文档](https://triton-lang.org/main/python-api/generated/triton.autotune.html)、[参考源码 v3.8.0](https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/runtime/autotuner.py) | 配置搜索与缓存相关工作；最终实验实际使用 Triton 3.6.0 |
| Tiny Shakespeare | [karpathy/char-rnn 数据来源](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) | 小型语言模型训练数据；数据与分词器摘要见 [数据清单](../data/lm_text/manifest.json) |

## 相关项目

以下资料用于了解已有工程方法，不代表本项目对它们进行了性能实验。分支链接会随上游更新，历史查询日期与快照摘要见 [来源元数据](reference_metadata.json)。

- [FlagGems](https://github.com/FlagOpen/FlagGems)：算子实现与调优；[调优说明](https://github.com/FlagOpen/FlagGems/blob/master/docs/content/zh-cn/usage/tuning.md)。
- [TileLang](https://github.com/tile-ai/tilelang)：GPU kernel 编程相关项目。
- [TileBench](https://github.com/Deep-Learning-Profiling-Tools/Tilebench)：算子测试与调参相关项目；[论文](https://arxiv.org/abs/2609.29067)。
- Liger [PR #1208](https://github.com/linkedin/Liger-Kernel/pull/1208) 与 [PR #1357](https://github.com/linkedin/Liger-Kernel/pull/1357)：自动调参与完整 MLP 优化的开发记录。

## 工作归属

本项目围绕论文方法实现教学复现、实验对照、配置搜索和缩规模模型验证。论文方法与官方实现属于原作者；自动调参、按形状选择配置和缓存已有成熟先例，本项目不将这些通用机制作为首创成果。项目贡献与实验边界见 [完整实验说明](../docs/extended_reproduction.md) 和 [最终结果分析](../results/final_full/review_zh.md)。

第三方项目的许可条件以各自仓库及对应版本的许可证为准，本项目不对第三方材料重新授权。后续若引入或修改第三方源码，应按其许可证保留必要的版权、许可声明及修改说明。

[来源核对说明](verified_sources.md) 保留本项目对官方接口的核对要点。来源元数据中的摘要对应此前查阅的快照，内容副本已从当前版本移除。
