本次定向检索日期为 2026-12-12。原始响应及解析结果保存在本目录，可核对来源和检索范围。

学术数据库检索了 arXiv 与 Crossref，代码及开发记录检索了 GitHub，并核对 Triton 官方文档。

arXiv 查询返回 12 篇记录，解析后的标题、日期、作者和摘要在 arxiv_related_parsed.json。Crossref 核实了 Triton 2019 年论文的 DOI 和出版信息。

GitHub 首次使用截断词 autotun 的查询返回 0 条，改用 autotune 后返回 31 条，读取了第一页 30 条。随后分别读取 PR 1208 与 PR 1357 的详情，确认均已合并。

Liger 0.5.10 utils 的本次网络请求曾超时，复用了本次对话中此前已下载的同版本源码。

已核实的关键事实如下。

- Triton 3.8.0 自带候选配置搜索、按 key 选择和磁盘调参缓存。
- Liger 0.5.10 的 calculate_settings 已按宽度选择 BLOCK 和 warp 数。
- FlagGems RMSNorm 的部分路径使用 triton.autotune；LibTuner 文档说明了硬件相关的持久缓存。核查到的普通 SwiGLU 路径采用固定 tile，不能据此称其所有 SwiGLU 路径都有自动搜索。
- Liger PR 1208 为 DyT 前向与反向加入自动调参，2026 年已合并。DyT 与本项目的 RMSNorm/SwiGLU 属于不同算子。
- Liger PR 1357 为完整 SwiGLU MLP 增加前后向协同优化，2026 年已合并，范围包括线性投影。
- TileBench 2026 论文及仓库提供 45 个算子的默认配置与自动调参对照、正确性和计时协议。

本次检索足以确认自动调参、按形状选配置和缓存机制已有成熟先例。它不构成穷尽性新颖性检索。

| 本地原始响应 | 来源 |
|---|---|
| [triton_autotune.html](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/triton_autotune.html) | [访问来源](https://triton-lang.org/main/python-api/generated/triton.autotune.html) |
| [triton_autotuner_v3.8.0.py](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/triton_autotuner_v3.8.0.py) | [访问来源](https://raw.githubusercontent.com/triton-lang/triton/v3.8.0/python/triton/runtime/autotuner.py) |
| [liger_utils_v0.5.10.py](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/liger_utils_v0.5.10.py) | [访问来源](https://raw.githubusercontent.com/linkedin/Liger-Kernel/v0.5.10/src/liger_kernel/ops/utils.py) |
| [liger_autotune_search.json](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/liger_autotune_search.json) | [访问来源](https://api.github.com/search/issues?q=repo%3Alinkedin%2FLiger-Kernel%20autotun&per_page=30) |
| [liger_autotune_exact.json](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/liger_autotune_exact.json) | [访问来源](https://api.github.com/search/issues?q=repo%3Alinkedin%2FLiger-Kernel%20autotune&per_page=30) |
| [liger_dyt_autotune_pr1208.json](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/liger_dyt_autotune_pr1208.json) | [访问来源](https://api.github.com/repos/linkedin/Liger-Kernel/pulls/1208) |
| [liger_mlp_pr1357.json](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/liger_mlp_pr1357.json) | [访问来源](https://api.github.com/repos/linkedin/Liger-Kernel/pulls/1357) |
| [flaggems_tree.json](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/flaggems_tree.json) | [访问来源](https://api.github.com/repos/FlagOpen/FlagGems/git/trees/master?recursive=1) |
| [flaggems_readme.md](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/flaggems_readme.md) | [访问来源](https://raw.githubusercontent.com/FlagOpen/FlagGems/master/README.md) |
| [flaggems_tuning_zh.md](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/flaggems_tuning_zh.md) | [访问来源](https://raw.githubusercontent.com/FlagOpen/FlagGems/master/docs/content/zh-cn/usage/tuning.md) |
| [flaggems_rms_norm.py](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/flaggems_rms_norm.py) | [访问来源](https://raw.githubusercontent.com/FlagOpen/FlagGems/master/src/flag_gems/ops/rms_norm.py) |
| [flaggems_swiglu.py](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/flaggems_swiglu.py) | [访问来源](https://raw.githubusercontent.com/FlagOpen/FlagGems/master/src/flag_gems/fused/swiglu.py) |
| [tilelang_readme.md](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/tilelang_readme.md) | [访问来源](https://raw.githubusercontent.com/tile-ai/tilelang/main/README.md) |
| [tilebench_readme.md](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/tilebench_readme.md) | [访问来源](https://raw.githubusercontent.com/Deep-Learning-Profiling-Tools/Tilebench/main/README.md) |
| [tilebench_arxiv.html](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/tilebench_arxiv.html) | [访问来源](https://arxiv.org/abs/2609.29067) |
| [triton_paper_crossref.json](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/triton_paper_crossref.json) | [访问来源](https://api.crossref.org/works/10.1145/3315508.3329973) |
| [arxiv_related.xml](/Users/lucy_lzh/本科学习/大三/并行计算与算子编程/liger-reproduction/sources/related_work_20261212/arxiv_related.xml) | [访问来源](https://export.arxiv.org/api/query?search_query=%28all%3Aautotuning%20OR%20all%3A%22auto-tuning%22%29%20AND%20%28all%3ATriton%20OR%20all%3ARMSNorm%20OR%20all%3ASwiGLU%29&start=0&max_results=15&sortBy=submittedDate&sortOrder=descending) |
