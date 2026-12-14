设备为 Tesla T4，以下为算子前向加反向（含独立输入复制）的实测结果。

| 算子 | 精度 | 实现 | 相对 PyTorch 的几何平均加速比 |
|---|---|---|---|
| rmsnorm | torch.float32 | pytorch | 1.000× |
| rmsnorm | torch.float32 | triton | 3.473× |
| rmsnorm | torch.float32 | liger | 3.549× |
| rmsnorm | torch.float32 | autotuned | 3.473× |
| swiglu | torch.float32 | pytorch | 1.000× |
| swiglu | torch.float32 | triton | 2.367× |
| swiglu | torch.float32 | liger | 2.436× |
| swiglu | torch.float32 | autotuned | 2.434× |
| layernorm | torch.float32 | pytorch | 1.000× |
| layernorm | torch.float32 | triton | 0.969× |
| layernorm | torch.float32 | liger | 1.090× |
| layernorm | torch.float32 | autotuned | 0.969× |
| geglu | torch.float32 | pytorch | 1.000× |
| geglu | torch.float32 | triton | 1.494× |
| geglu | torch.float32 | liger | 1.506× |
| geglu | torch.float32 | autotuned | 1.519× |
| rope | torch.float32 | pytorch | 1.000× |
| rope | torch.float32 | triton | 3.656× |
| rope | torch.float32 | liger | 2.767× |
| rope | torch.float32 | autotuned | 3.656× |
| cross_entropy | torch.float32 | pytorch | 1.000× |
| cross_entropy | torch.float32 | triton | 1.515× |
| cross_entropy | torch.float32 | liger | 1.335× |
| cross_entropy | torch.float32 | autotuned | 1.534× |
| linear_ce | torch.float32 | pytorch | 1.000× |
| linear_ce | torch.float32 | triton | 0.124× |
| linear_ce | torch.float32 | liger | 0.122× |
| linear_ce | torch.float32 | autotuned | 1.089× |
| rmsnorm | torch.float16 | pytorch | 1.000× |
| rmsnorm | torch.float16 | triton | 6.387× |
| rmsnorm | torch.float16 | liger | 6.278× |
| rmsnorm | torch.float16 | autotuned | 6.387× |
| swiglu | torch.float16 | pytorch | 1.000× |
| swiglu | torch.float16 | triton | 6.154× |
| swiglu | torch.float16 | liger | 6.552× |
| swiglu | torch.float16 | autotuned | 6.353× |
| layernorm | torch.float16 | pytorch | 1.000× |
| layernorm | torch.float16 | triton | 0.798× |
| layernorm | torch.float16 | liger | 0.951× |
| layernorm | torch.float16 | autotuned | 0.798× |
| geglu | torch.float16 | pytorch | 1.000× |
| geglu | torch.float16 | triton | 4.094× |
| geglu | torch.float16 | liger | 4.264× |
| geglu | torch.float16 | autotuned | 4.213× |
| rope | torch.float16 | pytorch | 1.000× |
| rope | torch.float16 | triton | 6.117× |
| rope | torch.float16 | liger | 5.024× |
| rope | torch.float16 | autotuned | 6.117× |
| cross_entropy | torch.float16 | pytorch | 1.000× |
| cross_entropy | torch.float16 | triton | 3.010× |
| cross_entropy | torch.float16 | liger | 2.815× |
| cross_entropy | torch.float16 | autotuned | 3.028× |
| linear_ce | torch.float16 | pytorch | 1.000× |
| linear_ce | torch.float16 | triton | 0.061× |
| linear_ce | torch.float16 | liger | 0.088× |
| linear_ce | torch.float16 | autotuned | 0.973× |

| 算子 | 精度 | 阶段 | 相对固定配置的几何平均加速比 |
|---|---|---|---|
| rmsnorm | torch.float32 | forward | 1.015× |
| rmsnorm | torch.float32 | forward_backward | 1.000× |
| rmsnorm | torch.float16 | forward | 1.008× |
| rmsnorm | torch.float16 | forward_backward | 1.000× |
| swiglu | torch.float32 | forward | 1.028× |
| swiglu | torch.float32 | forward_backward | 1.028× |
| swiglu | torch.float16 | forward | 1.115× |
| swiglu | torch.float16 | forward_backward | 1.032× |
| layernorm | torch.float32 | forward | 1.013× |
| layernorm | torch.float32 | forward_backward | 1.000× |
| layernorm | torch.float16 | forward | 1.004× |
| layernorm | torch.float16 | forward_backward | 1.000× |
| geglu | torch.float32 | forward | 1.017× |
| geglu | torch.float32 | forward_backward | 1.016× |
| geglu | torch.float16 | forward | 1.081× |
| geglu | torch.float16 | forward_backward | 1.029× |
| rope | torch.float32 | forward | 1.000× |
| rope | torch.float32 | forward_backward | 1.000× |
| rope | torch.float16 | forward | 1.000× |
| rope | torch.float16 | forward_backward | 1.000× |
| cross_entropy | torch.float32 | forward_backward | 1.012× |
| cross_entropy | torch.float16 | forward_backward | 1.006× |
| linear_ce | torch.float32 | forward_backward | 8.811× |
| linear_ce | torch.float16 | forward_backward | 15.962× |

CE/FLCE 的官方版本读取标签统计，使用普通 CUDA Event 计时；其余算子使用 CUDA Graph。每个算子内部的各实现采用同一协议。

FLCE 的默认 chunk 使用论文公式，自动搜索在给定的临时 logits 预算内尝试更多 chunk。需结合时间与显存判断取舍。

数值正确性、候选记录和实际配置分别保存在 correctness.csv、calibration.json 和 benchmark.csv。
