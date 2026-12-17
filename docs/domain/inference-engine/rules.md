---
title: inference-engine 业务规则
status: active
owner: spark-lang
last_reviewed: 2026-12-17
source_of_truth: true
applies_to:
  - engine/**
---

# inference-engine 业务规则

## 术语

- **CED**：Causal Encoder-Decoder（40 层分为 20 层 Causal Encoder + 20 层 Decoder）。
- **CSA2**：Compressed Sparse Attention 2（滑动窗口 128 + 压缩 KV + 2 级 Hierarchical Sparse Indexer）。
- **Single-Pass mHC**：4 路并行残差流 Hyper-Connections（20 轮 Sinkhorn 双随机矩阵混合）。
- **DSpark**：3 层 MTP 投机草稿块（`block_size=5`，含 Markov Head 与 Confidence Head）。

## 硬限制（不可违反）

- **零双倍权重拷贝**：权重文件 `.spkw` 必须通过 `mmap` + `cudaHostRegister` 或直接零拷贝映射加载，严禁在 host malloc 和 device malloc 各持有一份完整权重；`.spko` 叠加融合后如无 mmap 引用必须立即 unmap 并 `POSIX_FADV_DONTNEED`。
- **算子数学精度契约**：
  - 严禁开启全局 `--use_fast_math`；YaRN RoPE 频率表必须在 FP64 预计算后再落盘 FP32。
  - `RMSNorm` 必须使用 FP32 累加，`eps = 1e-20`。
  - `Attention` 输出后 64 维必须执行 `apply_rotary_emb(..., inverse=True)`；`wo_a` 按 `o_groups=8` 做分组块对角矩阵乘；`attn_sink` softmax 必须与 `m_max` 联合归约防溢出。
  - `MoE Gate` 使用 `sqrt(softplus(x))`，`bias` 仅参与 top-k 选择而不参与权重归一化，归一化分母加 `1e-20`，乘以 `routed_scaling_factor = 1.5`。
  - `SwiGLU` 严格裁剪：`up = clamp(up, -10.0, 10.0)`，`gate = clamp(gate, max=10.0)`，且路由权重在 `w2` 之前乘入。
- **MTP Confidence Head 精度保护**：`mtp.2.confidence_head.proj` 必须按权重头原始 BF16/F16 正确解包并转 FP32 推理，绝不能错误按 raw F32 字节读取导致草稿接受率崩溃。
- **CUDA Graph 捕获安全**：所有算子辅助缓冲区在 `cudaStreamCaptureStatusActive` 下严禁 `cudaFree`/`cudaMalloc`，所有共享句柄/缓冲区扩容前必须先 `invalidate_decode_graphs()`。
- **集中配置与零空转控制面**：所有 `SPARK_*` 环境变量统一收拢至 `RuntimeConfig` 并在多卡启动时做哈希一致性校验；多卡控制广播必须通过 `broadcast_ctrl_bytes_host()`（OS `poll()` 阻塞），严禁轮询数据面 CQ 或分配临时 GPU 缓冲。
- **双模式同构支持**：同一二进制必须支持 `EXL3_TRELLIS_RHT`（2× Spark）与 `MXFP4_UE8M0`（3× Spark）两种路由专家后端。

## 软限制（可权衡）

- CUDA Graph 捕获优先覆盖 Decode 单 token / DSpark 验证路径，Prefill 变长序列走动态核发射。
