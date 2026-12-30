---
title: inference-engine 业务规则
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/include/spark/config.hpp
  - engine/include/spark/runtime_config.hpp
  - engine/include/spark/log.hpp
  - engine/include/spark/json_lite.hpp
  - engine/include/spark/radix_cache.hpp
  - engine/include/spark/suffix_cache.hpp
  - engine/include/spark/spec_sampling.hpp
  - engine/include/spark/model.hpp
  - engine/include/spark/vision.hpp
  - engine/src/config.cpp
  - engine/src/runtime_config.cpp
  - engine/src/main.cpp
  - engine/src/bench_runner.hpp
  - engine/src/bench_runner.cpp
  - engine/src/bench_layer.cpp
  - engine/src/model/**
---

# inference-engine 业务规则

## 术语

- **CED**：Causal Encoder-Decoder（40 层分为 20 层 Causal Encoder + 20 层 Decoder）。
- **CSA2**：Compressed Sparse Attention 2（滑动窗口 128 + 压缩 KV + 2 级 Hierarchical Sparse Indexer）。
- **Single-Pass mHC**：4 路并行残差流 Hyper-Connections（20 轮 Sinkhorn 双随机矩阵混合）。
- **DSpark**：3 层 MTP 投机草稿块（`block_size=5`，含 Markov Head 与 Confidence Head）。

## 硬限制（不可违反）

- **零双倍权重拷贝**：权重文件 `.spkw` 在 GB10 统一内存模式下必须通过单块 `cudaMalloc` GPU Slab + `pread` + `POSIX_FADV_DONTNEED` 单副本加载（纯 CPU 模式使用只读 `mmap`），严禁在 host 堆内存和 GPU 显存同时各持有一份完整权重；`.spko` 叠加必须强制校验 `KL <= 0.02`，在 GPU Slab 原地覆写融合后立即 `munmap` 并 `POSIX_FADV_DONTNEED`，不产生任何额外 GPU 分配。
- **算子数学精度契约**：
  - 严禁开启全局 `--use_fast_math`；YaRN RoPE 频率表必须在 FP64 预计算后再落盘 FP32。
  - `RMSNorm` 必须使用 FP32 累加，`eps = 1e-20`。
  - `Attention` 输出后 64 维必须执行 `apply_rotary_emb(..., inverse=True)`；`wo_a` 按 `o_groups=8` 做分组块对角矩阵乘；`attn_sink` softmax 必须与 `m_max` 联合归约防溢出。
  - `MoE Gate` 使用 `sqrt(softplus(x))`，`bias` 仅参与 top-k 选择而不参与权重归一化，归一化分母加 `1e-20`，乘以 `routed_scaling_factor = 1.5`。
  - `SwiGLU` 严格裁剪：`up = clamp(up, -10.0, 10.0)`，`gate = clamp(gate, max=10.0)`，且路由权重在 `w2` 之前乘入。
- **MTP Confidence Head 精度保护**：`mtp.2.confidence_head.proj` 必须按权重头原始 BF16/F16 正确解包并转 FP32 推理，绝不能错误按 raw F32 字节读取导致草稿接受率崩溃。
- **CUDA Graph 捕获安全**：所有算子辅助缓冲区在 `cudaStreamCaptureStatusActive` 下严禁 `cudaFree`/`cudaMalloc`，所有共享句柄/缓冲区扩容前必须先 `invalidate_decode_graphs()`。
- **集中配置与零空转控制面**：所有 `SPARK_*` 环境变量统一收拢至 `RuntimeConfig` 并在多卡启动时做哈希一致性校验；多卡控制广播必须通过 `broadcast_ctrl_bytes_host()`（OS `poll()` 阻塞），严禁轮询数据面 CQ 或分配临时 GPU 缓冲。
- **双模式同构支持**：同一二进制必须支持 `EXL3_TRELLIS`（2× Spark，支持 `2.00..4.00 bpw` 同构或逐专家混合位宽）与 `MXFP4_UE8M0`（3× Spark，支持 TP=3 与 EP=3）两种路由专家后端。

## 软限制（可权衡）

- CUDA Graph 捕获优先覆盖 Decode 单 token / DSpark 验证路径，Prefill 变长序列走动态核发射。
