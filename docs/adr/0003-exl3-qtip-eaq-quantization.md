---
title: ADR-0003：2× DGX Spark 的 EXL3/QTIP Trellis EAQ（~2.85 bpw）量化与 .spkw v1 打包格式
status: accepted
date: 2026-12-15
owners:
  - spark-lang
supersedes: []
superseded_by: []
tags:
  - quantization
  - exl3
  - qtip
  - mxfp4
---

# ADR-0003：2× DGX Spark 的 EXL3/QTIP Trellis EAQ（~2.85 bpw）量化与 .spkw v1 打包格式

## 背景

在 2× DGX Spark（可用统一内存合计 `242 GiB`，单机权重硬上限 `~100 GiB`）上运行 `DeepSeek-V4.1-Flash-1214`，必须将 543.58B 路由 MoE 专家从官方 MXFP4（`268.95 GiB`）压缩至约 `178–183 GiB`（加上 `10.46 GiB` Dense/Attention/Shared/Embed 与 `6.72 GiB` MTP，总计 `195–200 GiB`，单机 `~98–100 GiB`）。
在 `< 3.0 bpw` 超低比特区间，智力退化（尤其是代码、数学与长链路 Agent 工具调用）对量化算法极度敏感。

## 决策

采用 **EXL3 / QTIP 8-state Trellis + Randomized Hadamard Transform (RHT) + LDLQ 块二阶误差反馈 + EAQ（Expert-Aware Quantization）敏感度混合位宽** 方案：
1. **无损保留敏感主干**：全部 Attention（`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`）、Shared Experts、Embed、LM Head、Compressor、Indexer、mHC、DSpark MTP 保持官方原生精度（MXFP8 / MXFP4 / BF16 / FP32），绝不压缩至 3-bit 以下。
2. **EAQ 分层混合位宽（均摊 ~2.85 bpw）**：
   - Encoder 前 4 层（L0–L3）与 Decoder 末 4 层（L36–L39）及高路由频率热点专家：分配 **3.0–3.5 bpw**（或敏感 top 专家直接保留原生 MXFP4）。
   - 其余路由专家（按层/专家校准误差敏感度动态规划）：分配 **2.5–2.875 bpw**（16×16 tile 内支持精确半比特/四分之一比特步长：`2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0 bpw`）。
3. **流式逐层量化（低内存峰值）**：每次仅从 HF safetensors 解包 1 层专家到 FP32/BF16（单层 384 专家 ≈ 6.7 GiB 压缩态 / 27 GiB FP16 态，实际逐专家批处理峰值内存 `< 16 GiB`），可在单台或双台 Spark 上安全运行。
4. **Hadamard + 8-state Trellis（`K=256` 块，16×16 tile）**：
   - 先对输入/输出维做随机符号快速 Walsh-Hadamard 变换（RHT），消除权重离群值并使误差高斯化；
   - 基于多域校准集（代码 + 中英推理 + 工具调用轨迹）计算的输入 Hessian $H = X^T X + \lambda I$，执行 LDLQ 误差传播 + 8-state（$L=16$ 状态/位流）Viterbi Trellis 编码；
   - 推理时 GPU Warp 直接按位流解码 Trellis codebook + 融合反 RHT，单次内存读取即可完成 GEMV。
5. **`.spkw` v1 二进制格式**：4096 字节页对齐（直接 `mmap` 零拷贝友好），头部包含魔数、拓扑元信息（`world_size`, `rank`, `parallel_mode`）、完整 `ModelConfig` JSON 与定长 Tensor 描述表。

## 不采用的方案

### 方案 A：朴素 RTN / 标量 INT2-INT3 分组量化
在 2.8 bpw 下 KL 散度与代码通过率退化明显，违背「智力第一」目标。

### 方案 B：静态离线 AWQ 仅 4-bit
4-bit 无法装入 2× DGX Spark（`286 GiB > 242 GiB`）。

## 后果

### 正向影响
- 在 2× Spark 内存红线内实现业界最高智力保留率（目标相对原生 MXFP4 KL 散度 `< 0.03`）。
- 打包器同时支持 `--mode native-3x` 直接输出 3× Spark 零二次量化 `.spkw`。

### 代价与限制
- 全量 543B 二阶 Hessian + Trellis 量化计算量较大，需提供 CUDA 加速与断点续跑（per-layer checkpointing）。

### 后续约束
- 量化器必须支持按层断点续跑、实时写入 `quant_report.json`（每层 MSE / 余弦相似度 / 精确字节数），并在打包前硬校验总字节数 `<= budget_gib`。

## 关联内容
- Domain docs: `docs/domain/quantizer/`
- OpenSpec changes: `openspec/changes/dsv41-1214-2x-spark-v1/`
- Related ADRs: `ADR-0002`, `ADR-0004`
