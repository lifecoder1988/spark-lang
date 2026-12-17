---
title: ADR-0002：面向 DGX Spark GB10 的双拓扑（2机 EXL3 / 3机原生 MXFP4）C++20 推理引擎
status: accepted
date: 2026-12-15
owners:
  - spark-lang
supersedes: []
superseded_by: []
tags:
  - architecture
  - cuda
  - gb10
  - rdma
---

# ADR-0002：面向 DGX Spark GB10 的双拓扑（2机 EXL3 / 3机原生 MXFP4）C++20 推理引擎

## 背景

`deepseek-ai/DeepSeek-V4.1-Flash-1214` 原始仓库为 `475.26 GiB`，扣除走 NVMe 的 Engram 查表（`189.12 GiB`）后，骨干权重为 `286.13 GiB`（其中 543.58B 路由 MoE 专家已是官方 MXFP4 = `268.95 GiB`，MTP 专家 `6.72 GiB`，Dense/Attention/Shared/Embed/Vision 仅 `10.46 GiB`）。
单台 NVIDIA DGX Spark（GB10, `sm_121a`）仅有 `121 GiB` 可用统一内存与 `273 GB/s` 带宽，且配有 2 个 ConnectX-7 200GbE RoCE 口：
- 2 台 Spark 总可用内存 `242 GiB`，权重硬预算约 `~200 GiB`，必须将路由 MoE 压到 ~2.85 bpw；
- 3 台 Spark 总可用内存 `363 GiB`，可直接零二次量化装下完整 `286.13 GiB` 官方原版（每台 ~98 GiB）。
用户明确第一优先级为**智力**、第二优先级为**Token 速度**，先交付 **2× Spark 高智力量化版（B）**，并原生支持后续扩展到 **3× Spark 满血无损版（A）**。

## 决策

构建单一 C++20 + CUDA 13（`sm_121a`）原生引擎 `spark-infer`，采用**统一计算图 + 双重量化后端 + 双并行拓扑**：
1. **统一权重容器 `.spkw` v1**：每个 tensor 独立声明存储类型（`BF16` / `FP32` / `MXFP8_UE8M0` / `MXFP4_UE8M0` / `EXL3_TRELLIS_RHT`）与位宽，引擎按 tensor 元数据自动分派对应 `sm_121a` CUDA Kernel。
2. **并行策略自适应**：
   - `world_size = 2`（2× Spark）：TP=2 + EP=2（`64/2=32` heads, `8/2=4` o_groups, `384/2=192` experts, `128/2=64` MTP experts，全整除），双轨 ConnectX-7 RoCE v2 RDMA。
   - `world_size = 3`（3× Spark）：Pure EP=3 + 均衡分片 Embed/Head/Shared（`384/3=128` experts, `2304/3=768` shared inter_dim；Attention 副本化零跨机 AllReduce），无交换机三角直连 ConnectX-7 RoCE v2 RDMA。
3. **GB10 统一内存零拷贝**：基于 `mmap` + `cudaHostRegister`（`cudaHostRegisterMapped`）或 `cudaMallocManaged` 避免权重在 CPU/GPU 间双份占用。
4. **Engram NVMe 异步流水线**：`model-00047/00048` 转为紧凑 `.spke` 二进制表驻留 NVMe，在 Layer 0 期间异步预取 Layer 1 所需 24 行，在 Layer 2–13 期间预取 Layer 14 所需 24 行，完全掩盖 50 µs SSD 读取延迟。

## 不采用的方案

### 方案 A：复用 vLLM / SGLang Python 栈
Python 调度开销大、GB10 统一内存下 PyTorch 容易双倍缓冲触发 OOM、难以手写 `sm_121a` EXL3 Trellis 融合 MoE GEMV 与双轨直连 RoCE 极低延迟 AllReduce。

### 方案 B：仅支持单一 2 机格式，3 机另起炉灶
会导致 CSA2、Mega-mHC、DSpark、Engram、HTTP Server 大量重复维护。通过 tensor 级编码分派可在同一代码库内无痛覆盖 2 机与 3 机。

## 后果

### 正向影响
- 同一套 C++/CUDA 代码无缝覆盖 2× Spark EXL3（B）与 3× Spark 原版 MXFP4（A）。
- Decode 阶段内存带宽利用率最大化，无 Python GIL/调度延迟。

### 代价与限制
- 需自行维护 CUDA 13 `sm_121a` 算子与数值对齐测试套件。

### 后续约束
- 所有新增模型算子必须通过相对 `deepseek-ai/DeepSeek-V4.1-Flash-1214` 官方 `model.py` 的合成权重数值一致性测试。

## 关联内容
- Domain docs: `docs/domain/inference-engine/`, `docs/domain/cluster-rdma/`
- OpenSpec changes: `openspec/changes/dsv41-1214-2x-spark-v1/`
- Related ADRs: `ADR-0003`, `ADR-0004`
