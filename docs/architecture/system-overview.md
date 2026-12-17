---
title: 系统总体架构
status: active
owner: spark-lang
last_reviewed: 2026-12-15
source_of_truth: true
applies_to:
  - engine/**
  - tools/**
---

# 系统总体架构

`spark-lang` 是面向 **NVIDIA DGX Spark（GB10, 128 GB 统一内存, ConnectX-7 RoCE v2）** 打造的端到端大模型推理、超低比特量化与正交化去审查工程套件，首发完整支持 **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**（763B 级参数：543.58B 路由 MoE + 13.59B MTP + 10.46B Dense/Vision + 189.12 GiB Engram）。

## 核心数据流

1. **离线准备层（`tools/`）**：
   - `tools/quantizer/`：流式读取 48 个官方 HF safetensors，支持两条打包路径：
     - **2× Spark 模式（优先）**：逐层解包 MXFP4 → 收集多域校准集（代码/推理/中英/工具调用）二阶 Hessian → EAQ 敏感度位宽分配（均值 ~2.85 bpw）→ EXL3/QTIP 8-state Trellis + RHT 量化 → 输出 `rank0.spkw` / `rank1.spkw`（每份 ~98 GiB）+ NVMe Engram 分片 `engram_l{1,14}.spke`。
     - **3× Spark 模式（原生无损）**：零二次量化重排官方 MXFP4 + MXFP8 权重 → 按 EP=3 输出 `rank{0,1,2}.spkw`（每份 ~98 GiB）+ Engram。
   - `tools/abliterate/`：采集对照激活残差方向 → 执行 Norm-Preserving `wo_b` 正交投影 + KL 散度网格寻优 → 输出轻量化可插拔侧挂文件 `ablit_wo_b.spko`（~250 MiB – 1.1 GiB，2 机/3 机通用）。
2. **分布式推理引擎层（`engine/`）**：
   - 统一内存零拷贝加载 `.spkw` + 可选融合 `.spko` 到 `wo_b` 权重（零推理开销）。
   - 40 层 CED + Single-Pass mHC（`hc_mult=4`）+ CSA2 稀疏注意力（SW 128 + 2 级 Indexer + FP4 E4M3 压缩 KV Cache）+ 384 专家 MoE（EXL3/QTIP Kernel 或原生 MXFP4 Kernel）+ NVMe Engram 异步预取 + 3 层 DSpark 投机解码。
   - 节点间通信：ConnectX-7 RoCE v2 RDMA（`N=2` 双轨 TP+EP / `N=3` 三角无交换机 EP=3）。
   - Rank 0 暴露 OpenAI 兼容 HTTP/SSE API。
