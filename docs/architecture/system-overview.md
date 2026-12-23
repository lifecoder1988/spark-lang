---
title: 系统总体架构
status: active
owner: spark-lang
last_reviewed: 2026-12-23
source_of_truth: true
applies_to:
  - engine/**
  - tools/**
---

# 系统总体架构

`spark-lang` 是面向 **NVIDIA DGX Spark（GB10, 128 GB 统一内存, ConnectX-7 RoCE v2）** 打造的端到端大模型推理、超低比特量化与正交化去审查工程套件，首发完整支持 **`deepseek-ai/DeepSeek-V4.1-Flash-1214`**（763B 级参数：543.58B 路由 MoE + 13.59B MTP + 10.46B Dense/Vision + 189.12 GiB Engram）。

## 一、核心数据流

1. **离线准备层（`tools/`）**：
   - `tools/common/`：共享 `.spkw`/`.spko`/`.spke` 二进制容器读写（与 `engine/include/spark/spkw_abi.hpp` 严格字节级对齐），彻底解耦 `quantizer` 与 `abliterate`。
   - `tools/quantizer/`：流式读取 48 个官方 HF safetensors（每分片读完主动 `POSIX_FADV_DONTNEED` 驱逐页缓存），支持两条打包路径：
     - **2× Spark 模式（EXL3/QTIP EAQ）**：逐层解包 MXFP4 → 收集多域校准集二阶 Hessian → EAQ 位宽分配（均值 ~2.85 bpw）→ EXL3/QTIP 8-state Trellis + RHT 量化 → 输出 `rank{0,1}.spkw`（每份 ~98–101 GiB，支持 TP=2 / EP=2）+ NVMe Engram 分片 `engram_L{1,14}.spke`。
     - **3× Spark 模式（Native 无损 MXFP4 TP=3 / EP=3）**：零二次量化重排官方 MXFP4 + MXFP8 权重 → 按 `native-3x-tp3`（MoE `w1/w3` 行切、`w2` 32-aligned 列切）或 `EP=3` 输出 `rank{0,1,2}.spkw`（每份 `~96.8 GiB` 常驻）+ Engram。真机 3× Spark TP=3 实测纯 Decode 吞吐 **`81.57 – 98.58 tok/s`**，长上下文冷启动 Prefill 达 **`3,261 – 3,303 tok/s`**（开启 `SPARK_FP4_TC_PREFILL=1` 达 **`3,444 – 3,491 tok/s`**，Radix 热缓存 **`39,505 tok/s`**），三机可用内存余量保持 **`12.1 – 14.2 GiB`**。
   - `tools/abliterate/`：流式逐层 Concept-Cone 对照激活提取 → Norm-Preserving `wo_b` 正交投影 + KL 散度门控（`KL <= 0.02`）→ 输出可插拔侧挂文件 `ablit_1214.spko`（2 机/3 机通用）。
2. **分布式推理引擎层（`engine/`）**：
   - 统一内存零拷贝加载 `.spkw` + 启动期融合 `.spko` 到 `wo_b`（零推理开销，融合后释放 mmap）。
   - 40 层 CED + Single-Pass mHC（`hc_mult=4`）+ CSA2 稀疏注意力（SW 128 + 2 级 Indexer + FP4 E4M3 压缩 KV Cache）+ 384 专家 MoE（EXL3/QTIP 或原生 MXFP4）+ NVMe Engram 异步预取 + 3 层 DSpark 投机解码 + 32 层 Vision 编码器。
   - 节点间通信：ConnectX-7 RoCE v2 RDMA（`N=2` 双轨直连 / `N=3` 三角无交换机直连，按 IPv4-mapped GID 子网自动配对物理口），控制面独立为 `cluster_control`（OS `poll()` 零空转）。
   - Rank 0 暴露 OpenAI 兼容 HTTP/1.1 + SSE API（含工具调用 DSML 解析、JSON Schema 受限解码与多模态图像输入）。

## 二、引擎 7 层静态库 DAG（链接器强制单向）

`engine/CMakeLists.txt` 与 `scripts/arch_gate.py` 联合锁死以下无环分层结构（详见 [ADR-0005](../adr/0005-layered-architecture-and-hard-gates.md)）：

```text
Layer 0 (纯头文件 ABI):    spkw_abi.hpp | config.hpp | log.hpp | json_lite.hpp | exl3_quant_capi.h
                              │
Layer 1 (纯 CPU 零 CUDA):  spark_base (config, runtime_config, engram, radix_cache, tokenizer, tool_parser, constrained_decoder)
                              │
Layer 2 (存储/算子/通信):  spark_storage   |   spark_kernels_elem ◄── spark_comm (PRIVATE ibverbs)
                           spark_kernels (复用 device_primitives.cuh)
                              │
Layer 3 (模型编排):        spark_model (vision_encoder [PRIVATE ZLIB] + DeepSeekV41Model)
                              │
Layer 4 (控制面与接入):    spark_server (http_codec + cluster_control + OpenAIServer)
```
