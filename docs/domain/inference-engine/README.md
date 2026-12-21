---
title: inference-engine 模型编排与投机运行时模块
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

# inference-engine 模型编排与投机运行时模块（L2 黑盒契约）

## 唯一对外公共接口

- 基础配置与前缀缓存头（Layer 1，零 CUDA）：`engine/include/spark/{config,runtime_config,radix_cache,log,json_lite}.hpp`
- 模型与多模态编码器头（Layer 3）：`engine/include/spark/model.hpp` (`DeepSeekV41Model`), `engine/include/spark/vision.hpp` (`VisionEncoder`)

## 职责

- 编排 `DeepSeek-V4.1-Flash-1214` 40 层 CED 主干、CSA2 KV Cache / `RadixPrefixCache`、3 层 DSpark 投机草稿与验证、32 层 Vision 多模态编码器及 `C=1..16` 连续批处理（`generate_batch`）。
- 统一管理分段 Decode / DSpark CUDA Graph 捕获生命周期、`ScratchArena` 峰值预算（含 Native TP=3 内存门控全集群锁步 `8192` 单块 Prefill）以及全部 `SPARK_*` 运行时配置（`RuntimeConfig`）。

## 非职责（明确不做什么）

- **不在** `model/*.cpp` 中直接编写 `__global__` CUDA 核函数（算子一律下沉至 `cuda-kernels`）或直接调用 `ibv_*` Verbs（通信一律走 `cluster-rdma` `Communicator`）。
- **不在** `runtime_config.cpp` 之外的任何文件读取 `getenv()` / `std::getenv()`。

## 核心对象与生命周期

| 对象 | 生命周期与不变量 |
|---|---|
| `RuntimeConfig` | 进程启动单一入口解析并校验 `SPARK_*`，通过 `cluster_consistency_hash()` 与 `runtime_feature_hash()` 强制跨节点一致。 |
| `DeepSeekV41Model` | 持有预分配 KV Cache、`ScratchArena` 与分段 CUDA Graph 缓存；任何句柄/缓冲重分配或槽位交换前必须校验指针或调用 `invalidate_decode_graphs()`。 |
| `RadixPrefixCache` | 按 `lcm(compress_ratios)` 对齐管理只读前缀快照，线程安全统计并在预算内执行 LRU 驱逐（严禁自我驱逐新叶节点）。 |

## 上游依赖与下游影响

- **上游依赖**：`spark_base`、`spark_storage`、`spark_comm`、`spark_kernels`（及 `PRIVATE ZLIB`）。
- **下游影响**：向 `openai-server` 与 CLI `spark-infer` 提供确定性单流与连续批处理推理能力。

## 关键规则入口与关联 ADR

- [业务规则](./rules.md)
- [ADR-0001：Repository conventions](../../adr/0001-repository-conventions.md)
- [ADR-0002：面向 DGX Spark GB10 的双拓扑 C++20 推理引擎](../../adr/0002-dual-topology-gb10-engine.md)
- [ADR-0005：分层依赖架构与自动化硬门禁](../../adr/0005-layered-architecture-and-hard-gates.md)
- [ADR-0006：3×3 正交棘轮护栏治理体系](../../adr/0006-three-by-three-ratchet-guardrails.md)
