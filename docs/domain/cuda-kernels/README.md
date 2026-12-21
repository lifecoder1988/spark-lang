---
title: cuda-kernels GB10 sm_121a 算子内核模块
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/include/spark/kernels.cuh
  - engine/include/spark/kernels_elem.cuh
  - engine/include/spark/pdl.cuh
  - engine/include/spark/exl3_codebook.cuh
  - engine/include/spark/memory.hpp
  - engine/src/kernels/**
---

# cuda-kernels GB10 sm_121a 算子内核模块（L2 黑盒契约）

## 唯一对外公共接口

- 轻量逐元素归约头（供 `comm` 与 `kernels` 共享）：`engine/include/spark/kernels_elem.cuh`
- 完整推理算子调度头：`engine/include/spark/kernels.cuh`
- 统一内存与 Arena 原语：`engine/include/spark/memory.hpp` (`GpuBuffer`, `ScratchArena`)
- 私有内部头（严禁外部模块 `#include`）：`engine/src/kernels/device_primitives.cuh`, `engine/src/kernels/gemm_internal.cuh`, `engine/src/kernels/moe_internal.cuh`

## 职责

- 提供面向 NVIDIA Blackwell GB10 (`sm_121a`, 48 SMs, 24 MiB L2, LPDDR5X) 深度调优的全部无状态/流绑定 CUDA 13 算子：RMSNorm、FP64 预计算 YaRN RoPE、Single-Pass mHC Sinkhorn、MXFP8/MXFP4/BF16 GEMV & 硬件块缩放 Tensor Core GEMM、EXL3/QTIP Trellis MoE、CSA2 稀疏注意力与 32 层 Vision 算子。

## 非职责（明确不做什么）

- **不负责**跨节点网络通信、HTTP 解析、BPE 分词或全局环境变量读取（严禁依赖 `comm.hpp`、`model.hpp`、`server.hpp`）。
- **不持有**跨模型实例泄漏的未受控全局显存；所有流级辅助缓冲必须注册到 `release_stream_scratch(cudaStream_t)`。

## 核心对象与生命周期

| 对象 | 生命周期与不变量 |
|---|---|
| `GpuBuffer` / `ScratchArena` | 256B 对齐设备/统一内存 RAII 封装；显式区分 `requested_bytes()` 与 `aligned_capacity_bytes()`。 |
| Stream Scratch Tables | `HcScratch`、`MoeGroupScratch`、`GemvSplitKScratch` 等按 `cudaStream_t` 槽位懒分配；CUDA Graph 捕获态下严禁扩容或 `cudaMalloc`/`cudaFree`。 |

## 上游依赖与下游影响

- **上游依赖**：`spark_base`、`spark_storage`（`MappedTensor` 只读描述符）、`CUDA::cudart`。
- **下游影响**：支撑 `inference-engine` 与 `cluster-rdma`（仅 `spark_kernels_elem`），直接决定算子数值精度与 GB10 Roofline 吞吐。

## 关键规则入口与关联 ADR

- [业务规则](./rules.md)
- [ADR-0002：面向 DGX Spark GB10 的双拓扑 C++20 推理引擎](../../adr/0002-dual-topology-gb10-engine.md)
- [ADR-0003：EXL3/QTIP Trellis EAQ 量化](../../adr/0003-exl3-qtip-eaq-quantization.md)
- [ADR-0005：分层依赖架构与自动化硬门禁](../../adr/0005-layered-architecture-and-hard-gates.md)
- [ADR-0006：3×3 正交棘轮护栏治理体系](../../adr/0006-three-by-three-ratchet-guardrails.md)
