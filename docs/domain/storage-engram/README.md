---
title: storage-engram 存储与 NVMe Engram 模块
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/include/spark/spkw_abi.hpp
  - engine/include/spark/spkw_format.hpp
  - engine/include/spark/engram.hpp
  - engine/src/spkw_format.cpp
  - engine/src/engram/**
  - tools/common/**
---

# storage-engram 存储与 NVMe Engram 模块（L2 黑盒契约）

## 唯一对外公共接口

- 纯 ABI 头（Layer 0，零 CUDA）：`engine/include/spark/spkw_abi.hpp` 与 Python 镜像 `tools/common/spkw_io.py`
- NVMe Engram 引擎（Layer 1，零 CUDA）：`engine/include/spark/engram.hpp` (`EngramEngine`)
- GPU 统一内存权重仓（Layer 2a）：`engine/include/spark/spkw_format.hpp` (`WeightStore`, `MappedTensor`)

## 职责

- 管理 `.spkw` v1（权重）、`.spko` v1（去审查 Overlay）、`.spke` v1（NVMe Engram 表）的 IEEE CRC-32 校验、4096B 对齐边界校验与零冗余单副本加载。
- 通过 `O_DIRECT` + 常驻双层（24/128 线程）去重预取池与固定预算 Clock-LRU 缓存，在 Layer 0 / Layer 2–13 异步预取 L1 / L14 Engram 向量。

## 非职责（明确不做什么）

- **不负责**任何张量计算或 CUDA 算子调度（交由 `cuda-kernels`）；`engram.cpp` 严禁引入任何 `<cuda*>` 头文件。
- **不负责**离线量化或拒绝方向计算（交由 `quantizer` 与 `abliterate`）。

## 核心对象与生命周期

| 对象 | 生命周期与不变量 |
|---|---|
| `WeightStore` | 启动期分配单块 `cudaMalloc` GPU Slab，`pread` 顺序读入后立即 `POSIX_FADV_DONTNEED` 驱逐页缓存；`.spko` 原地覆写 `wo_b` 后立即 `munmap`。 |
| `EngramEngine` | 持有只读文件句柄与固定上限（`SPARK_ENGRAM_CACHE_MB`）行缓存；`st_size % 4096 != 0` 时自动降级为带 `POSIX_FADV_DONTNEED` 的 buffered `pread`。 |

## 上游依赖与下游影响

- **上游依赖**：`spark_base`（`config`, `runtime_config`, `log`）与 `CUDA::cudart`（仅 `spark_storage`）。
- **下游影响**：向 `cuda-kernels` 与 `inference-engine` 提供只读 `MappedTensor` 视图与异步预取的 Host Engram 激活。

## 关键规则入口与关联 ADR

- [业务规则](./rules.md)
- [ADR-0001：Repository conventions](../../adr/0001-repository-conventions.md)
- [ADR-0002：面向 DGX Spark GB10 的双拓扑 C++20 推理引擎](../../adr/0002-dual-topology-gb10-engine.md)
- [ADR-0005：分层依赖架构与自动化硬门禁](../../adr/0005-layered-architecture-and-hard-gates.md)
- [ADR-0006：3×3 正交棘轮护栏治理体系](../../adr/0006-three-by-three-ratchet-guardrails.md)
