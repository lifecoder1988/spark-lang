---
title: storage-engram 存储与 NVMe Engram 模块业务规则
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/include/spark/spkw_abi.hpp
  - engine/include/spark/spkw_format.hpp
  - engine/include/spark/engram.hpp
  - engine/src/spkw_format.cpp
  - engine/src/spkw_overlay.cpp
  - engine/src/spkw_internal.hpp
  - engine/src/engram/**
  - tools/common/**
---

# storage-engram 存储与 NVMe Engram 模块业务规则

## 术语

- **Single-Slab Unified Load**：单块 `cudaMalloc` 统一内存分配 + `pread` + `POSIX_FADV_DONTNEED`，杜绝 CPU/GPU 双份权重驻留。
- **ABI Lockstep**：`spkw_abi.hpp` 与 `tools/common/spkw_io.py` 结构体字节布局与枚举值严格一一对应。

## 硬限制（不可违反）

- **单机内存与零双倍拷贝**：单节点 `.spkw` 常驻权重必须 `<= 104 GiB`；严禁在 CPU 堆和 GPU 统一内存同时保留两份权重；`.spko` 叠加必须强制校验有限 `kl_divergence <= 0.02` 并在现有 GPU Slab 容量内原地融合，零额外 GPU 分配。
- **Engram 强制驻留 NVMe**：189.12 GiB `.spke` 表严禁全量 `mmap`/载入 RAM；必须走 `O_DIRECT` + 固定上限 Clock-LRU 缓存，且具备非 4096B 尾页对齐自动降级保护。
- **二进制容器完整性校验**：加载 `.spkw`/`.spko`/`.spke` 时必须校验 Magic、Version、Header/Table 越界与 IEEE CRC-32 校验和，损坏或截断文件必须立即拒绝并抛出明确异常。
- **纯 CPU 隔离**：`spkw_abi.hpp`、`engram.hpp`、`engram.cpp` 与 `tools/common/` 严禁包含任何 CUDA 头文件或符号。

## 软限制（可权衡）

- Engram 预取线程池按批大小自适应切换轻载（`<= 96` 请求唤醒 24 线程保低延迟）与重载（`> 96` 请求唤醒 128 线程并按行号排序拉满 NVMe 队列深度）。
