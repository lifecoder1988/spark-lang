---
title: quantizer EXL3/QTIP 量化与原生权重打包模块
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/include/spark/exl3_quant_capi.h
  - engine/src/quantizer/**
  - tools/quantizer/**
---

# quantizer EXL3/QTIP 量化与原生权重打包模块（L2 黑盒契约）

## 唯一对外公共接口

- CUDA Viterbi 量化器 C-ABI 头（Layer 0）：`engine/include/spark/exl3_quant_capi.h` (`libspark_quant.so`)
- Python CLI 入口：`python3 -m tools.quantizer.cli`（`plan` / `quantize` / `pack-native` / `pack-vision`）与纯 CPU `spark-repack`

## 职责

- 流式读取官方 `DeepSeek-V4.1-Flash-1214` safetensors 分片，支持 **2× Spark 模式**（Block-LDL/LDLQ Hessian + RHT + 8-state Viterbi EXL3/QTIP EAQ ~2.85 bpw）与 **3× Spark 模式**（`native-3x-tp3` / `ep3` 零二次量化无损切片重打包），输出 `.spkw` v1、`.spke` v1 与 `engram_meta.bin`。

## 非职责（明确不做什么）

- **不负责**去审查拒绝方向提取或 `.spko` 生成（严禁与 `tools/abliterate` 互相导入，共享容器读写统一走 `tools/common/spkw_io.py`）。
- `repack_ep_to_tp.cpp` 必须保持 **100% 纯 CPU 零 CUDA 依赖**。

## 核心对象与生命周期

| 对象 | 生命周期与不变量 |
|---|---|
| `EAQPlanner` | 按层与专家敏感度规划混合位宽，确保单 Rank `.spkw` 严格 `<= 103 GiB`。 |
| Streaming Packer | 逐层解包并量化/切片，每读完一个分片主动调用 `POSIX_FADV_DONTNEED`，主机峰值内存 `<= 32 GiB`，落盘前写入 IEEE CRC-32。 |

## 上游依赖与下游影响

- **上游依赖**：`tools/common/spkw_io.py`、`engine/include/spark/{spkw_abi.hpp,exl3_quant_capi.h}`。
- **下游影响**：产出的 `.spkw` / `.spke` 直接被 `storage-engram` 零拷贝映射，决定模型智力上限与常驻内存体积。

## 关键规则入口与关联 ADR

- [业务规则](./rules.md)
- [ADR-0002：面向 DGX Spark GB10 的双拓扑 C++20 推理引擎](../../adr/0002-dual-topology-gb10-engine.md)
- [ADR-0003：2× DGX Spark 的 EXL3/QTIP Trellis EAQ 量化与 .spkw v1 打包格式](../../adr/0003-exl3-qtip-eaq-quantization.md)
- [ADR-0005：分层依赖架构与自动化硬门禁](../../adr/0005-layered-architecture-and-hard-gates.md)
- [ADR-0006：3×3 正交棘轮护栏治理体系](../../adr/0006-three-by-three-ratchet-guardrails.md)
