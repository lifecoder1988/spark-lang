---
title: quantizer 业务规则
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/include/spark/exl3_quant_capi.h
  - engine/src/quantizer/**
  - tools/quantizer/**
---

# quantizer 业务规则

## 术语

- **EAQ**：Expert-Aware Quantization（按层与专家敏感度分配 2.5–4.0 bpw，均摊 ~2.85 bpw）。
- **RHT**：Randomized Hadamard Transform（随机符号快速 Walsh-Hadamard 旋转，消除离群值）。
- **`.spkw` v1**：4096B 页对齐单 rank 权重包格式。

## 硬限制（不可违反）

- **2× Spark 体积硬门禁**：`mode=exl3-2x` 产出的每个 rank `.spkw` 文件大小必须严格 `<= 103 GiB`（不含 NVMe Engram），打包前自动做字节级硬校验，超预算直接中止并报错。
- **3× Spark 零二次量化门禁**：`mode=native-3x` 必须 100% 原样保留官方 MXFP4 专家与 MXFP8 密集权重，禁止任何有损重定量。
- **非专家主干保真**：Attention（`wq_a/wq_b/wkv/wo_a/wo_b`）、Shared Experts、Embed、LM Head、Compressor、Indexer、mHC 与 DSpark MTP 严禁降到 4-bit 以下。
- **流式低内存执行**：单次仅加载并反量化 1 层专家，主机内存峰值必须 `<= 32 GiB`，确保在单台 DGX Spark 上可安全运行。
- **断点续跑与校验报告**：每完成 1 层必须原子落盘 checkpoint 与该层 MSE/余弦相似度，并在最终产物目录输出 `quant_report.json`。

## 软限制（可权衡）

- 校准集默认覆盖代码、数学、中英推理与 JSON 工具调用四类语料，支持用户通过 `--calib-dir` 自定义替换。
