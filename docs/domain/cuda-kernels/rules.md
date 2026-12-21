---
title: cuda-kernels GB10 sm_121a 算子内核模块业务规则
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

# cuda-kernels GB10 sm_121a 算子内核模块业务规则

## 术语

- **Block-Scaled MMA (`sm_121a`)**：寄存器级 `mma.sync.aligned.kind::mxf8f6f4.block_scale` 与 `mxf4nvf4.block_scale` 指令（GB10 无 `sm_100a` TMEM / `tcgen05`）。
- **PDL**：Programmatic Dependent Launch，消除相邻小核尾部排空延迟。

## 硬限制（不可违反）

- **硬件与访存铁律**：
  - 严禁在随机权重查表路径使用 `__constant__` LUT（GB10 实测退化为 32-way 串行化 `54.7 GB/s`；必须用 PTX 硬件转换、`__shared__` LUT 或 `__ldg`）。
  - 核心热路径算子（`moe_mxfp4`、`moe_prefill_tc`、`moe_decode_exl3`、`quant_gemv`、`mhc_kernels`、`csa2_attn`）在 `-Xptxas=-v` 下必须保持 **`0 bytes spill stores, 0 bytes spill loads`**。
  - `cp.async` 多级流水环在无尾屏障单 `__syncthreads()` 模式下必须使用 **`>= 3` 级缓冲（`SA_ST >= 3`）**，严禁 2 级缓冲无尾屏障引发读写竞态。
- **官方 1214 算术精确性**：
  - 严禁开启 `--use_fast_math` / `--ftz=true`；UE8M0 `scale == 255` 零哨兵必须精确解码为 `0.0f`（防 `0 * NaN`），`scale == 0` 精确解码为 `2^-127`。
  - 融合算子（如 `hc_post_*_pre_rmsnorm`、`mxfp8_fused_w13_swiglu_kernel`）必须保留与分离算子一致的中间 BF16 舍入语义，确保 `plain vs dspark` 与跨 `M` 档位 Bit-Exact。
- **CUDA Graph 捕获零分配**：`cudaStreamIsCapturing` 激活期间严禁触发任何 `cudaMalloc` / `cudaFree` / 同步 D2H 拷贝。

## 软限制（可权衡）

- 冷权重流式读取优先使用 `ld.global.cs.v4.u32`，大中间激活写出优先使用 `st.global.cs`，将 24 MiB L2 留给复用率最高的输入激活 `X`。
