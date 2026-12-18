---
title: 测试与验证规范
status: active
owner: spark-lang
last_reviewed: 2026-12-18
source_of_truth: true
applies_to:
  - engine/**
  - tools/**
---

# 测试与验证规范

## 0. 架构与治理硬门禁（本地 & CI 必过）

每次提交与 PR 必须先通过以下纯离线静态门禁（< 2 秒）：
- **架构与依赖硬门禁**：`python3 scripts/arch_gate.py`（8 项架构与公开仓库脱敏硬门禁全通过，见 [ADR-0005](../adr/0005-layered-architecture-and-hard-gates.md)）。
- **文档与 Skill 治理门禁**：`wing check --strict`（`0 Errors, 0 Warnings`）。

## 1. C++/CUDA 单元测试（`engine/tests/`）

必须在目标硬件 NVIDIA GB10（CUDA 13.0, `sm_121a`）上编译并通过 `ctest`：
- **算子数值对齐测试**：RMSNorm (`eps=1e-20`)、YaRN RoPE & Inverse RoPE、Single-Pass mHC 20-iter Sinkhorn、SwiGLU Clamped (`limit=10.0`)、MoE Router (`sqrtsoftplus` + bias)、MXFP8 GEMV/GEMM、MXFP4 MoE GEMV、EXL3/QTIP 8-state Trellis + RHT GEMV、CSA2 Sparse Attention + FP4 E4M3 KV Quant。
- **合成端到端一致性测试**：使用与官方 `inference/model.py` 默认 `ModelArgs` 一致的小型合成 1214 权重，验证 C++ 引擎 prefill + decode logits 与 PyTorch 参考实现的最大绝对误差和余弦相似度（`cos >= 0.999`）。
- **分布式通信测试**：单机多进程 Loopback（TCP）与双机 CX7 RoCE v2 RDMA 的 `all_reduce` / `all_gather` 正确性与延迟基准测试（`N=2` 与 `N=3`）。
- **Engram NVMe 查表测试**：验证素数桶分配、压缩词表哈希、XOR 滚动哈希与 NVMe `O_DIRECT`（及非对齐尾页安全 buffered `pread` 回退）读取结果与官方 `inference/engram.py` 100% 比特一致。

## 2. Python 工具链测试（`tools/tests/`）

- **EXL3/QTIP 量化器单测**：验证 RHT 可逆性、8-state Trellis Viterbi 编解码、EAQ 字节预算规划（精确 `<= 198 GiB` for 2× Spark）、`.spkw` v1 读写往返与 C++ 加载器二进制兼容。
- **去审查工具单测**：验证多方向概念锥 Norm-Preserving Biprojection 正交性（`Q^T W'' == 0`）、列范数守恒（`||W''_{:,j}||_2 == ||W_{:,j}||_2`）、强制 `KL <= 0.02` 门控、MXFP8 重定量误差与 `.spko` v1（含 CRC32 校验）读写往返。

## 3. 真机验收基准（上机运行大权重时）

- 内存红线：每台 Spark 常驻权重 `<= 104 GiB`，运行期可用内存余量 `>= 6 GiB`。
- 智力基准：相对原版 MXFP4 的 KL 散度、代码/数学/工具调用准确率与长上下文 Needle 召回。
- 速度基准：1–4 并发流 Decode tok/s（开启/关闭 DSpark）、4K–256K Prefill TTFT。
