---
title: 技术栈选型
status: active
owner: spark-lang
last_reviewed: 2026-12-15
source_of_truth: true
applies_to:
  - engine/**
  - tools/**
---

# 技术栈选型

## 核心推理引擎（`engine/`）

- **语言**：C++20 + CUDA 13.0（目标架构 `sm_121a` — NVIDIA Blackwell GB10）
- **构建系统**：CMake 3.28+ + Ninja
- **并行与通信**：
  - 节点间主通路：原生 `libibverbs`（ConnectX-7 RoCE v2 RDMA，支持 `N=2` 双轨与 `N=3` 三角/环形 AllReduce）
  - 开发/单机回退：POSIX TCP Socket + 共享内存（单机多 rank 测试）
- **CUDA 算子**：手写 `sm_121a` 融合 Kernel（EXL3/QTIP 8-state Trellis + Hadamard GEMV、原生 MXFP4/MXFP8 MoE GEMV/GEMM、CSA2 Sparse Attention + FP4 KV Cache、Mega-mHC Sinkhorn、DSpark Speculative Verify）
- **Engram 存储**：Linux `mmap` / `pread` + 固定容量分片 LRU 缓存（无锁读路径）
- **HTTP 服务**：轻量零外部大依赖 C++20 POSIX HTTP/1.1 + SSE OpenAI 兼容服务端（`/v1/chat/completions`, `/v1/models`, `/health`）

## 量化与去审查工具链（`tools/`）

- **语言**：Python 3.12 + PyTorch（CUDA 13）+ NumPy + Safetensors + 可选 C++/CUDA 扩展加速 Trellis Viterbi 搜索
- **量化算法**：EXL3 / QTIP 8-state Trellis + Randomized Hadamard Transform (RHT) + 块对角二阶 Hessian LDLQ 误差反馈 + EAQ 敏感度混合位宽分配
- **去审查算法**：Norm-Preserving Biprojected Refusal Orthogonalization（作用于 `layers.{L}.attn.wo_b` 等密集投影，带 KL 散度自动约束搜索）

## 工程治理

- **规范与测试**：OpenSpec 基线规格 + 8 项架构与依赖硬门禁（`scripts/arch_gate.py`） + CTest + Pytest + GitHub Actions CI
