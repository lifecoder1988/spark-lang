---
title: 项目级硬限制
status: active
owner: spark-lang
last_reviewed: 2026-12-15
source_of_truth: true
applies_to:
  - engine/**
  - tools/**
  - scripts/**
---

# 项目级硬限制

## 硬限制（不可违反）

- **单机显存/统一内存红线**：单台 DGX Spark（121 GiB 可用统一内存）上，进程常驻权重必须 `<= 104 GiB`，峰值 RSS（含 KV Cache、激活与 CUDA Graph）必须留出至少 `6 GiB` 系统安全余量（防止 Linux OOM / 统一内存换页雪崩）。
- **GB10 零拷贝内存分配**：大模型权重严禁在 CPU 堆与 GPU 显存各存一份双倍拷贝；必须使用 `mmap` + `cudaHostRegister` / 统一内存零拷贝或流式直接加载至 GPU 驻留页。
- **Engram 严禁常驻 RAM**：189.12 GiB 的 Engram n-gram 查表必须常驻 NVMe SSD（通过 `mmap` / `pread` + 固定上限 LRU 热点缓存），严禁全量载入统一内存。
- **数学对齐官方 1214**：所有核心算子（RMSNorm `eps=1e-20`、Single-Pass mHC 20-iter Sinkhorn、CSA2 压缩与 2 级 Indexer、RoPE + Inverse RoPE、SwiGLU `limit=10.0`、`sqrtsoftplus` 路由 + 无偏权重归一化、FP4 E2M1 + UE8M0/E4M3 缩放）必须与 `deepseek-ai/DeepSeek-V4.1-Flash-1214` 官方参考实现数值对齐。
- **双拓扑兼容**：引擎与权重格式（`.spkw` v1）必须同时原生支持 `world_size=2`（EXL3/QTIP EAQ ~2.85 bpw）与 `world_size=3`（官方原版 MXFP4 + MXFP8，EP=3）。
- **智力守护红线**：量化与去审查管线必须输出量化/正交化前后的 KL 散度与困惑度校验报告；去审查 Overlay（`.spko`）加载后前向推理不得引入额外算子或吞吐退化。
- **生产环境安全**：未经用户明确确认，严禁停止 `node1`/`node0` 上现有运行中的服务，严禁自动触发数百 GiB 模型下载。
- **Wing & SkillHub 治理**：所有文档变更必须通过 `wing check --strict`；外部 Skill 仅声明在 `skills.json`，绝不把外部 Skill 目录提交进 Git。

## 软限制（可权衡）

- 首版（V1）优先纯文本极致吞吐与智力（含 DSpark 投机解码与 CSA2 长上下文），32 层 Vision 编码器可按里程碑在后续迭代补全。
- RDMA 通信层在无 CX7 或单机单测场景下可自动降级为 TCP Loopback/Socket，便于本地开发与 CI 回归。
