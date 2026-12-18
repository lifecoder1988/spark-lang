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
- **架构与依赖硬门禁（`scripts/arch_gate.py`，见 ADR-0005）**：所有提交必须通过 7 项可执行硬门禁，任何违背均由 CI 与构建脚本直接阻断：
  1. **C++ 分层无环 DAG**：`base` → `{storage, kernels_elem}` → `{comm, kernels}` → `model` → `server` → `app`，严禁跨层逆向 include 或同层循环；
  2. **纯 CPU 模块零 CUDA 污染**：`spark_base`（`config`、`runtime_config`、`engram`、`tokenizer`、`tool_parser`、`constrained_decoder`、`http_codec` 等）与独立工具 `tools/quantizer/repack_ep_to_tp.cpp` 严禁直接或传递引入 `<cuda_runtime.h>` / `<cuda_bf16.h>` / `<cuda_fp16.h>` / `spark/memory.hpp`；
  3. **唯一环境变量入口**：全引擎 `std::getenv` 只能出现在 `engine/src/runtime_config.cpp`，并通过 `RuntimeConfig::cluster_consistency_hash()` 在多机启动前强校验；
  4. **单源二进制契约与 C-ABI**：`.spkw/.spko/.spke` 布局唯一真源为 `spark/spkw_abi.hpp`，EXL3 CUDA 量化器 C-ABI 唯一真源为 `spark/exl3_quant_capi.h`，严禁手工拷贝结构定义或散落 `extern "C"` 声明；
  5. **严禁全局 `--use_fast_math`**：保留 IEEE-754 精确 `rsqrtf`/`expf`/双随机 Sinkhorn 精度；
  6. **Python 工具域隔离**：`tools/abliterate` 与 `tools/quantizer` 平级隔离（共享容器读写收敛在 `tools/common/spkw_io.py`），严禁运行时 `sys.path.insert` 污染全局模块空间；
  7. **CMake 7 层静态库边界**：禁止把引擎重新合并为单体 `spark_core`，并禁止在 `engine/CMakeLists.txt` 跨目录编译 `../tools/`。
- **公开仓库脱敏红线**：向公开分支同步前必须校验不含内网 IP、内网主机名与私有域名。

## 软限制（可权衡）

- 首版（V1）优先纯文本极致吞吐与智力（含 DSpark 投机解码与 CSA2 长上下文），32 层 Vision 编码器可按里程碑在后续迭代补全。
- RDMA 通信层在无 CX7 或单机单测场景下可自动降级为 TCP Loopback/Socket，便于本地开发与 CI 回归。
