---
title: 项目级硬限制
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/**
  - tools/**
  - scripts/**
---

# 项目级硬限制

## 一、运行期与硬件硬限制（不可违反）

- **单机显存/统一内存红线**：单台 DGX Spark（121.7 GiB 可用统一内存）上，进程常驻权重必须 `<= 104 GiB`，峰值 RSS（含 KV Cache、激活与 CUDA Graph）必须 `<= 112 GiB`（至少留出 `6 GiB` 系统安全余量，防止 Linux OOM / 统一内存换页雪崩）。
- **GB10 单副本零冗余权重内存分配**：大模型权重严禁在 CPU 堆与 GPU 显存各存一份双倍拷贝；GB10 GPU 模式下采用单块 `cudaMalloc` 统一内存 Slab + `pread` 顺序读入并立即调用 `POSIX_FADV_DONTNEED` 驱逐 Linux Page Cache（纯 CPU 模式走只读 `mmap`）；`.spko` 去审查 Overlay 必须校验 `KL <= 0.02` 并在现有 GPU Slab 容量内原地覆写融合，随后立即 `munmap` + `POSIX_FADV_DONTNEED`，零额外显存占用。
- **Engram 严禁常驻 RAM**：189.12 GiB 的 Engram n-gram 查表必须常驻 NVMe SSD（`O_DIRECT` + 固定上限 Clock/LRU 缓存；文件尾非 4096B 对齐时自动安全降级至带 `POSIX_FADV_DONTNEED` 的 buffered `pread`），严禁全量载入统一内存。
- **数学对齐官方 1214**：严禁开启全局 `--use_fast_math`；所有核心算子（RMSNorm `eps=1e-20`、FP64 预计算 YaRN RoPE & Inverse RoPE、Single-Pass mHC 20-iter Sinkhorn、CSA2 压缩与 `attn_sink` 联合归约、SwiGLU `limit=10.0`、`sqrtsoftplus` 路由 + 无偏归一化、FP4 E2M1 + UE8M0/E4M3、MTP Confidence Head 原始精度解包）必须与 `deepseek-ai/DeepSeek-V4.1-Flash-1214` 数值对齐。
- **双拓扑兼容**：引擎与 `.spkw` v1 格式必须同时原生支持 `world_size=2`（EXL3/QTIP EAQ ~2.85 bpw）与 `world_size=3`（官方原版无损 MXFP4 + MXFP8，支持 TP=3 与 EP=3）。
- **智力守护红线**：量化与去审查管线必须输出 KL 散度与质量校验报告（去审查严格满足 `KL <= 0.02` 且仅修改允许列表张量）；`.spko` 加载融合后前向推理不得引入额外算子或吞吐退化。
- **Serving 安全红线**：HTTP/1.1 严禁接受 `Content-Length` 与 `Transfer-Encoding` 并存请求；用户文本编码默认 `allow_special=false` 防控制 token 注入；JSON Schema 受限解码器必须具备 `$ref` memo 与 PDA 状态上限防护。
- **生产环境安全**：未经用户明确确认，严禁停止目标 DGX Spark 集群节点（`spark<N>`）上现有运行中的用户服务，严禁自动触发数百 GiB 模型下载。

## 二、架构、契约与微观卫生 11 道硬门禁（`python3 scripts/arch_gate.py` + Git Hooks + CI 强制拦断）

以下 11 条架构、模块封装与微观卫生门禁由 [arch_gate.py](../../scripts/arch_gate.py)、`.githooks/pre-commit` 与 Fail-Closed CI 自动检查，任一违规均阻断合入（详见 [ADR-0005](../adr/0005-layered-architecture-and-hard-gates.md) 与 [ADR-0006](../adr/0006-three-by-three-ratchet-guardrails.md)）：

1. **C++ 模块分层 DAG 零循环**：`engine/` 必须严格遵守 7 层单向依赖（`abi`/`base`/`cuda_base`/`radix_cache`/`kernels_elem` → `storage`/`engram`/`comm`/`kernels` → `model` → `cluster_control`/`http_server`），严禁跨模块循环、未分类源文件或逆向 `#include`（同时覆盖 `"..."` 与 `<spark/...>`）。
2. **纯 CPU 层零 CUDA 污染**：`spark_base`（动态解析 `CMakeLists.txt` 及其传递头文件闭包）与 `tools/quantizer/repack_ep_to_tp.cpp` 严禁直接或传递包含 `<cuda*>`、`*.cuh`、`spark/memory.hpp`、`spark/spkw_format.hpp`、`spark/model.hpp` 或 `spark/server.hpp`，且必须在无 GPU 环境常驻通过 `SPARK_PURE_CPU_ONLY` + `ASan/UBSan` 单测。
3. **环境变量单一入口**：`engine/` 全仓所有 `std::getenv()` / `getenv()` 必须集中于 `engine/src/runtime_config.cpp`，并在多机启动与模型特征加载后经 `verify_cluster_consistency` 校验哈希一致。
4. **二进制 ABI & C-ABI 单一真源**：`.spkw`/`.spko`/`.spke` 结构体仅定义于 `engine/include/spark/spkw_abi.hpp`，且字段顺序/类型及 `TensorDType`/`ParallelMode` 枚举值与 `tools/common/spkw_io.py` 逐项一致；`libspark_quant` 的 `extern "C"` 接口仅声明于 `engine/include/spark/exl3_quant_capi.h`。
5. **禁全局 Fast-Math / FTZ**：`engine/CMakeLists.txt`、`CMakePresets.json` 与 `scripts/*.sh` 严禁出现 `--use_fast_math`、`-ffast-math`、`-Ofast`、`--ftz=true`、`--prec-div=false`。
6. **Python 工具域边界隔离**：`tools/abliterate/` 严禁导入 `tools.quantizer*`（共享格式 I/O 统一走 `tools/common/`）；生产脚本由 AST 级校验强制所有 `sys.path.insert/append` 位于带清理的 `try...finally` 内。
7. **CMake 7 层静态库锁死**：严禁回退为单体 `spark_core`；`IBVERBS` 仅对 `spark_comm` `PRIVATE`，`ZLIB` 仅对 `spark_model` `PRIVATE`（禁止 `PUBLIC`/`INTERFACE` 泄露）。
8. **公开仓库脱敏门禁**：全仓代码、脚本、基准 JSON、钩子、CI 与文档严禁硬编码内网私网 IP（`192.168.x.x`）或内部机器主机名（`spark<N>`）。
9. **`RuntimeConfig` 与运维手册双向零漂移**：`engine/src/runtime_config.cpp` 中的每一个 `SPARK_*` 环境变量必须 100% 登记在 [Operations Runbook](../runbooks/README.md) 配置表中，严禁出现未归档隐藏开关或过期幽灵配置项。
10. **L2 模块私有头封装与 100% `applies_to` 契约归属**：`engine/src/<submod>/` 下的私有内部头（如 `device_primitives.cuh`, `gemm_internal.cuh`, `moe_internal.cuh`, `comm_internal.hpp`, `http_codec.hpp`）严禁被 `engine/include/**` 或其他子模块 `#include`；所有生产头文件与源文件必须 100% 被至少一个 `docs/domain/*/rules.md` 的 `applies_to` 覆盖。
11. **L3 代码微观卫生与单调递减技术债棘轮**：由 [code_style_gate.py](../../scripts/code_style_gate.py) 与 [coding-standards.md](./coding-standards.md) 强制拦截 `cudaMemcpy(..., buf.bytes(), ...)` 256B 对齐越界、`new T[...]` 裸数组分配、非 `launch_*`/`release_*` 公共算子命名，以及双轨文件/函数行数上限与存量技术债单调递减棘轮。

## 三、治理硬限制

- **公开仓库脱敏红线**：向公开 GitHub 同步前由 `arch_gate.py` Gate 8 自动拦截任何内网 IP（`192.168.x.x`）、内部主机名（`spark<N>`）与私有域名。

## 软限制（可权衡）

- RDMA 通信层在无 CX7 或单机单测场景下可自动降级为 TCP Loopback/Socket，便于本地开发与 CI 回归。
- 3 机无交换机三角直连当前每对节点启用 1 条 200GbE 轨道（`MAX_RDMA_RAILS=2`），后续可按需扩展至 `MAX_RDMA_RAILS=4` 实现 3 机全双轨 400GbE。
