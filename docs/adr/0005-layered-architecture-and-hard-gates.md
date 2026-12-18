---
title: ADR-0005：分层依赖架构、GB10 多机工程经验沉淀与自动化硬门禁
status: accepted
date: 2026-12-18
owners:
  - spark-lang
supersedes: []
superseded_by: []
tags:
  - architecture
  - hard-gates
  - cmake
  - dgxs-gb10
  - rdma
---

# ADR-0005：分层依赖架构、GB10 多机工程经验沉淀与自动化硬门禁

## 背景

在完成 DeepSeek-V4.1-Flash-1214 的 2× DGX Spark（EXL3/QTIP EAQ）与 3× DGX Spark（Native 无损 MXFP4 TP=3，实测 50.3 tok/s）双拓扑推理引擎、32K LOC 深度代码审查（3 批安全/数值/稳定性修复）以及全仓静态依赖审查后，我们暴露并解决了以下典型演进债：

1. **隐式模块循环依赖**：`comm ↔ runtime_config ↔ kernels` 存在逻辑闭环（`runtime_config.cpp` 反向依赖 `comm`，`rdma_comm.cpp` 引入整份 664 行 `kernels.cuh`，而 `pdl.cuh` 又依赖 `runtime_config.hpp`），仅因单体 `spark_core` 掩盖了链接期错误。
2. **契约复制与 CUDA 依赖污染**：`spkw_format.hpp` 混放纯 POD 二进制头与 CUDA `WeightStore`，迫使纯 CPU 工具 `repack_ep_to_tp.cpp` 手工复制 struct，且 `engram.cpp` 被迫拉入 `<cuda_runtime.h>`；`Tokenizer` 混在 `server.hpp` 中导致纯文本模块传递拉入 `model.hpp` 与 CUDA；`exl3_cuda_quant.cu` 与 `comm` 工厂函数缺少共享声明头，靠手写 `extern` 隐式链接。
3. **Python 域边界越界**：平级领域 `tools/abliterate` 直接依赖 `tools/quantizer/spkw_io.py`，且外部 HF 模型加载永久污染全局 `sys.path`。
4. **单机内存与系统级坑点**：GB10 128 GB 统一内存上，Linux page cache、第三方常驻 GPU 服务、`.spke` O_DIRECT 尾页对齐、CUDA Graph 捕获期内存变更、HTTP/SSE 走私与分片边界、JSON Schema `$ref` 递归爆栈等，必须由工程门禁而非人工记忆守住。

## 决策

### 一、确立 7 层严格单向 DAG（由 CMake 静态库链接器永久锁死）

废弃单体 `spark_core`，在 `engine/CMakeLists.txt` 拆分为 7 个单向静态库，各可执行文件与测试仅链接最小依赖层：

```text
Layer 0 (零 CUDA 纯头文件 ABI):
  spkw_abi.hpp  config.hpp  log.hpp  json_lite.hpp  exl3_codebook.cuh  exl3_quant_capi.h
        │
Layer 1 — spark_base (纯 CPU，编译期不包含 CUDA 头文件):
  config  runtime_config  engram  radix_cache  tokenizer  tool_parser  constrained_decoder
        │
Layer 2 — 基础设施层 (横向零循环):
  spark_storage (WeightStore)
  spark_kernels_elem (launch_add_{bf16,f32}_inplace，零 spkw/runtime_config 依赖)
  spark_comm (RoCE v2 RDMA / TCP + verify_cluster_consistency，PRIVATE ibverbs)
  spark_kernels (Norm/RoPE/mHC/GEMV/TC-GEMM/MoE/CSA2/Vision，共享 device_primitives.cuh)
        │
Layer 3 — spark_model:
  vision_encoder (PRIVATE ZLIB)  +  DeepSeekV41Model (init/layers/dspark/generate/batch)
        │
Layer 4 — spark_server:
  http_codec  +  cluster_control (CtrlHeader + worker loop)  +  http_server (OpenAIServer)
```

Python `tools/` 侧同步确立 `tools/common/`（共享 `.spkw/.spko/.spke` I/O，与 `spkw_abi.hpp` 字节级对齐），`tools/quantizer/` 与 `tools/abliterate/` 平级互不依赖。

### 二、沉淀 8 条核心架构工程经验（GB10 + 多机推理实战）

1. **统一内存即显存，零双倍拷贝 + 主动驱逐 Page Cache**：
   - GB10 121.7 GiB 可用统一内存中，权重采用单块 `cudaMalloc` 统一内存 Slab + `pread` 顺序载入并立即调用 `POSIX_FADV_DONTNEED` 驱逐 Page Cache（纯 CPU 模式走只读 `mmap`）；`.spko` 强制校验 `KL <= 0.02` 并在现有 GPU Slab 原地覆写融合后立即 `munmap` + `POSIX_FADV_DONTNEED`。
   - 离线打包 286 GiB Native TP=3 权重与运行时读 190 GiB Engram `.spke` 均需周期性 `POSIX_FADV_DONTNEED`，防止 Linux page cache 挤爆统一内存。
   - **真机实测基准（3× DGX Spark Native MXFP4 TP=3）**：每节点常驻 `100.29 GiB`，峰值 `109.20 / 121.69 GiB`（余量 `12.48 GiB`），DSpark 实测 **44–50.3 tok/s**（`plain-M1` 23.7 tok/s）。
2. **3 机无交换机三角 RoCE v2 必须按子网 GID 自动配对**：
   - 3× Spark 两两直连构成 `.200` / `.202` / `.204` 三个独立子网；`setup_peer_rails()` 必须通过 IPv4-mapped GID 前三段子网精确匹配对端物理口，而非按 HCA 枚举下标硬配对。
   - 控制面（`broadcast_ctrl_bytes_host`）与数据面（预注册 MR + RDMA Write/Imm）必须彻底分离：控制面走 OS `poll()` 零 CPU 空转，数据面保微秒级延迟。
3. **TP 优于 EP 的 Decode 负载均衡（尤其 `N=3` 无损 MXFP4）**：
   - 路由 MoE 切分采用 `moe_tp=true`（`w1/w3` 行切 `2304 → 768`，`w2` 列切 32-aligned `2304 → 768`），3 个节点在任意 token 路由下计算量 100% 均衡，消除 EP 负载倾斜，且 0 二次量化损失。
4. **绝不开启全局 `--use_fast_math`，关键路径保 FP64/FP32 精度**：
   - YaRN RoPE 频率表必须在 FP64 预计算再转 FP32；RMSNorm 累加 FP32 且 `eps=1e-20`；CSA2 `attn_sink` 必须与 `m_max` 联合归约防指数溢出；MTP `confidence_head` 必须按源 BF16/FP16 精确解包，否则 DSpark 接受率断崖下跌。
5. **CUDA Graph 捕获期绝对禁止隐式分配与句柄漂移**：
   - 任何缓冲扩容、序列状态切换、配置变更前必须先 `invalidate_decode_graphs()`；CUDA Graph 捕获流内严禁 `cudaMalloc`/`cudaFree` 或 host 同步。
6. **NVMe `O_DIRECT` 必须带对齐与降级守卫**：
   - `.spke` 若文件尾未按 4096B 对齐，Linux `O_DIRECT` 读尾页必返 `EINVAL`；打开时必须探测 `st_size % 4096`，不对齐时显式告警并安全降级为带 `POSIX_FADV_DONTNEED` 的 buffered `pread`。
7. **Serving 层按公网安全标准设防**：
   - HTTP/1.1 必须拒绝 `Content-Length` 与 `Transfer-Encoding` 并存（防走私）、限制单连接体量与并发队列上限、校验 Bearer 鉴权（常量时间比对）。
   - BPE Tokenizer 必须区分 `allow_special=false`（用户文本绝不可伪造 `<｜end▁of▁sentence｜>` 等控制 token）并维护流式 UTF-8 carry 缓冲防多字节字符撕裂。
   - JSON Schema 受限解码器必须对 `$ref` 做 memo 化且不叠加嵌套深度，同时对 PDA 活跃状态数设硬上限防恶意 Schema DoS。
8. **配置集中化 + 跨机一致性哈希**：
   - 全引擎所有 `SPARK_*` 环境变量只允许在 `runtime_config.cpp` 解析并校验合法范围；多机启动时通过 `verify_cluster_consistency(*comm, rcfg.cluster_consistency_hash())` 强制 fast-fail，彻底杜绝节点间隐式参数漂移。

### 三、确立 8 道自动化架构与脱敏硬门禁（`scripts/arch_gate.py` + CI + `wing check --strict`）

所有硬门禁不再停留在口头规范，由 `scripts/arch_gate.py`（纯 Python 标准库，< 100ms）与 CI 自动拦截：

| 门禁编号 | 检查项 | 拦截条件 | 执行位置 |
|---|---|---|---|
| **Gate 1** | C++ 模块分层 DAG 零循环 | 出现任何跨模块环、未分类源文件或违反允许边矩阵的 `#include`（含 `"..."` 与 `<spark/...>`） | `scripts/arch_gate.py` + CMake 链接器 |
| **Gate 2** | 纯 CPU 层零 CUDA 污染 | `spark_base`（含传递头文件闭包）或 `repack_ep_to_tp.cpp` 引入 `<cuda*>` / `*.cuh` / `memory.hpp` / `spkw_format.hpp` / `model.hpp` / `server.hpp` | `scripts/arch_gate.py` + CMake 头文件隔离 |
| **Gate 3** | 环境变量单一入口 | `engine/src/runtime_config.cpp` 之外出现 `getenv()` / `std::getenv()` | `scripts/arch_gate.py` |
| **Gate 4** | 二进制 ABI & C-ABI 单一真源 | 在 `spkw_abi.hpp` 外复制 `Spkw*/Spko*/Spke*` struct、C++/Python 字段类型或 `TensorDType`/`ParallelMode` 枚举值漂移、或在 `exl3_quant_capi.h` 外手写 `extern "C" spark_exl3_quantize_*` | `scripts/arch_gate.py` |
| **Gate 5** | 禁全局 `--use_fast_math` / FTZ | `CMakeLists.txt` / `CMakePresets.json` / `scripts/*.sh` 出现 `--use_fast_math` / `-ffast-math` / `-Ofast` / `--ftz=true` | `scripts/arch_gate.py` |
| **Gate 6** | Python 工具域边界隔离 | `tools/abliterate/` 导入 `tools.quantizer*`，或生产脚本 AST 出现未包裹 `try...finally` 清理的 `sys.path.insert/append` | `scripts/arch_gate.py` |
| **Gate 7** | CMake 7 层静态库锁死 | 重新引入单体 `spark_core`、缺失任一分层库、或将 `IBVERBS`/`ZLIB` 泄露为 `PUBLIC`/`INTERFACE` | `scripts/arch_gate.py` |
| **Gate 8** | 公开仓库脱敏门禁 | 全仓代码、脚本、Web 前端与文档出现内网私网 IP（`192.168.x.x`）或内部机器名 | `scripts/arch_gate.py` |
| **Gate 9** | 文档与 Skill 治理 | `wing check --strict` 出现任意 Error 或 Warning | CI & 本地提交前 |
| **Gate 10** | 真机硬件数值与回归 | `ctest` 全通过（算子、ABI/Engram、E2E、Viterbi、HTTP/Tokenizer、Tools/Schema/Vision）+ `pytest` + `ruff` | CI & `build_and_test_spark.sh` |

## 不采用的方案

### 方案 A：仅靠代码评审人工约束，保留单体 `spark_core`

- **不采用原因**：单体库无法在链接期阻止逆向依赖，随着迭代必然再次退化为隐式循环；人工评审漏检率高，且每次修改上层头文件会连带重编译无关目标。

### 方案 B：一步到位拆散 `DeepSeekV41Model` 内部所有字段

- **不采用原因**：`DeepSeekV41Model` 的 5 个 `.cpp` 共享大量热路径 GPU 指针与 CUDA Graph 捕获状态，在刚完成 3 批大修后同时大拆私有字段风险过高；先用 7 层静态库与 `arch_gate.py` 锁死模块外部边界，后续再按 `KVCachePool` / `DecodeGraphCache` / `DSparkEngine` 演进式内聚拆分。

## 后果

### 正向影响

- 分层边界由 **CMake 链接器 + `scripts/arch_gate.py` + CI** 三重自动锁死，零回归风险。
- 纯 CPU 测试与独立工具（`spark-repack`、`test_spkw_engram`、`spark-rdma-bench`）不再传递依赖上层模型/HTTP/ZLIB/IBVERBS。
- 2× EXL3 与 3× Native TP=3 共享同一套二进制 ABI、RDMA 控制面与回归门禁。

### 代价与限制

- 新增头文件或跨模块调用时必须遵守分层边矩阵；若确有新模块引入，需同步更新 `scripts/arch_gate.py` 与本 ADR。

### 后续约束

- 每次合入 `main` 前必须通过 `python3 scripts/arch_gate.py`、`wing check --strict` 及目标硬件 `ctest`。
- 下一阶段架构演进聚焦于 `DeepSeekV41Model` 内部子组件化（`KVCachePool` / `DecodeGraphCache` / `DSparkEngine`）与 3 机 4-rail 双轨 RDMA 扩展（将 `MAX_RDMA_RAILS` 从 2 扩展至 4，实现 3 机每边 400GbE 双轨并发）。

## 关联内容

- Domain docs: `docs/domain/inference-engine/rules.md`, `docs/domain/cluster-rdma/rules.md`, `docs/engineering/constraints.md`
- OpenSpec changes: `openspec/changes/archive/`
- Related ADRs: `docs/adr/0002-dual-topology-gb10-engine.md`, `docs/adr/0003-exl3-qtip-eaq-quantization.md`, `docs/adr/0004-norm-preserving-abliteration-overlay.md`
- Related scripts/CI: `scripts/arch_gate.py`, `.gitea/workflows/ci.yaml`
