# wing-3x3-fortress-guardrails — Design

## Context

`spark-lang` 需要一套既不拖慢算子极限创新、又能长期遏制 4.5 万行 C++20/CUDA13/Python 代码腐化的多层护栏体系。

## Goals / Non-Goals

- **Goals**:
  - 落地 **「3 级空间漏斗（L1 系统&DAG → L2 模块黑盒契约 → L3 代码微观卫生）× 3 道时间闸门（动工前 → 提交/CI → 真机棘轮）」** 正交治理体系。
  - 实现纯标准库 `< 0.5s` 静态门禁（11 项架构 + 代码行数/命名防呆棘轮）、无 GPU 环境下的 C++20 `ASan + UBSan` 常驻单测、以及 GB10 PTX `0-spill` 与 Roofline 账本棘轮。
- **Non-Goals**:
  - 不在本变更内对 2,000 行存量热路径文件做激进大拆，而是通过 `code_metrics_baseline.json` 锁定水位（「新增严格达标，存量只降不升」）。
  - 不改变 `.spkw` / `.spko` / `.spke` 二进制 ABI 或任何推理算子数学行为。

## Decisions

1. **`GpuBuffer` 容量与请求大小显式解耦**：保留 256B 物理对齐以支持 `uint4` 128-bit 向量化访存，同时在 `GpuBuffer` 记录 `requested_bytes_`，提供 `requested_bytes()` 与 `aligned_capacity_bytes()`，并在 `code_style_gate.py` 中静态禁止 `cudaMemcpy*(..., *.bytes(), ...)`。
2. **CMake `SPARK_PURE_CPU_ONLY` 开关**：当 `SPARK_PURE_CPU_ONLY=ON` 时跳过 `enable_language(CUDA)`，直接编译 `spark_base`、`http_codec`、`spark-repack` 与 `test_pure_cpu_base`，使 macOS 开发机和 Tea `homelab-arm64` Runner 无需 GPU 即可执行 C++20 `ASan + UBSan`。
3. **双轨代码容量棘轮**：区分 Host C++20/Python（函数 `<= 80/120` 行、文件 `<= 800` 行）与 CUDA `.cu/.cuh`（核函数 `<= 160` 行、文件 `<= 1,000` 行），存量超标项记录精确基线，严禁净增。

## Hard Constraints（硬限制核对）

| 硬限制 | 来源 | 核对结论 |
|---|---|---|
| 单机常驻权重 `<= 104 GiB`，峰值 RSS `<= 112 GiB` | `docs/engineering/constraints.md` | 合规：治理与纯 CPU 测试不增加运行期显存占用 |
| 严禁全局 `--use_fast_math`；保持 1214 数值对齐与 `plain vs dspark` Bit-Exact | `docs/domain/inference-engine/rules.md` | 合规：Gate 5 与 Gate 3 `gb10_ratchet_gate.py` 双重锁死 |
| 7 层 CMake 静态库单向无环 DAG 与纯 CPU 层零 CUDA 污染 | `docs/adr/0005-layered-architecture-and-hard-gates.md` | 合规：`SPARK_PURE_CPU_ONLY=ON` 在物理编译器层面直接验证零 CUDA 依赖 |
| 全仓代码与文档零私网 IP / 内部主机名硬编码 | `docs/engineering/constraints.md` | 合规：Gate 8 全仓扫描持续生效 |

## Risks / Trade-offs

- **C++ 函数解析准确度 vs 速度**：`code_style_gate.py` 采用零第三方依赖的注释/字符串剥离大括号深度扫描器，在 `< 0.3s` 内完成 4.5 万行扫描，足以在 `pre-commit` 中无感运行。
