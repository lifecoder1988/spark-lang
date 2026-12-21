---
title: ADR-0006：3×3 正交棘轮护栏治理体系（空间三漏斗 × 时间三闸门）
status: accepted
date: 2026-12-21
owners:
  - spark-lang
supersedes: []
superseded_by: []
tags:
  - governance
  - wing-cli
  - ratchet
  - hard-gates
  - code-hygiene
---

# ADR-0006：3×3 正交棘轮护栏治理体系（空间三漏斗 × 时间三闸门）

## 背景

随着 `spark-lang` 规模超过 4.5 万行（涵盖 C++20、CUDA 13 `sm_121a` 内核、双轨/三角 ConnectX-7 RoCE v2 RDMA、离线 EXL3/QTIP 量化与 Concept-Cone 去审查），单纯依赖口头规范或扁平的多层静态文档面临三大腐化风险：

1. **注意力稀释**：人与 AI Agent 的上下文窗口有限，文档层级过多会淹没生死红线；
2. **存量文件与函数膨胀**：核心文件向 2,000+ 行演进，若无微观容量上限与零歧义命名防呆（如 `GpuBuffer` 对齐容量与请求字节混用），极易滋生越界或寄存器溢出；
3. **运行态温水煮青蛙**：静态结构合规并不保证 `plain vs dspark` Bit-Exact、PTX 零寄存器溢出或 GB10 冷 DRAM 吞吐不退化，且缺工具即跳过的 CI（Fail-Open）会让护栏形同虚设。

## 决策

确立基于 `Wing CLI` 的 **`3×3` 正交棘轮护栏架构**（`fortress` 堡垒档 / `systems-cuda` 规则包），核心哲学为 **「用确定性的棘轮铁笼驾驭概率性的高速创造；机械规则全面代码化，文档只留设计灵魂」**：

### 一、纵向：3 级空间漏斗（按需渐进投喂上下文）

1. **L1 系统与拓扑级（System & DAG）**：
   - 根 `AGENTS.md`（压控在 `<= 90` 行，仅做导航与生死红线）、`docs/architecture/system-overview.md`、`docs/engineering/constraints.md`、`docs/domain/glossary.md`（标准术语与命名词根）、7 层单向无环模块 DAG（[ADR-0005](./0005-layered-architecture-and-hard-gates.md)）及 `.spkw/.spko/.spke`/RDMA/HTTP 跨版本 ABI。
2. **L2 模块黑盒契约级（Module Contracts）**：
   - 将全仓精确划分为 7 个正交领域模块（`storage-engram`、`cuda-kernels`、`cluster-rdma`、`inference-engine`、`openai-server`、`quantizer`、`abliteration`），每篇 `README.md` + `rules.md` 控制在 `<= 100` 行，强制声明 **唯一公共头文件、核心生命周期、硬限制、非职责**，并通过 `applies_to` 绑定源码路径。
3. **L3 代码微观卫生级（Code Hygiene）**：
   - 建立 `docs/engineering/coding-standards.md` 与 `scripts/code_style_gate.py`：
     - **双轨容量棘轮**：Host C++20/Python 新函数 `<= 80` 行（硬上限 `120` 行）、新文件 `<= 800` 行；CUDA `__global__` 核函数 `<= 160` 行、`__device__` 子原语 `<= 50` 行、新 `.cu` 文件 `<= 1,000` 行；历史超标存量纳入 `benchmarks/baselines/code_metrics_baseline.json`，**只许变短、不许变长**。
     - **零歧义命名与 API 防呆**：设备/主机指针显式带 `d_`/`_dev` 与 `h_`/`_host`；`GpuBuffer` 明确区分 `requested_bytes()` 与 `aligned_capacity_bytes()`，严禁在 `cudaMemcpy*` 中直传 `.bytes()` / `.aligned_capacity_bytes()`。

### 二、横向：3 道时间闸门（一环扣一环自动执法）

1. **Gate 1 — 动工前（Pre-Work）**：跨模块/高危变更走 `wing new-change`；Agent `PreToolUse` Hook（`scripts/hooks/agent_guard.py`）物理拦截手改自动生成索引及误停集群在途服务（ComfyUI/vLLM/IndexTTS）。
2. **Gate 2 — 提交与 CI 时（Commit & Fail-Closed CI）**：
   - 本地 `.githooks/pre-commit` 秒级执行 `scripts/arch_gate.py`（11 项硬门禁，含 L1 DAG、L2 公共头隔离与 `SPARK_*` 文档同步、L3 代码容量棘轮）+ `wing check --strict`；
   - Tea CI 全面改为 **Fail-Closed**（严禁缺工具跳过 `wing check`），并启用 `SPARK_PURE_CPU_ONLY=ON` + `-DSPARK_ENABLE_ASAN=ON` 在无 GPU 的 ARM64 Runner 上每次 push 编译运行纯 CPU C++20 `ASan + UBSan` 单测套件（`test_pure_cpu_base`）。
3. **Gate 3 — 真机准出归档（GB10 Silicon Ratchet）**：
   - `scripts/gb10_ratchet_gate.py` 校验核心 `.cu` 算子 `-Xptxas=-v` **`0 bytes spill`**、`compute-sanitizer` 零错误、`ctest` 全通过、以及相对 `benchmarks/baselines/gb10_roofline.json` 无超阈值性能退化，通过后沉淀回 `openspec/specs/engine-core.md`。

## 不采用的方案

### 方案 A：7~10 层扁平文档规范手册
会导致项目文档与架构文档重复打架、人工记忆负担过重且稀释 AI 上下文窗口；无代码化门禁支撑的文字规范两周内必然腐化。

### 方案 B：对存量 2,000 行大文件执行一刀切停工重构
热路径 CUDA Graph 与 RDMA 状态机一次性全拆风险极高；采用存量水位棘轮（新增零容忍 + 存量单向递减）可在不中断交付的前提下持续消解技术债。

## 后果

### 正向影响

- 每次踩坑（如 SMEM 双缓冲竞态、256B 对齐拷贝越界、1-ULP 舍入漂移）均转化为永久自动化门禁，实现单向反脆弱进化。
- 即使 GPU 节点忙于业务，每次代码推送仍可通过纯 CPU 层 C++20 `ASan/UBSan` 与 11 项静态门禁获得毫秒/秒级安全反馈。

### 代价与限制

- 新增 `SPARK_*` 环境变量、新增源文件或公共头文件时，必须同步注册所属层级与运维文档。

### 后续约束

- 任何对 `code_metrics_baseline.json` 或 `gb10_roofline.json` 的放宽必须附带明确的架构或精度修复理由，禁止静默调高坏账水位。

## 关联内容

- Domain docs: [storage-engram](../domain/storage-engram/README.md), [cuda-kernels](../domain/cuda-kernels/README.md), [cluster-rdma](../domain/cluster-rdma/README.md), [inference-engine](../domain/inference-engine/README.md), [openai-server](../domain/openai-server/README.md), [quantizer](../domain/quantizer/README.md), [abliteration](../domain/abliteration/README.md)
- OpenSpec changes: `openspec/changes/wing-3x3-fortress-guardrails/`
- Related ADRs: [ADR-0001](./0001-repository-conventions.md), [ADR-0005](./0005-layered-architecture-and-hard-gates.md)
- Related APIs: [API Conventions](../api/conventions.md)
