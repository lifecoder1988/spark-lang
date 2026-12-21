---
title: L3 代码微观卫生与防呆规范
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/**
  - tools/**
  - scripts/**
---

# L3 代码微观卫生与防呆规范（Coding Standards）

本规范定义 `spark-lang` 在 **3×3 正交护栏体系（[ADR-0006](../adr/0006-three-by-three-ratchet-guardrails.md)）** 中的 L3 代码微观契约。**所有机械可判规则统一由 `scripts/code_style_gate.py`、`ruff` 与编译器标志自动执法，不依赖人工记忆。**

## 一、双轨容量上限与存量棘轮（Ratchet）

区分「Host C++20 / Python 编排逻辑」与「CUDA 寄存器展开算子核」，防止一刀切损害算子性能，同时严控大泥球化：

| 代码类别 | 单函数行数上限（新增） | 单文件行数上限（新增） | 参数与复杂度指导 |
|---|---:|---:|---|
| **Host C++20** (`engine/src/{model,server,comm,engram}/**`, `*.cpp`) | 推荐 `<= 80` 行（硬阻断 `120` 行） | `<= 800` 行 | 参数超过 `8` 个应封装为 `Config` / `Desc` / `Params` 结构体 |
| **CUDA 算子层** (`engine/src/kernels/*.cu`, `*.cuh`) | `__global__` 核 `<= 180` 行；`__device__` 原语 `<= 60` 行 | `<= 1,000` 行 | 热路径强制通过 `-Xptxas=-v` **`0 bytes spill`** 校验 |
| **Python 工具链** (`tools/{common,quantizer,abliterate}/**/*.py`) | 推荐 `<= 80` 行（硬阻断 `120` 行） | `<= 800` 行 | 强制通过 `ruff check` |

- **存量单向棘轮（`benchmarks/baselines/code_metrics_baseline.json`）**：
  - **新增文件与新增函数**：100% 按上表硬阻断，超 1 行均拒绝提交。
  - **历史超标存量**：锁定当前行数为最高水位，**只许变短、严禁净增**；重构瘦身后运行 `python3 scripts/code_style_gate.py --tighten` 自动下调基线，永不反弹。

## 二、零歧义命名防呆法则（Zero-Ambiguity Naming）

业务词根必须对齐 [全局标准术语表](../domain/glossary.md)：

1. **内存域显式标注（防 Host/Device 指针混传）**：
   - GPU 设备指针/缓冲：`d_<name>` 或 `<name>_dev`（如 `d_topk_idx`, `pos_dev_`）。
   - CPU 主机缓冲/向量：`h_<name>` 或 `<name>_host`（如 `h_descs`, `step_host_`）。
   - CPU/GPU 零拷贝映射锁页内存：`mapped_<name>` 或明确配对 `*_host` / `*_dev`。
2. **字节与单位显式入名（消灭 `.bytes()` 对齐越界）**：
   - `GpuBuffer` 向上 256B 对齐以支持 128-bit 向量化加载；必须区分 **`requested_bytes()`**（逻辑请求字节数）与 **`aligned_capacity_bytes()`**（物理对齐容量）。
   - **硬禁令**：严禁在 `cudaMemcpy` / `cudaMemcpyAsync` 的拷贝长度参数中直接传入 `.bytes()` 或 `.aligned_capacity_bytes()`（防止越界读写未按 256B 对齐的 `std::vector` 堆内存；由 `code_style_gate.py` 静态拦截）。
   - 物理量与维度变量显式带单位或语义：`timeout_ms`、`stage_bytes`、`dual_kb`、`n_tokens`、`n_local_experts`、`k_blocks`。
3. **标识符大小写约定**：
   - 类型 / `struct` / `class` / `enum class`：`PascalCase`（如 `ScratchArena`, `PeerRailQp`）。
   - 函数 / 方法 / 局部变量：`snake_case`；类私有数据成员：`trailing_underscore_`。
   - 编译期常量：`kPascalCase`（如 `kHcSplitK`）或全大写 `UPPER_SNAKE`（如 `RDMA_STAGE_BYTES`）。
   - CUDA 算子约定：Host 侧启动函数统一 `launch_<module>_<action>(...)`，Device 侧核函数统一 `<module>_<variant>_kernel(...)`。

## 三、资源与异常安全

- **RAII 优先**：主机文件描述符（`UniqueFd`）、mmap 映射、CUDA 内存（`GpuBuffer`）均须通过 RAII 或明确 `cleanup()` 预遍历管理，严禁裸 `new`/`malloc` 跨异常边界泄漏。
- **Fail-Closed 校验**：所有外部输入（HTTP 头、JSON、`.spkw/.spko/.spke` 文件头、RDMA `imm_data` 长度、`SPARK_*` 环境变量）在边界处立即做强类型与范围校验，非法输入立即拒绝。
