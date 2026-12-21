# wing-3x3-fortress-guardrails

## Why

`spark-lang` 代码量已突破 4.5 万行，涵盖 C++20、CUDA 13 (`sm_121a`) 内核、双轨/三角 ConnectX-7 RoCE v2 RDMA、离线 EXL3/QTIP 量化与去审查工具。当前治理体系存在以下缺口：
1. `wing.config.yaml` 未开启 Git Hooks，高风险词仍为 Web 模板词，4 篇历史 ADR 处于 `orphan` 状态，`docs/domain/*/README.md` 与 `glossary.md` 为空占位符；
2. `inference-engine` 单域统管 3.5 万行代码，缺少按子系统（存储、算子、模型运行时、HTTP 接入）隔离的 L2 黑盒模块契约；
3. 缺少 L3 微观代码卫生门禁（Host/CUDA 双轨函数与文件行数棘轮、`GpuBuffer` 对齐容量 vs 请求字节命名防呆）；
4. Tea CI 在缺少 `wing` 时静默跳过（Fail-Open），且未利用纯 CPU 层隔离优势在无 GPU Runner 上执行 C++20 `ASan + UBSan`；
5. 缺少编译期 PTX `0 bytes spill` 与 GB10 冷 DRAM Roofline 性能防退化账本。

## What Changes

1. **L1 系统与拓扑层加固**：更新 `wing.config.yaml`（开启 `hooks: true`、注入 `systems-cuda` 高风险词、收紧评审周期至 90 天），新增 [ADR-0006](../../../docs/adr/0006-three-by-three-ratchet-guardrails.md)，填充 `docs/domain/glossary.md`，消除全部孤立 ADR。
2. **L2 7 大模块黑盒契约全覆盖**：细化并补齐 `storage-engram`、`cuda-kernels`、`cluster-rdma`、`inference-engine`、`openai-server`、`quantizer`、`abliteration` 7 个领域的 `README.md`、`rules.md` 与局部 `AGENTS.md`，全部通过 `applies_to` 绑定源码目录。
3. **L3 代码微观规范与防呆 API**：新增 `docs/engineering/coding-standards.md`、在 `GpuBuffer` 中显式拆分 `requested_bytes()` 与 `aligned_capacity_bytes()`（修复 `bench_layer.cpp` 6 处对齐越界隐患），并实现 `scripts/code_style_gate.py` + `benchmarks/baselines/code_metrics_baseline.json` 存量瘦身棘轮。
4. **Gate 1 & Gate 2 自动化执法闭环**：将 `scripts/arch_gate.py` 扩展至 11 项硬门禁；新增 `.claude/settings.json` Agent 护栏 Hook（`scripts/hooks/agent_guard.py`）与 `.githooks/{pre-commit,pre-push}`；在 `engine/CMakeLists.txt` 新增 `SPARK_PURE_CPU_ONLY` 模式与 `test_pure_cpu_base`，升级 `.gitea/workflows/ci.yaml` 为 Fail-Closed + C++20 `ASan/UBSan` 常驻校验。
5. **Gate 3 GB10 真机算力棘轮**：新增 `benchmarks/baselines/gb10_roofline.json` 与 `scripts/gb10_ratchet_gate.py`（PTX `0-spill` 扫描 + 冷 DRAM Roofline 退化拦截）。

## Impact

- Affected domains: `storage-engram`, `cuda-kernels`, `cluster-rdma`, `inference-engine`, `openai-server`, `quantizer`, `abliteration`
- Affected specs: `openspec/specs/engine-core.md`
- Affected code: `wing.config.yaml`, `.claude/settings.json`, `.githooks/*`, `.gitea/workflows/ci.yaml`, `docs/**`, `engine/CMakeLists.txt`, `engine/include/spark/memory.hpp`, `engine/src/bench_layer.cpp`, `engine/tests/test_pure_cpu_base.cpp`, `scripts/{arch_gate.py,code_style_gate.py,gb10_ratchet_gate.py,install_hooks.sh,hooks/agent_guard.py}`, `benchmarks/baselines/*.json`
