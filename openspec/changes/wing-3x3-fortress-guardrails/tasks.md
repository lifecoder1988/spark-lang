# wing-3x3-fortress-guardrails — Tasks

## 1. L1 & L2 Spatial Funnel (Wing Metadata & Module Contracts)

- [x] 1.1 Update `wing.config.yaml` (`hooks: true`, `systems-cuda` `risk_keywords`, `stale_review_days: 90`) and author `ADR-0006` + `docs/domain/glossary.md`
- [x] 1.2 Populate all 7 L2 module black-box contracts (`storage-engram`, `cuda-kernels`, `cluster-rdma`, `inference-engine`, `openai-server`, `quantizer`, `abliteration`) with zero orphan ADRs

## 2. L3 Code Hygiene & Static Gates (Gate 1 & Gate 2)

- [x] 2.1 Author `docs/engineering/coding-standards.md`, add `requested_bytes()` / `aligned_capacity_bytes()` to `GpuBuffer`, and fix `bench_layer.cpp` `cudaMemcpy` byte lengths
- [x] 2.2 Implement `scripts/code_style_gate.py` + `benchmarks/baselines/code_metrics_baseline.json` (dual-track Host/CUDA file & function line ratchet + dangerous API checks)
- [x] 2.3 Upgrade `scripts/arch_gate.py` from 8 to 11 interlocking hard gates (`SPARK_*` runbook sync, L2 `applies_to` & private header encapsulation, L3 ratchet integration)
- [x] 2.4 Configure Agent lifecycle guard (`.claude/settings.json` + `scripts/hooks/agent_guard.py`) and local Git hooks (`.githooks/pre-commit`, `.githooks/pre-push`, `scripts/install_hooks.sh`)
- [x] 2.5 Add `SPARK_PURE_CPU_ONLY` CMake mode + `engine/tests/test_pure_cpu_base.cpp` and upgrade `.gitea/workflows/ci.yaml` to Fail-Closed + C++20 `ASan/UBSan`

## 3. Gate 3 Silicon Ratchet & End-to-End Verification

- [x] 3.1 Implement `benchmarks/baselines/gb10_roofline.json` and `scripts/gb10_ratchet_gate.py` (PTX `0-spill` verifier + GB10 Roofline regression gate)
- [x] 3.2 Run local macOS `ASan + UBSan` pure-CPU CTest, GB10 `ptxas 0-spill` + full GPU CTest, `pytest`, `arch_gate.py`, `wing sync`, and `wing check --strict` (`0 Errors, 0 Warnings`)
