---
title: abliteration 保范数多方向概念锥去审查模块
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - tools/abliterate/**
  - tools/tests/**
---

# abliteration 保范数多方向概念锥去审查模块（L2 黑盒契约）

## 唯一对外公共接口

- Python CLI 入口：`python3 -m tools.abliterate.cli` → 产出可插拔侧挂容器 `.spko` v1 与 `ablit_report.json`

## 职责

- 通过流式对照提示词激活提取多方向拒绝概念锥（Top-K SVD），执行无害子空间双向正交剔除与残差流列 L2 范数守恒投影（Norm-Preserving Biprojection），并在保留校准集 `KL <= 0.02` 门控下生成跨 2×/3× 拓扑通用的 `.spko` v1 Overlay。

## 非职责（明确不做什么）

- **严禁导入** `tools.quantizer*`（共享 `.spko`/`.spkw` 容器 I/O 统一通过 `tools/common/spkw_io.py`，由 Gate 6 强制锁死）。
- **严禁修改** 543.58B 路由 MoE 专家或任何 `mtp.*`（尤指 `confidence_head`）权重。

## 核心对象与生命周期

| 对象 | 生命周期与不变量 |
|---|---|
| `ConceptConeOrthogonalizer` | 计算双向正交拒绝子空间并重归一化 `wo_b` 列 L2 范数（相对误差 `< 1e-4`），重编码为 MXFP8 `[32,32]` 块缩放格式。 |
| `OverlayBuilder` | 强制校验实测有限 `kl_divergence <= 0.02` 后写出带 CRC-32 的 `.spko` v1，拒绝未验证或超标参数落盘。 |

## 上游依赖与下游影响

- **上游依赖**：`tools/common/spkw_io.py`。
- **下游影响**：产出的 `.spko` 由 `storage-engram` `WeightStore` 在启动期原地覆写融合进 GPU Slab，实现零推理开销与秒级插拔。

## 关键规则入口与关联 ADR

- [业务规则](./rules.md)
- [ADR-0004：无损智力与零速度损耗的 Norm-Preserving wo_b 正交化去审查 Overlay](../../adr/0004-norm-preserving-abliteration-overlay.md)
- [ADR-0005：分层依赖架构与自动化硬门禁](../../adr/0005-layered-architecture-and-hard-gates.md)
- [ADR-0006：3×3 正交棘轮护栏治理体系](../../adr/0006-three-by-three-ratchet-guardrails.md)
