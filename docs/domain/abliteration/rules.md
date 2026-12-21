---
title: abliteration 业务规则
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - tools/abliterate/**
  - tools/tests/**
---

# abliteration 业务规则

## 术语

- **`.spko` v1**：轻量化可插拔正交化 Overlay 容器（仅含被修改的密集投影 tensor）。
- **Norm-Preserving Biprojection**：在去除多方向拒绝概念锥分量并双向正交剔除无害主方向重叠后，严格保持残差流空间每列 L2 范数（`||W_{:,j}||_2`）不变的投影方法。

## 硬限制（不可违反）

- **严禁触碰路由 MoE 专家与 MTP**：去审查管线只允许修改 `layers.{L}.attn.wo_b`（及显式启用时的 `shared_experts.w2`），严禁修改 543.58B 路由专家和 `mtp.*` 权重。
- **列范数守恒（残差流空间）**：正交化后的每个矩阵列向量 L2 范数相对误差必须 `< 1e-4`，在保持精确正交性的同时保护 Single-Pass mHC 残差流尺度稳定性。
- **KL 散度智力闸门**：默认要求在通用推理/代码保留集上的 KL 散度 `<= 0.02`；超过阈值必须自动降低强度系数 `alpha` 或缩小层区间。
- **双拓扑通用性与零推理开销**：产出的 `.spko` v1 必须记录实测 `kl_divergence <= 0.02`，同时兼容 2× Spark（TP=2 自动切分列维）与 3× Spark（TP=3 自动切分列维 / EP=3 全量加载），并在引擎启动阶段原地融合进 GPU 权重 Slab，零额外显存、推理零额外算子。

## 软限制（可权衡）

- 默认候选作用层区间为 `L10..L35`，可通过 `--layer-range` 与 `--alpha-grid` 微调。
