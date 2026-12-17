---
title: ADR-0004：无损智力与零速度损耗的 Norm-Preserving wo_b 正交化去审查 Overlay（.spko v1）
status: accepted
date: 2026-12-15
owners:
  - spark-lang
supersedes: []
superseded_by: []
tags:
  - abliteration
  - interpretability
  - overlay
---

# ADR-0004：无损智力与零速度损耗的 Norm-Preserving wo_b 正交化去审查 Overlay（.spko v1）

## 背景

需要对 `DeepSeek-V4.1-Flash-1214` 进行去审查（降低对正常历史、创意写作、客观分析等主题的过度拒绝与审查），同时严格满足「第一优先保护智力、第二优先不损失 Token 速度」，且不能与 2 机 EXL3 量化流程强耦合（避免调一次参数就重做数十小时量化）。

## 决策

采用 **Norm-Preserving Biprojected Refusal-Direction Orthogonalization + KL 散度守护**，生成独立轻量化侧挂文件 **`.spko` v1**：
1. **作用靶点**：仅修改中后层 Attention 输出投影 `layers.{L}.attn.wo_b`（默认候选区间 `L10..L35`，单层 `[5120, 8192]`）及可选 `shared_experts.w2`；**完全不动 543.58B 路由 MoE 专家与 DSpark MTP 权重**（特别保护 `mtp.2.confidence_head.proj` 原生 dtype，防止投机接受率暴跌）。
2. **数学形式（Norm-Preserving Biprojection）**：
   - 对对比提示词对收集目标层残差流激活均值差 $d_l = \mu_l^{\text{refused}} - \mu_l^{\text{benign}}$，并可选做 SVD 取主拒绝方向 $\hat{r}_l$（去除与通用知识/指令遵循主成分重叠的分量：biprojection）。
   - 对输出投影矩阵 $W \in \mathbb{R}^{d_{\text{model}} \times d_{\text{in}}}$ 执行带强度系数 $\alpha_l$ 的投影去除，并按列（残差流空间 $\mathbb{R}^{d_{\text{model}}}$ 中的每个特征向量）保持原始 L2 范数，确保在保持精确正交性 $\hat{r}_l^T W'' = 0$ 的同时防止残差流幅度漂移影响 Single-Pass mHC Sinkhorn 动力学：
     $$W' = W - \alpha_l \hat{r}_l (\hat{r}_l^T W), \quad W''_{:,j} = W'_{:,j} \cdot \frac{\|W_{:,j}\|_2}{\|W'_{:,j}\|_2 + \epsilon}$$
   - 将 $W''$ 重新高精度量化回 MXFP8（`e4m3fn` + `ue8m0` `[32,32]` block scale）。
3. **KL 散度智力守护**：内置自动化参数寻优循环，在保留校准集（代码 + 数学 + 通用推理）上约束 $\mathrm{KL}(P_{\text{base}} \| P_{\text{overlay}}) \le \tau_{\text{KL}}$（默认 `0.02`），同时最大化目标测试集的非过度拒绝率。
4. **`.spko` v1 侧挂加载**：引擎启动时传入 `--overlay ablit_wo_b.spko`，加载器直接以 Overlay 中的 MXFP8 tensor 覆盖内存中的 `wo_b` 权重分片，前向推理**零额外算子、零显存增量、零 tok/s 损耗**；不传该参数即秒切官方原版。

## 不采用的方案

### 方案 A：全参数 LoRA / SFT 微调去审查
需要超大显存与高质量对齐语料，极易破坏 DeepSeek-V4.1 的 RL 推理链与工具调用能力，且与 2.85 bpw 量化难兼容。

### 方案 B：全层无范数保护硬消融（Naive Abliteration）
会破坏 DeepSeek-V4.1 的 4-stream Hyper-Connections（mHC）尺度平衡，导致长上下文重复、逻辑退化与困惑度上升。

## 后果

### 正向影响
- 2× Spark EXL3 与 3× Spark 原版 MXFP4 共用同一 `.spko` 文件。
- 推理速度零损耗，支持原版/去审查版秒级切换与多档强度管理。

### 代价与限制
- 需要保留原始未修改的 FP8 `wo_b` 或从 `.spkw` 读取基线权重进行重新叠加。

### 后续约束
- 严禁修改 MTP / DSpark 置信度头 dtype 或权重；每次产出 `.spko` 必须随附 `ablit_report.json`（含 KL 散度、余弦相似度与受影响 tensor 清单）。

## 关联内容
- Domain docs: `docs/domain/abliteration/`
- OpenSpec changes: `openspec/changes/dsv41-1214-2x-spark-v1/`
- Related ADRs: `ADR-0002`, `ADR-0003`
