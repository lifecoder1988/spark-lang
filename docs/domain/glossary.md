---
title: 全局标准术语与命名词根表
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/**
  - tools/**
---

# 全局标准术语与命名词根表（L1 Glossary）

本表定义 `spark-lang` 跨模块唯一合法的核心术语及其在 **L3 代码命名规范（[coding-standards.md](../engineering/coding-standards.md)）** 中的标准标识符词根，遵循 [ADR-0001](../adr/0001-repository-conventions.md) 与 [ADR-0006](../adr/0006-three-by-three-ratchet-guardrails.md)。

| 标准术语 | 代码标准词根 | 精确定义 | 禁用混淆写法 |
|---|---|---|---|
| **CED** | `ced`, `layer_id` | Causal Encoder-Decoder（40 层主干：20 层 Encoder + 20 层 Decoder） | `block_no`, `stage_idx` |
| **Single-Pass mHC** | `hc_mult`, `pre_mix`, `post_mix`, `comb_mix` | 4 路并行残差流 Hyper-Connections（20 轮 Sinkhorn 双随机混合） | `residual_streams`, `mix_mat` |
| **CSA2** | `csa2`, `sw_kv`, `comp_kv`, `attn_sink` | 压缩稀疏注意力 2（128 滑窗 + FP4 压缩 KV + 2 级稀疏 Indexer） | `mla_kv`, `window_cache` |
| **DSpark** | `dspark`, `mtp`, `markov_head`, `conf_proj` | 3 层 MTP 投机草稿生成与单遍并行验证引擎（`block_size = 5`） | `spec_draft`, `eagle_head` |
| **Engram** | `engram`, `.spke` | 常驻 NVMe SSD（`O_DIRECT`）的 189.12 GiB 确定性 n-gram 记忆查表 | `ram_table`, `ngram_mem` |
| **Weight / Overlay Container** | `.spkw`, `.spko` | 4096B 页对齐单 Rank 权重文件（`.spkw`）与正交化去审查侧挂包（`.spko`） | `.bin`, `.safetensors`（运行时） |
| **Cluster Topology** | `rank`, `world_size`, `peer`, `rail` | 节点编号 `rank in [0, world_size)`、对端节点 `peer`、物理 CX7 链路 `rail` | `node_id`, `gpu_idx`, `nic_id` |
| **Memory Domain Prefix** | `d_` / `_dev`, `h_` / `_host`, `mapped_` | GPU 设备内存、CPU 主机内存、CPU/GPU 零拷贝映射锁页内存 | 无域标识的裸指针名 `ptr`, `buf1` |
| **Buffer Byte Semantics** | `requested_bytes`, `aligned_capacity_bytes` | 调用方请求的逻辑字节数 vs 向上 256B/4096B 对齐后的物理分配容量 | 在 `cudaMemcpy` 中混用 `.bytes()` |
