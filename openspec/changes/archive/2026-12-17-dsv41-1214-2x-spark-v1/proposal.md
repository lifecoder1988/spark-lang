# Proposal: DeepSeek-V4.1-Flash-1214 2×/3× DGX Spark 推理引擎、量化与去审查 V1

## Why

`deepseek-ai/DeepSeek-V4.1-Flash-1214` 骨干权重为 286.13 GiB（另加 189.12 GiB NVMe Engram），官方 Python/TileLang 参考实现面向 8 卡集群，无法直接跑在 2× DGX Spark（242 GiB 统一内存）上，也无法压榨 GB10 (`sm_121a`) 273 GB/s 带宽与 ConnectX-7 RoCE v2 延迟优势。同时需要高智力保留率的 2 机量化管线与零速度损耗的去审查能力。

## What Changes

1. **C++20 / CUDA 13 (`sm_121a`) 原生推理引擎 `spark-infer`（`engine/`）**：
   - 完整实现 DeepSeek-V4.1-Flash-1214 计算图（40 层 CED、Single-Pass mHC Sinkhorn、CSA2 稀疏注意力 + 2 级 Indexer + FP4 KV Cache、384 专家 MoE、NVMe mmap Engram 异步预取、3 层 DSpark 投机解码、OpenAI HTTP/SSE API）。
   - 同时支持 2× Spark（EXL3/QTIP Trellis EAQ ~2.85 bpw, TP=2+EP=2）与 3× Spark（官方原生 MXFP4+MXFP8, EP=3）双拓扑与双权重后端。
   - 原生 `libibverbs` ConnectX-7 RoCE v2 RDMA（附 TCP 开发回退）。
2. **流式量化与打包管线（`tools/quantizer/`）**：
   - 优先交付 2× Spark EXL3/QTIP 8-state Trellis + RHT + LDLQ + EAQ 混合位宽量化器与 `.spkw` v1 打包器（含断点续跑、预算硬校验与质量报告）。
   - 同步内置 3× Spark 原生 MXFP4+MXFP8 零损打包模式与 Engram `.spke` 转换器。
3. **Norm-Preserving 去审查 Overlay 管线（`tools/abliterate/`）**：
   - 对比激活采集、双投影行范数守恒 `wo_b` 正交化、KL 散度智力守护寻优，产出双拓扑通用 `.spko` v1 侧挂文件。

## Impact

- 影响目录：`engine/`, `tools/quantizer/`, `tools/abliterate/`, `tools/tests/`, `scripts/`
- 关联 ADR：`ADR-0002`, `ADR-0003`, `ADR-0004`
