# Proposal: SOTA Engine (vLLM/SGLang/FlashMLA/ExLlamaV3) & 2025–2026 Paper Adoption (Wave 1+)

## Why

To make `spark-lang` stay at the frontier of **intelligence**, **token throughput**, and **2×/3× DGX Spark (`sm_121a`) hardware efficiency** over the long term, we must systematically absorb proven innovations from open-source serving engines (vLLM, SGLang, FlashMLA, DeepGEMM, ExLlamaV3) and recent 2025–2026 papers (QTIP/LDLQ, Blackwell SM12x block-scaled MMA, Programmatic Dependent Launch, Concept Cones multi-directional abliteration, RadixAttention, adaptive MTP).

## What Changes

1. **Living Research Radar** (`docs/architecture/sota-research-roadmap.md`) + SOP integration in `.claude/skills/spark-lang-dev/SKILL.md`.
2. **Wave 1 (Immediate High-ROI Implementations)**:
   - **S7 (ICML 2025 Concept Cones)**: Upgrade `tools/abliterate/orthogonalize.py` from rank-1 refusal direction to multi-direction Concept Cone (Top-$k$ SVD refusal basis orthogonalized against harmless prompt subspace + column-L2 norm preservation + KL guard).
   - **S1 (QTIP / ExLlamaV3 LDLQ)**: Add exact Block-LDL (`L D L^T`) Hessian cross-column error propagation (`LDLQ`) to `tools/quantizer/trellis.py` and `engine/src/quantizer/exl3_cuda_quant.cu` so calibration Hessians $H = X^T X / N + \lambda I$ drastically reduce downstream layer output distortion at identical 2.85 bpw and zero decode cost.
   - **S3 (vLLM/SGLang Blackwell PDL)**: Wire native CUDA 13 `sm_121a` Programmatic Dependent Launch (`cudaLaunchAttributeProgrammaticStreamSerialization` + `cudaTriggerProgrammaticLaunchCompletion` + `cudaGridDependencySynchronize`) into decode kernels and verify real GB10 latency impact via `spark-layer-bench`.
3. **Wave 2 & Wave 3 (Tracked Follow-Ups)**:
   - **S2**: Native `sm_121` `mma.sync.aligned.kind::mxf4nvf4.block_scale` & `kind::mxf8f6f4` Tensor Core kernels for Prefill & DSpark multi-token verify.
   - **S4**: Full GPU Radix/Bitonic Top-K Sparse Indexer + zero-host-sync real-model Decode CUDA Graph.
   - **S6**: Dual-stream Shared-Expert/AllReduce overlap + Dual-Rail ConnectX-7 RoCE v2 striping.
   - **S5 / S8**: CSA2 Radix Prefix Cache + Confidence-Adaptive DSpark draft length.

## Impact

- Zero regression on hard constraints (`<= 104 GiB/Spark` resident weights, official 1214 numerical parity `cos >= 0.999`, `KL <= 0.02` abliteration guard).
- Every SOTA adoption is gated by A/B hardware benchmarks on `node-0` (`sm_121a`).
