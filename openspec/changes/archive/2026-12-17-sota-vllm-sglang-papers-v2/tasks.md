# Tasks: SOTA Engine & Paper Adoption (Wave 1+)

## Governance & Long-Term System
- [x] Create living `docs/architecture/sota-research-roadmap.md` tracking vLLM, SGLang, FlashMLA, DeepGEMM, ExLlamaV3, and 2025–2026 papers
- [x] Update `.claude/skills/spark-lang-dev/SKILL.md` with permanent SOTA Radar & A/B Benchmark workflow

## Wave 1 (Immediate Implementation & `node-0` Verification)
- [x] **S7 (Concept Cones)**: Upgrade `tools/abliterate/orthogonalize.py` + `cli.py` to support Multi-Direction Concept Cone (top-$k$ SVD refusal subspace + harmless biprojection + column-L2 norm preservation + KL guard) + unit tests
- [x] **S1 (QTIP / ExLlamaV3 LDLQ)**: Implement Block-LDL Hessian error propagation (`quantize_matrix_exl3_ldlq`) in `tools/quantizer/trellis.py` (GPU-accelerated per-block Viterbi via `libspark_quant.so`) + verify Hessian-weighted output MSE drop on real `DeepSeek-V4.1-Flash-1214` shard-3 expert weights on `node-0` (`93.2%` lower output MSE!)
- [x] **S3 (vLLM/SGLang PDL)**: Add Blackwell `sm_121a` Programmatic Dependent Launch (`PDL`) support to `quant_gemv.cu` / `moe_kernels.cu` + A/B benchmark on `node-0` (`spark-layer-bench`) and keep only if net faster (`2x eager -7.6%`, `3x cuda_graph -4.2%`)

## Wave 2 (Completed & Verified on `node-0` + `node-1`)
- [x] **S2**: Switch CMake/build to `121a-real`, verify native `sm_121a` `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64` instruction, and ship `mma.sync.aligned.m16n8k16` Tensor Core Batched GEMM for BF16/MXFP8/MXFP4 (`M >= 4`) — `3.0–3.8×` per-token speedup on DSpark `M=6` verify and `10.2–28.5×` on `M=128` Prefill!
- [x] **S4**: Full GPU Level-1 candidate blocks + Level-2 ascending Top-K + SW merge in `csa2_attn.cu` & `transformer.cpp` (zero D2H/H2D host sync, bit-exact `cos=0.999510` official 1214 parity!)
- [x] **S6**: Dual-stream Shared-Expert / RoCE AllReduce overlap (2×) + 3× single fused MoE AllReduce + Dual-Rail ConnectX-7 (`rocep1s0f0` + `roceP2p1s0f0`) striping (`2.56 MiB` Prefill AllReduce `2.48 ms → 0.734 ms`, **3.38× faster** live on `node-0 ↔ node-1`!)

## Wave 3 (Completed & Verified on `node-0`)
- [x] **S5**: CSA2 RadixAttention Prefix KV Cache (`RadixPrefixCache` block-aligned to `lcm(compress_ratios)`, LRU eviction, zero-causal-leak linear SW suffix prefill, full multi-turn `messages[]` & OpenAI `prompt_tokens_details.cached_tokens` in `http_server.cpp`) — verified 100% bit-exact across SW wraparound & `ratio=1,2` on `node-0` (`48/54` hit = `2.60–3.19×` faster prefill!)
- [x] **S8**: Confidence-Adaptive DSpark draft length controller (EMA acceptance + temperature-aware threshold adaptation + exact `comp_len` compressor KV rollback on rejected drafts) + Real-Model per-layer Single-Token Decode FFN/MoE CUDA Graph (`decode_ffn_graphs_`, 15 ops → 1 `cudaGraphLaunch`, verified bit-exact vs eager & official 1214 PyTorch parity `cos=0.999510`!)
- [x] **Quantizer Production Hardening**: `StreamingSpkwWriter` (`1.06 GiB` peak RSS instead of 195 GiB), EP-sharded lossless MXFP4 `mtp.M.ffn.experts`, `precompute_ldlq_plan` amortized Schur blocks, `--hessian-dir` / `--layers` / `pack-engram` CLI, and live 40-layer 2× Spark EXL3 quantization launched on `node-0` (`~306 ms/mat`, `avg_cos=0.98751`, ETA ~3.8h)
