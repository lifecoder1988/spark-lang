# tp3-roofline-prefill-decode

## Why

On 3× DGX Spark (`world_size=3`, `native-3x-tp3` lossless MXFP4 + MXFP8 for `DeepSeek-V4.1-Flash-1214`), real-hardware profiles show clear gaps between current execution and the GB10 (`sm_121a`) LPDDR5X (`252.5–273 GB/s`) + Tensor Core + 4-rail ConnectX-7 RoCE v2 physical roofline:
- **Decode (`M=1` & `DSpark M=6`)**:
  - `moe_routed` at `M=1` achieves `~164 GB/s` (`9.17 ms` for `1.504 GB`) due to 128-thread blocks and unpipelined MXFP4 `w13` loads; `M=2..8` grouped `w13`/`w2` lacks register prefetch and wastes 25% warp lanes on `K=768` (`k_blocks=24` with `STRIDE=16` instead of `STRIDE=8`), preceded by a single-thread `moe_group_slots_kernel`.
  - `M=1` dense `MXFP8` (`wq_a`, `wkv`, `wo_b`, `shared_experts.w1/w3`) and `grouped_wo_a` fall through to legacy non-pipelined 128-thread kernels and skip `Split-K=4` (`M >= 2` only).
  - `mhc` (`3.14 ms` at `M=1` vs `0.62 ms` DRAM floor; `~270 ms` at `M=4096`) re-reads `x` 24× across single-row blocks on decode and re-reads `160–320 MiB` `h_stream` across separate `hc_post` and `hc_pre_rmsnorm` launches on prefill/decode.
  - `dspark_draft` (`5.8–5.9 ms` for `~0.43 GB` MTP + head) executes 3 MTP layers ungraphed with 20+ tiny `cudaMemcpyAsync` calls in the 5-step Markov/Confidence loop.
- **Prefill (`M=512..8192+`) & 3-Node RDMA**:
  - `SPARK_PREFILL_CHUNK` is hard-capped at `4096`, forcing `L=8192` prefill to stream all `96.26 GB` of TP=3 routed MoE weights twice from LPDDR5X (`~800 ms` instead of `~405 ms`).
  - `mxfp4_grouped_tc_w13_swiglu_kernel` / `w2` caps `BM=64` (instead of `BM=80` for large chunks) and `rdma_comm.cpp` performs single-threaded CPU `std::memcpy(hi.send_buf, lo.send_buf, ...)` across all `world_size=3` AllReduces (`6.56 GB` extra host copy per `8K` prefill, plus extra latency on 82 decode AllReduces/step).

## What Changes

1. **Pillar 1 — Roofline TP=3 MXFP4 Decode MoE (`moe_mxfp4.cu`, `moe_internal.cuh`)**:
   - Upgrade `M=1` `w13` and `M=2..16` grouped `w13`/`w2` to 256-thread (8-warp) software-pipelined `moe_ld_cs_u4` register prefetch, warp-parallel slot grouping, and **100%-active-lane `STRIDE=8` (quarter-warp, 32 rows/block)** for `K=768` (`k_blocks=24 = 3 × 8`, zero idle lanes).
2. **Pillar 2 — Roofline `M=1` Dense MXFP8, BF16 Split-K=4 & Grouped `wo_a` (`quant_gemv.cu`, `grouped_wo_a.cu`)**:
   - Enable software-pipelined 256-thread `mxfp8_batched_gemv_kernel<OutT, 1, true>` (`N >= 2048`) and `grouped_wo_a_batched_mxfp8_kernel<1, true>` at `M=1`, extend deterministic BF16 `Split-K=4` (`gate`) to `M=1`, and add fused `shared_experts` `w1+w3+ClampedSwiGLU` (`launch_shared_w13_swiglu`) for single-pass `x_norm` reads.
3. **Pillar 3 — Multi-Row Warp mHC & Fused `hc_post + hc_pre_rmsnorm` (`mhc_kernels.cu`, `norm_rope.cu`, `model_layers.cpp`)**:
   - Replace 1-row/block `hc_mixes_proj_kernel` with a zero-SMEM, zero-barrier software-pipelined `hc_mixes_proj_warp_kernel` + PDL Sinkhorn chain, eliminate global `y8` scratch from `hc_pre_rmsnorm_kernel`, and fuse `hc_post_{bf16,f32}_update` + next-sublayer `hc_pre_rmsnorm` in registers to eliminate 80 kernel launches and `12.8–25.6 GB` of cold `h_stream` DRAM re-reads per prefill.
4. **Pillar 4 — Segmented CUDA-Graphed DSpark MTP Draft & Fused Markov-Confidence-Argmax (`model_dspark.cpp`)**:
   - Capture seeded 3-layer MTP draft (`B=5`, Attention + dual-stream FFN/MoE + LM head) into reusable segmented CUDA Graphs with `SlotSwapGuard` pointer verification, and fuse scalar-id Markov embedding + confidence projection + local shard argmax (`launch_dspark_conf_argmax_f32`) with mapped 16-byte host sync.
5. **Pillar 5 — Large-Chunk (`8192`) TP=3 Prefill & `BK=64` / `BM=96..160` Native MXFP4 TC (`moe_prefill_tc.cu`, `runtime_config.cpp`, `model_init.cpp`, `model_generate.cpp`)**:
   - Raise `SPARK_PREFILL_CHUNK` support to `[64, 8192]` (with automatic Native TP=3 promotion guarded by `/proc/meminfo` `MemAvailable >= 11 GiB`, cross-rank `std::min` lockstep, `1280 MiB` `ScratchArena`, and `256 MiB` `idx_sc` allowance) so `8K` prefill reads `96.26 GB` routed MoE weights once instead of twice, and upgrade MXFP4 TC prefill to `BK=64`, bank-conflict-free 80B `s_a` stride, `st.global.cs.u32` L2 retention, and `BM=16..160` zero-spill tiling.
6. **Pillar 6 — Zero-Host-Copy Cross-PD Shared `send_mr` for 3-Node Triangle RDMA (`rdma_comm.cpp`)**:
   - Register `lo` rail pinned `send_buf` directly on `hi` rail `ibv_pd` (`shared_lo_send_mr`) so both triangle peers transmit zero-copy from one `cudaMemcpyAsync` staging buffer, eliminating `100%` of `std::memcpy(hi.send_buf, lo.send_buf)` across all 3-node BF16/FP32 AllReduces and AllGathers.

## Impact

- **Affected domains**: `inference-engine`, `cluster-rdma`
- **Affected specs**: `openspec/specs/engine-core.md`
- **Affected code**: `engine/include/spark/{kernels.cuh,model.hpp,runtime_config.hpp}`, `engine/src/{runtime_config.cpp,bench_layer.cpp,bench_rdma.cpp}`, `engine/src/kernels/{device_primitives.cuh,moe_internal.cuh,moe_mxfp4.cu,moe_prefill_tc.cu,quant_gemv.cu,grouped_wo_a.cu,mhc_kernels.cu,norm_rope.cu}`, `engine/src/model/{model_init.cpp,model_layers.cpp,model_dspark.cpp,model_generate.cpp}`, `engine/src/comm/rdma_comm.cpp`, `engine/tests/{test_kernels.cu,test_server_tokenizer.cpp}`
