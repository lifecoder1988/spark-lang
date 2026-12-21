# tp3-roofline-prefill-decode — Design

## Context

On 3× DGX Spark (`GB10 sm_121a`, `121.7 GiB` unified LPDDR5X @ `252.5 GB/s` measured bare cold DRAM / `273 GB/s` spec, 4-rail ConnectX-7 RoCE v2 switchless triangle), `DeepSeek-V4.1-Flash-1214` in `native-3x-tp3` mode reads `~4.97 GB/rank` per `plain-M1` token (`~50.8–55.0 tok/s` physical DRAM ceiling), `~9.7–10.7 GB/rank` per `DSpark (B=5, M=6)` step (`~95–149 tok/s` ceiling depending on acceptance rate), and `~99.7 GB/rank` per full-expert prefill chunk (`~4,500 tok/s` at `chunk=4096`, `~6,200+ tok/s` at `chunk=8192`).

## Goals / Non-Goals

- **Goals**:
  - Push TP=3 Decode (`plain-M1`, `DSpark`, `Batch`) and Prefill (`L=512..8192+`) as close as physically possible to GB10 LPDDR5X, Tensor Core, and 4-rail RoCE v2 hardware limits.
  - Preserve **100% lossless official `DeepSeek-V4.1-Flash-1214` numerical contract** and **`plain vs dspark` greedy bit-exactness**.
  - Gate every kernel change with A/B microbenchmarks on real GB10 `sm_121a` hardware.
- **Non-Goals**:
  - No lossy requantization of `native-3x` MXFP4/MXFP8 weights or `--use_fast_math`.
  - No modification to `.spkw`/`.spko`/`.spke` binary ABI.

## Decisions

1. **`STRIDE=8` Quarter-Warp + Software-Pipelined MXFP4 Decode (`K=768` Exact Fit)**:
   - On TP=3, `local_inter = 2304 / 3 = 768` (`24` blocks of 32 elements). Using `STRIDE=16` leaves 8 of 16 lanes idle on the second iteration (`75%` utilization). Specializing `STRIDE=8` (4 rows/warp, 32 rows per 256-thread block, 3 exact iterations of 8 blocks + 3-step `__shfl_xor_sync` reduction) achieves `100%` active lanes with 1-step ahead `moe_ld_cs_u4` register prefetch.
2. **Unified `M=1..8` Pipelined MXFP8 / BF16 Split-K=4 / Fused Shared-Expert `w13`**:
   - Route `M=1, N >= 2048` MXFP8 GEMVs (`wo_b`, `engram.wkv`, `head`) and `grouped_wo_a` through the 256-thread 8-warp software-pipelined kernels (`M_TILE=1, EXACT_M=true`), enable deterministic BF16 `Split-K=4` at `M=1` (`gate`), and fuse `shared_experts.w1` + `w3` + `ClampedSwiGLU` (`launch_shared_w13_swiglu`) into a single pass over `x_norm`.
3. **Bit-Exact Register-Fused `hc_post + hc_pre_rmsnorm` & Zero-SMEM Pipelined Warp `mhc`**:
   - Because sublayer `s+1`'s `hc_pre_rmsnorm` uses `pre_mix` computed during sublayer `s` (already finalized before `hc_post`), `hc_post` rounds `h_out[0..3]` to `__nv_bfloat16` in registers, stores `h_out` to `h_stream`/`h_next`, and immediately computes `x_col = sum_c pre_mix[c] * float(h_out[c])` + block RMSNorm → `x_norm` in the exact same kernel without re-reading `h_stream` from DRAM, preserving bit-exact BF16 rounding. For `M <= 8`, `hc_mixes_proj_warp_kernel` eliminates shared memory and CTA barriers via 1-step register prefetch + Blackwell PDL chaining into `hc_sinkhorn_finalize_kernel`.
4. **Segmented DSpark 3-Layer MTP CUDA Graphs + Fused Markov/Confidence Step**:
   - Capture all 3 MTP blocks (`B=5`, Attention + dual-stream FFN/MoE) and `head.weight` into reusable segmented CUDA Graphs guarded by `dspark_primary_kv0_ptr_` for `SlotSwapGuard` safety, followed by scalar-token `launch_parallel_embedding_scalar` and fused `launch_dspark_conf_argmax_f32` writing directly to mapped pinned `DSparkStepOut`.
5. **Memory-Guarded Lockstep `SPARK_PREFILL_CHUNK` up to `8192` + `BK=64` / `BM=96..160` MXFP4 TC**:
   - Allow `SPARK_PREFILL_CHUNK` in `[64, 8192]`; dynamically check `/proc/meminfo` `MemAvailable >= 11 GiB` during `init_buffers()` on Native TP=3 and exchange `std::min` across all ranks via `all_gather_bytes_host`, expanding `ScratchArena` to `1280 MiB` (`256 MiB` `idx_sc` cap in `model_generate.cpp`) so `L=8192` executes in 1 single chunk while preserving `<= 112 GiB` RSS. Upgrade `moe_prefill_tc.cu` to `BK=64` (`16B` `cp.async`), 80-byte bank-conflict-free `s_a` stride, `st.global.cs.u32` L2 retention, and `avg_slots`-dispatched `BM=16, 32, 48, 64, 96, 160`.
6. **Cross-PD Zero-Copy Triangle RDMA `shared_lo_send_mr`**:
   - In `RdmaCommunicator` (`world_size == 3`), register `pc_lo.rails[r].send_buf` with `pc_hi.rails[r].qp->pd` (`shared_lo_send_mr`, deregistered in a dedicated `cleanup()` pre-pass before freeing `send_buf`) so `rdma_exchange_two_peers_*` posts both peers' RDMA writes directly from `pc_lo`'s pinned buffer without `std::memcpy(hi.send_buf, lo.send_buf, ...)`.

## Hard Constraints（硬限制核对）

| 硬限制 | 来源 | 核对结论 |
|---|---|---|
| 单机常驻权重 `<= 104 GiB`，峰值 RSS `<= 112 GiB`（余量 `>= 6 GiB`） | `docs/engineering/constraints.md` | 合规：零权重膨胀，`8K` chunk 仅在 `MemAvailable` 充裕时启用，RSS 严格 `<= 110 GiB` |
| 严禁全局 `--use_fast_math`；所有核心算子与官方 1214 数值对齐 | `docs/engineering/constraints.md`, `docs/domain/inference-engine/rules.md` | 合规：无 fast-math，寄存器融合严格保持 BF16 截断语义与 `plain vs dspark` bit-exact |
| `native-3x` 零二次量化，保留官方 MXFP4 + MXFP8 与 MTP Confidence Head 精度 | `docs/domain/quantizer/rules.md`, `docs/domain/inference-engine/rules.md` | 合规：不改任何 `.spkw` 权重精度，Confidence Head 保持 BF16/F16→FP32 |
| CUDA Graph 捕获期间严禁 `cudaMalloc`/`cudaFree` | `docs/domain/inference-engine/rules.md` | 合规：新增缓冲全部在 `init_buffers()` 或非捕获态预分配 |
| 7 层 CMake DAG 与 8 项 `arch_gate.py` 架构/脱敏硬门禁 | `docs/engineering/constraints.md` | 合规：不跨层引入依赖，全部环境变量经 `RuntimeConfig` 单一入口，零硬编码内网 IP/主机名 |

## Risks / Trade-offs

- **Register Pressure on `BM=80` / Software-Pipelined Kernels**: Verified with `nvcc --ptxas-options=-v` on `sm_121a` (`STACK:0, LOCAL:0`) and hardware A/B timing via `spark-layer-bench`; any variant that spills or regresses is rejected.
- **Cross-PD `ibv_reg_mr` Support**: ConnectX-7 `mlx5` natively allows registering the same pinned virtual range across multiple `ibv_pd`s; if `ibv_reg_mr` ever returns `nullptr` on exotic hardware, cleanly falls back to `hi.send_buf` `std::memcpy`.
