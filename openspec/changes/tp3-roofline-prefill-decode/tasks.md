# tp3-roofline-prefill-decode — Tasks

## 1. Implementation

- [x] 1.1 Upgrade TP=3 MXFP4 Decode MoE (`moe_mxfp4.cu`, `moe_internal.cuh`) with 256-thread software-pipelined `w13`/`w2`, warp-parallel slot grouping, and 100%-active-lane `STRIDE=8` for `K=768`
- [x] 1.2 Upgrade `M=1` dense MXFP8 GEMV (`N >= 2048`), deterministic BF16 `Split-K=4` (`gate`), `M=1` pipelined `grouped_wo_a`, and fused `shared_experts` `w13+SwiGLU` (`quant_gemv.cu`, `grouped_wo_a.cu`)
- [x] 1.3 Implement zero-SMEM software-pipelined `mhc` decode projection + PDL Sinkhorn chain and bit-exact register-fused `hc_post + hc_pre_rmsnorm` for Decode & Prefill (`mhc_kernels.cu`, `norm_rope.cu`, `model_layers.cpp`)
- [x] 1.4 Add segmented 3-layer MTP CUDA Graph capture and scalar-token fused Markov/Confidence/Argmax draft step (`model_dspark.cpp`, `model_init.cpp`, `model.hpp`)
- [x] 1.5 Add memory-guarded lockstep `SPARK_PREFILL_CHUNK` up to `8192` and `BK=64` / `BM=96..160` native MXFP4 TC prefill tiling (`runtime_config.cpp`, `model_init.cpp`, `model_generate.cpp`, `moe_prefill_tc.cu`)
- [x] 1.6 Eliminate 3-node triangle RDMA `std::memcpy(hi.send_buf, lo.send_buf)` via cross-PD `shared_lo_send_mr` (`rdma_comm.cpp`)
- [x] 1.7 Extend `spark-layer-bench` with cold-DRAM TP=3 bottleneck-rank Decode (`M=1`, `M=6`) and Prefill (`M=512..8192`) roofline benchmarks

## 2. Validation

- [x] 2.1 Run `ctest` (`test_kernels`, `test_e2e_parity`, etc.) and A/B `spark-layer-bench` + `spark-rdma-bench` on DGX Spark GB10 (`sm_121a`)
- [x] 2.2 Run Python `pytest tools/tests -v`
- [x] 2.3 Update `openspec/specs/engine-core.md` and run `python3 scripts/arch_gate.py && wing sync && wing check --strict`
