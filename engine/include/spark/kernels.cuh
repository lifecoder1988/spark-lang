#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

#include "spark/kernels_elem.cuh"
#include "spark/spkw_format.hpp"

namespace spark {
namespace kernels {

// ============================================================================
// 1. RMSNorm, YaRN RoPE (forward & inverse), Single-Pass Mega-mHC Sinkhorn
// ============================================================================

void launch_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,  // may be FP32 if weight_f32 != nullptr
    const float* weight_f32,
    __nv_bfloat16* out,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream);

// Precompute YaRN RoPE cos/sin table [max_seq_len, rope_dim/2]
void launch_precompute_rope(
    float* cos_out,
    float* sin_out,
    int max_seq_len,
    int rope_dim,
    int original_seq_len,
    float base_theta,
    float factor,
    float beta_fast,
    float beta_slow,
    cudaStream_t stream);

// Apply interleaved complex rotary embedding to the LAST `rope_dim` elements of each head/vector.
// `x`: [n_tokens, n_heads, head_dim] (n_heads=1 for KV). `positions`: [n_tokens] int32.
// `inverse=true` conjugates rotation (required for CSA2 attention output!).
void launch_apply_rope_tail(
    __nv_bfloat16* x,
    const float* cos_table,
    const float* sin_table,
    const int32_t* positions,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse,
    cudaStream_t stream,
    int max_rope_pos = INT32_MAX);

// Single-Pass Mega-mHC: computes mixes = (flatten(x) / rms(flatten(x))) @ hc_fn^T,
// then runs exact 20-iteration Sinkhorn-Knopp doubly stochastic projection -> pre, post, comb.
// x: [n_tokens, hc_mult, dim], hc_fn: [(2+hc)*hc, hc*dim] fp32, hc_scale: [3] fp32, hc_base: [(2+hc)*hc] fp32.
void launch_hc_mixes_sinkhorn(
    const __nv_bfloat16* x,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* pre_out,      // [n_tokens, hc_mult]
    float* post_out,     // [n_tokens, hc_mult]
    float* comb_out,     // [n_tokens, hc_mult, hc_mult]
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    cudaStream_t stream);

// Collapse hc_mult copies into 1: y[t, d] = sum_c pre[t, c] * x[t, c, d]
void launch_hc_pre(
    const __nv_bfloat16* x,
    const float* pre,
    __nv_bfloat16* out,
    int n_tokens,
    int dim,
    int hc_mult,
    cudaStream_t stream);

// Fused hc_pre + RMSNorm (vectorized uint4): collapses 2 kernels into 1 (80 fewer launches/step!)
void launch_hc_pre_rmsnorm(
    const __nv_bfloat16* x,
    const float* pre,
    const __nv_bfloat16* weight_bf16,
    const float* weight_f32,
    __nv_bfloat16* out,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    cudaStream_t stream);

// Single-launch embedding broadcast into hc_mult copies + identity pre_mix [1, 0, 0, 0] on GPU.
void launch_broadcast_hc_init(
    const __nv_bfloat16* emb,
    __nv_bfloat16* h_out,
    float* pre_mix_out,
    int seqlen,
    int dim,
    int hc_mult,
    cudaStream_t stream);

// Fused BF16 sublayer + hc_post + optional pre_mix update (used with BF16-wire RDMA AllReduce).
void launch_hc_post_bf16_update(
    const __nv_bfloat16* sub_bf16,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,
    const float* pre_mix_src,
    int n_tokens,
    int dim,
    int hc_mult,
    cudaStream_t stream);

// Fused FP32 sublayer -> BF16 + hc_post + optional pre_mix update (collapses 3 ops into 1!)
void launch_hc_post_f32_update(
    const float* sub_f32,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,       // optional: if non-null, copies pre_mix_src -> pre_mix_dst
    const float* pre_mix_src, // [n_tokens, hc_mult]
    int n_tokens,
    int dim,
    int hc_mult,
    cudaStream_t stream);

// Fused BF16 sublayer hc_post + optional pre_mix copy + register-direct hc_pre + RMSNorm:
// Writes updated residual stream `out` [n_tokens, hc_mult, dim] AND normalized input `x_norm_out` [n_tokens, dim]
// in a single pass with zero DRAM re-read of `out` or `x_col` (100% bit-exact with hc_post + hc_pre_rmsnorm!).
void launch_hc_post_bf16_pre_rmsnorm(
    const __nv_bfloat16* sub_bf16,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,
    const float* pre_mix_src,
    const float* norm_pre,
    const __nv_bfloat16* norm_w_bf16,
    const float* norm_w_f32,
    __nv_bfloat16* x_norm_out,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    cudaStream_t stream);

// Fused FP32 sublayer -> BF16 rounding + hc_post + optional pre_mix copy + register-direct hc_pre + RMSNorm.
void launch_hc_post_f32_pre_rmsnorm(
    const float* sub_f32,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,
    const float* pre_mix_src,
    const float* norm_pre,
    const __nv_bfloat16* norm_w_bf16,
    const float* norm_w_f32,
    __nv_bfloat16* x_norm_out,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    cudaStream_t stream);

// Zero-sync GPU ratio=2 CSA2 compressor softmax pooling using a 32-slot power-of-2 ring history.
// Safe for seqlen <= 31 with zero rollback copy needed when DSpark / Copy-Drafter rejects drafts!
void launch_compressor_pool_r2(
    const float* raw_kv,        // [seqlen, head_dim]
    const float* raw_sc,        // [seqlen, head_dim]
    float* ring_kv,             // [32, head_dim]
    float* ring_sc,             // [32, head_dim]
    __nv_bfloat16* pooled_out,  // [new_groups, head_dim]
    int seqlen,
    int start_pos,
    int head_dim,
    cudaStream_t stream);

// Tree-DSpark 2-branch ratio=2 compressor pooling for divergent Branch B without mutating ring_kv.
void launch_compressor_pool_r2_branch(
    const float* raw_kv,
    const float* raw_sc,
    __nv_bfloat16* pooled_out,
    int anchor_row,
    int branch_off,
    int branch_len,
    int fork_pos,
    int head_dim,
    cudaStream_t stream);
// Expand sublayer output back to hc_mult copies and mix residual through comb:
// y[t, c, d] = post[t, c] * sub[t, d] + sum_k comb[t, k, c] * res[t, k, d]
void launch_hc_post(
    const __nv_bfloat16* sub,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    int n_tokens,
    int dim,
    int hc_mult,
    cudaStream_t stream);

// ============================================================================
// 2. Quantized Linear / GEMV / GEMM Kernels (GB10 sm_121a)
//    - BF16 / FP32 dense linear
//    - MXFP8 (E4M3FN + UE8M0 32x32 block scales)
//    - MXFP4 (E2M1 packed + UE8M0 1x32 scales)  [3x Spark Native + MTP]
//    - EXL3 / QTIP 8-state Trellis + RHT 16x16 tiles (2.0..4.0 bpw) [2x Spark]
// ============================================================================

// Unified dispatch: y[M, N] = x[M, K] @ W[N, K]^T (accumulates into y if accumulate=true).
void launch_linear(
    const __nv_bfloat16* x,
    const MappedTensor& weight,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    bool accumulate,
    cudaStream_t stream);

// FP32 output variant (used for LM head, Gate router, Compressor, Confidence head).
void launch_linear_f32_out(
    const __nv_bfloat16* x,
    const MappedTensor& weight,
    float* y,
    int M,
    int N,
    int K,
    bool accumulate,
    cudaStream_t stream);

// Direct EXL3/QTIP 8-state Trellis + RHT 16x16 tile GEMV/GEMM kernel.
// tiles_packed: [n_tiles_n * n_tiles_k * tile_bytes] bitstream
// tile_scales:  [n_tiles_n * n_tiles_k] fp16 per-tile scale
// su_signs:     [N] int8 (+1/-1) or nullptr; sv_signs: [K] int8 (+1/-1) or nullptr
void launch_exl3_trellis_gemm(
    const __nv_bfloat16* x,
    const uint8_t* tiles_packed,
    const __half* tile_scales,
    const int8_t* su_signs,
    const int8_t* sv_signs,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    int bpw_x100,
    bool accumulate,
    cudaStream_t stream);

// Block-diagonal grouped output projection wo_a:
// o: [M, n_local_groups, group_in_dim], wo_a: [n_local_groups, o_lora_rank, group_in_dim] (BF16 or MXFP8)
// -> out: [M, n_local_groups * o_lora_rank]
void launch_grouped_wo_a(
    const __nv_bfloat16* o,
    const __nv_bfloat16* wo_a,
    __nv_bfloat16* out,
    int M,
    int n_local_groups,
    int o_lora_rank,
    int group_in_dim,
    cudaStream_t stream);

void launch_grouped_wo_a_tensor(
    const __nv_bfloat16* o,
    const MappedTensor& wo_a,
    __nv_bfloat16* out,
    int M,
    int n_local_groups,
    int o_lora_rank,
    int group_in_dim,
    cudaStream_t stream);

// ============================================================================
// 3. MoE Router (sqrtsoftplus + noaux_tc + bias) & Clamped SwiGLU (limit=10.0)
// ============================================================================

void launch_moe_gate(
    const float* router_logits,   // [n_tokens, n_experts]
    const float* bias,            // [n_experts]
    float* topk_weights,          // [n_tokens, topk]
    int32_t* topk_indices,        // [n_tokens, topk]
    int n_tokens,
    int n_experts,
    int topk,
    bool norm_topk_prob,
    float route_scale,
    cudaStream_t stream,
    float expert_topp = 1.0f,
    const float* bias_vl = nullptr,
    const uint8_t* image_mask = nullptr,
    const float* expert_topp_dev = nullptr);

// Clamped SwiGLU: up = clamp(up, -limit, limit); gate = clamp(gate, max=limit);
// out = (silu(gate) * up) * route_weight (if route_weight != nullptr)
void launch_swiglu_clamped(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const float* token_scale,     // optional [M] scalar per row (route weight)
    __nv_bfloat16* out,
    int M,
    int inter_dim,
    float swiglu_limit,
    cudaStream_t stream);

// Fused Shared-Expert w1 + w3 + Clamped SwiGLU (single-pass x read + 8-warp software-pipelined MXFP8 for M<=8,
// falling back transparently to launch_linear + launch_swiglu_clamped for M>8 or non-MXFP8 dtypes).
void launch_shared_w13_swiglu(
    const __nv_bfloat16* x,
    const MappedTensor& w1,
    const MappedTensor& w3,
    __nv_bfloat16* tmp_g,
    __nv_bfloat16* tmp_u,
    __nv_bfloat16* out_act,
    int M,
    int inter_dim,
    int hidden_size,
    float swiglu_limit,
    cudaStream_t stream);

// Single-pass BF16 -> MXFP8 (E4M3 + per-32 UE8M0) activation quantizer shared across Shared Experts & Routed MoE.
void launch_quant_bf16_to_mxfp8_row32(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream);

// Fused Blackwell sm_121a 3-stage cp.async Tensor Core Shared-Expert (w1 + w3 + ClampedSwiGLU) on pre-quantized X.
bool launch_shared_w13_swiglu_mxfp8_prequant_tc(
    const uint8_t* x_fp8,
    const uint8_t* x_sc,
    const MappedTensor& w1,
    const MappedTensor& w3,
    __nv_bfloat16* out_act,
    int M,
    int inter_dim,
    int hidden_size,
    float swiglu_limit,
    cudaStream_t stream);

// Device descriptor for a single local routed expert (pre-built once at model load for zero-sync GPU MoE!)
struct ExpertWeightDesc {
    int32_t expert_id;
    uint32_t dtype;      // TensorDType (EXL3_TRELLIS or MXFP4_UE8M0)
    uint32_t bpw_x100;
    uint32_t flags;
    const void* w1_data;
    const void* w1_scale;
    const void* w1_aux;
    const void* w3_data;
    const void* w3_scale;
    const void* w3_aux;
    const void* w2_data;
    const void* w2_scale;
    const void* w2_aux;
};

// Zero-host-sync GPU-driven Decode (M=1) MoE Stage 1:
// Runs ALL active local routed experts (out of topk) in parallel across SMs:
// For each slot k in [0..topk-1]: if topk_indices[k] is owned by this rank, computes
//   inter_act[k, i] = (silu(clamp(w1(x)[i], max=limit)) * clamp(w3(x)[i], -limit, limit)) * topk_weights[k]
// ZERO cudaStreamSynchronize, ZERO CPU loop, 100% CUDA Graph capturable!
// Fast L2-hot dequantization of an EXL3/QTIP Trellis+RHT matrix [N, K] into MXFP8 (E4M3 + 32x32 UE8M0)
// for high-throughput Prefill (reads each expert weight ONCE from DRAM into 24 MiB GB10 L2 cache!).
void launch_exl3_dequant_to_mxfp8(
    const void* tiles_packed,
    const void* tile_scales,
    const void* aux_signs,
    uint32_t flags,
    int bpw_x100,
    uint8_t* out_fp8,
    uint8_t* out_scale,
    int N,
    int K,
    cudaStream_t stream);

// Zero-host-sync fused on-chip EXL3/QTIP -> FP8 E4M3 -> Blackwell sm_121a m16n8k32 Tensor Core
// grouped MoE prefill (w1, w3, clamped SwiGLU, w2 scatter-add). Reads each active expert weight
// ONCE from DRAM (no global dequant buffer, no CPU expert loop, 8.5 KB SMEM/block).
// Returns false if requirements are not met (caller falls back to g4/scalar path).
bool launch_moe_prefill_exl3_fp8_tc(
    const __nv_bfloat16* x,               // [M, hidden_size]
    const ExpertWeightDesc* local_experts, // [n_local_experts]
    const int32_t* topk_indices,          // [M, topk]
    const float* topk_weights,            // [M, topk]
    __nv_bfloat16* g_buf,                 // [M * topk, inter_dim]
    __nv_bfloat16* u_buf,                 // [M * topk, inter_dim]
    __nv_bfloat16* act_buf,               // [M * topk, inter_dim]
    float* y_acc_f32,                     // [M, hidden_size] (zeroed by caller, accumulates via atomicAdd)
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int M,
    int uniform_bpw_x100,
    cudaStream_t stream);

// Zero-host-sync Native MXFP4 (E2M1 -> exact E4M3 on-chip) Blackwell sm_121a m16n8k32 Tensor Core
// grouped MoE prefill (fused w1+w3+SwiGLU+MXFP8-quant + w2 coalesced scatter-add).
// Reads each active expert weight ONCE from DRAM (15x-25x faster than scalar MXFP4 prefill!).
bool launch_moe_prefill_mxfp4_tc(
    const __nv_bfloat16* x,               // [M, hidden_size] (optional if prequant_x_fp8/sc provided)
    const ExpertWeightDesc* local_experts, // [n_local_experts]
    const int32_t* topk_indices,          // [M, topk]
    const float* topk_weights,            // [M, topk]
    uint8_t* x2_fp8_buf,                  // [M * topk, inter_dim] transient FP8 intermediate
    uint8_t* x2_sc_buf,                   // [M * topk, inter_dim / 32] transient UE8M0 scales
    float* y_acc_f32,                     // [M, hidden_size] (zeroed or pre-filled with shared_experts)
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int M,
    cudaStream_t stream,
    const uint8_t* prequant_x_fp8 = nullptr,
    const uint8_t* prequant_x_sc = nullptr);

void launch_moe_decode_w13_swiglu(
    const __nv_bfloat16* x,                  // [M, hidden_size]
    const ExpertWeightDesc* local_experts,   // [n_local_experts] on device
    const int32_t* topk_indices,             // [M * topk] on device
    const float* topk_weights,               // [M * topk] on device
    __nv_bfloat16* inter_act_out,            // [M * topk, inter_dim]
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    cudaStream_t stream,
    int M,
    int uniform_bpw_x100 = 0);

// Zero-host-sync GPU-driven Batched/Decode (M = 1..32) MoE Stage 2:
// Runs w2 for all active local experts in parallel and reduces into y_acc_f32[M, hidden_size]!
// Concurrent 3-stream fork-join EXL3 MoE (s1, g2, g4 each run w13->w2 simultaneously,
// eliminating 4 of 6 serial GPU pipeline drains & tail-wave stalls per layer; CUDA Graph safe!).
bool launch_moe_decode_exl3_paired(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    __nv_bfloat16* inter_act_scratch,
    float* y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int M,
    int uniform_bpw_x100,
    cudaStream_t stream,
    const float* shared_out_f32 = nullptr,
    __nv_bfloat16* y_out_bf16 = nullptr,
    cudaEvent_t wait_ev_before_reduce = nullptr);

void launch_moe_decode_w2_reduce(
    const __nv_bfloat16* inter_act,          // [M * topk, inter_dim]
    const ExpertWeightDesc* local_experts,   // [n_local_experts] on device
    const int32_t* topk_indices,             // [M * topk] on device
    float* y_acc_f32,                        // [M, hidden_size] (zeroed before or overwritten if det)
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    cudaStream_t stream,
    int M,
    int uniform_bpw_x100 = 0,
    bool reuse_split = false,
    const float* shared_out_f32 = nullptr,
    __nv_bfloat16* y_out_bf16 = nullptr,
    cudaEvent_t wait_ev_before_reduce = nullptr);

// Specialized high-occupancy (1 warp/row + 128-bit uint4 loads) pure MXFP4 Batched/Decode MoE kernels
void launch_moe_decode_w13_swiglu_mxfp4(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    __nv_bfloat16* inter_act_out,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    cudaStream_t stream,
    int M = 1,
    float* zero_y_acc_f32 = nullptr);

void launch_moe_decode_w2_reduce_mxfp4(
    const __nv_bfloat16* inter_act,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    float* y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    cudaStream_t stream,
    int M = 1,
    bool reuse_groups = false,
    const float* shared_out_f32 = nullptr,
    __nv_bfloat16* y_out_bf16 = nullptr,
    cudaEvent_t wait_ev_before_reduce = nullptr);

void launch_add_f32_to_bf16(
    __nv_bfloat16* dst,
    const float* src,
    size_t n,
    cudaStream_t stream);

void launch_copy_f32_to_bf16(
    __nv_bfloat16* dst,
    const float* src,
    size_t n,
    cudaStream_t stream);

// Fast GPU row-wise argmax over [rows, local_vocab] -> returns (val, global_idx = vocab_start + local_idx)
void launch_argmax_f32(
    const float* logits,
    float* out_vals,
    int32_t* out_idxs,
    int rows,
    int local_vocab,
    int vocab_start,
    cudaStream_t stream);

struct alignas(16) ArgmaxDoorbellOut {
    static constexpr int kMaxRows = 32;
    float vals[kMaxRows];
    int32_t idxs[kMaxRows];
    uint32_t done_cnt;
    uint32_t pad;
    uint64_t seq;
};

// Zero-cudaStreamSynchronize NVLink-C2C mapped-pinned row-wise argmax (1 <= rows <= 32) with system-scope release doorbell.
void launch_argmax_f32_doorbell(
    const float* logits,
    ArgmaxDoorbellOut* out_dev,
    int rows,
    int local_vocab,
    int vocab_start,
    uint64_t target_seq,
    cudaStream_t stream);

struct TopKPair {
    float val;
    int32_t idx;
};

// Fast 2-stage GPU row-wise exact top-k (1 <= k <= 256) over [rows, local_vocab] -> sorted descending
// TopKPair[rows, k] with deterministic tie-breaking (higher val, then lower global_idx = vocab_start + local_idx).
void launch_topk_f32(
    const float* logits,
    TopKPair* out_pairs,
    TopKPair* stage1_scratch,
    int rows,
    int local_vocab,
    int vocab_start,
    int k,
    cudaStream_t stream);

// GPU-only hc-mean capture for DSpark target layers (eliminates 3 host syncs + D2H/H2D per verify!)
void launch_hc_mean_capture(
    const __nv_bfloat16* h,
    __nv_bfloat16* out,
    int seqlen,
    int dim,
    int hc_mult,
    int n_targets,
    int target_idx,
    cudaStream_t stream);

void launch_bf16_to_f32_add(
    float* dst,
    const __nv_bfloat16* src,
    size_t n,
    cudaStream_t stream);

// ============================================================================
// 4. CSA2 Sparse Attention, FP4 E4M3 Compressed KV Quant, & Engram Gate
// ============================================================================

// In-place FP8 E4M3 + UE8M0 block=32 quant-dequant simulation (matching official act_quant inplace=True)
void launch_act_quant_fp8_inplace(
    __nv_bfloat16* x,
    int rows,
    int dim,
    cudaStream_t stream);

// In-place FP4 E2M1 + E4M3 (block=16) or UE8M0 (block=32) quant-dequant (matching fp4_act_quant)
void launch_act_quant_fp4_inplace(
    __nv_bfloat16* x,
    int rows,
    int dim,
    int block_size,
    bool use_e4m3_scale,
    cudaStream_t stream);

// Pack BF16 KV vector [n_tokens, head_dim] into compact FP4 E2M1 + E4M3 scale (block=16) cache:
// 512 dims -> 256 bytes FP4 + 32 bytes E4M3 scale = 288 bytes/token per KV source!
void launch_pack_fp4_kv(
    const __nv_bfloat16* kv_in,
    uint8_t* kv_fp4_out,       // [n_tokens, head_dim / 2]
    uint8_t* kv_scale_out,     // [n_tokens, head_dim / 16] (E4M3 raw)
    int n_tokens,
    int head_dim,
    cudaStream_t stream);

// Sparse Multi-Head Attention with online softmax + learnable attn_sink bias.
// Supports both BF16 sliding-window KV cache and compact FP4 compressed KV cache!
// q: [seqlen, n_heads, head_dim]
// sw_kv: [sw_len, head_dim] (BF16)
// comp_kv_fp4: [comp_len, head_dim/2] (optional, nullptr if compress_ratio==0)
// comp_kv_scale: [comp_len, head_dim/16] (E4M3 raw, optional)
// topk_idxs: [seqlen, total_topk] int32; [0..sw_len-1] indexes sw_kv, [sw_len..] indexes comp_kv, -1 = masked.
void launch_csa2_sparse_attn(
    const __nv_bfloat16* q,
    const __nv_bfloat16* sw_kv,
    const uint8_t* comp_kv_fp4,
    const uint8_t* comp_kv_scale,
    const float* attn_sink,
    const int32_t* topk_idxs,
    __nv_bfloat16* out,
    int seqlen,
    int n_heads,
    int head_dim,
    int sw_len,
    int comp_len,
    int total_topk,
    float softmax_scale,
    cudaStream_t stream);

// CSA2 2-Level Hierarchical Sparse Indexer scoring kernel:
// scores[s, t] = sum_h relu(dot(q_idx[s, h], k_idx[t])) * (weights[s, h] * scale)
// Matching model.py Indexer.forward lines 556-558 exactly!
void launch_csa2_indexer_scores(
    const __nv_bfloat16* q_idx,       // [seqlen, n_local_heads, index_head_dim]
    const __nv_bfloat16* k_idx,       // [comp_len, index_head_dim]
    const __nv_bfloat16* weights,     // [seqlen, n_local_heads]
    float* scores_out,                // [seqlen, comp_len]
    int seqlen,
    int comp_len,
    int n_local_heads,
    int index_head_dim,
    float head_weight_scale,          // index_head_dim^-0.5 * total_index_heads^-0.5
    cudaStream_t stream);

// 100% GPU Level-1 Candidate Block Selection (zero host sync!)
void launch_csa2_gpu_cand_blocks(
    const float* scores,
    uint8_t* cand_mask_out,
    int seqlen,
    int comp_len,
    int start_pos,
    int ratio,
    int block_size,
    int topk_blocks,
    cudaStream_t stream);

// 100% GPU Sliding-Window + Level-2 Sparse Top-K Merge (ascending position order, zero host sync!)
// When sw_hist_len >= 0, sw_kv is a contiguous linear buffer [hist (sw_hist_len) | cur (seqlen)]
// so multi-token suffix prefill / DSpark verify has zero causal ring-buffer leak!
// When sw_hist_len < 0, sw_kv is the single-token Decode ring buffer of size `win`.
void launch_csa2_gpu_topk_merge(
    const float* scores,
    const uint8_t* cand_mask,
    int32_t* out_idxs,
    int seqlen,
    int start_pos,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode,
    cudaStream_t stream,
    int sw_hist_len = -1);

// Tree-DSpark 2-branch causal Top-K merge (Trunk+BranchA in [0..len_a-1], divergent BranchB in [len_a..total_seqlen-1]).
void launch_csa2_tree_2branch_topk_merge(
    const float* scores,
    int32_t* out_idxs,
    int total_seqlen,
    int start_pos,
    int len_a,
    int shared_p,
    int win,
    int sw_len,
    int sw_topk,
    int sw_hist_len,
    int total_comp_len,
    int comp_a_end,
    int fork_g,
    int comp_topk,
    int ratio,
    int mode,
    cudaStream_t stream);

// ============================================================================
// 4b. Multi-Slot Batched CSA2 KV Update, Compressor, Top-K Merge & Sparse Attn
//     Eliminates O(C * 40) serial per-slot kernel launches & duplicate compressor
//     weight reads in generate_batch (C=2..16 plain & DSpark verify).
// ============================================================================

struct alignas(16) BatchSwSliceDesc {
    __nv_bfloat16* window_kv;  // [win_cap, head_dim] slot ring buffer
    __nv_bfloat16* sw_lin;     // optional [hist_len + seqlen, head_dim] linear causal buffer (nullptr if unused)
    int32_t tok_off;           // token row offset in kv_norm [M, head_dim]
    int32_t seqlen;            // tokens in this slice
    int32_t start_pos;
    int32_t hist_len;          // >0 when sw_lin != nullptr
};
static_assert(sizeof(BatchSwSliceDesc) == 32, "BatchSwSliceDesc must be 32B aligned");

struct alignas(16) BatchCompPoolR2Desc {
    float* ring_kv;            // [32, head_dim] slot compressor KV ring
    float* ring_sc;            // [32, head_dim] slot compressor gate score ring
    int32_t tok_off;           // token row offset in raw_kv / raw_sc [M, head_dim]
    int32_t seqlen;            // tokens in this slice (<= 31)
    int32_t start_pos;
    int32_t group_off;         // output group row offset in pooled_out [total_new_groups, head_dim]
};
static_assert(sizeof(BatchCompPoolR2Desc) == 32, "BatchCompPoolR2Desc must be 32B aligned");

struct alignas(16) BatchCompGroupScatterDesc {
    uint8_t* dst_fp4;          // &kc.comp_kv_fp4[dst_g * (head_dim / 2)]
    uint8_t* dst_scale;        // &kc.comp_kv_scale[dst_g * (head_dim / 16)]
    __nv_bfloat16* dst_idx_k;  // &kc.index_k[dst_g * index_head_dim] (or nullptr)
    uint64_t reserved;
};
static_assert(sizeof(BatchCompGroupScatterDesc) == 32, "BatchCompGroupScatterDesc must be 32B aligned");

struct alignas(16) BatchAttnTokenDesc {
    const __nv_bfloat16* sw_kv;
    const uint8_t* comp_kv_fp4;
    const uint8_t* comp_kv_scale;
    const float* idx_scores;   // [comp_len] row for this token (or nullptr)
    const uint8_t* cand_mask;  // [comp_len] row for this token (or nullptr)
    int32_t* topk_idxs;        // [sw_topk + comp_topk] row in slot's shared_topk_idxs_dev
    int32_t local_s;           // 0 .. slice_seqlen - 1
    int32_t start_pos;         // slice start_pos
    int32_t sw_len;
    int32_t sw_topk;
    int32_t comp_len;
    int32_t comp_topk;
    int32_t sw_hist_len;       // -1 for ring buffer, >= 0 for linear [hist | cur]
    int32_t merge_mode;        // 0 = idx_scores topk, 1 = reuse comp_topk, 2 = recent fallback
};
static_assert(sizeof(BatchAttnTokenDesc) == 80, "BatchAttnTokenDesc must be 80B (16B aligned)");

void launch_csa2_batched_sw_kv(
    const __nv_bfloat16* kv_norm,
    const BatchSwSliceDesc* descs,
    int num_slices,
    int head_dim,
    int win,
    int win_cap,
    cudaStream_t stream);

void launch_csa2_batched_compressor_pool_r2(
    const float* raw_kv,
    const float* raw_sc,
    const BatchCompPoolR2Desc* descs,
    __nv_bfloat16* pooled_out,
    int num_slices,
    int head_dim,
    cudaStream_t stream);

void launch_csa2_batched_pack_scatter_kv(
    const __nv_bfloat16* kv_in,
    const __nv_bfloat16* idx_k_in,
    const BatchCompGroupScatterDesc* descs,
    int total_new_groups,
    int head_dim,
    int index_head_dim,
    cudaStream_t stream);

void launch_csa2_batched_topk_merge(
    const BatchAttnTokenDesc* descs,
    int total_tokens,
    int win,
    int ratio,
    cudaStream_t stream);

void launch_csa2_batched_sparse_attn(
    const __nv_bfloat16* q,
    const BatchAttnTokenDesc* descs,
    const float* attn_sink,
    __nv_bfloat16* out,
    int total_tokens,
    int n_heads,
    int head_dim,
    int max_total_topk,
    float softmax_scale,
    cudaStream_t stream);

// Engram gated residual injection: x += gate * value (matching official Engram.forward exactly)
// Optional `image_mask` [seqlen]: positions where image_mask[s] != 0 receive zero Engram contribution.
void launch_engram_gate_inject(
    __nv_bfloat16* x,            // [seqlen, hc_mult, dim] in-place
    const __nv_bfloat16* kv,     // [seqlen, (hc_mult + 1) * dim]
    const __nv_bfloat16* q_w,    // [hc_mult, dim]
    const __nv_bfloat16* k_w,    // [hc_mult, dim]
    int seqlen,
    int hc_mult,
    int dim,
    float eps,
    cudaStream_t stream,
    const uint8_t* image_mask = nullptr);

// Embedding lookup with optional vocab sharding (out-of-range ids zeroed for AllReduce)
void launch_parallel_embedding(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* out,
    int n_tokens,
    int dim,
    int vocab_start,
    int vocab_count,
    cudaStream_t stream);

struct alignas(16) DSparkStepOut {
    float best_val;
    int32_t best_idx;
    float clogit;
    int32_t second_idx;
    float second_val;
    int32_t pad;
    uint64_t seq;
};

// Zero-H2D single-token embedding lookup (passes token_id by value in kernel parameters).
void launch_parallel_embedding_scalar(
    int32_t token_id,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* out,
    int dim,
    int vocab_start,
    int vocab_count,
    cudaStream_t stream);

// Fused DSpark draft initial state builder: broadcasts emb0 (slot 0) and noise_emb (slots 1..B-1)
// across hc_mult copies into h_out and initializes pre_mix_out to [1, 0, 0, 0] in a single launch.
void launch_dspark_broadcast_hc_init(
    const __nv_bfloat16* emb0,
    const __nv_bfloat16* noise_emb,
    __nv_bfloat16* h_out,
    float* pre_mix_out,
    int block_size,
    int dim,
    int hc_mult,
    cudaStream_t stream);

// Single-launch BF16 buffer concatenation out = [a (a_elems) | b (b_elems)] (CUDA-Graph-friendly).
void launch_concat_bf16_rows(
    const __nv_bfloat16* a,
    int a_elems,
    const __nv_bfloat16* b,
    int b_elems,
    __nv_bfloat16* out,
    cudaStream_t stream);

// Fused DSpark confidence-head projection (no cat_dev D2D copy!) + local vocab argmax into mapped pinned memory.
void launch_dspark_conf_argmax_f32(
    const float* logits_row,
    int local_vocab,
    int vocab_start,
    const __nv_bfloat16* x_col_row,
    const __nv_bfloat16* mk_e,
    int dim,
    int markov_rank,
    const MappedTensor* conf_proj,
    DSparkStepOut* out_dev,
    cudaStream_t stream,
    uint64_t target_seq = 0);

// ============================================================================
// 5. 32-Layer Vision Encoder (ViT + 2D RoPE + Bidirectional SDPA + 3x3 Aligner)
// ============================================================================

void launch_add_bias_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias_bf16,
    const float* bias_f32,
    int rows,
    int dim,
    cudaStream_t stream);

void launch_vision_precompute_2d_rope(
    float* cos_out,
    float* sin_out,
    int n_h,
    int n_w,
    int head_dim,
    float theta,
    cudaStream_t stream);

void launch_vision_qkv_split_2d_rope(
    const __nv_bfloat16* qkv,
    const float* cos_tbl,
    const float* sin_tbl,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int n_tokens,
    int n_heads,
    int head_dim,
    cudaStream_t stream);

void launch_vision_sdpa(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int n_tokens,
    int n_heads,
    int head_dim,
    float scale,
    cudaStream_t stream);

void launch_vision_swiglu_chunk(
    const __nv_bfloat16* w1_out,
    __nv_bfloat16* out,
    int n_tokens,
    int inter_dim,
    cudaStream_t stream);

void launch_vision_aligner_unfold(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int n_h,
    int n_w,
    int dim,
    int r,
    cudaStream_t stream);

void launch_gelu_exact_bf16(
    __nv_bfloat16* x,
    size_t n,
    cudaStream_t stream);

void launch_splice_image_embeddings(
    __nv_bfloat16* emb_span,
    const int8_t* types,
    const int32_t* aligner_idx,
    const __nv_bfloat16* aligner_out,
    const __nv_bfloat16* image_start,
    const __nv_bfloat16* image_newline,
    const __nv_bfloat16* image_end,
    int span_len,
    int dim,
    cudaStream_t stream);

// Release per-stream static scratch slots (HcScratch, GemvSplitKScratch, SplitKScratch, MoeGroupScratch)
// before destroying `stream` so repeated model lifecycles never exhaust the 16-stream tables.
void release_stream_scratch(cudaStream_t stream);

}  // namespace kernels
}  // namespace spark
