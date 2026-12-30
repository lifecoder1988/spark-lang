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

void launch_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* weight_f32,
                    __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream);

void launch_precompute_rope(float* cos_out, float* sin_out, int max_seq_len, int rope_dim,
                            int original_seq_len, float base_theta, float factor,
                            float beta_fast, float beta_slow, cudaStream_t stream);

void launch_apply_rope_tail(__nv_bfloat16* x, const float* cos_table, const float* sin_table,
                            const int32_t* positions, int n_tokens, int n_heads, int head_dim,
                            int rope_dim, bool inverse, cudaStream_t stream,
                            int max_rope_pos = INT32_MAX);

// Fused RMSNorm + tail RoPE + optional in-place FP8 E4M3/UE8M0 block=32 quant (single launch for kv_norm!).
void launch_rmsnorm_rope_fp8_inplace(const __nv_bfloat16* x, const __nv_bfloat16* w_bf16,
                                     const float* w_f32, const float* cos_table, const float* sin_table,
                                     const int32_t* positions, __nv_bfloat16* out, int rows, int dim,
                                     int rope_dim, float eps, bool quant_fp8, cudaStream_t stream,
                                     int max_rope_pos = INT32_MAX);

// Fused inverse tail RoPE + in-place FP8 E4M3/UE8M0 block=32 quant (single launch for decode attn_o!).
void launch_rope_inv_fp8_inplace(__nv_bfloat16* x, const float* cos_table, const float* sin_table,
                                 const int32_t* positions, int n_tokens, int n_heads, int head_dim,
                                 int rope_dim, bool quant_fp8, cudaStream_t stream,
                                 int max_rope_pos = INT32_MAX);

// Graph-capturable GPU ring write: copies kv_norm[0..seqlen-1] into window_kv[(pos_dev[0]+s) % win_cap].
void launch_write_sw_kv_ring(const __nv_bfloat16* kv_norm, __nv_bfloat16* window_kv,
                             const int32_t* pos_dev, int seqlen, int win_cap,
                             int head_dim, cudaStream_t stream);

// Graph-capturable GPU-driven SW + mode 1/2 compressed top-k merge reading start_pos from pos_dev[0].
void launch_csa2_gpu_topk_merge_posdev(const int32_t* pos_dev, int32_t* out_idxs, int seqlen,
                                       int win, int sw_len, int sw_topk, int comp_len,
                                       int comp_topk, int ratio, int mode, cudaStream_t stream);

void launch_hc_mixes_sinkhorn(const __nv_bfloat16* x, const float* hc_fn, const float* hc_scale,
                              const float* hc_base, float* pre_out, float* post_out, float* comb_out,
                              int n_tokens, int dim, int hc_mult, int sinkhorn_iters,
                              float norm_eps, float hc_eps, cudaStream_t stream);

void launch_hc_pre(const __nv_bfloat16* x, const float* pre, __nv_bfloat16* out,
                   int n_tokens, int dim, int hc_mult, cudaStream_t stream);

void launch_hc_pre_rmsnorm(const __nv_bfloat16* x, const float* pre, const __nv_bfloat16* weight_bf16,
                           const float* weight_f32, __nv_bfloat16* out, int n_tokens, int dim,
                           int hc_mult, float eps, cudaStream_t stream);

void launch_broadcast_hc_init(const __nv_bfloat16* emb, __nv_bfloat16* h_out, float* pre_mix_out,
                              int seqlen, int dim, int hc_mult, cudaStream_t stream);

void launch_hc_post_bf16_update(const __nv_bfloat16* sub_bf16, const __nv_bfloat16* res,
                                const float* post, const float* comb, __nv_bfloat16* out,
                                float* pre_mix_dst, const float* pre_mix_src, int n_tokens,
                                int dim, int hc_mult, cudaStream_t stream);

void launch_hc_post_f32_update(const float* sub_f32, const __nv_bfloat16* res, const float* post,
                               const float* comb, __nv_bfloat16* out, float* pre_mix_dst,
                               const float* pre_mix_src, int n_tokens, int dim, int hc_mult,
                               cudaStream_t stream);

void launch_hc_post_bf16_pre_rmsnorm(const __nv_bfloat16* sub_bf16, const __nv_bfloat16* res,
                                     const float* post, const float* comb, __nv_bfloat16* out,
                                     float* pre_mix_dst, const float* pre_mix_src, const float* norm_pre,
                                     const __nv_bfloat16* norm_w_bf16, const float* norm_w_f32,
                                     __nv_bfloat16* x_norm_out, int n_tokens, int dim, int hc_mult,
                                     float eps, cudaStream_t stream);

void launch_hc_post_f32_pre_rmsnorm(const float* sub_f32, const __nv_bfloat16* res, const float* post,
                                    const float* comb, __nv_bfloat16* out, float* pre_mix_dst,
                                    const float* pre_mix_src, const float* norm_pre,
                                    const __nv_bfloat16* norm_w_bf16, const float* norm_w_f32,
                                    __nv_bfloat16* x_norm_out, int n_tokens, int dim, int hc_mult,
                                    float eps, cudaStream_t stream);

void launch_compressor_pool_r2(const float* raw_kv, const float* raw_sc, float* ring_kv,
                               float* ring_sc, __nv_bfloat16* pooled_out, int seqlen,
                               int start_pos, int head_dim, cudaStream_t stream);

void launch_compressor_pool_r2_branch(const float* raw_kv, const float* raw_sc,
                                      __nv_bfloat16* pooled_out, int anchor_row, int branch_off,
                                      int branch_len, int fork_pos, int head_dim, cudaStream_t stream);

void launch_hc_post(const __nv_bfloat16* sub, const __nv_bfloat16* res, const float* post,
                    const float* comb, __nv_bfloat16* out, int n_tokens, int dim,
                    int hc_mult, cudaStream_t stream);

// ============================================================================
// 2. Quantized Linear / GEMV / GEMM Kernels (BF16, FP32, MXFP8, MXFP4, EXL3)
// ============================================================================

void launch_linear(const __nv_bfloat16* x, const MappedTensor& weight, __nv_bfloat16* y,
                   int M, int N, int K, bool accumulate, cudaStream_t stream);

void launch_linear_f32_out(const __nv_bfloat16* x, const MappedTensor& weight, float* y,
                           int M, int N, int K, bool accumulate, cudaStream_t stream);

void launch_exl3_trellis_gemm(const __nv_bfloat16* x, const uint8_t* tiles_packed,
                              const __half* tile_scales, const int8_t* su_signs,
                              const int8_t* sv_signs, __nv_bfloat16* y, int M, int N, int K,
                              int bpw_x100, bool accumulate, cudaStream_t stream);

void launch_grouped_wo_a(const __nv_bfloat16* o, const __nv_bfloat16* wo_a, __nv_bfloat16* out,
                         int M, int n_local_groups, int o_lora_rank, int group_in_dim,
                         cudaStream_t stream);

void launch_grouped_wo_a_tensor(const __nv_bfloat16* o, const MappedTensor& wo_a, __nv_bfloat16* out,
                                int M, int n_local_groups, int o_lora_rank, int group_in_dim,
                                cudaStream_t stream);

// ============================================================================
// 3. MoE Router (sqrtsoftplus + noaux_tc + bias) & Clamped SwiGLU (limit=10.0)
// ============================================================================

void launch_moe_gate(const float* router_logits, const float* bias, float* topk_weights,
                     int32_t* topk_indices, int n_tokens, int n_experts, int topk,
                     bool norm_topk_prob, float route_scale, cudaStream_t stream,
                     float expert_topp = 1.0f, const float* bias_vl = nullptr,
                     const uint8_t* image_mask = nullptr, const float* expert_topp_dev = nullptr);

void launch_swiglu_clamped(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                           const float* token_scale, __nv_bfloat16* out, int M, int inter_dim,
                           float swiglu_limit, cudaStream_t stream);

void launch_shared_w13_swiglu(const __nv_bfloat16* x, const MappedTensor& w1, const MappedTensor& w3,
                              __nv_bfloat16* tmp_g, __nv_bfloat16* tmp_u, __nv_bfloat16* out_act,
                              int M, int inter_dim, int hidden_size, float swiglu_limit,
                              cudaStream_t stream);

void launch_quant_bf16_to_mxfp8_row32(const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc,
                                      int M, int K, cudaStream_t stream);

void launch_quant_bf16_to_mxfp8_gemm_act(const __nv_bfloat16* x, uint8_t* out_fp8, uint8_t* out_sc,
                                         int M, int K, cudaStream_t stream);

bool launch_linear_mxfp8_prequant(const uint8_t* x_fp8, const uint8_t* x_sc,
                                  const MappedTensor& weight, __nv_bfloat16* y,
                                  int M, int N, int K, bool accumulate, cudaStream_t stream);

bool launch_linear_mxfp8_prequant_f32_out(const uint8_t* x_fp8, const uint8_t* x_sc,
                                          const MappedTensor& weight, float* y,
                                          int M, int N, int K, bool accumulate, cudaStream_t stream);

bool launch_shared_w13_swiglu_mxfp8_prequant_tc(const uint8_t* x_fp8, const uint8_t* x_sc,
                                                const MappedTensor& w1, const MappedTensor& w3,
                                                __nv_bfloat16* out_act, int M, int inter_dim,
                                                int hidden_size, float swiglu_limit,
                                                cudaStream_t stream);

bool launch_shared_w13_swiglu_mxfp8_out_tc(const uint8_t* x_fp8, const uint8_t* x_sc,
                                           const MappedTensor& w1, const MappedTensor& w3,
                                           uint8_t* out_fp8, uint8_t* out_sc, int M, int inter_dim,
                                           int hidden_size, float swiglu_limit,
                                           cudaStream_t stream);

struct ExpertWeightDesc {
    int32_t expert_id;
    uint32_t dtype;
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

void launch_exl3_dequant_to_mxfp8(const void* tiles_packed, const void* tile_scales,
                                  const void* aux_signs, uint32_t flags, int bpw_x100,
                                  uint8_t* out_fp8, uint8_t* out_scale, int N, int K,
                                  cudaStream_t stream);

bool launch_moe_prefill_exl3_fp8_tc(const __nv_bfloat16* x, const ExpertWeightDesc* local_experts,
                                    const int32_t* topk_indices, const float* topk_weights,
                                    __nv_bfloat16* g_buf, __nv_bfloat16* u_buf, __nv_bfloat16* act_buf,
                                    float* y_acc_f32, int exp_start, int n_local_experts, int topk,
                                    int hidden_size, int inter_dim, float swiglu_limit, int M,
                                    int uniform_bpw_x100, cudaStream_t stream, int n_total_experts = 0);

bool launch_moe_prefill_mxfp4_tc(const __nv_bfloat16* x, const ExpertWeightDesc* local_experts,
                                 const int32_t* topk_indices, const float* topk_weights,
                                 uint8_t* x2_fp8_buf, uint8_t* x2_sc_buf, float* y_acc_f32,
                                 int exp_start, int n_local_experts, int topk, int hidden_size,
                                 int inter_dim, float swiglu_limit, int M, cudaStream_t stream,
                                 const uint8_t* prequant_x_fp8 = nullptr,
                                 const uint8_t* prequant_x_sc = nullptr, int n_total_experts = 0,
                                 __nv_bfloat16* out_bf16 = nullptr, bool* out_wrote_bf16 = nullptr);

bool launch_moe_prefill_mxf4_tc(const __nv_bfloat16* x, const ExpertWeightDesc* local_experts,
                                const int32_t* topk_indices, const float* topk_weights,
                                uint8_t* x2_fp4_buf, uint8_t* x2_sc_buf, float* y_acc_f32,
                                int exp_start, int n_local_experts, int topk, int hidden_size,
                                int inter_dim, float swiglu_limit, int M, cudaStream_t stream,
                                int n_total_experts = 0, __nv_bfloat16* out_bf16 = nullptr,
                                bool* out_wrote_bf16 = nullptr,
                                const uint8_t* prequant_x_fp4 = nullptr,
                                const uint8_t* prequant_x_fp4_sc = nullptr);

void launch_quant_bf16_to_mxfp8_and_mxfp4_row32(const __nv_bfloat16* x, uint8_t* out_fp8,
                                                uint8_t* out_fp8_sc, uint8_t* out_fp4,
                                                uint8_t* out_fp4_sc, int M, int K,
                                                cudaStream_t stream);

void launch_moe_decode_w13_swiglu(const __nv_bfloat16* x, const ExpertWeightDesc* local_experts,
                                  const int32_t* topk_indices, const float* topk_weights,
                                  __nv_bfloat16* inter_act_out, int exp_start, int n_local_experts,
                                  int topk, int hidden_size, int inter_dim, float swiglu_limit,
                                  cudaStream_t stream, int M, int uniform_bpw_x100 = 0);

bool launch_moe_decode_exl3_paired(const __nv_bfloat16* x, const ExpertWeightDesc* local_experts,
                                   const int32_t* topk_indices, const float* topk_weights,
                                   __nv_bfloat16* inter_act_scratch, float* y_acc_f32, int exp_start,
                                   int n_local_experts, int topk, int hidden_size, int inter_dim,
                                   float swiglu_limit, int M, int uniform_bpw_x100, cudaStream_t stream,
                                   const float* shared_out_f32 = nullptr,
                                   __nv_bfloat16* y_out_bf16 = nullptr,
                                   cudaEvent_t wait_ev_before_reduce = nullptr);

void launch_moe_decode_w2_reduce(const __nv_bfloat16* inter_act, const ExpertWeightDesc* local_experts,
                                 const int32_t* topk_indices, float* y_acc_f32, int exp_start,
                                 int n_local_experts, int topk, int hidden_size, int inter_dim,
                                 cudaStream_t stream, int M, int uniform_bpw_x100 = 0,
                                 bool reuse_split = false, const float* shared_out_f32 = nullptr,
                                 __nv_bfloat16* y_out_bf16 = nullptr,
                                 cudaEvent_t wait_ev_before_reduce = nullptr);

void launch_moe_decode_w13_swiglu_mxfp4(const __nv_bfloat16* x, const ExpertWeightDesc* local_experts,
                                        const int32_t* topk_indices, const float* topk_weights,
                                        __nv_bfloat16* inter_act_out, int exp_start, int n_local_experts,
                                        int topk, int hidden_size, int inter_dim, float swiglu_limit,
                                        cudaStream_t stream, int M = 1, float* zero_y_acc_f32 = nullptr);

void launch_moe_decode_w2_reduce_mxfp4(const __nv_bfloat16* inter_act,
                                       const ExpertWeightDesc* local_experts,
                                       const int32_t* topk_indices, float* y_acc_f32, int exp_start,
                                       int n_local_experts, int topk, int hidden_size, int inter_dim,
                                       cudaStream_t stream, int M = 1, bool reuse_groups = false,
                                       const float* shared_out_f32 = nullptr,
                                       __nv_bfloat16* y_out_bf16 = nullptr,
                                       cudaEvent_t wait_ev_before_reduce = nullptr);

void launch_add_f32_to_bf16(__nv_bfloat16* dst, const float* src, size_t n, cudaStream_t stream);
void launch_copy_f32_to_bf16(__nv_bfloat16* dst, const float* src, size_t n, cudaStream_t stream);

void launch_argmax_f32(const float* logits, float* out_vals, int32_t* out_idxs, int rows,
                       int local_vocab, int vocab_start, cudaStream_t stream);

struct alignas(16) ArgmaxDoorbellOut {
    static constexpr int kMaxRows = 32;
    float vals[kMaxRows];
    int32_t idxs[kMaxRows];
    uint32_t done_cnt;
    uint32_t pad;
    uint64_t seq;
};

void launch_argmax_f32_doorbell(const float* logits, ArgmaxDoorbellOut* out_dev, int rows,
                                int local_vocab, int vocab_start, uint64_t target_seq,
                                cudaStream_t stream);

struct TopKPair {
    float val;
    int32_t idx;
};

void launch_topk_f32(const float* logits, TopKPair* out_pairs, TopKPair* stage1_scratch, int rows,
                     int local_vocab, int vocab_start, int k, cudaStream_t stream);

void launch_hc_mean_capture(const __nv_bfloat16* h, __nv_bfloat16* out, int seqlen, int dim,
                            int hc_mult, int n_targets, int target_idx, cudaStream_t stream);

void launch_bf16_to_f32_add(float* dst, const __nv_bfloat16* src, size_t n, cudaStream_t stream);

// ============================================================================
// 4. CSA2 Sparse Attention, FP4 E4M3 Compressed KV Quant, Native MXFP4 Indexer
// ============================================================================

inline constexpr int kIndexMxf4RowBytes = 80;  // 64B E2M1 nibbles + 4B UE8M0 scales + 12B pad (16B aligned, 0 bank conflict)

void launch_act_quant_fp8_inplace(__nv_bfloat16* x, int rows, int dim, cudaStream_t stream);
void launch_act_quant_fp4_inplace(__nv_bfloat16* x, int rows, int dim, int block_size,
                                  bool use_e4m3_scale, cudaStream_t stream);

void launch_pack_fp4_kv(const __nv_bfloat16* kv_in, uint8_t* kv_fp4_out, uint8_t* kv_scale_out,
                        int n_tokens, int head_dim, cudaStream_t stream);

// Pack BF16 [rows, 128] -> compact 80B/row MXFP4 ([64B E2M1 | 4B UE8M0 | 12B pad]) for native mxf4 Indexer.
void launch_pack_mxfp4_index_128(const __nv_bfloat16* x, uint8_t* out_packed80, int rows,
                                 cudaStream_t stream);

void launch_csa2_sparse_attn(const __nv_bfloat16* q, const __nv_bfloat16* sw_kv,
                             const uint8_t* comp_kv_fp4, const uint8_t* comp_kv_scale,
                             const float* attn_sink, const int32_t* topk_idxs, __nv_bfloat16* out,
                             int seqlen, int n_heads, int head_dim, int sw_len, int comp_len,
                             int total_topk, float softmax_scale, cudaStream_t stream);

void launch_csa2_indexer_scores(const __nv_bfloat16* q_idx, const __nv_bfloat16* k_idx,
                                const __nv_bfloat16* weights, float* scores_out, int seqlen,
                                int comp_len, int n_local_heads, int index_head_dim,
                                float head_weight_scale, cudaStream_t stream,
                                int start_pos = -1, int ratio = 0);

// Native sm_121a 446.83 TFLOPS mxf4.m16n8k64 CSA2 Indexer on 80B/row packed MXFP4 Q/K with optional cand_mask skip.
void launch_csa2_indexer_scores_mxf4(const uint8_t* q_idx80, const uint8_t* k_idx80,
                                     const __nv_bfloat16* weights, float* scores_out, int seqlen,
                                     int comp_len, int n_local_heads, float head_weight_scale,
                                     cudaStream_t stream, int start_pos = -1, int ratio = 0,
                                     const uint8_t* cand_mask = nullptr, int cand_block_size = 0,
                                     size_t cand_mask_row_bytes = 0, bool zero_skipped = false,
                                     const int32_t* comp_len_dev = nullptr, int score_stride = 0);

void launch_csa2_gpu_cand_blocks(const float* scores, uint8_t* cand_mask_out, int seqlen,
                                 int comp_len, int start_pos, int ratio, int block_size,
                                 int topk_blocks, cudaStream_t stream,
                                 const int32_t* pos_dev = nullptr,
                                 const int32_t* comp_len_dev = nullptr,
                                 int score_stride = 0, size_t cand_mask_row_bytes = 0);

void launch_csa2_gpu_topk_merge(const float* scores, const uint8_t* cand_mask, int32_t* out_idxs,
                                int seqlen, int start_pos, int win, int sw_len, int sw_topk,
                                int comp_len, int comp_topk, int ratio, int mode,
                                cudaStream_t stream, int sw_hist_len = -1, int sw_len_delta = 0,
                                int cand_block_size = 0,
                                const int32_t* pos_dev = nullptr,
                                const int32_t* comp_len_dev = nullptr,
                                int score_stride = 0, size_t cand_mask_row_bytes = 0);

void launch_csa2_tree_2branch_topk_merge(const float* scores, int32_t* out_idxs, int total_seqlen,
                                         int start_pos, int len_a, int shared_p, int win, int sw_len,
                                         int sw_topk, int sw_hist_len, int total_comp_len,
                                         int comp_a_end, int fork_g, int comp_topk, int ratio,
                                         int mode, cudaStream_t stream,
                                         const uint8_t* cand_mask = nullptr,
                                         int cand_block_size = 0, size_t cand_mask_row_bytes = 0);

// ============================================================================
// 4b. Multi-Slot Batched CSA2 KV Update, Compressor, Top-K Merge & Sparse Attn
// ============================================================================

struct alignas(16) BatchSwSliceDesc {
    __nv_bfloat16* window_kv;
    __nv_bfloat16* sw_lin;
    int32_t tok_off;
    int32_t seqlen;
    int32_t start_pos;
    int32_t hist_len;
};
static_assert(sizeof(BatchSwSliceDesc) == 32, "BatchSwSliceDesc must be 32B aligned");

struct alignas(16) BatchCompPoolR2Desc {
    float* ring_kv;
    float* ring_sc;
    int32_t tok_off;
    int32_t seqlen;
    int32_t start_pos;
    int32_t group_off;
};
static_assert(sizeof(BatchCompPoolR2Desc) == 32, "BatchCompPoolR2Desc must be 32B aligned");

struct alignas(16) BatchCompGroupScatterDesc {
    uint8_t* dst_fp4;
    uint8_t* dst_scale;
    void* dst_idx_k;   // &kc.index_k[dst_g * row_bytes] (80B packed MXFP4 when D=128, else BF16)
    uint64_t reserved;
};
static_assert(sizeof(BatchCompGroupScatterDesc) == 32, "BatchCompGroupScatterDesc must be 32B aligned");

struct alignas(16) BatchAttnTokenDesc {
    const __nv_bfloat16* sw_kv;
    const uint8_t* comp_kv_fp4;
    const uint8_t* comp_kv_scale;
    const float* idx_scores;
    const uint8_t* cand_mask;
    int32_t* topk_idxs;
    int32_t local_s;
    int32_t start_pos;
    int32_t sw_len;
    int32_t sw_topk;
    int32_t comp_len;
    int32_t comp_topk;
    int32_t sw_hist_len;
    int32_t merge_mode;
};
static_assert(sizeof(BatchAttnTokenDesc) == 80, "BatchAttnTokenDesc must be 80B (16B aligned)");

void launch_csa2_batched_sw_kv(const __nv_bfloat16* kv_norm, const BatchSwSliceDesc* descs,
                               int num_slices, int head_dim, int win, int win_cap,
                               cudaStream_t stream);

void launch_csa2_batched_compressor_pool_r2(const float* raw_kv, const float* raw_sc,
                                            const BatchCompPoolR2Desc* descs,
                                            __nv_bfloat16* pooled_out, int num_slices, int head_dim,
                                            cudaStream_t stream);

void launch_csa2_batched_pack_scatter_kv(const __nv_bfloat16* kv_in, const void* idx_k_in,
                                         const BatchCompGroupScatterDesc* descs,
                                         int total_new_groups, int head_dim, int index_head_dim,
                                         cudaStream_t stream, bool idx_is_packed_mxf4 = false);

void launch_csa2_batched_topk_merge(const BatchAttnTokenDesc* descs, int total_tokens, int win,
                                    int ratio, cudaStream_t stream, int cand_block_size = 0);

void launch_csa2_batched_sparse_attn(const __nv_bfloat16* q, const BatchAttnTokenDesc* descs,
                                     const float* attn_sink, __nv_bfloat16* out, int total_tokens,
                                     int n_heads, int head_dim, int max_total_topk,
                                     float softmax_scale, cudaStream_t stream);

void launch_engram_gate_inject(__nv_bfloat16* x, const __nv_bfloat16* kv, const __nv_bfloat16* q_w,
                               const __nv_bfloat16* k_w, int seqlen, int hc_mult, int dim,
                               float eps, cudaStream_t stream, const uint8_t* image_mask = nullptr);

void launch_parallel_embedding(const int32_t* token_ids, const __nv_bfloat16* embed_weight,
                               __nv_bfloat16* out, int n_tokens, int dim, int vocab_start,
                               int vocab_count, cudaStream_t stream);

struct alignas(16) DSparkStepOut {
    float best_val;
    int32_t best_idx;
    float clogit;
    int32_t second_idx;
    float second_val;
    int32_t pad;
    uint64_t seq;
};

struct alignas(16) DSparkBatchStepOut {
    static constexpr int kMaxBatch = 32;
    float best_vals[kMaxBatch];
    int32_t best_idxs[kMaxBatch];
    float clogits[kMaxBatch];
    uint32_t done_cnt;
    uint32_t pad;
    uint64_t seq;
};

void launch_parallel_embedding_scalar(int32_t token_id, const __nv_bfloat16* embed_weight,
                                      __nv_bfloat16* out, int dim, int vocab_start, int vocab_count,
                                      cudaStream_t stream);

void launch_parallel_embedding_scalar_dev(const int32_t* token_id_dev, const __nv_bfloat16* embed_weight,
                                          __nv_bfloat16* out, int dim, int vocab_start, int vocab_count,
                                          cudaStream_t stream);

void launch_dspark_broadcast_hc_init(const __nv_bfloat16* emb0, const __nv_bfloat16* noise_emb,
                                     __nv_bfloat16* h_out, float* pre_mix_out, int block_size,
                                     int dim, int hc_mult, cudaStream_t stream);

void launch_dspark_batch_broadcast_hc_init(const __nv_bfloat16* c_emb, const __nv_bfloat16* noise_emb,
                                           __nv_bfloat16* h_out, float* pre_mix_out, int C,
                                           int block_size, int dim, int hc_mult, cudaStream_t stream);

void launch_transpose_bf16_rows(const __nv_bfloat16* src, __nv_bfloat16* dst, int C, int src_stride_b,
                                int max_b, int dim, cudaStream_t stream);

void launch_gather_bf16_f32_rows(const __nv_bfloat16* h_src, const float* pm_src,
                                 const int32_t* row_idxs, __nv_bfloat16* h_dst, float* pm_dst,
                                 int n_out, int hc_dim, int hc, cudaStream_t stream);

void launch_dspark_batch_conf_argmax_f32(const float* logits_step, int C, int local_vocab,
                                         int vocab_start, const __nv_bfloat16* x_col_base, int B,
                                         int step_i, const __nv_bfloat16* mk_e, int dim,
                                         int markov_rank, const MappedTensor* conf_proj,
                                         DSparkBatchStepOut* out_dev, uint64_t target_seq,
                                         cudaStream_t stream);

void launch_concat_bf16_rows(const __nv_bfloat16* a, int a_elems, const __nv_bfloat16* b,
                             int b_elems, __nv_bfloat16* out, cudaStream_t stream);

void launch_dspark_conf_argmax_f32(const float* logits_row, int local_vocab, int vocab_start,
                                   const __nv_bfloat16* x_col_row, const __nv_bfloat16* mk_e,
                                   int dim, int markov_rank, const MappedTensor* conf_proj,
                                   DSparkStepOut* out_dev, cudaStream_t stream,
                                   uint64_t target_seq = 0);

void launch_dspark_conf_scalar_f32(const __nv_bfloat16* x_col_row, const __nv_bfloat16* mk_e,
                                   int dim, int markov_rank, const MappedTensor* conf_proj,
                                   DSparkStepOut* out_dev, cudaStream_t stream);

// ============================================================================
// 5. 32-Layer Vision Encoder (ViT + 2D RoPE + Bidirectional SDPA + 3x3 Aligner)
// ============================================================================

void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias_bf16, const float* bias_f32,
                          int rows, int dim, cudaStream_t stream);

void launch_vision_precompute_2d_rope(float* cos_out, float* sin_out, int n_h, int n_w,
                                      int head_dim, float theta, cudaStream_t stream);

void launch_vision_qkv_split_2d_rope(const __nv_bfloat16* qkv, const float* cos_tbl,
                                     const float* sin_tbl, __nv_bfloat16* q_out,
                                     __nv_bfloat16* k_out, __nv_bfloat16* v_out, int n_tokens,
                                     int n_heads, int head_dim, cudaStream_t stream);

void launch_vision_sdpa(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                        __nv_bfloat16* out, int n_tokens, int n_heads, int head_dim, float scale,
                        cudaStream_t stream);

void launch_vision_swiglu_chunk(const __nv_bfloat16* w1_out, __nv_bfloat16* out, int n_tokens,
                                int inter_dim, cudaStream_t stream);

void launch_vision_aligner_unfold(const __nv_bfloat16* x, __nv_bfloat16* out, int n_h, int n_w,
                                  int dim, int r, cudaStream_t stream);

void launch_gelu_exact_bf16(__nv_bfloat16* x, size_t n, cudaStream_t stream);

void launch_splice_image_embeddings(__nv_bfloat16* emb_span, const int8_t* types,
                                    const int32_t* aligner_idx, const __nv_bfloat16* aligner_out,
                                    const __nv_bfloat16* image_start,
                                    const __nv_bfloat16* image_newline,
                                    const __nv_bfloat16* image_end, int span_len, int dim,
                                    cudaStream_t stream);

void release_stream_scratch(cudaStream_t stream);

}  // namespace kernels
}  // namespace spark
