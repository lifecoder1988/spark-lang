#pragma once

#include "moe_internal.cuh"

namespace spark {
namespace kernels {

void launch_moe_slot_reduce_impl(
    const float* slot_y,
    const int32_t* topk_indices,
    const float* shared_out_f32,
    float* y_out_f32,
    __nv_bfloat16* y_out_bf16,
    int M, int topk, int hidden_size, int exp_start, int n_local_experts,
    cudaStream_t stream);

namespace detail {

static __device__ __forceinline__ uint4 moe_decode_ld_cs_u4_safe(const uint8_t* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        return moe_ld_cs_u4(reinterpret_cast<const uint4*>(ptr));
    }
    auto rd32 = [&](int off) -> uint32_t {
        if ((reinterpret_cast<uintptr_t>(ptr + off) & 3u) == 0u) {
            return __ldcs(reinterpret_cast<const uint32_t*>(ptr + off));
        }
        return static_cast<uint32_t>(__ldg(ptr + off + 0)) |
               (static_cast<uint32_t>(__ldg(ptr + off + 1)) << 8) |
               (static_cast<uint32_t>(__ldg(ptr + off + 2)) << 16) |
               (static_cast<uint32_t>(__ldg(ptr + off + 3)) << 24);
    };
    return make_uint4(rd32(0), rd32(4), rd32(8), rd32(12));
}

void launch_moe_u4_w13_s1_from_list(
    int rb,
    bool tail,
    bool use_pdl,
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const MoeGroupScratch& sc,
    const float* topk_weights,
    __nv_bfloat16* inter_act_out,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int uniform_bpw_x100,
    cudaStream_t stream);

void launch_moe_u4_w2_s1_from_list(
    int rb,
    bool tail,
    bool use_det,
    bool use_pdl,
    const __nv_bfloat16* inter_act,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const MoeGroupScratch& sc,
    float* w2_dst,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int hidden_size,
    int inter_dim,
    int uniform_bpw_x100,
    cudaStream_t stream);

void launch_moe_epilogue_add_cast(
    float* y_acc_f32,
    const float* shared_out_f32,
    __nv_bfloat16* y_out_bf16,
    size_t tot,
    cudaStream_t stream);

void launch_moe_decode_multi_w13(
    int rb,
    bool tail,
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    __nv_bfloat16* inter_act_out,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int uniform_bpw_x100,
    cudaStream_t stream);

void launch_moe_decode_multi_w2(
    int rb,
    bool tail,
    bool use_det,
    bool reuse_split,
    const __nv_bfloat16* inter_act,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    float* w2_dst,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int hidden_size,
    int inter_dim,
    int uniform_bpw_x100,
    MoeGroupScratch& sc,
    cudaStream_t stream);

}  // namespace detail
}  // namespace kernels
}  // namespace spark
