#include "moe_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {
__global__ void moe_group_slots_kernel(
    const int32_t* __restrict__ topk_indices,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int32_t* __restrict__ out_n_groups,
    int32_t* __restrict__ out_group_local_e,
    int32_t* __restrict__ out_group_cnt,
    int32_t* __restrict__ out_group_slots,
    int32_t* __restrict__ out_group_toks) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int ng = 0;
    int16_t e2g[512];
    bool use_lut = (n_local_experts <= 512);
    if (use_lut) {
        for (int e = 0; e < n_local_experts; ++e) e2g[e] = -1;
    }
    for (int slot = 0; slot < n_slots; ++slot) {
        int raw_idx = topk_indices[slot];
        if (raw_idx < 0) continue;
        int local_idx = raw_idx - exp_start;
        if (local_idx < 0 || local_idx >= n_local_experts) continue;
        int g = -1;
        if (use_lut) {
            int cand = e2g[local_idx];
            if (cand >= 0 && out_group_cnt[cand] < MoeGroupScratch::MAX_G) {
                g = cand;
            }
        } else {
            for (int k = 0; k < ng; ++k) {
                if (out_group_local_e[k] == local_idx && out_group_cnt[k] < MoeGroupScratch::MAX_G) {
                    g = k;
                    break;
                }
            }
        }
        if (g < 0) {
            g = ng++;
            out_group_local_e[g] = local_idx;
            out_group_cnt[g] = 0;
            if (use_lut) e2g[local_idx] = static_cast<int16_t>(g);
        }
        int pos = out_group_cnt[g];
        out_group_slots[g * MoeGroupScratch::MAX_G + pos] = slot;
        out_group_toks[g * MoeGroupScratch::MAX_G + pos] = slot / topk;
        out_group_cnt[g] = pos + 1;
    }
    out_n_groups[0] = ng;
}

template <int MAX_G>
__global__ void moe_grouped_w13_swiglu_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_n_groups,
    const int32_t* __restrict__ d_group_local_e,
    const int32_t* __restrict__ d_group_cnt,
    const int32_t* __restrict__ d_group_slots,
    const int32_t* __restrict__ d_group_toks,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ inter_act_out,
    int hidden_size,
    int inter_dim,
    float swiglu_limit) {
    int g = blockIdx.y;
    pdl_wait_producer();
    if (g >= d_n_groups[0]) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_i = blockIdx.x * 4 + warp_id;
    if (row_i >= inter_dim) return;

    int local_idx = d_group_local_e[g];
    int cnt = d_group_cnt[g];
    const int32_t* slots = d_group_slots + g * MAX_G;
    const int32_t* toks  = d_group_toks + g * MAX_G;
    const ExpertWeightDesc& ed = local_experts[local_idx];

    float gv[MAX_G], uv[MAX_G];
    warp_mxfp4_row_grouped<MAX_G>(x, toks, cnt, static_cast<const uint8_t*>(ed.w1_data),
                                  static_cast<const uint8_t*>(ed.w1_scale), row_i, hidden_size, lane, gv);
    warp_mxfp4_row_grouped<MAX_G>(x, toks, cnt, static_cast<const uint8_t*>(ed.w3_data),
                                  static_cast<const uint8_t*>(ed.w3_scale), row_i, hidden_size, lane, uv);
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < MAX_G; ++j) {
            if (j < cnt) {
                float gval = gv[j], uval = uv[j];
                if (swiglu_limit > 0.0f) { uval = fminf(fmaxf(uval, -swiglu_limit), swiglu_limit); gval = fminf(gval, swiglu_limit); }
                int slot = slots[j];
                inter_act_out[static_cast<size_t>(slot) * inter_dim + row_i] =
                    __float2bfloat16((gval / (1.0f + expf(-gval))) * uval * topk_weights[slot]);
            }
        }
    }
    pdl_trigger_next();
}

template <int MAX_G>
__global__ void moe_grouped_w2_reduce_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ inter_act,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_n_groups,
    const int32_t* __restrict__ d_group_local_e,
    const int32_t* __restrict__ d_group_cnt,
    const int32_t* __restrict__ d_group_slots,
    const int32_t* __restrict__ d_group_toks,
    float* __restrict__ y_acc_f32,
    int hidden_size,
    int inter_dim) {
    int g = blockIdx.y;
    pdl_wait_producer();
    if (g >= d_n_groups[0]) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_d = blockIdx.x * 4 + warp_id;
    if (row_d >= hidden_size) return;

    int local_idx = d_group_local_e[g];
    int cnt = d_group_cnt[g];
    const int32_t* slots = d_group_slots + g * MAX_G;
    const int32_t* toks  = d_group_toks + g * MAX_G;
    const ExpertWeightDesc& ed = local_experts[local_idx];

    float yv[MAX_G];
    warp_mxfp4_row_grouped<MAX_G>(inter_act, slots, cnt, static_cast<const uint8_t*>(ed.w2_data),
                                  static_cast<const uint8_t*>(ed.w2_scale), row_d, inter_dim, lane, yv);
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < MAX_G; ++j) {
            if (j < cnt) atomicAdd(&y_acc_f32[static_cast<size_t>(toks[j]) * hidden_size + row_d], yv[j]);
        }
    }
    pdl_trigger_next();
}

// High-occupancy Fused Stage 1:
// - For MXFP4: 1 warp per 1 output row -> Grid = (ceil(inter_dim / 4), topk) -> 576 blocks * 2..3 experts = 1152+ blocks!
// - For EXL3:  1 warp per 16 output rows (all 32 lanes active!) -> Grid = (ceil(inter_dim / 64), topk)
__global__ void moe_decode_w13_swiglu_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ inter_act_out,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit) {
    int slot = blockIdx.y;  // flat [0 .. M*topk - 1]
    int tok  = slot / topk;
    pdl_wait_producer();
    int eid = topk_indices[slot];
    int local_idx = eid - exp_start;
    if (local_idx < 0 || local_idx >= n_local_experts) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_i = blockIdx.x * 4 + warp_id;
    if (row_i >= inter_dim) return;

    const __nv_bfloat16* x_tok = x + static_cast<size_t>(tok) * hidden_size;
    const ExpertWeightDesc& ed = local_experts[local_idx];
    float g = warp_mxfp4_row(x_tok, static_cast<const uint8_t*>(ed.w1_data),
                             static_cast<const uint8_t*>(ed.w1_scale), row_i, hidden_size, lane);
    float u = warp_mxfp4_row(x_tok, static_cast<const uint8_t*>(ed.w3_data),
                             static_cast<const uint8_t*>(ed.w3_scale), row_i, hidden_size, lane);
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
            g = fminf(g, swiglu_limit);
        }
        float act = (g / (1.0f + expf(-g))) * u * topk_weights[slot];
        inter_act_out[static_cast<size_t>(slot) * inter_dim + row_i] = __float2bfloat16(act);
    }
    pdl_trigger_next();
}

__global__ void moe_decode_w2_reduce_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ inter_act,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim) {
    int slot = blockIdx.y;
    int tok  = slot / topk;
    pdl_wait_producer();
    int eid = topk_indices[slot];
    int local_idx = eid - exp_start;
    if (local_idx < 0 || local_idx >= n_local_experts) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_d = blockIdx.x * 4 + warp_id;
    if (row_d >= hidden_size) return;

    const ExpertWeightDesc& ed = local_experts[local_idx];
    const __nv_bfloat16* act_slot = inter_act + static_cast<size_t>(slot) * inter_dim;
    float yv = warp_mxfp4_row(act_slot, static_cast<const uint8_t*>(ed.w2_data),
                              static_cast<const uint8_t*>(ed.w2_scale), row_d, inter_dim, lane);
    if (lane == 0) atomicAdd(&y_acc_f32[static_cast<size_t>(tok) * hidden_size + row_d], yv);
    pdl_trigger_next();
}


}  // namespace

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
    int M) {
    int n_slots = M * topk;
    if (M >= 2 && n_slots <= MoeGroupScratch::MAX_SLOTS) {
        moe_group_scratch().ensure(stream);
        moe_group_slots_kernel<<<1, 1, 0, stream>>>(
            topk_indices, exp_start, n_local_experts, topk, n_slots,
            moe_group_scratch().d_n_groups, moe_group_scratch().d_group_local_e,
            moe_group_scratch().d_group_cnt, moe_group_scratch().d_group_slots,
            moe_group_scratch().d_group_toks);
        dim3 grid((inter_dim + 3) / 4, n_slots);
        launch_pdl(moe_grouped_w13_swiglu_mxfp4_kernel<MoeGroupScratch::MAX_G>, grid, dim3(128), 0, stream,
            x, local_experts, moe_group_scratch().d_n_groups, moe_group_scratch().d_group_local_e,
            moe_group_scratch().d_group_cnt, moe_group_scratch().d_group_slots,
            moe_group_scratch().d_group_toks, topk_weights, inter_act_out,
            hidden_size, inter_dim, swiglu_limit);
        return;
    }
    dim3 grid((inter_dim + 3) / 4, n_slots);
    launch_pdl(moe_decode_w13_swiglu_mxfp4_kernel, grid, dim3(128), 0, stream,
        x, local_experts, topk_indices, topk_weights, inter_act_out,
        exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit);
}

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
    int M) {
    int n_slots = M * topk;
    if (M >= 2 && n_slots <= MoeGroupScratch::MAX_SLOTS) {
        moe_group_scratch().ensure(stream);
        moe_group_slots_kernel<<<1, 1, 0, stream>>>(
            topk_indices, exp_start, n_local_experts, topk, n_slots,
            moe_group_scratch().d_n_groups, moe_group_scratch().d_group_local_e,
            moe_group_scratch().d_group_cnt, moe_group_scratch().d_group_slots,
            moe_group_scratch().d_group_toks);
        dim3 grid((hidden_size + 3) / 4, n_slots);
        launch_pdl(moe_grouped_w2_reduce_mxfp4_kernel<MoeGroupScratch::MAX_G>, grid, dim3(128), 0, stream,
            inter_act, local_experts, moe_group_scratch().d_n_groups, moe_group_scratch().d_group_local_e,
            moe_group_scratch().d_group_cnt, moe_group_scratch().d_group_slots,
            moe_group_scratch().d_group_toks, y_acc_f32, hidden_size, inter_dim);
        return;
    }
    dim3 grid((hidden_size + 3) / 4, n_slots);
    launch_pdl(moe_decode_w2_reduce_mxfp4_kernel, grid, dim3(128), 0, stream,
        inter_act, local_experts, topk_indices, y_acc_f32,
        exp_start, n_local_experts, topk, hidden_size, inter_dim);
}

}  // namespace kernels
}  // namespace spark
