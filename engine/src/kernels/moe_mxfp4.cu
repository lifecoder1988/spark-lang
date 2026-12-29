#include "moe_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

// PDL-enabled fused slot grouping + parallel 128-bit y_acc_f32 zeroing (eliminates 43 non-PDL cudaMemsetAsync drains/step!).
__global__ void moe_group_and_zero_kernel(
    const int32_t* __restrict__ topk_indices,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int32_t* __restrict__ out_n_groups,
    int32_t* __restrict__ out_group_local_e,
    int32_t* __restrict__ out_group_cnt,
    int32_t* __restrict__ out_group_slots,
    int32_t* __restrict__ out_group_toks,
    float* __restrict__ zero_y_acc_f32,
    size_t zero_elems) {
    __shared__ int16_t e2g[512];
    __shared__ int32_t s_raw[MoeGroupScratch::MAX_SLOTS];
    const int tid = threadIdx.x;
    pdl_wait_producer();

    if (zero_y_acc_f32 != nullptr && zero_elems > 0) {
        const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
        const size_t gstride = static_cast<size_t>(gridDim.x) * blockDim.x;
        if (((reinterpret_cast<uintptr_t>(zero_y_acc_f32) & 15u) == 0u) && ((zero_elems & 3u) == 0u)) {
            float4* z4 = reinterpret_cast<float4*>(zero_y_acc_f32);
            const size_t n4 = zero_elems >> 2;
            const float4 zval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (size_t i = gtid; i < n4; i += gstride) z4[i] = zval;
        } else {
            for (size_t i = gtid; i < zero_elems; i += gstride) zero_y_acc_f32[i] = 0.0f;
        }
    }

    if (blockIdx.x == 0) {
        const bool use_lut = (n_local_experts <= 512);
        if (use_lut) {
            for (int e = tid; e < n_local_experts; e += blockDim.x) e2g[e] = -1;
        }
        const bool cache_slots = (n_slots <= MoeGroupScratch::MAX_SLOTS);
        if (cache_slots) {
            for (int s = tid; s < n_slots; s += blockDim.x) s_raw[s] = topk_indices[s];
        }
        __syncthreads();
        if (tid == 0) {
            int ng = 0;
            for (int slot = 0; slot < n_slots; ++slot) {
                int raw_idx = cache_slots ? s_raw[slot] : topk_indices[slot];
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
    }
    pdl_trigger_next();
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
    int row_i = blockIdx.x * 8 + warp_id;  // 256 threads = 8 warps/block -> 2x LPDDR5X MLP!
    if (row_i >= inter_dim) return;

    int local_idx = d_group_local_e[g];
    int cnt = d_group_cnt[g];
    const int32_t* slots = d_group_slots + g * MAX_G;
    const int32_t* toks  = d_group_toks + g * MAX_G;
    const ExpertWeightDesc& ed = local_experts[local_idx];
    const uint8_t* w1p = static_cast<const uint8_t*>(ed.w1_data);
    const uint8_t* w1s = static_cast<const uint8_t*>(ed.w1_scale);
    const uint8_t* w3p = static_cast<const uint8_t*>(ed.w3_data);
    const uint8_t* w3s = static_cast<const uint8_t*>(ed.w3_scale);

    float gv[MAX_G], uv[MAX_G];
    if (cnt == 1) {
        warp_mxfp4_row_w13(x + static_cast<size_t>(toks[0]) * hidden_size,
                           w1p, w1s, w3p, w3s, row_i, hidden_size, lane, gv[0], uv[0]);
    } else if (cnt == 2) {
        warp_mxfp4_row_w13_grouped_exact<2>(x, toks, w1p, w1s, w3p, w3s, row_i, hidden_size, lane, gv, uv);
    } else if (cnt == 3) {
        warp_mxfp4_row_w13_grouped_exact<3>(x, toks, w1p, w1s, w3p, w3s, row_i, hidden_size, lane, gv, uv);
    } else {
        warp_mxfp4_row_w13_grouped_exact<4>(x, toks, w1p, w1s, w3p, w3s, row_i, hidden_size, lane, gv, uv);
    }

    if (lane == 0) {
        for (int j = 0; j < cnt; ++j) {
            float gval = gv[j], uval = uv[j];
            if (swiglu_limit > 0.0f) {
                uval = fminf(fmaxf(uval, -swiglu_limit), swiglu_limit);
                gval = fminf(gval, swiglu_limit);
            }
            int slot = slots[j];
            inter_act_out[static_cast<size_t>(slot) * inter_dim + row_i] =
                __float2bfloat16((gval / (1.0f + expf(-gval))) * uval * topk_weights[slot]);
        }
    }
    pdl_trigger_next();
}

// Grouped MXFP4 w2 kernel (256 threads/block):
//   - STRIDE=8  (quarter-warp/row -> 32 rows/block!) when k_blocks <= 24 && k_blocks % 8 == 0 (TP=3 inter_dim=768 -> k_blocks=24: 100% active lanes!)
//   - STRIDE=16 (half-warp/row    -> 16 rows/block!) when k_blocks <= 32
//   - STRIDE=32 (1 warp/row       ->  8 rows/block)  when k_blocks > 32
template <int MAX_G, int STRIDE>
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

    const int lane = threadIdx.x & 31;
    const int row_in_blk = (STRIDE == 4) ? (threadIdx.x >> 2)
                         : ((STRIDE == 8) ? (threadIdx.x >> 3)
                                          : ((STRIDE == 16) ? (threadIdx.x >> 4) : (threadIdx.x >> 5)));
    constexpr int ROWS_PER_BLK = 256 / STRIDE;
    const int row_d = blockIdx.x * ROWS_PER_BLK + row_in_blk;
    if (row_d >= hidden_size) return;

    int local_idx = d_group_local_e[g];
    int cnt = d_group_cnt[g];
    const int32_t* slots = d_group_slots + g * MAX_G;
    const int32_t* toks  = d_group_toks + g * MAX_G;
    const ExpertWeightDesc& ed = local_experts[local_idx];

    float yv[MAX_G];
    warp_mxfp4_row_grouped<MAX_G, STRIDE>(inter_act, slots, cnt, static_cast<const uint8_t*>(ed.w2_data),
                                          static_cast<const uint8_t*>(ed.w2_scale), row_d, inter_dim, lane, yv);
    const bool is_leader = (STRIDE == 4) ? ((lane & 3) == 0)
                         : ((STRIDE == 8) ? ((lane & 7) == 0)
                                          : ((STRIDE == 16) ? ((lane & 15) == 0) : (lane == 0)));
    if (is_leader) {
        for (int j = 0; j < cnt; ++j) {
            atomicAdd(&y_acc_f32[static_cast<size_t>(toks[j]) * hidden_size + row_d], yv[j]);
        }
    }
    pdl_trigger_next();
}

// Single-pass fused w1 + w3 MXFP4 M=1 Decode / large-slot fallback kernel (256 threads = 8 warps/block + register prefetch!).
__global__ void moe_decode_w13_swiglu_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ inter_act_out,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int hidden_size,
    int inter_dim,
    float swiglu_limit) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_i = blockIdx.x * 8 + warp_id;
    pdl_wait_producer();
    if (row_i < inter_dim) {
        for (int slot = blockIdx.y; slot < n_slots; slot += gridDim.y) {
            int eid = topk_indices[slot];
            if (eid < 0) continue;
            int local_idx = eid - exp_start;
            if (local_idx < 0 || local_idx >= n_local_experts) continue;

            int tok = slot / topk;
            const __nv_bfloat16* x_tok = x + static_cast<size_t>(tok) * hidden_size;
            const ExpertWeightDesc& ed = local_experts[local_idx];
            float g = 0.0f, u = 0.0f;
            warp_mxfp4_row_w13(x_tok,
                               static_cast<const uint8_t*>(ed.w1_data), static_cast<const uint8_t*>(ed.w1_scale),
                               static_cast<const uint8_t*>(ed.w3_data), static_cast<const uint8_t*>(ed.w3_scale),
                               row_i, hidden_size, lane, g, u);
            if (lane == 0) {
                if (swiglu_limit > 0.0f) {
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                    g = fminf(g, swiglu_limit);
                }
                float act = (g / (1.0f + expf(-g))) * u * topk_weights[slot];
                inter_act_out[static_cast<size_t>(slot) * inter_dim + row_i] = __float2bfloat16(act);
            }
        }
    }
    pdl_trigger_next();
}

// 100%-Active-Lane, ZERO-Atomic, Deterministic + Shared-Expert-Fused MXFP4 w2 kernel for M=1 Decode (256 threads)!
// Stages active expert pointers in __shared__ once per CTA (saving 32 regs/thread) + division-free stride stepping:
//   - TP=3 (6 experts x 24 = 144 blocks): STRIDE=16 -> 9 exact iters (320 CTAs, 0% idle lanes)
//   - TP=2 (6 experts x 36 = 216 blocks): STRIDE=8  -> 27 exact iters (160 CTAs, 0% idle lanes)
template <int STRIDE>
__global__ void moe_decode_w2_det_mxfp4_kernel(
    const __nv_bfloat16* __restrict__ inter_act,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ shared_out_f32,
    float* __restrict__ y_acc_f32,
    __nv_bfloat16* __restrict__ y_out_bf16,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim) {
    __shared__ const uint8_t* s_w2_data[16];
    __shared__ const uint8_t* s_w2_scale[16];
    __shared__ int32_t s_slot[16];
    __shared__ int32_t s_n_active;

    pdl_wait_producer();
    if (threadIdx.x == 0) {
        int na = 0;
        for (int k = 0; k < topk; ++k) {
            const int raw_idx = topk_indices[k];
            if (raw_idx < 0) continue;
            const int local_idx = raw_idx - exp_start;
            if (local_idx >= 0 && local_idx < n_local_experts) {
                const ExpertWeightDesc& ed = local_experts[local_idx];
                s_w2_data[na] = static_cast<const uint8_t*>(ed.w2_data);
                s_w2_scale[na] = static_cast<const uint8_t*>(ed.w2_scale);
                s_slot[na] = k;
                ++na;
            }
        }
        s_n_active = na;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int lane_in = (STRIDE == 8) ? (lane & 7) : ((STRIDE == 16) ? (lane & 15) : lane);
    constexpr int ROWS_PER_BLK = 256 / STRIDE;
    const int row_in_blk = (STRIDE == 8) ? (threadIdx.x >> 3) : ((STRIDE == 16) ? (threadIdx.x >> 4) : (threadIdx.x >> 5));
    const int row_d = blockIdx.x * ROWS_PER_BLK + row_in_blk;

    if (row_d < hidden_size) {
        const int n_active = s_n_active;
        const int k_blocks = inter_dim >> 5;
        const int total_blks = n_active * k_blocks;
        const size_t w_row_off = static_cast<size_t>(row_d) * (inter_dim >> 1);
        const size_t s_row_off = static_cast<size_t>(row_d) * k_blocks;

        float acc = 0.0f;
        if (lane_in < total_blks) {
            int cur_a = lane_in / k_blocks;
            int cur_kb = lane_in - cur_a * k_blocks;
            uint4 pk = moe_ld_cs_u4(reinterpret_cast<const uint4*>(s_w2_data[cur_a] + w_row_off) + cur_kb);
            uint8_t sc_b = __ldg(s_w2_scale[cur_a] + s_row_off + cur_kb);
            int cur_slot = s_slot[cur_a];
            for (int idx = lane_in; idx < total_blks; idx += STRIDE) {
                const int nidx = idx + STRIDE;
                uint4 pk_n = make_uint4(0, 0, 0, 0);
                uint8_t sc_n = 255u;
                int nxt_a = cur_a;
                int nxt_kb = cur_kb + STRIDE;
                int nxt_slot = 0;
                if (nidx < total_blks) {
                    while (nxt_kb >= k_blocks) {
                        nxt_kb -= k_blocks;
                        ++nxt_a;
                    }
                    nxt_slot = s_slot[nxt_a];
                    pk_n = moe_ld_cs_u4(reinterpret_cast<const uint4*>(s_w2_data[nxt_a] + w_row_off) + nxt_kb);
                    sc_n = __ldg(s_w2_scale[nxt_a] + s_row_off + nxt_kb);
                }
                const uint4* xm8 = reinterpret_cast<const uint4*>(
                    inter_act + static_cast<size_t>(cur_slot) * inter_dim);
                uint4 xv[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) xv[g] = __ldg(xm8 + cur_kb * 4 + g);
                acc += mxfp4_dot_block32(xv, pk, moe_ue8m0_decode(sc_b));
                pk = pk_n;
                sc_b = sc_n;
                cur_a = nxt_a;
                cur_slot = nxt_slot;
                cur_kb = nxt_kb;
            }
        }

        float sum = (STRIDE == 8) ? quarter_warp_sum(acc)
                  : ((STRIDE == 16) ? half_warp_sum(acc, lane) : moe_warp_sum(acc));
        if (lane_in == 0) {
            if (shared_out_f32) sum += shared_out_f32[row_d];
            if (y_out_bf16) {
                y_out_bf16[row_d] = __float2bfloat16_rn(sum);
            } else {
                y_acc_f32[row_d] = sum;
            }
        }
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
    int n_slots,
    int hidden_size,
    int inter_dim) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_d = blockIdx.x * 4 + warp_id;
    pdl_wait_producer();
    if (row_d < hidden_size) {
        for (int slot = blockIdx.y; slot < n_slots; slot += gridDim.y) {
            int eid = topk_indices[slot];
            if (eid < 0) continue;
            int local_idx = eid - exp_start;
            if (local_idx < 0 || local_idx >= n_local_experts) continue;

            int tok = slot / topk;
            const ExpertWeightDesc& ed = local_experts[local_idx];
            const __nv_bfloat16* act_slot = inter_act + static_cast<size_t>(slot) * inter_dim;
            float yv = warp_mxfp4_row(act_slot, static_cast<const uint8_t*>(ed.w2_data),
                                      static_cast<const uint8_t*>(ed.w2_scale), row_d, inter_dim, lane);
            if (lane == 0) atomicAdd(&y_acc_f32[static_cast<size_t>(tok) * hidden_size + row_d], yv);
        }
    }
    pdl_trigger_next();
}

// PDL-enabled vectorized epilogue: y_out_bf16[i] = bf16(y_acc_f32[i] + shared_out_f32[i]) or in-place y_acc_f32 += shared
__global__ void moe_fuse_shared_epilogue_kernel(
    float* __restrict__ y_acc_f32,
    const float* __restrict__ shared_out_f32,
    __nv_bfloat16* __restrict__ y_out_bf16,
    size_t n) {
    pdl_wait_producer();
    const bool vec4 = ((n & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(y_acc_f32) & 15u) == 0u) &&
                      (!shared_out_f32 || ((reinterpret_cast<uintptr_t>(shared_out_f32) & 15u) == 0u)) &&
                      (!y_out_bf16 || ((reinterpret_cast<uintptr_t>(y_out_bf16) & 7u) == 0u));
    if (vec4) {
        const size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i4 < (n >> 2)) {
            float4 yv = reinterpret_cast<const float4*>(y_acc_f32)[i4];
            if (shared_out_f32) {
                const float4 sv = reinterpret_cast<const float4*>(shared_out_f32)[i4];
                yv.x += sv.x; yv.y += sv.y; yv.z += sv.z; yv.w += sv.w;
            }
            if (y_out_bf16) {
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(y_out_bf16) + (i4 << 1);
                dst2[0] = __float22bfloat162_rn(make_float2(yv.x, yv.y));
                dst2[1] = __float22bfloat162_rn(make_float2(yv.z, yv.w));
            } else {
                reinterpret_cast<float4*>(y_acc_f32)[i4] = yv;
            }
        }
    } else {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n) {
            float v = y_acc_f32[i] + (shared_out_f32 ? shared_out_f32[i] : 0.0f);
            if (y_out_bf16) {
                y_out_bf16[i] = __float2bfloat16_rn(v);
            } else {
                y_acc_f32[i] = v;
            }
        }
    }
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
    int M,
    float* zero_y_acc_f32) {
    if (M <= 0 || hidden_size <= 0) return;
    const size_t zero_elems = static_cast<size_t>(M) * static_cast<size_t>(hidden_size);
    if (topk <= 0 || n_local_experts <= 0 || inter_dim <= 0) {
        if (zero_y_acc_f32 != nullptr) {
            SPARK_CUDA_CHECK(cudaMemsetAsync(zero_y_acc_f32, 0, zero_elems * sizeof(float), stream));
        }
        return;
    }
    if ((hidden_size % 32) != 0) {
        throw std::invalid_argument("launch_moe_decode_w13_swiglu_mxfp4: hidden_size must be a multiple of 32");
    }
    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 > INT_MAX) {
        throw std::invalid_argument("launch_moe_decode_w13_swiglu_mxfp4: M * topk overflow");
    }
    const int n_slots = static_cast<int>(n_slots64);
    if (M >= 2 && n_slots <= MoeGroupScratch::MAX_SLOTS) {
        auto& sc = moe_group_scratch(stream);
        sc.ensure(stream);
        const int g_blocks = (zero_y_acc_f32 != nullptr) ? 8 : 1;
        launch_pdl(moe_group_and_zero_kernel, dim3(g_blocks), dim3(256), 0, stream,
            topk_indices, exp_start, n_local_experts, topk, n_slots,
            sc.d_n_groups, sc.d_group_local_e,
            sc.d_group_cnt, sc.d_group_slots,
            sc.d_group_toks, zero_y_acc_f32, zero_elems);
        dim3 grid((inter_dim + 7) / 8, n_slots);
        launch_pdl(moe_grouped_w13_swiglu_mxfp4_kernel<MoeGroupScratch::MAX_G>, grid, dim3(256), 0, stream,
            x, local_experts, sc.d_n_groups, sc.d_group_local_e,
            sc.d_group_cnt, sc.d_group_slots,
            sc.d_group_toks, topk_weights, inter_act_out,
            hidden_size, inter_dim, swiglu_limit);
        return;
    }
    if (zero_y_acc_f32 != nullptr) {
        SPARK_CUDA_CHECK(cudaMemsetAsync(zero_y_acc_f32, 0, zero_elems * sizeof(float), stream));
    }
    dim3 grid((inter_dim + 7) / 8, std::min(n_slots, 65535));
    launch_pdl(moe_decode_w13_swiglu_mxfp4_kernel, grid, dim3(256), 0, stream,
        x, local_experts, topk_indices, topk_weights, inter_act_out,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit);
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
    int M,
    bool reuse_groups,
    const float* shared_out_f32,
    __nv_bfloat16* y_out_bf16,
    cudaEvent_t wait_ev_before_reduce) {
    if (M <= 0 || hidden_size <= 0) return;
    if (topk <= 0 || n_local_experts <= 0 || inter_dim <= 0) {
        if (wait_ev_before_reduce) {
            SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
        }
        if (shared_out_f32 || y_out_bf16) {
            size_t total = static_cast<size_t>(M) * hidden_size;
            int blocks = static_cast<int>((total + 255) / 256);
            launch_pdl(moe_fuse_shared_epilogue_kernel, dim3(blocks), dim3(256), 0, stream,
                y_acc_f32, shared_out_f32, y_out_bf16, total);
        }
        return;
    }
    if ((inter_dim % 32) != 0) {
        throw std::invalid_argument("launch_moe_decode_w2_reduce_mxfp4: inter_dim must be a multiple of 32");
    }
    // M=1 deterministic zero-atomic 100%-active-lane fast path (256 threads + 1-step prefetch + shared_out/BF16 fusion!)
    if (M == 1 && topk <= 16) {
        if (wait_ev_before_reduce) {
            SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
        }
        const int k_blocks = inter_dim >> 5;
        if (((topk * k_blocks) % 16 == 0) && ((topk * k_blocks) % 32 != 0)) {
            dim3 grid((hidden_size + 15) / 16, 1);
            launch_pdl(moe_decode_w2_det_mxfp4_kernel<16>, grid, dim3(256), 0, stream,
                inter_act, local_experts, topk_indices, shared_out_f32, y_acc_f32, y_out_bf16,
                exp_start, n_local_experts, topk, hidden_size, inter_dim);
        } else if (((topk * k_blocks) % 8 == 0) && ((topk * k_blocks) % 32 != 0)) {
            dim3 grid((hidden_size + 31) / 32, 1);
            launch_pdl(moe_decode_w2_det_mxfp4_kernel<8>, grid, dim3(256), 0, stream,
                inter_act, local_experts, topk_indices, shared_out_f32, y_acc_f32, y_out_bf16,
                exp_start, n_local_experts, topk, hidden_size, inter_dim);
        } else {
            dim3 grid((hidden_size + 7) / 8, 1);
            launch_pdl(moe_decode_w2_det_mxfp4_kernel<32>, grid, dim3(256), 0, stream,
                inter_act, local_experts, topk_indices, shared_out_f32, y_acc_f32, y_out_bf16,
                exp_start, n_local_experts, topk, hidden_size, inter_dim);
        }
        return;
    }

    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 > INT_MAX) {
        throw std::invalid_argument("launch_moe_decode_w2_reduce_mxfp4: M * topk overflow");
    }
    const int n_slots = static_cast<int>(n_slots64);
    if (M >= 2 && n_slots <= MoeGroupScratch::MAX_SLOTS) {
        auto& sc = moe_group_scratch(stream);
        sc.ensure(stream);
        if (!reuse_groups) {
            launch_pdl(moe_group_and_zero_kernel, dim3(1), dim3(256), 0, stream,
                topk_indices, exp_start, n_local_experts, topk, n_slots,
                sc.d_n_groups, sc.d_group_local_e,
                sc.d_group_cnt, sc.d_group_slots,
                sc.d_group_toks, static_cast<float*>(nullptr), static_cast<size_t>(0));
        }
        const int k_blocks = inter_dim >> 5;
        if (k_blocks <= 32 && (k_blocks % 8 == 0)) {
            dim3 grid((hidden_size + 31) / 32, n_slots);
            launch_pdl(moe_grouped_w2_reduce_mxfp4_kernel<MoeGroupScratch::MAX_G, 8>, grid, dim3(256), 0, stream,
                inter_act, local_experts, sc.d_n_groups, sc.d_group_local_e,
                sc.d_group_cnt, sc.d_group_slots,
                sc.d_group_toks, y_acc_f32, hidden_size, inter_dim);
        } else if (k_blocks <= 48 && (k_blocks % 4 == 0)) {
            dim3 grid((hidden_size + 63) / 64, n_slots);
            launch_pdl(moe_grouped_w2_reduce_mxfp4_kernel<MoeGroupScratch::MAX_G, 4>, grid, dim3(256), 0, stream,
                inter_act, local_experts, sc.d_n_groups, sc.d_group_local_e,
                sc.d_group_cnt, sc.d_group_slots,
                sc.d_group_toks, y_acc_f32, hidden_size, inter_dim);
        } else if (k_blocks <= 32) {
            dim3 grid((hidden_size + 15) / 16, n_slots);
            launch_pdl(moe_grouped_w2_reduce_mxfp4_kernel<MoeGroupScratch::MAX_G, 16>, grid, dim3(256), 0, stream,
                inter_act, local_experts, sc.d_n_groups, sc.d_group_local_e,
                sc.d_group_cnt, sc.d_group_slots,
                sc.d_group_toks, y_acc_f32, hidden_size, inter_dim);
        } else {
            dim3 grid((hidden_size + 7) / 8, n_slots);
            launch_pdl(moe_grouped_w2_reduce_mxfp4_kernel<MoeGroupScratch::MAX_G, 32>, grid, dim3(256), 0, stream,
                inter_act, local_experts, sc.d_n_groups, sc.d_group_local_e,
                sc.d_group_cnt, sc.d_group_slots,
                sc.d_group_toks, y_acc_f32, hidden_size, inter_dim);
        }
    } else {
        dim3 grid((hidden_size + 3) / 4, std::min(n_slots, 65535));
        launch_pdl(moe_decode_w2_reduce_mxfp4_kernel, grid, dim3(128), 0, stream,
            inter_act, local_experts, topk_indices, y_acc_f32,
            exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim);
    }

    if (shared_out_f32 || y_out_bf16) {
        if (wait_ev_before_reduce) {
            SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
        }
        size_t total = static_cast<size_t>(M) * hidden_size;
        const bool vec4 = ((total & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(y_acc_f32) & 15u) == 0u) &&
                          (!shared_out_f32 || ((reinterpret_cast<uintptr_t>(shared_out_f32) & 15u) == 0u)) &&
                          (!y_out_bf16 || ((reinterpret_cast<uintptr_t>(y_out_bf16) & 7u) == 0u));
        size_t work = vec4 ? (total >> 2) : total;
        int blocks = static_cast<int>((work + 255) / 256);
        launch_pdl(moe_fuse_shared_epilogue_kernel, dim3(blocks), dim3(256), 0, stream,
            y_acc_f32, shared_out_f32, y_out_bf16, total);
    }
}

}  // namespace kernels
}  // namespace spark
