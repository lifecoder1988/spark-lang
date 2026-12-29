#include "moe_decode_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

template <int RB_CONST>
__device__ __forceinline__ float exl3_dot_row16_s1_shfl(
    uint32_t lo,
    uint32_t hi,
    float xrot_lane,
    int hw_base,
    const float* __restrict__ s_lut) {
    uint32_t state = kExl3InitState;
    float dot = 0.0f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int prev_b = exl3_col_bit_offset(c, RB_CONST);
        const int next_b = exl3_col_bit_offset(c + 1, RB_CONST);
        const int kbits = next_b - prev_b;
        const uint32_t mask = (1u << kbits) - 1u;
        uint32_t bits = (next_b <= 32) ? ((lo >> prev_b) & mask)
                      : ((prev_b >= 32) ? ((hi >> (prev_b - 32)) & mask)
                                        : (__funnelshift_r(lo, hi, prev_b) & mask));
        state = ((state << kbits) | bits) & 0xFFFFu;
        uint32_t idx = (state * 2654435761u) >> 24;
        const float xc = __shfl_sync(0xFFFFFFFFu, xrot_lane, hw_base + c);
        dot = fmaf(s_lut[idx], xc, dot);
    }
    return dot;
}

// 256-thread Double-Buffered 128-bit uint4 Coalesced EXL3 Evaluator (Singleton cnt=1, zero s_xrot SMEM!)
// Verified 232.4+ GB/s on cold GB10 DRAM (ld.global.cs streaming evict, 32-bit funnelshift, __shfl_sync xrot!).
template <int ROW_BITS, bool HAS_K_TAIL>
__device__ __forceinline__ float block_exl3_u4_dbuf_s1(
    const __nv_bfloat16* __restrict__ x,
    const void* w_data,
    const void* w_scale,
    const void* w_aux,
    uint32_t flags,
    int row_bits_rt,
    int nt,
    int N,
    int K,
    int tid,
    int warp_id,
    int lane16,
    int hw,
    int hw_id,
    const float* __restrict__ s_lut,
    uint32_t s_tiles[2][16 * ((ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32)],
    float s_sc[2][16],
    float s_red[8][16]) {
    const int row_bits = (ROW_BITS > 0) ? ROW_BITS : row_bits_rt;
    if constexpr (ROW_BITS == 0) {
        if (row_bits < 16 || row_bits > 64 || (row_bits & 3) != 0) return 0.0f;
    }
    const int tile_bytes = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 3) : ((16 * row_bits) >> 3);
    const int n_words = tile_bytes >> 2;
    const int n_u4 = tile_bytes;

    const uint8_t* tiles = static_cast<const uint8_t*>(w_data);
    const __half* scales = static_cast<const __half*>(w_scale);
    const int8_t* su = (w_aux && (flags & 1u)) ? static_cast<const int8_t*>(w_aux) : nullptr;
    const int8_t* sv = su ? (su + N) : nullptr;

    const int n_tiles_k = K >> 4;
    const size_t row_tile_base = static_cast<size_t>(nt) * n_tiles_k;
    const int hw_base = hw << 4;
    float y_rot = 0.0f;

    {
        int rem0 = n_tiles_k;
        int nu4 = (HAS_K_TAIL && rem0 < 16) ? ((rem0 * tile_bytes) >> 4) : n_u4;
        int nlim = (HAS_K_TAIL && rem0 < 16) ? rem0 : 16;
        const uint8_t* t_ptr = tiles + row_tile_base * tile_bytes;
        if (tid < nu4) reinterpret_cast<uint4*>(s_tiles[0])[tid] = moe_decode_ld_cs_u4_safe(t_ptr + tid * 16);
        if (tid < nlim) s_sc[0][tid] = __half2float(__ldg(scales + row_tile_base + tid));
    }
    __syncthreads();

    int cur = 0;
    for (int kt0 = 0; kt0 < n_tiles_k; kt0 += 16) {
        int nxt = cur ^ 1;
        int nrem = n_tiles_k - (kt0 + 16);
        uint4 pref_v = make_uint4(0, 0, 0, 0);
        float pref_sc = 0.0f;
        int next_nu4 = n_u4, next_nlim = 16;
        if (nrem > 0) {
            if constexpr (HAS_K_TAIL) {
                if (nrem < 16) {
                    next_nu4 = (nrem * tile_bytes) >> 4;
                    next_nlim = nrem;
                }
            }
            const uint8_t* t_ptr = tiles + (row_tile_base + kt0 + 16) * tile_bytes;
            if (tid < next_nu4) pref_v = moe_decode_ld_cs_u4_safe(t_ptr + tid * 16);
            if (tid < next_nlim) pref_sc = __half2float(__ldg(scales + row_tile_base + kt0 + 16 + tid));
        }

        const int crem = n_tiles_k - kt0;
        const bool active_hw = (!HAS_K_TAIL || hw_id < crem);
        float xrot_lane = 0.0f;
        if (active_hw) {
            int kt = kt0 + hw_id;
            float xv = __bfloat162float(__ldg(x + kt * 16 + lane16));
            if (sv) xv *= static_cast<float>(__ldg(sv + kt * 16 + lane16));
            xrot_lane = moe_fwht16(xv, lane16);
        }

        // All 32 lanes participate in __shfl_sync (safe even when upper half-warp is inactive on tail!).
        uint32_t lo = 0u, hi = 0u;
        float sc = 0.0f;
        if (active_hw) {
            const uint32_t* st = s_tiles[cur] + hw_id * n_words;
            sc = s_sc[cur][hw_id];
            moe_extract_smem_u32x2(st, n_words, lane16 * row_bits, lo, hi);
        }
        float dot = 0.0f;
        if constexpr (ROW_BITS > 0) {
            dot = exl3_dot_row16_s1_shfl<ROW_BITS>(lo, hi, xrot_lane, hw_base, s_lut);
        } else if (row_bits == 40) {
            dot = exl3_dot_row16_s1_shfl<40>(lo, hi, xrot_lane, hw_base, s_lut);
        } else if (row_bits == 44) {
            dot = exl3_dot_row16_s1_shfl<44>(lo, hi, xrot_lane, hw_base, s_lut);
        } else if (row_bits == 48) {
            dot = exl3_dot_row16_s1_shfl<48>(lo, hi, xrot_lane, hw_base, s_lut);
        } else {
            uint32_t state = kExl3InitState;
            int prev_b = 0;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int next_b = exl3_col_bit_offset(c + 1, row_bits);
                const int kbits = next_b - prev_b;
                const uint32_t mask = (1u << kbits) - 1u;
                uint32_t bits = (next_b <= 32) ? ((lo >> prev_b) & mask)
                              : ((prev_b >= 32) ? ((hi >> (prev_b - 32)) & mask)
                                                : (__funnelshift_r(lo, hi, prev_b) & mask));
                prev_b = next_b;
                state = ((state << kbits) | bits) & 0xFFFFu;
                uint32_t idx = (state * 2654435761u) >> 24;
                const float xc = __shfl_sync(0xFFFFFFFFu, xrot_lane, hw_base + c);
                dot = fmaf(s_lut[idx], xc, dot);
            }
        }
        if (active_hw) {
            y_rot = fmaf(dot, sc, y_rot);
        }

        if (nrem > 0) {
            if (tid < next_nu4) reinterpret_cast<uint4*>(s_tiles[nxt])[tid] = pref_v;
            if (tid < next_nlim) s_sc[nxt][tid] = pref_sc;
        }
        __syncthreads();
        cur = nxt;
    }

    y_rot += __shfl_down_sync(0xffffffff, y_rot, 16);
    if (hw == 0) s_red[warp_id][lane16] = y_rot;
    __syncthreads();

    float yv = 0.0f;
    if (warp_id == 0) {
        float tot = (hw == 0)
            ? ((s_red[0][lane16] + s_red[1][lane16] + s_red[2][lane16] + s_red[3][lane16]) +
               (s_red[4][lane16] + s_red[5][lane16] + s_red[6][lane16] + s_red[7][lane16]))
            : 0.0f;
        yv = moe_fwht16(tot, lane16);
        if (hw == 0 && su && (nt * 16 + lane16) < N) {
            yv *= static_cast<float>(__ldg(su + nt * 16 + lane16));
        }
    }
    __syncthreads();
    return yv;
}

template <int ROW_BITS, bool FROM_LIST, bool HAS_K_TAIL>
__global__ void __launch_bounds__(256, (ROW_BITS > 0 ? 4 : 3)) moe_u4_w13_exl3_s1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ d_n_s1,
    const int32_t* __restrict__ d_s1_e,
    const int32_t* __restrict__ d_s1_slot,
    const int32_t* __restrict__ d_s1_tok,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ inter_act_out,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int uniform_bpw_x100) {
    int nt = blockIdx.x;
    int tid = threadIdx.x;
    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    __shared__ float s_lut[256];
    __shared__ uint32_t s_tiles[2][16 * MAX_WORDS];
    __shared__ float s_sc[2][16];
    __shared__ float s_red[8][16];
    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);
    pdl_wait_producer();
    if (nt * 16 >= inter_dim) {
        pdl_trigger_next();
        return;
    }
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int lane16 = lane & 15;
    int hw = lane >> 4;
    int hw_id = warp_id * 2 + hw;

    const int y_lim = FROM_LIST ? d_n_s1[0] : n_slots;
    for (int by = blockIdx.y; by < y_lim; by += gridDim.y) {
        int local_idx, slot, tok;
        if constexpr (FROM_LIST) {
            local_idx = d_s1_e[by];
            slot = d_s1_slot[by];
            tok = d_s1_tok[by];
        } else {
            slot = by;
            int eid = topk_indices[slot];
            if (eid < 0) continue;
            local_idx = eid - exp_start;
            if (local_idx < 0 || local_idx >= n_local_experts) continue;
            tok = slot / topk;
        }

        const __nv_bfloat16* x_tok = x + static_cast<size_t>(tok) * hidden_size;
        const ExpertWeightDesc& ed = local_experts[local_idx];
        if constexpr (ROW_BITS == 0) {
            if (ed.dtype == static_cast<uint32_t>(TensorDType::MXFP4_UE8M0)) {
                for (int r = warp_id; r < 16; r += 8) {
                    int row_i = nt * 16 + r;
                    if (row_i >= inter_dim) break;
                    float g = 0.0f, u = 0.0f;
                    warp_mxfp4_row_w13(x_tok,
                                       static_cast<const uint8_t*>(ed.w1_data), static_cast<const uint8_t*>(ed.w1_scale),
                                       static_cast<const uint8_t*>(ed.w3_data), static_cast<const uint8_t*>(ed.w3_scale),
                                       row_i, hidden_size, lane, g, u);
                    if (lane == 0) {
                        if (swiglu_limit > 0.0f) { u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit); g = fminf(g, swiglu_limit); }
                        inter_act_out[static_cast<size_t>(slot) * inter_dim + row_i] =
                            __float2bfloat16((g / (1.0f + expf(-g))) * u * topk_weights[slot]);
                    }
                }
                continue;
            }
        }
        const int eff_bpw = (ROW_BITS > 0) ? 0 : ((uniform_bpw_x100 > 0) ? uniform_bpw_x100 : static_cast<int>(ed.bpw_x100));
        const int row_bits_rt = (ROW_BITS > 0) ? ROW_BITS : ((16 * eff_bpw) / 100);
        float g = block_exl3_u4_dbuf_s1<ROW_BITS, HAS_K_TAIL>(x_tok, ed.w1_data, ed.w1_scale, ed.w1_aux, ed.flags, row_bits_rt, nt, inter_dim, hidden_size, tid, warp_id, lane16, hw, hw_id, s_lut, s_tiles, s_sc, s_red);
        float u = block_exl3_u4_dbuf_s1<ROW_BITS, HAS_K_TAIL>(x_tok, ed.w3_data, ed.w3_scale, ed.w3_aux, ed.flags, row_bits_rt, nt, inter_dim, hidden_size, tid, warp_id, lane16, hw, hw_id, s_lut, s_tiles, s_sc, s_red);
        if (warp_id == 0 && hw == 0) {
            int out_i = nt * 16 + lane16;
            if (out_i < inter_dim) {
                if (swiglu_limit > 0.0f) { u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit); g = fminf(g, swiglu_limit); }
                inter_act_out[static_cast<size_t>(slot) * inter_dim + out_i] = __float2bfloat16((g / (1.0f + expf(-g))) * u * topk_weights[slot]);
            }
        }
    }
    pdl_trigger_next();
}

template <int ROW_BITS, bool FROM_LIST, bool HAS_K_TAIL, bool WRITE_SLOTS = false>
__global__ void __launch_bounds__(256, 3) moe_u4_w2_exl3_s1_kernel(
    const __nv_bfloat16* __restrict__ inter_act,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ d_n_s1,
    const int32_t* __restrict__ d_s1_e,
    const int32_t* __restrict__ d_s1_slot,
    const int32_t* __restrict__ d_s1_tok,
    float* __restrict__ y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int hidden_size,
    int inter_dim,
    int uniform_bpw_x100) {
    int nt = blockIdx.x;
    int tid = threadIdx.x;
    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    __shared__ float s_lut[256];
    __shared__ uint32_t s_tiles[2][16 * MAX_WORDS];
    __shared__ float s_sc[2][16];
    __shared__ float s_red[8][16];
    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);
    pdl_wait_producer();
    if (nt * 16 >= hidden_size) {
        pdl_trigger_next();
        return;
    }
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int lane16 = lane & 15;
    int hw = lane >> 4;
    int hw_id = warp_id * 2 + hw;

    const int y_lim = FROM_LIST ? d_n_s1[0] : n_slots;
    for (int by = blockIdx.y; by < y_lim; by += gridDim.y) {
        int local_idx, slot, tok;
        if constexpr (FROM_LIST) {
            local_idx = d_s1_e[by];
            slot = d_s1_slot[by];
            tok = d_s1_tok[by];
        } else {
            slot = by;
            int eid = topk_indices[slot];
            if (eid < 0) continue;
            local_idx = eid - exp_start;
            if (local_idx < 0 || local_idx >= n_local_experts) continue;
            tok = slot / topk;
        }

        const __nv_bfloat16* act_slot = inter_act + static_cast<size_t>(slot) * inter_dim;
        const ExpertWeightDesc& ed = local_experts[local_idx];
        if constexpr (ROW_BITS == 0) {
            if (ed.dtype == static_cast<uint32_t>(TensorDType::MXFP4_UE8M0)) {
                for (int r = warp_id; r < 16; r += 8) {
                    int row_d = nt * 16 + r;
                    if (row_d >= hidden_size) break;
                    float yv = warp_mxfp4_row(act_slot, static_cast<const uint8_t*>(ed.w2_data),
                                              static_cast<const uint8_t*>(ed.w2_scale), row_d, inter_dim, lane);
                    if (lane == 0) {
                        if constexpr (WRITE_SLOTS) {
                            y_acc_f32[static_cast<size_t>(slot) * hidden_size + row_d] = yv;
                        } else {
                            atomicAdd(&y_acc_f32[static_cast<size_t>(tok) * hidden_size + row_d], yv);
                        }
                    }
                }
                continue;
            }
        }
        const int eff_bpw = (ROW_BITS > 0) ? 0 : ((uniform_bpw_x100 > 0) ? uniform_bpw_x100 : static_cast<int>(ed.bpw_x100));
        const int row_bits_rt = (ROW_BITS > 0) ? ROW_BITS : ((16 * eff_bpw) / 100);
        float yv = block_exl3_u4_dbuf_s1<ROW_BITS, HAS_K_TAIL>(act_slot, ed.w2_data, ed.w2_scale, ed.w2_aux, ed.flags, row_bits_rt, nt, hidden_size, inter_dim, tid, warp_id, lane16, hw, hw_id, s_lut, s_tiles, s_sc, s_red);
        if (warp_id == 0 && hw == 0) {
            int out_d = nt * 16 + lane16;
            if (out_d < hidden_size) {
                if constexpr (WRITE_SLOTS) {
                    y_acc_f32[static_cast<size_t>(slot) * hidden_size + out_d] = yv;
                } else {
                    atomicAdd(&y_acc_f32[static_cast<size_t>(tok) * hidden_size + out_d], yv);
                }
            }
        }
    }
    pdl_trigger_next();
}

__global__ void moe_decode_w13_swiglu_exl3_kernel(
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
    pdl_wait_producer();
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nt = blockIdx.x;
    if (nt * 16 >= inter_dim) {
        pdl_trigger_next();
        return;
    }

    __shared__ float s_xrot[4][2][16];
    __shared__ uint32_t s_tile[4][2][32];
    __shared__ float s_red[4][16];

    for (int slot = blockIdx.y; slot < n_slots; slot += gridDim.y) {
        int eid = topk_indices[slot];
        if (eid < 0) continue;
        int local_idx = eid - exp_start;
        if (local_idx < 0 || local_idx >= n_local_experts) continue;

        int tok = slot / topk;
        const __nv_bfloat16* x_tok = x + static_cast<size_t>(tok) * hidden_size;
        const ExpertWeightDesc& ed = local_experts[local_idx];
        if (ed.dtype == static_cast<uint32_t>(TensorDType::MXFP4_UE8M0)) {
            for (int r = warp_id; r < 16; r += 4) {
                int row_i = nt * 16 + r;
                if (row_i >= inter_dim) break;
                float g = warp_mxfp4_row(x_tok, static_cast<const uint8_t*>(ed.w1_data), static_cast<const uint8_t*>(ed.w1_scale), row_i, hidden_size, lane);
                float u = warp_mxfp4_row(x_tok, static_cast<const uint8_t*>(ed.w3_data), static_cast<const uint8_t*>(ed.w3_scale), row_i, hidden_size, lane);
                if (lane == 0) {
                    if (swiglu_limit > 0.0f) { u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit); g = fminf(g, swiglu_limit); }
                    inter_act_out[static_cast<size_t>(slot) * inter_dim + row_i] = __float2bfloat16((g / (1.0f + expf(-g))) * u * topk_weights[slot]);
                }
            }
            continue;
        }

        int row_bits = (16 * static_cast<int>(ed.bpw_x100)) / 100;
        float g = 0.0f, u = 0.0f;
        if (row_bits == 44) {
            g = block_exl3_tile16<44>(x_tok, ed.w1_data, ed.w1_scale, ed.w1_aux, ed.bpw_x100, ed.flags, nt, inter_dim, hidden_size, warp_id, lane, s_xrot, s_tile, s_red);
            u = block_exl3_tile16<44>(x_tok, ed.w3_data, ed.w3_scale, ed.w3_aux, ed.bpw_x100, ed.flags, nt, inter_dim, hidden_size, warp_id, lane, s_xrot, s_tile, s_red);
        } else if (row_bits == 48) {
            g = block_exl3_tile16<48>(x_tok, ed.w1_data, ed.w1_scale, ed.w1_aux, ed.bpw_x100, ed.flags, nt, inter_dim, hidden_size, warp_id, lane, s_xrot, s_tile, s_red);
            u = block_exl3_tile16<48>(x_tok, ed.w3_data, ed.w3_scale, ed.w3_aux, ed.bpw_x100, ed.flags, nt, inter_dim, hidden_size, warp_id, lane, s_xrot, s_tile, s_red);
        } else if (row_bits == 40) {
            g = block_exl3_tile16<40>(x_tok, ed.w1_data, ed.w1_scale, ed.w1_aux, ed.bpw_x100, ed.flags, nt, inter_dim, hidden_size, warp_id, lane, s_xrot, s_tile, s_red);
            u = block_exl3_tile16<40>(x_tok, ed.w3_data, ed.w3_scale, ed.w3_aux, ed.bpw_x100, ed.flags, nt, inter_dim, hidden_size, warp_id, lane, s_xrot, s_tile, s_red);
        } else {
            g = block_exl3_tile16<0>(x_tok, ed.w1_data, ed.w1_scale, ed.w1_aux, ed.bpw_x100, ed.flags, nt, inter_dim, hidden_size, warp_id, lane, s_xrot, s_tile, s_red);
            u = block_exl3_tile16<0>(x_tok, ed.w3_data, ed.w3_scale, ed.w3_aux, ed.bpw_x100, ed.flags, nt, inter_dim, hidden_size, warp_id, lane, s_xrot, s_tile, s_red);
        }
        if (warp_id == 0 && (lane >> 4) == 0) {
            int out_i = nt * 16 + (lane & 15);
            if (out_i < inter_dim) {
                if (swiglu_limit > 0.0f) {
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                    g = fminf(g, swiglu_limit);
                }
                float act = (g / (1.0f + expf(-g))) * u * topk_weights[slot];
                inter_act_out[static_cast<size_t>(slot) * inter_dim + out_i] = __float2bfloat16(act);
            }
        }
    }
    pdl_trigger_next();
}

__global__ void moe_decode_w2_reduce_exl3_kernel(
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
    pdl_wait_producer();
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nt = blockIdx.x;
    if (nt * 16 >= hidden_size) {
        pdl_trigger_next();
        return;
    }

    __shared__ float s_xrot[4][2][16];
    __shared__ uint32_t s_tile[4][2][32];
    __shared__ float s_red[4][16];

    for (int slot = blockIdx.y; slot < n_slots; slot += gridDim.y) {
        int eid = topk_indices[slot];
        if (eid < 0) continue;
        int local_idx = eid - exp_start;
        if (local_idx < 0 || local_idx >= n_local_experts) continue;

        int tok = slot / topk;
        const ExpertWeightDesc& ed = local_experts[local_idx];
        const __nv_bfloat16* act_slot = inter_act + static_cast<size_t>(slot) * inter_dim;
        float* y_tok = y_acc_f32 + static_cast<size_t>(tok) * hidden_size;
        if (ed.dtype == static_cast<uint32_t>(TensorDType::MXFP4_UE8M0)) {
            for (int r = warp_id; r < 16; r += 4) {
                int row_d = nt * 16 + r;
                if (row_d >= hidden_size) break;
                float yv = warp_mxfp4_row(act_slot, static_cast<const uint8_t*>(ed.w2_data), static_cast<const uint8_t*>(ed.w2_scale), row_d, inter_dim, lane);
                if (lane == 0) atomicAdd(&y_tok[row_d], yv);
            }
            continue;
        }

        int row_bits = (16 * static_cast<int>(ed.bpw_x100)) / 100;
        float yv = 0.0f;
        if (row_bits == 44) {
            yv = block_exl3_tile16<44>(act_slot, ed.w2_data, ed.w2_scale, ed.w2_aux, ed.bpw_x100, ed.flags, nt, hidden_size, inter_dim, warp_id, lane, s_xrot, s_tile, s_red);
        } else if (row_bits == 48) {
            yv = block_exl3_tile16<48>(act_slot, ed.w2_data, ed.w2_scale, ed.w2_aux, ed.bpw_x100, ed.flags, nt, hidden_size, inter_dim, warp_id, lane, s_xrot, s_tile, s_red);
        } else if (row_bits == 40) {
            yv = block_exl3_tile16<40>(act_slot, ed.w2_data, ed.w2_scale, ed.w2_aux, ed.bpw_x100, ed.flags, nt, hidden_size, inter_dim, warp_id, lane, s_xrot, s_tile, s_red);
        } else {
            yv = block_exl3_tile16<0>(act_slot, ed.w2_data, ed.w2_scale, ed.w2_aux, ed.bpw_x100, ed.flags, nt, hidden_size, inter_dim, warp_id, lane, s_xrot, s_tile, s_red);
        }
        if (warp_id == 0 && (lane >> 4) == 0) {
            int out_d = nt * 16 + (lane & 15);
            if (out_d < hidden_size) atomicAdd(&y_tok[out_d], yv);
        }
    }
    pdl_trigger_next();
}

__global__ void moe_slot_reduce_f32_kernel(
    const float* __restrict__ slot_y,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ shared_out_f32,
    float* __restrict__ y_out_f32,
    __nv_bfloat16* __restrict__ y_out_bf16,
    int M,
    int topk,
    int hidden_size,
    int exp_start,
    int exp_end) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_size) return;
    for (int tok = blockIdx.y; tok < M; tok += gridDim.y) {
        float acc = 0.0f;
        const int32_t* ti = topk_indices + static_cast<size_t>(tok) * topk;
        const int slot_base = tok * topk;
        for (int k = 0; k < topk; ++k) {
            int eid = ti[k];
            if (eid >= exp_start && eid < exp_end) {
                acc += slot_y[static_cast<size_t>(slot_base + k) * hidden_size + d];
            }
        }
        if (shared_out_f32) {
            acc += shared_out_f32[static_cast<size_t>(tok) * hidden_size + d];
        }
        size_t idx = static_cast<size_t>(tok) * hidden_size + d;
        if (y_out_bf16) {
            y_out_bf16[idx] = __float2bfloat16(acc);
        } else {
            y_out_f32[idx] = acc;
        }
    }
}

__global__ void moe_slot_reduce_f32x4_kernel(
    const float* __restrict__ slot_y,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ shared_out_f32,
    float* __restrict__ y_out_f32,
    __nv_bfloat16* __restrict__ y_out_bf16,
    int M,
    int topk,
    int hidden_size,
    int exp_start,
    int exp_end) {
    int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    int h4 = hidden_size >> 2;
    if (d4 >= h4) return;

    const float4* sy4 = reinterpret_cast<const float4*>(slot_y);
    for (int tok = blockIdx.y; tok < M; tok += gridDim.y) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const int32_t* ti = topk_indices + static_cast<size_t>(tok) * topk;
        const int slot_base = tok * topk;
        for (int k = 0; k < topk; ++k) {
            int eid = ti[k];
            if (eid >= exp_start && eid < exp_end) {
                float4 v = sy4[static_cast<size_t>(slot_base + k) * h4 + d4];
                a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
            }
        }
        size_t idx4 = static_cast<size_t>(tok) * h4 + d4;
        if (shared_out_f32) {
            float4 sv = reinterpret_cast<const float4*>(shared_out_f32)[idx4];
            a0 += sv.x; a1 += sv.y; a2 += sv.z; a3 += sv.w;
        }
        if (y_out_bf16) {
            uint2 packed;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&packed);
            b2[0] = __floats2bfloat162_rn(a0, a1);
            b2[1] = __floats2bfloat162_rn(a2, a3);
            reinterpret_cast<uint2*>(y_out_bf16)[idx4] = packed;
        } else {
            reinterpret_cast<float4*>(y_out_f32)[idx4] = make_float4(a0, a1, a2, a3);
        }
    }
}

__global__ void moe_add_f32_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void moe_copy_f32_to_bf16_local_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

}  // namespace

namespace detail {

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
    cudaStream_t stream) {
    dim3 gs1((inter_dim + 15) / 16, n_slots);
    auto run = [&](auto rb_tag, auto t_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        constexpr bool TAIL = decltype(t_tag)::value;
        if (use_pdl) {
            launch_pdl(moe_u4_w13_exl3_s1_kernel<RB, true, TAIL>, gs1, dim3(256), 0, stream,
                x, local_experts, topk_indices, sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
                topk_weights, inter_act_out, exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
        } else {
            moe_u4_w13_exl3_s1_kernel<RB, true, TAIL><<<gs1, 256, 0, stream>>>(
                x, local_experts, topk_indices, sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
                topk_weights, inter_act_out, exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
            SPARK_KERNEL_CHECK();
        }
    };
    auto run_t = [&](auto rb_tag) {
        if (tail) run(rb_tag, std::true_type{});
        else run(rb_tag, std::false_type{});
    };
    if (rb == 40) run_t(std::integral_constant<int, 40>{});
    else if (rb == 44) run_t(std::integral_constant<int, 44>{});
    else if (rb == 48) run_t(std::integral_constant<int, 48>{});
    else run_t(std::integral_constant<int, 0>{});
}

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
    cudaStream_t stream) {
    dim3 gs1((hidden_size + 15) / 16, n_slots);
    auto run = [&](auto rb_tag, auto t_tag, auto d_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        constexpr bool TAIL = decltype(t_tag)::value;
        constexpr bool DET = decltype(d_tag)::value;
        if (use_pdl) {
            launch_pdl(moe_u4_w2_exl3_s1_kernel<RB, true, TAIL, DET>, gs1, dim3(256), 0, stream,
                inter_act, local_experts, topk_indices, sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
                w2_dst, exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100);
        } else {
            moe_u4_w2_exl3_s1_kernel<RB, true, TAIL, DET><<<gs1, 256, 0, stream>>>(
                inter_act, local_experts, topk_indices, sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
                w2_dst, exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100);
            SPARK_KERNEL_CHECK();
        }
    };
    auto run_td = [&](auto rb_tag) {
        if (tail) {
            if (use_det) run(rb_tag, std::true_type{}, std::true_type{});
            else run(rb_tag, std::true_type{}, std::false_type{});
        } else {
            if (use_det) run(rb_tag, std::false_type{}, std::true_type{});
            else run(rb_tag, std::false_type{}, std::false_type{});
        }
    };
    if (rb == 40) run_td(std::integral_constant<int, 40>{});
    else if (rb == 44) run_td(std::integral_constant<int, 44>{});
    else if (rb == 48) run_td(std::integral_constant<int, 48>{});
    else run_td(std::integral_constant<int, 0>{});
}

void launch_moe_epilogue_add_cast(
    float* y_acc_f32,
    const float* shared_out_f32,
    __nv_bfloat16* y_out_bf16,
    size_t tot,
    cudaStream_t stream) {
    if (shared_out_f32) {
        moe_add_f32_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_acc_f32, shared_out_f32, tot);
        SPARK_KERNEL_CHECK();
    }
    if (y_out_bf16) {
        moe_copy_f32_to_bf16_local_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_out_bf16, y_acc_f32, tot);
        SPARK_KERNEL_CHECK();
    }
}

}  // namespace detail

void launch_moe_slot_reduce_impl(
    const float* slot_y,
    const int32_t* topk_indices,
    const float* shared_out_f32,
    float* y_out_f32,
    __nv_bfloat16* y_out_bf16,
    int M, int topk, int hidden_size, int exp_start, int n_local_experts,
    cudaStream_t stream) {
    if (M <= 0 || hidden_size <= 0) return;
    int exp_end = exp_start + n_local_experts;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(slot_y) & 15u) == 0u) &&
        (!shared_out_f32 || ((reinterpret_cast<uintptr_t>(shared_out_f32) & 15u) == 0u)) &&
        (y_out_bf16 ? ((reinterpret_cast<uintptr_t>(y_out_bf16) & 15u) == 0u)
                    : (y_out_f32 && ((reinterpret_cast<uintptr_t>(y_out_f32) & 15u) == 0u)));
    const int grid_y = std::min(M, 65535);
    if ((hidden_size & 3) == 0 && aligned16) {
        int h4 = hidden_size >> 2;
        dim3 rgrid((h4 + 255) / 256, grid_y);
        moe_slot_reduce_f32x4_kernel<<<rgrid, 256, 0, stream>>>(
            slot_y, topk_indices, shared_out_f32, y_out_f32, y_out_bf16,
            M, topk, hidden_size, exp_start, exp_end);
        SPARK_KERNEL_CHECK();
    } else {
        dim3 rgrid((hidden_size + 255) / 256, grid_y);
        moe_slot_reduce_f32_kernel<<<rgrid, 256, 0, stream>>>(
            slot_y, topk_indices, shared_out_f32, y_out_f32, y_out_bf16,
            M, topk, hidden_size, exp_start, exp_end);
        SPARK_KERNEL_CHECK();
    }
}

void launch_moe_decode_w13_swiglu(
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
    int uniform_bpw_x100) {
    if (M <= 0 || topk <= 0 || n_local_experts <= 0 || hidden_size <= 0 || inter_dim <= 0) return;
    if ((hidden_size % 16) != 0) {
        throw std::invalid_argument("launch_moe_decode_w13_swiglu: hidden_size must be a multiple of 16");
    }
    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 > INT_MAX) {
        throw std::invalid_argument("launch_moe_decode_w13_swiglu: M * topk overflow");
    }
    const int n_slots = static_cast<int>(n_slots64);
    const bool bpw_ok = (uniform_bpw_x100 == 0) || is_supported_exl3_bpw(uniform_bpw_x100);
    const bool use_u4_fast = ((hidden_size % 128) == 0 && bpw_ok);
    if (use_u4_fast) {
        const int rb = (uniform_bpw_x100 == 250) ? 40 : (uniform_bpw_x100 == 275) ? 44 : (uniform_bpw_x100 == 300) ? 48 : 0;
        const bool tail = ((hidden_size % 256) != 0);
        if (M == 1 || n_slots > MoeGroupScratch::MAX_SLOTS) {
            dim3 grid((inter_dim + 15) / 16, std::min(n_slots, 65535));
            auto launch_s1 = [&](auto rb_tag, auto tail_tag) {
                constexpr int RB = decltype(rb_tag)::value;
                constexpr bool TAIL = decltype(tail_tag)::value;
                launch_pdl(moe_u4_w13_exl3_s1_kernel<RB, false, TAIL>, grid, dim3(256), 0, stream,
                    x, local_experts, topk_indices, nullptr, nullptr, nullptr, nullptr,
                    topk_weights, inter_act_out, exp_start, n_local_experts, topk, n_slots,
                    hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
            };
            auto launch_rb = [&](auto rb_tag) {
                if (tail) launch_s1(rb_tag, std::true_type{});
                else launch_s1(rb_tag, std::false_type{});
            };
            if (rb == 40) launch_rb(std::integral_constant<int, 40>{});
            else if (rb == 44) launch_rb(std::integral_constant<int, 44>{});
            else if (rb == 48) launch_rb(std::integral_constant<int, 48>{});
            else launch_rb(std::integral_constant<int, 0>{});
        } else {
            detail::launch_moe_decode_multi_w13(
                rb, tail, x, local_experts, topk_indices, topk_weights, inter_act_out,
                exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100, stream);
        }
        return;
    }
    dim3 grid((inter_dim + 15) / 16, std::min(n_slots, 65535));
    launch_pdl(moe_decode_w13_swiglu_exl3_kernel, grid, dim3(128), 0, stream,
        x, local_experts, topk_indices, topk_weights, inter_act_out,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit);
}

void launch_moe_decode_w2_reduce(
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
    int uniform_bpw_x100,
    bool reuse_split,
    const float* shared_out_f32,
    __nv_bfloat16* y_out_bf16,
    cudaEvent_t wait_ev_before_reduce) {
    if (M <= 0 || hidden_size <= 0) return;
    const size_t tot = static_cast<size_t>(M) * hidden_size;
    if (topk <= 0 || n_local_experts <= 0 || inter_dim <= 0) {
        if (wait_ev_before_reduce) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
        detail::launch_moe_epilogue_add_cast(y_acc_f32, shared_out_f32, y_out_bf16, tot, stream);
        return;
    }
    if ((inter_dim % 16) != 0) {
        throw std::invalid_argument("launch_moe_decode_w2_reduce: inter_dim must be a multiple of 16");
    }
    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 > INT_MAX) {
        throw std::invalid_argument("launch_moe_decode_w2_reduce: M * topk overflow");
    }
    const int n_slots = static_cast<int>(n_slots64);
    const bool bpw_ok = (uniform_bpw_x100 == 0) || is_supported_exl3_bpw(uniform_bpw_x100);
    if ((inter_dim % 128) == 0 && bpw_ok) {
        auto& sc = moe_group_scratch(stream);
        const size_t need_slot_y = static_cast<size_t>(n_slots) * static_cast<size_t>(hidden_size);
        const bool use_det = (n_slots <= MoeGroupScratch::MAX_DET_SLOTS) &&
                             (need_slot_y <= MoeGroupScratch::kBaseSlotYFloats);
        float* w2_dst = use_det ? sc.ensure_slot_y(need_slot_y, stream) : y_acc_f32;
        const int rb = (uniform_bpw_x100 == 250) ? 40 : (uniform_bpw_x100 == 275) ? 44 : (uniform_bpw_x100 == 300) ? 48 : 0;
        const bool tail = ((inter_dim % 256) != 0);
        if (M == 1 || n_slots > MoeGroupScratch::MAX_SLOTS) {
            dim3 grid((hidden_size + 15) / 16, std::min(n_slots, 65535));
            auto launch_s1 = [&](auto rb_tag, auto t_tag, auto d_tag) {
                constexpr int RB = decltype(rb_tag)::value;
                constexpr bool TAIL = decltype(t_tag)::value;
                constexpr bool DET = decltype(d_tag)::value;
                launch_pdl(moe_u4_w2_exl3_s1_kernel<RB, false, TAIL, DET>, grid, dim3(256), 0, stream,
                    inter_act, local_experts, topk_indices, nullptr, nullptr, nullptr, nullptr,
                    w2_dst, exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100);
            };
            auto launch_rb = [&](auto rb_tag) {
                if (tail) {
                    if (use_det) launch_s1(rb_tag, std::true_type{}, std::true_type{});
                    else launch_s1(rb_tag, std::true_type{}, std::false_type{});
                } else {
                    if (use_det) launch_s1(rb_tag, std::false_type{}, std::true_type{});
                    else launch_s1(rb_tag, std::false_type{}, std::false_type{});
                }
            };
            if (rb == 40) launch_rb(std::integral_constant<int, 40>{});
            else if (rb == 44) launch_rb(std::integral_constant<int, 44>{});
            else if (rb == 48) launch_rb(std::integral_constant<int, 48>{});
            else launch_rb(std::integral_constant<int, 0>{});
        } else {
            detail::launch_moe_decode_multi_w2(
                rb, tail, use_det, reuse_split, inter_act, local_experts, topk_indices, w2_dst,
                exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100, sc, stream);
        }
        if (wait_ev_before_reduce) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
        if (use_det) {
            launch_moe_slot_reduce_impl(
                w2_dst, topk_indices, shared_out_f32, y_acc_f32, y_out_bf16,
                M, topk, hidden_size, exp_start, n_local_experts, stream);
        } else {
            detail::launch_moe_epilogue_add_cast(y_acc_f32, shared_out_f32, y_out_bf16, tot, stream);
        }
        return;
    }
    dim3 grid((hidden_size + 15) / 16, std::min(n_slots, 65535));
    launch_pdl(moe_decode_w2_reduce_exl3_kernel, grid, dim3(128), 0, stream,
        inter_act, local_experts, topk_indices, y_acc_f32,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim);
    if (wait_ev_before_reduce) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
    detail::launch_moe_epilogue_add_cast(y_acc_f32, shared_out_f32, y_out_bf16, tot, stream);
}

}  // namespace kernels
}  // namespace spark
