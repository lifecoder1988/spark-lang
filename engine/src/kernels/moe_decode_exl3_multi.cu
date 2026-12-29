#include "moe_decode_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

__global__ void moe_split_group_slots_kernel(
    const int32_t* __restrict__ topk_indices,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    int32_t* __restrict__ tmp_e,
    int32_t* __restrict__ tmp_cnt,
    int32_t* __restrict__ tmp_slots,
    int32_t* __restrict__ tmp_toks,
    int32_t* __restrict__ out_n_s1,
    int32_t* __restrict__ out_s1_e,
    int32_t* __restrict__ out_s1_slot,
    int32_t* __restrict__ out_s1_tok,
    int32_t* __restrict__ out_n_g2,
    int32_t* __restrict__ out_g2_e,
    int32_t* __restrict__ out_g2_slots,
    int32_t* __restrict__ out_g2_toks,
    int32_t* __restrict__ out_n_g4,
    int32_t* __restrict__ out_g4_e,
    int32_t* __restrict__ out_g4_cnt,
    int32_t* __restrict__ out_g4_slots,
    int32_t* __restrict__ out_g4_toks) {
    __shared__ int16_t s_e2g[512];
    pdl_wait_producer();
    const bool use_lut = (n_local_experts <= 512);
    if (use_lut) {
        for (int e = threadIdx.x; e < n_local_experts; e += blockDim.x) s_e2g[e] = -1;
    }
    __syncthreads();
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        pdl_trigger_next();
        return;
    }

    int ng = 0;
    for (int slot = 0; slot < n_slots; ++slot) {
        int raw_idx = topk_indices[slot];
        if (raw_idx < 0) continue;
        int local_idx = raw_idx - exp_start;
        if (local_idx < 0 || local_idx >= n_local_experts) continue;
        int g = -1;
        if (use_lut) {
            int cand = s_e2g[local_idx];
            if (cand >= 0 && tmp_cnt[cand] < MoeGroupScratch::MAX_G) g = cand;
        } else {
            for (int k = 0; k < ng; ++k) {
                if (tmp_e[k] == local_idx && tmp_cnt[k] < MoeGroupScratch::MAX_G) { g = k; break; }
            }
        }
        if (g < 0) {
            g = ng++;
            tmp_e[g] = local_idx;
            tmp_cnt[g] = 0;
            if (use_lut) s_e2g[local_idx] = static_cast<int16_t>(g);
        }
        int pos = tmp_cnt[g];
        tmp_slots[g * MoeGroupScratch::MAX_G + pos] = slot;
        tmp_toks[g * MoeGroupScratch::MAX_G + pos] = slot / topk;
        tmp_cnt[g] = pos + 1;
    }
    int ns1 = 0, ng2 = 0, ng4 = 0;
    for (int g = 0; g < ng; ++g) {
        int c = tmp_cnt[g];
        if (c == 1) {
            out_s1_e[ns1] = tmp_e[g];
            out_s1_slot[ns1] = tmp_slots[g * MoeGroupScratch::MAX_G];
            out_s1_tok[ns1] = tmp_toks[g * MoeGroupScratch::MAX_G];
            ++ns1;
        } else if (c == 2) {
            out_g2_e[ng2] = tmp_e[g];
            out_g2_slots[ng2 * 2 + 0] = tmp_slots[g * MoeGroupScratch::MAX_G + 0];
            out_g2_slots[ng2 * 2 + 1] = tmp_slots[g * MoeGroupScratch::MAX_G + 1];
            out_g2_toks[ng2 * 2 + 0] = tmp_toks[g * MoeGroupScratch::MAX_G + 0];
            out_g2_toks[ng2 * 2 + 1] = tmp_toks[g * MoeGroupScratch::MAX_G + 1];
            ++ng2;
        } else {
            out_g4_e[ng4] = tmp_e[g];
            out_g4_cnt[ng4] = c;
            for (int j = 0; j < c; ++j) {
                out_g4_slots[ng4 * MoeGroupScratch::MAX_G + j] = tmp_slots[g * MoeGroupScratch::MAX_G + j];
                out_g4_toks[ng4 * MoeGroupScratch::MAX_G + j] = tmp_toks[g * MoeGroupScratch::MAX_G + j];
            }
            ++ng4;
        }
    }
    out_n_s1[0] = ns1;
    out_n_g2[0] = ng2;
    out_n_g4[0] = ng4;
    pdl_trigger_next();
}

template <int RB_CONST, int G_EXACT>
static __device__ __forceinline__ void exl3_dot_row16_g(
    uint32_t lo,
    uint32_t hi,
    int hw_id,
    const float2 (*s_xr2)[16],
    const float4 (*s_xr4)[16],
    const float* __restrict__ s_lut,
    float& d0,
    float& d1,
    float& d2,
    float& d3) {
    uint32_t state = kExl3InitState;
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
        float w = s_lut[idx];
        if constexpr (G_EXACT == 2) {
            float2 xv = s_xr2[hw_id][c];
            d0 = fmaf(w, xv.x, d0);
            d1 = fmaf(w, xv.y, d1);
        } else {
            float4 xv = s_xr4[hw_id][c];
            d0 = fmaf(w, xv.x, d0);
            d1 = fmaf(w, xv.y, d1);
            d2 = fmaf(w, xv.z, d2);
            d3 = fmaf(w, xv.w, d3);
        }
    }
}

template <int G_EXACT>
static __device__ __forceinline__ void exl3_dot_row16_g_rt(
    uint32_t lo,
    uint32_t hi,
    int row_bits,
    int hw_id,
    const float2 (*s_xr2)[16],
    const float4 (*s_xr4)[16],
    const float* __restrict__ s_lut,
    float& d0,
    float& d1,
    float& d2,
    float& d3) {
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
        float w = s_lut[idx];
        if constexpr (G_EXACT == 2) {
            float2 xv = s_xr2[hw_id][c];
            d0 = fmaf(w, xv.x, d0);
            d1 = fmaf(w, xv.y, d1);
        } else {
            float4 xv = s_xr4[hw_id][c];
            d0 = fmaf(w, xv.x, d0);
            d1 = fmaf(w, xv.y, d1);
            d2 = fmaf(w, xv.z, d2);
            d3 = fmaf(w, xv.w, d3);
        }
    }
}

template <int G_EXACT, int NT_PER_BLK>
static __device__ __forceinline__ void exl3_reduce_row_g(
    int r,
    int nt_base,
    int N,
    int warp_id,
    int hw,
    int lane16,
    const int8_t* su,
    float a0,
    float a1,
    float a2,
    float a3,
    float s_red[8][G_EXACT][16],
    float y_out[NT_PER_BLK][G_EXACT]) {
    a0 += __shfl_down_sync(0xffffffff, a0, 16);
    a1 += __shfl_down_sync(0xffffffff, a1, 16);
    if (hw == 0) { s_red[warp_id][0][lane16] = a0; s_red[warp_id][1][lane16] = a1; }
    if constexpr (G_EXACT > 2) {
        a2 += __shfl_down_sync(0xffffffff, a2, 16);
        a3 += __shfl_down_sync(0xffffffff, a3, 16);
        if (hw == 0) { s_red[warp_id][2][lane16] = a2; s_red[warp_id][3][lane16] = a3; }
    }
    __syncthreads();
    if (warp_id == 0) {
        int out_i = (nt_base + r) * 16 + lane16;
        float su_val = (hw == 0 && su && out_i < N) ? static_cast<float>(__ldg(su + out_i)) : 1.0f;
        #pragma unroll
        for (int j = 0; j < G_EXACT; ++j) {
            float tot = (hw == 0)
                ? ((s_red[0][j][lane16] + s_red[1][j][lane16] + s_red[2][j][lane16] + s_red[3][j][lane16]) +
                   (s_red[4][j][lane16] + s_red[5][j][lane16] + s_red[6][j][lane16] + s_red[7][j][lane16]))
                : 0.0f;
            float yv = moe_fwht16(tot, lane16);
            if (hw == 0) y_out[r][j] = yv * su_val;
        }
    }
    __syncthreads();
}

// 256-thread Double-Buffered 128-bit uint4 Coalesced EXL3 Evaluator (Multi-Token cnt = 2..4)
template <int ROW_BITS, int G_EXACT, int NT_PER_BLK, bool HAS_K_TAIL>
static __device__ __forceinline__ void block_exl3_u4_dbuf_g_nt(
    const __nv_bfloat16* __restrict__ x,
    int r0, int r1, int r2, int r3,
    const void* w_data,
    const void* w_scale,
    const void* w_aux,
    uint32_t flags,
    int row_bits_rt,
    int nt_base,
    int N,
    int K,
    int tid,
    int warp_id,
    int lane16,
    int hw,
    int hw_id,
    const float* __restrict__ s_lut,
    void* s_xrot_raw,
    uint32_t s_tiles[2][NT_PER_BLK][16 * ((ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32)],
    float s_sc[2][NT_PER_BLK][16],
    float s_red[8][G_EXACT][16],
    float y_out[NT_PER_BLK][G_EXACT]) {
    const int row_bits = (ROW_BITS > 0) ? ROW_BITS : row_bits_rt;
    if constexpr (ROW_BITS == 0) {
        if (row_bits < 16 || row_bits > 64 || (row_bits & 3) != 0) {
            #pragma unroll
            for (int r = 0; r < NT_PER_BLK; ++r)
                #pragma unroll
                for (int j = 0; j < G_EXACT; ++j)
                    y_out[r][j] = 0.0f;
            return;
        }
    }
    const int tile_bytes = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 3) : ((16 * row_bits) >> 3);
    const int n_words = tile_bytes >> 2;
    const int n_u4 = tile_bytes;

    const uint8_t* tiles = static_cast<const uint8_t*>(w_data);
    const __half* scales = static_cast<const __half*>(w_scale);
    const int8_t* su = (w_aux && (flags & 1u)) ? static_cast<const int8_t*>(w_aux) : nullptr;
    const int8_t* sv = su ? (su + N) : nullptr;

    const __nv_bfloat16* x0 = x + static_cast<size_t>(r0) * K;
    const __nv_bfloat16* x1 = x + static_cast<size_t>(r1) * K;
    const __nv_bfloat16* x2 = (G_EXACT > 2) ? (x + static_cast<size_t>(r2) * K) : x0;
    const __nv_bfloat16* x3 = (G_EXACT > 3) ? (x + static_cast<size_t>(r3) * K) : x0;

    const int n_tiles_k = K >> 4;
    const int n_tiles_n = (N + 15) >> 4;
    // Zero-stack scalar accumulators for NT_PER_BLK <= 2, G_EXACT <= 4 (avoids STACK:32 spill!)
    float y00 = 0.0f, y01 = 0.0f, y02 = 0.0f, y03 = 0.0f;
    float y10 = 0.0f, y11 = 0.0f, y12 = 0.0f, y13 = 0.0f;

    auto load_chunk = [&](int kt_start, uint4 (&dst_v)[NT_PER_BLK], float (&dst_sc)[NT_PER_BLK], int& out_nu4, int& out_nlim) {
        int rem = n_tiles_k - kt_start;
        out_nu4 = (HAS_K_TAIL && rem < 16) ? ((rem * tile_bytes) >> 4) : n_u4;
        out_nlim = (HAS_K_TAIL && rem < 16) ? rem : 16;
        if constexpr (NT_PER_BLK == 2) {
            int total_u4 = out_nu4 * 2;
            if (tid < total_u4) {
                int r = (tid >= out_nu4) ? 1 : 0;
                int u = tid - r * out_nu4;
                int nt_cur = min(nt_base + r, n_tiles_n - 1);
                const uint8_t* t_ptr = tiles + (static_cast<size_t>(nt_cur) * n_tiles_k + kt_start) * tile_bytes;
                dst_v[0] = moe_decode_ld_cs_u4_safe(t_ptr + u * 16);
            }
            if (tid < out_nlim * 2) {
                int r = (tid >= out_nlim) ? 1 : 0;
                int u = tid - r * out_nlim;
                int nt_cur = min(nt_base + r, n_tiles_n - 1);
                dst_sc[0] = __half2float(__ldg(scales + static_cast<size_t>(nt_cur) * n_tiles_k + kt_start + u));
            }
        } else {
            const uint8_t* t_ptr = tiles + (static_cast<size_t>(nt_base) * n_tiles_k + kt_start) * tile_bytes;
            if (tid < out_nu4) dst_v[0] = moe_decode_ld_cs_u4_safe(t_ptr + tid * 16);
            if (tid < out_nlim) dst_sc[0] = __half2float(__ldg(scales + static_cast<size_t>(nt_base) * n_tiles_k + kt_start + tid));
        }
    };
    auto store_chunk = [&](int buf_idx, const uint4 (&src_v)[NT_PER_BLK], const float (&src_sc)[NT_PER_BLK], int nu4, int nlim) {
        if constexpr (NT_PER_BLK == 2) {
            int total_u4 = nu4 * 2;
            if (tid < total_u4) {
                int r = (tid >= nu4) ? 1 : 0;
                int u = tid - r * nu4;
                reinterpret_cast<uint4*>(s_tiles[buf_idx][r])[u] = src_v[0];
            }
            if (tid < nlim * 2) {
                int r = (tid >= nlim) ? 1 : 0;
                int u = tid - r * nlim;
                s_sc[buf_idx][r][u] = src_sc[0];
            }
        } else {
            if (tid < nu4) reinterpret_cast<uint4*>(s_tiles[buf_idx][0])[tid] = src_v[0];
            if (tid < nlim) s_sc[buf_idx][0][tid] = src_sc[0];
        }
    };

    {
        uint4 pv0[NT_PER_BLK]; float ps0[NT_PER_BLK]; int nu4 = 0, nlim = 0;
        load_chunk(0, pv0, ps0, nu4, nlim);
        store_chunk(0, pv0, ps0, nu4, nlim);
    }
    __syncthreads();

    auto* s_xr2 = reinterpret_cast<float2(*)[16]>(s_xrot_raw);
    auto* s_xr4 = reinterpret_cast<float4(*)[16]>(s_xrot_raw);

    int cur = 0;
    for (int kt0 = 0; kt0 < n_tiles_k; kt0 += 16) {
        int nxt = cur ^ 1;
        uint4 pref_v[NT_PER_BLK]; float pref_sc[NT_PER_BLK]; int next_nu4 = 0, next_nlim = 0;
        if (kt0 + 16 < n_tiles_k) load_chunk(kt0 + 16, pref_v, pref_sc, next_nu4, next_nlim);

        const int crem = n_tiles_k - kt0;
        const bool active_hw = (!HAS_K_TAIL || hw_id < crem);
        if (active_hw) {
            const int k_idx = (kt0 + hw_id) * 16 + lane16;
            const float sv_val = sv ? static_cast<float>(__ldg(sv + k_idx)) : 1.0f;
            const float v0 = moe_fwht16(__bfloat162float(__ldg(x0 + k_idx)) * sv_val, lane16);
            const float v1 = moe_fwht16(__bfloat162float(__ldg(x1 + k_idx)) * sv_val, lane16);
            if constexpr (G_EXACT == 2) {
                s_xr2[hw_id][lane16] = make_float2(v0, v1);
            } else {
                const float v2 = moe_fwht16(__bfloat162float(__ldg(x2 + k_idx)) * sv_val, lane16);
                const float v3 = moe_fwht16(__bfloat162float(__ldg(x3 + k_idx)) * sv_val, lane16);
                s_xr4[hw_id][lane16] = make_float4(v0, v1, v2, v3);
            }
        }
        __syncwarp();

        if (active_hw) {
            auto accum_row = [&](int r, float& a0, float& a1, float& a2, float& a3) {
                const uint32_t* st = s_tiles[cur][r] + hw_id * n_words;
                float sc = s_sc[cur][r][hw_id];
                uint32_t lo, hi;
                moe_extract_smem_u32x2(st, n_words, lane16 * row_bits, lo, hi);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if constexpr (ROW_BITS > 0) {
                    exl3_dot_row16_g<ROW_BITS, G_EXACT>(lo, hi, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3);
                } else {
                    exl3_dot_row16_g_rt<G_EXACT>(lo, hi, row_bits, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3);
                }
                a0 = fmaf(d0, sc, a0);
                a1 = fmaf(d1, sc, a1);
                if constexpr (G_EXACT > 2) {
                    a2 = fmaf(d2, sc, a2);
                    a3 = fmaf(d3, sc, a3);
                }
            };
            accum_row(0, y00, y01, y02, y03);
            if constexpr (NT_PER_BLK == 2) accum_row(1, y10, y11, y12, y13);
        }

        if (kt0 + 16 < n_tiles_k) store_chunk(nxt, pref_v, pref_sc, next_nu4, next_nlim);
        __syncthreads();
        cur = nxt;
    }

    exl3_reduce_row_g<G_EXACT, NT_PER_BLK>(0, nt_base, N, warp_id, hw, lane16, su, y00, y01, y02, y03, s_red, y_out);
    if constexpr (NT_PER_BLK == 2) {
        exl3_reduce_row_g<G_EXACT, NT_PER_BLK>(1, nt_base, N, warp_id, hw, lane16, su, y10, y11, y12, y13, s_red, y_out);
    }
}

template <int ROW_BITS, int G_EXACT, int NT_PER_BLK, bool HAS_K_TAIL>
__global__ void __launch_bounds__(256, (ROW_BITS > 0 ? 3 : (G_EXACT > 2 ? 1 : 2))) moe_u4_w13_exl3_g_kernel(
    const __nv_bfloat16* __restrict__ x,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_n_g,
    const int32_t* __restrict__ d_g_e,
    const int32_t* __restrict__ d_g_cnt,  // nullptr when G_EXACT == 2
    const int32_t* __restrict__ d_g_slots,
    const int32_t* __restrict__ d_g_toks,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ inter_act_out,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int uniform_bpw_x100) {
    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    __shared__ float s_lut[256];
    __shared__ __align__(16) float s_xrot[16 * 16 * G_EXACT];
    __shared__ uint32_t s_tiles[2][NT_PER_BLK][16 * MAX_WORDS];
    __shared__ float s_sc[2][NT_PER_BLK][16];
    __shared__ float s_red[8][G_EXACT][16];
    int tid = threadIdx.x;
    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);

    int g = blockIdx.y;
    pdl_wait_producer();
    if (g >= d_n_g[0]) {
        pdl_trigger_next();
        return;
    }
    int cnt = (G_EXACT == 2) ? 2 : d_g_cnt[g];
    int nt_base = blockIdx.x * NT_PER_BLK;
    if (nt_base * 16 >= inter_dim) {
        pdl_trigger_next();
        return;
    }

    int local_idx = d_g_e[g];
    constexpr int STRIDE = (G_EXACT == 2) ? 2 : 4;
    const int32_t* slots = d_g_slots + g * STRIDE;
    const int32_t* toks  = d_g_toks + g * STRIDE;
    int t0 = toks[0], t1 = toks[1];
    int t2 = (G_EXACT > 2 && cnt > 2) ? toks[2] : t0;
    int t3 = (G_EXACT > 2 && cnt > 3) ? toks[3] : t0;

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int lane16 = lane & 15;
    int hw = lane >> 4;
    int hw_id = warp_id * 2 + hw;

    const ExpertWeightDesc& ed = local_experts[local_idx];
    if constexpr (ROW_BITS == 0) {
        if (ed.dtype == static_cast<uint32_t>(TensorDType::MXFP4_UE8M0)) {
            for (int r = warp_id; r < 16 * NT_PER_BLK; r += 8) {
                int row_i = nt_base * 16 + r;
                if (row_i >= inter_dim) break;
                float gm[G_EXACT], um[G_EXACT];
                warp_mxfp4_row_grouped<G_EXACT>(x, toks, cnt, static_cast<const uint8_t*>(ed.w1_data),
                                                static_cast<const uint8_t*>(ed.w1_scale), row_i, hidden_size, lane, gm);
                warp_mxfp4_row_grouped<G_EXACT>(x, toks, cnt, static_cast<const uint8_t*>(ed.w3_data),
                                                static_cast<const uint8_t*>(ed.w3_scale), row_i, hidden_size, lane, um);
                if (lane == 0) {
                    #pragma unroll
                    for (int j = 0; j < G_EXACT; ++j) {
                        if (j < cnt) {
                            float gval = gm[j], uval = um[j];
                            if (swiglu_limit > 0.0f) { uval = fminf(fmaxf(uval, -swiglu_limit), swiglu_limit); gval = fminf(gval, swiglu_limit); }
                            int slot = slots[j];
                            inter_act_out[static_cast<size_t>(slot) * inter_dim + row_i] =
                                __float2bfloat16((gval / (1.0f + expf(-gval))) * uval * topk_weights[slot]);
                        }
                    }
                }
            }
            pdl_trigger_next();
            return;
        }
    }
    const int eff_bpw = (ROW_BITS > 0) ? 0 : ((uniform_bpw_x100 > 0) ? uniform_bpw_x100 : static_cast<int>(ed.bpw_x100));
    const int row_bits_rt = (ROW_BITS > 0) ? ROW_BITS : ((16 * eff_bpw) / 100);
    float gv[NT_PER_BLK][G_EXACT], uv[NT_PER_BLK][G_EXACT];
    block_exl3_u4_dbuf_g_nt<ROW_BITS, G_EXACT, NT_PER_BLK, HAS_K_TAIL>(x, t0, t1, t2, t3, ed.w1_data, ed.w1_scale, ed.w1_aux, ed.flags, row_bits_rt, nt_base, inter_dim, hidden_size, tid, warp_id, lane16, hw, hw_id, s_lut, s_xrot, s_tiles, s_sc, s_red, gv);
    block_exl3_u4_dbuf_g_nt<ROW_BITS, G_EXACT, NT_PER_BLK, HAS_K_TAIL>(x, t0, t1, t2, t3, ed.w3_data, ed.w3_scale, ed.w3_aux, ed.flags, row_bits_rt, nt_base, inter_dim, hidden_size, tid, warp_id, lane16, hw, hw_id, s_lut, s_xrot, s_tiles, s_sc, s_red, uv);
    if (warp_id == 0 && hw == 0) {
        #pragma unroll
        for (int r = 0; r < NT_PER_BLK; ++r) {
            int out_i = (nt_base + r) * 16 + lane16;
            if (out_i < inter_dim) {
                #pragma unroll
                for (int j = 0; j < G_EXACT; ++j) {
                    if (j < cnt) {
                        float gval = gv[r][j], uval = uv[r][j];
                        if (swiglu_limit > 0.0f) { uval = fminf(fmaxf(uval, -swiglu_limit), swiglu_limit); gval = fminf(gval, swiglu_limit); }
                        int slot = slots[j];
                        inter_act_out[static_cast<size_t>(slot) * inter_dim + out_i] =
                            __float2bfloat16((gval / (1.0f + expf(-gval))) * uval * topk_weights[slot]);
                    }
                }
            }
        }
    }
    pdl_trigger_next();
}

template <int ROW_BITS, int G_EXACT, int NT_PER_BLK, bool HAS_K_TAIL, bool WRITE_SLOTS = false>
__global__ void __launch_bounds__(256, (ROW_BITS > 0 ? 3 : 2)) moe_u4_w2_exl3_g_kernel(
    const __nv_bfloat16* __restrict__ inter_act,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_n_g,
    const int32_t* __restrict__ d_g_e,
    const int32_t* __restrict__ d_g_cnt,  // nullptr when G_EXACT == 2
    const int32_t* __restrict__ d_g_slots,
    const int32_t* __restrict__ d_g_toks,
    float* __restrict__ y_acc_f32,
    int hidden_size,
    int inter_dim,
    int uniform_bpw_x100) {
    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    __shared__ float s_lut[256];
    __shared__ __align__(16) float s_xrot[16 * 16 * G_EXACT];
    __shared__ uint32_t s_tiles[2][NT_PER_BLK][16 * MAX_WORDS];
    __shared__ float s_sc[2][NT_PER_BLK][16];
    __shared__ float s_red[8][G_EXACT][16];
    int tid = threadIdx.x;
    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);

    int g = blockIdx.y;
    pdl_wait_producer();
    if (g >= d_n_g[0]) {
        pdl_trigger_next();
        return;
    }
    int cnt = (G_EXACT == 2) ? 2 : d_g_cnt[g];
    int nt_base = blockIdx.x * NT_PER_BLK;
    if (nt_base * 16 >= hidden_size) {
        pdl_trigger_next();
        return;
    }

    int local_idx = d_g_e[g];
    constexpr int STRIDE = (G_EXACT == 2) ? 2 : 4;
    const int32_t* slots = d_g_slots + g * STRIDE;
    const int32_t* toks  = d_g_toks + g * STRIDE;
    int s0 = slots[0], s1 = slots[1];
    int s2 = (G_EXACT > 2 && cnt > 2) ? slots[2] : s0;
    int s3 = (G_EXACT > 2 && cnt > 3) ? slots[3] : s0;

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int lane16 = lane & 15;
    int hw = lane >> 4;
    int hw_id = warp_id * 2 + hw;

    const ExpertWeightDesc& ed = local_experts[local_idx];
    if constexpr (ROW_BITS == 0) {
        if (ed.dtype == static_cast<uint32_t>(TensorDType::MXFP4_UE8M0)) {
            for (int r = warp_id; r < 16 * NT_PER_BLK; r += 8) {
                int row_d = nt_base * 16 + r;
                if (row_d >= hidden_size) break;
                float ym[G_EXACT];
                warp_mxfp4_row_grouped<G_EXACT>(inter_act, slots, cnt, static_cast<const uint8_t*>(ed.w2_data),
                                                static_cast<const uint8_t*>(ed.w2_scale), row_d, inter_dim, lane, ym);
                if (lane == 0) {
                    #pragma unroll
                    for (int j = 0; j < G_EXACT; ++j) {
                        if (j < cnt) {
                            if constexpr (WRITE_SLOTS) {
                                y_acc_f32[static_cast<size_t>(slots[j]) * hidden_size + row_d] = ym[j];
                            } else {
                                atomicAdd(&y_acc_f32[static_cast<size_t>(toks[j]) * hidden_size + row_d], ym[j]);
                            }
                        }
                    }
                }
            }
            pdl_trigger_next();
            return;
        }
    }
    const int eff_bpw = (ROW_BITS > 0) ? 0 : ((uniform_bpw_x100 > 0) ? uniform_bpw_x100 : static_cast<int>(ed.bpw_x100));
    const int row_bits_rt = (ROW_BITS > 0) ? ROW_BITS : ((16 * eff_bpw) / 100);
    float yv[NT_PER_BLK][G_EXACT];
    block_exl3_u4_dbuf_g_nt<ROW_BITS, G_EXACT, NT_PER_BLK, HAS_K_TAIL>(inter_act, s0, s1, s2, s3, ed.w2_data, ed.w2_scale, ed.w2_aux, ed.flags, row_bits_rt, nt_base, hidden_size, inter_dim, tid, warp_id, lane16, hw, hw_id, s_lut, s_xrot, s_tiles, s_sc, s_red, yv);
    if (warp_id == 0 && hw == 0) {
        #pragma unroll
        for (int r = 0; r < NT_PER_BLK; ++r) {
            int out_d = (nt_base + r) * 16 + lane16;
            if (out_d < hidden_size) {
                #pragma unroll
                for (int j = 0; j < G_EXACT; ++j) {
                    if (j < cnt) {
                        if constexpr (WRITE_SLOTS) {
                            y_acc_f32[static_cast<size_t>(slots[j]) * hidden_size + out_d] = yv[r][j];
                        } else {
                            atomicAdd(&y_acc_f32[static_cast<size_t>(toks[j]) * hidden_size + out_d], yv[r][j]);
                        }
                    }
                }
            }
        }
    }
    pdl_trigger_next();
}

}  // namespace

namespace detail {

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
    cudaStream_t stream) {
    auto& sc = moe_group_scratch(stream);
    sc.ensure(stream);
    launch_pdl(moe_split_group_slots_kernel, dim3(1), dim3(128), 0, stream,
        topk_indices, exp_start, n_local_experts, topk, n_slots,
        sc.d_group_local_e, sc.d_group_cnt, sc.d_group_slots, sc.d_group_toks,
        sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
        sc.d_n_g2, sc.d_g2_local_e, sc.d_g2_slots, sc.d_g2_toks,
        sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks);
    launch_moe_u4_w13_s1_from_list(
        rb, tail, true, x, local_experts, topk_indices, sc, topk_weights, inter_act_out,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100, stream);
    auto run_g = [&](auto rb_tag, auto t_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        constexpr bool TAIL = decltype(t_tag)::value;
        if (n_slots >= 2) {
            dim3 gg2((inter_dim + 15) / 16, n_slots / 2);
            launch_pdl(moe_u4_w13_exl3_g_kernel<RB, 2, 1, TAIL>, gg2, dim3(256), 0, stream,
                x, local_experts, sc.d_n_g2, sc.d_g2_local_e, nullptr, sc.d_g2_slots, sc.d_g2_toks,
                topk_weights, inter_act_out, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
        }
        if (n_slots >= 3) {
            dim3 gg4((inter_dim + 31) / 32, n_slots / 3);
            launch_pdl(moe_u4_w13_exl3_g_kernel<RB, 4, 2, TAIL>, gg4, dim3(256), 0, stream,
                x, local_experts, sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks,
                topk_weights, inter_act_out, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
        }
    };
    auto run_t = [&](auto rb_tag) {
        if (tail) run_g(rb_tag, std::true_type{});
        else run_g(rb_tag, std::false_type{});
    };
    if (rb == 40) run_t(std::integral_constant<int, 40>{});
    else if (rb == 44) run_t(std::integral_constant<int, 44>{});
    else if (rb == 48) run_t(std::integral_constant<int, 48>{});
    else run_t(std::integral_constant<int, 0>{});
}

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
    cudaStream_t stream) {
    sc.ensure(stream);
    if (!reuse_split || (hidden_size % 128) != 0) {
        moe_split_group_slots_kernel<<<1, 128, 0, stream>>>(
            topk_indices, exp_start, n_local_experts, topk, n_slots,
            sc.d_group_local_e, sc.d_group_cnt, sc.d_group_slots, sc.d_group_toks,
            sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
            sc.d_n_g2, sc.d_g2_local_e, sc.d_g2_slots, sc.d_g2_toks,
            sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks);
        SPARK_KERNEL_CHECK();
    }
    launch_moe_u4_w2_s1_from_list(
        rb, tail, use_det, true, inter_act, local_experts, topk_indices, sc, w2_dst,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100, stream);
    auto run_g = [&](auto rb_tag, auto t_tag, auto d_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        constexpr bool TAIL = decltype(t_tag)::value;
        constexpr bool DET = decltype(d_tag)::value;
        if (n_slots >= 2) {
            dim3 gg2((hidden_size + 15) / 16, n_slots / 2);
            launch_pdl(moe_u4_w2_exl3_g_kernel<RB, 2, 1, TAIL, DET>, gg2, dim3(256), 0, stream,
                inter_act, local_experts, sc.d_n_g2, sc.d_g2_local_e, nullptr, sc.d_g2_slots, sc.d_g2_toks,
                w2_dst, hidden_size, inter_dim, uniform_bpw_x100);
        }
        if (n_slots >= 3) {
            dim3 gg4((hidden_size + 31) / 32, n_slots / 3);
            launch_pdl(moe_u4_w2_exl3_g_kernel<RB, 4, 2, TAIL, DET>, gg4, dim3(256), 0, stream,
                inter_act, local_experts, sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks,
                w2_dst, hidden_size, inter_dim, uniform_bpw_x100);
        }
    };
    auto run_td = [&](auto rb_tag) {
        if (tail) {
            if (use_det) run_g(rb_tag, std::true_type{}, std::true_type{});
            else run_g(rb_tag, std::true_type{}, std::false_type{});
        } else {
            if (use_det) run_g(rb_tag, std::false_type{}, std::true_type{});
            else run_g(rb_tag, std::false_type{}, std::false_type{});
        }
    };
    if (rb == 40) run_td(std::integral_constant<int, 40>{});
    else if (rb == 44) run_td(std::integral_constant<int, 44>{});
    else if (rb == 48) run_td(std::integral_constant<int, 48>{});
    else run_td(std::integral_constant<int, 0>{});
}

}  // namespace detail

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
    const float* shared_out_f32,
    __nv_bfloat16* y_out_bf16,
    cudaEvent_t wait_ev_before_reduce) {
    if (M < 2 || topk <= 0 || n_local_experts <= 0 || hidden_size <= 0 || inter_dim <= 0) return false;
    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 > MoeGroupScratch::MAX_SLOTS) return false;
    const int n_slots = static_cast<int>(n_slots64);
    if ((hidden_size % 128) != 0 || (inter_dim % 128) != 0) return false;
    if (uniform_bpw_x100 != 0 && !is_supported_exl3_bpw(uniform_bpw_x100)) return false;

    auto& sc = moe_group_scratch(stream);
    sc.ensure(stream);
    const size_t need_slot_y = static_cast<size_t>(n_slots) * static_cast<size_t>(hidden_size);
    const bool use_det = (n_slots <= MoeGroupScratch::MAX_DET_SLOTS) &&
                         (need_slot_y <= MoeGroupScratch::kBaseSlotYFloats);
    float* w2_dst = y_acc_f32;
    if (use_det) {
        w2_dst = sc.ensure_slot_y(need_slot_y, stream);
    } else {
        SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(M) * hidden_size * sizeof(float), stream));
    }
    launch_pdl(moe_split_group_slots_kernel, dim3(1), dim3(128), 0, stream,
        topk_indices, exp_start, n_local_experts, topk, n_slots,
        sc.d_group_local_e, sc.d_group_cnt, sc.d_group_slots, sc.d_group_toks,
        sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
        sc.d_n_g2, sc.d_g2_local_e, sc.d_g2_slots, sc.d_g2_toks,
        sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks);

    const bool single_stream_pdl = (M <= 8);
    const bool use_g2 = (n_slots >= 2);
    const bool use_g4 = (M >= 3 && n_slots >= 3);
    if (!single_stream_pdl && (use_g2 || use_g4)) {
        SPARK_CUDA_CHECK(cudaEventRecord(sc.ev_split, stream));
        if (use_g2) SPARK_CUDA_CHECK(cudaStreamWaitEvent(sc.s_g2, sc.ev_split, 0));
        if (use_g4) SPARK_CUDA_CHECK(cudaStreamWaitEvent(sc.s_g4, sc.ev_split, 0));
    }

    const int rb = (uniform_bpw_x100 == 250) ? 40 : (uniform_bpw_x100 == 275) ? 44 : (uniform_bpw_x100 == 300) ? 48 : 0;
    const bool h_tail = ((hidden_size % 256) != 0);
    const bool i_tail = ((inter_dim % 256) != 0);

    // Branch 1 (caller stream): s1 w13 -> w2 (DRAM-bound, PDL-chained)
    detail::launch_moe_u4_w13_s1_from_list(
        rb, h_tail, false, x, local_experts, topk_indices, sc, topk_weights, inter_act_scratch,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100, stream);
    detail::launch_moe_u4_w2_s1_from_list(
        rb, i_tail, use_det, false, inter_act_scratch, local_experts, topk_indices, sc, w2_dst,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100, stream);

    auto run_g_branches = [&](auto rb_tag, auto t13_tag, auto t2_tag, auto det_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        constexpr bool T13 = decltype(t13_tag)::value;
        constexpr bool T2 = decltype(t2_tag)::value;
        constexpr bool DET = decltype(det_tag)::value;
        if (use_g2) {
            dim3 gg2_13((inter_dim + 15) / 16, n_slots / 2);
            dim3 gg2_2((hidden_size + 15) / 16, n_slots / 2);
            cudaStream_t sg2 = single_stream_pdl ? stream : sc.s_g2;
            launch_pdl(moe_u4_w13_exl3_g_kernel<RB, 2, 1, T13>, gg2_13, dim3(256), 0, sg2,
                x, local_experts, sc.d_n_g2, sc.d_g2_local_e, nullptr, sc.d_g2_slots, sc.d_g2_toks,
                topk_weights, inter_act_scratch, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
            launch_pdl(moe_u4_w2_exl3_g_kernel<RB, 2, 1, T2, DET>, gg2_2, dim3(256), 0, sg2,
                inter_act_scratch, local_experts, sc.d_n_g2, sc.d_g2_local_e, nullptr, sc.d_g2_slots, sc.d_g2_toks,
                w2_dst, hidden_size, inter_dim, uniform_bpw_x100);
            if (!single_stream_pdl) SPARK_CUDA_CHECK(cudaEventRecord(sc.ev_g2_done, sc.s_g2));
        }
        if (use_g4) {
            dim3 gg4_13((inter_dim + 31) / 32, n_slots / 3);
            dim3 gg4_2((hidden_size + 31) / 32, n_slots / 3);
            cudaStream_t sg4 = single_stream_pdl ? stream : sc.s_g4;
            launch_pdl(moe_u4_w13_exl3_g_kernel<RB, 4, 2, T13>, gg4_13, dim3(256), 0, sg4,
                x, local_experts, sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks,
                topk_weights, inter_act_scratch, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
            launch_pdl(moe_u4_w2_exl3_g_kernel<RB, 4, 2, T2, DET>, gg4_2, dim3(256), 0, sg4,
                inter_act_scratch, local_experts, sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks,
                w2_dst, hidden_size, inter_dim, uniform_bpw_x100);
            if (!single_stream_pdl) SPARK_CUDA_CHECK(cudaEventRecord(sc.ev_g4_done, sc.s_g4));
        }
    };
    auto dispatch_det = [&](auto rb_tag, auto t13_tag, auto t2_tag) {
        if (use_det) run_g_branches(rb_tag, t13_tag, t2_tag, std::true_type{});
        else run_g_branches(rb_tag, t13_tag, t2_tag, std::false_type{});
    };
    auto dispatch_t = [&](auto rb_tag) {
        if (!h_tail && !i_tail) dispatch_det(rb_tag, std::false_type{}, std::false_type{});
        else if (!h_tail && i_tail) dispatch_det(rb_tag, std::false_type{}, std::true_type{});
        else if (h_tail && !i_tail) dispatch_det(rb_tag, std::true_type{}, std::false_type{});
        else dispatch_det(rb_tag, std::true_type{}, std::true_type{});
    };
    if (rb == 40) dispatch_t(std::integral_constant<int, 40>{});
    else if (rb == 44) dispatch_t(std::integral_constant<int, 44>{});
    else if (rb == 48) dispatch_t(std::integral_constant<int, 48>{});
    else dispatch_t(std::integral_constant<int, 0>{});

    if (!single_stream_pdl) {
        if (use_g2) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, sc.ev_g2_done, 0));
        if (use_g4) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, sc.ev_g4_done, 0));
    }
    if (wait_ev_before_reduce) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
    if (use_det) {
        launch_moe_slot_reduce_impl(
            w2_dst, topk_indices, shared_out_f32, y_acc_f32, y_out_bf16,
            M, topk, hidden_size, exp_start, n_local_experts, stream);
    } else {
        detail::launch_moe_epilogue_add_cast(
            y_acc_f32, shared_out_f32, y_out_bf16, static_cast<size_t>(M) * hidden_size, stream);
    }
    return true;
}

}  // namespace kernels
}  // namespace spark
