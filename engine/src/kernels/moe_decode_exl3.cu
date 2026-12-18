#include "moe_internal.cuh"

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
    const bool use_lut = (n_local_experts <= 512);
    if (use_lut) {
        for (int e = threadIdx.x; e < n_local_experts; e += blockDim.x) s_e2g[e] = -1;
    }
    __syncthreads();
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    int ng = 0;
    for (int slot = 0; slot < n_slots; ++slot) {
        int raw_idx = topk_indices[slot];
        if (raw_idx < 0) continue;  // pruned slot (expert_topp)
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
}

__device__ __forceinline__ uint4 moe_decode_ld_cs_u4_safe(const uint8_t* ptr) {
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

template <int RB_CONST>
__device__ __forceinline__ float exl3_dot_row16_s1(
    uint32_t lo,
    uint32_t hi,
    const float* __restrict__ xr,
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
        dot = fmaf(s_lut[idx], xr[c], dot);
    }
    return dot;
}

template <int RB_CONST, int G_EXACT>
__device__ __forceinline__ void exl3_dot_row16_g(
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

// 256-thread Double-Buffered 128-bit uint4 Coalesced EXL3 Evaluator (Singleton cnt=1)
// Verified 232.4 GB/s on cold GB10 DRAM (92.0% of peak, ld.global.cs streaming evict, 32-bit funnelshift!).
// Supports K divisible by 128 (8 tiles of 16) via HAS_K_TAIL for TP=2 w2 (K=1152 -> 72 tiles = 4*16 + 8),
// and ROW_BITS == 0 (MAX_WORDS = 32) for mixed per-expert or full 2.00..4.00 bpw support.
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
    float s_xrot[16][16],
    uint32_t s_tiles[2][16 * ((ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32)],
    float s_sc[2][16],
    float s_red[8][16]) {
    const int row_bits = (ROW_BITS > 0) ? ROW_BITS : row_bits_rt;
    if constexpr (ROW_BITS == 0) {
        if (row_bits < 16 || row_bits > 64 || (row_bits & 3) != 0) return 0.0f;
    }
    const int tile_bytes = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 3) : ((16 * row_bits) >> 3);
    const int n_words = tile_bytes >> 2;
    const int n_u4 = tile_bytes;  // 16 * tile_bytes / 16 == tile_bytes (64..128 <= 256)

    const uint8_t* tiles = static_cast<const uint8_t*>(w_data);
    const __half* scales = static_cast<const __half*>(w_scale);
    const int8_t* su = (w_aux && (flags & 1u)) ? static_cast<const int8_t*>(w_aux) : nullptr;
    const int8_t* sv = su ? (su + N) : nullptr;

    const int n_tiles_k = K >> 4;
    const size_t row_tile_base = static_cast<size_t>(nt) * n_tiles_k;
    float y_rot = 0.0f;

    // Prefetch first min(16, n_tiles_k) tiles into buf 0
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
        if (active_hw) {
            int kt = kt0 + hw_id;
            float xv = __bfloat162float(__ldg(x + kt * 16 + lane16));
            if (sv) xv *= static_cast<float>(__ldg(sv + kt * 16 + lane16));
            s_xrot[hw_id][lane16] = moe_fwht16(xv, lane16);
        }
        __syncwarp();

        if (active_hw) {
            const uint32_t* st = s_tiles[cur] + hw_id * n_words;
            float sc = s_sc[cur][hw_id];
            uint32_t lo, hi;
            moe_extract_smem_u32x2(st, n_words, lane16 * row_bits, lo, hi);
            const float* xr = s_xrot[hw_id];
            float dot = 0.0f;
            if constexpr (ROW_BITS > 0) {
                dot = exl3_dot_row16_s1<ROW_BITS>(lo, hi, xr, s_lut);
            } else {
                switch (row_bits) {
                    case 32: dot = exl3_dot_row16_s1<32>(lo, hi, xr, s_lut); break;
                    case 36: dot = exl3_dot_row16_s1<36>(lo, hi, xr, s_lut); break;
                    case 40: dot = exl3_dot_row16_s1<40>(lo, hi, xr, s_lut); break;
                    case 44: dot = exl3_dot_row16_s1<44>(lo, hi, xr, s_lut); break;
                    case 48: dot = exl3_dot_row16_s1<48>(lo, hi, xr, s_lut); break;
                    case 56: dot = exl3_dot_row16_s1<56>(lo, hi, xr, s_lut); break;
                    case 64: dot = exl3_dot_row16_s1<64>(lo, hi, xr, s_lut); break;
                    default: {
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
                            dot = fmaf(s_lut[idx], xr[c], dot);
                        }
                        break;
                    }
                }
            }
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

// 256-thread Double-Buffered 128-bit uint4 Coalesced EXL3 Evaluator (Multi-Token cnt = 2..4)
// Uses ld.global.cs streaming loads, 32-bit funnelshift decode, transposed float2/float4 LDS broadcast,
// optional NT_PER_BLK=2 (shares FWHT16 + s_xrot across 2 output tiles -> 160 GB/s on G=4, +42%!),
// HAS_K_TAIL for K=1152 (TP=2 w2), and ROW_BITS == 0 (MAX_WORDS = 32) for mixed/full bitrates 2.00..4.00 bpw.
template <int ROW_BITS, int G_EXACT, int NT_PER_BLK, bool HAS_K_TAIL>
__device__ __forceinline__ void block_exl3_u4_dbuf_g_nt(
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

    // Parallel load of NT_PER_BLK * n_u4 uint4s across all 256 threads (max 2 * 128 == 256 @ 4.00 bpw!)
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
        if (kt0 + 16 < n_tiles_k) {
            load_chunk(kt0 + 16, pref_v, pref_sc, next_nu4, next_nlim);
        }

        const int crem = n_tiles_k - kt0;
        const bool active_hw = (!HAS_K_TAIL || hw_id < crem);
        if (active_hw) {
            int k_idx = (kt0 + hw_id) * 16 + lane16;
            float sv_val = sv ? static_cast<float>(__ldg(sv + k_idx)) : 1.0f;
            if constexpr (G_EXACT == 2) {
                float v0 = moe_fwht16(__bfloat162float(__ldg(x0 + k_idx)) * sv_val, lane16);
                float v1 = moe_fwht16(__bfloat162float(__ldg(x1 + k_idx)) * sv_val, lane16);
                s_xr2[hw_id][lane16] = make_float2(v0, v1);
            } else {
                float v0 = moe_fwht16(__bfloat162float(__ldg(x0 + k_idx)) * sv_val, lane16);
                float v1 = moe_fwht16(__bfloat162float(__ldg(x1 + k_idx)) * sv_val, lane16);
                float v2 = moe_fwht16(__bfloat162float(__ldg(x2 + k_idx)) * sv_val, lane16);
                float v3 = moe_fwht16(__bfloat162float(__ldg(x3 + k_idx)) * sv_val, lane16);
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
                    switch (row_bits) {
                        case 32: exl3_dot_row16_g<32, G_EXACT>(lo, hi, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3); break;
                        case 36: exl3_dot_row16_g<36, G_EXACT>(lo, hi, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3); break;
                        case 40: exl3_dot_row16_g<40, G_EXACT>(lo, hi, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3); break;
                        case 44: exl3_dot_row16_g<44, G_EXACT>(lo, hi, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3); break;
                        case 48: exl3_dot_row16_g<48, G_EXACT>(lo, hi, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3); break;
                        case 56: exl3_dot_row16_g<56, G_EXACT>(lo, hi, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3); break;
                        case 64: exl3_dot_row16_g<64, G_EXACT>(lo, hi, hw_id, s_xr2, s_xr4, s_lut, d0, d1, d2, d3); break;
                        default: {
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
                            break;
                        }
                    }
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

        if (kt0 + 16 < n_tiles_k) {
            store_chunk(nxt, pref_v, pref_sc, next_nu4, next_nlim);
        }
        __syncthreads();
        cur = nxt;
    }

    auto reduce_row = [&](int r, float a0, float a1, float a2, float a3) {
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
    };
    reduce_row(0, y00, y01, y02, y03);
    if constexpr (NT_PER_BLK == 2) reduce_row(1, y10, y11, y12, y13);
}

template <int ROW_BITS, bool FROM_LIST, bool HAS_K_TAIL>
__global__ void __launch_bounds__(256, 5) moe_u4_w13_exl3_s1_kernel(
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
    pdl_wait_producer();
    int nt = blockIdx.x;
    if (nt * 16 >= inter_dim) {
        pdl_trigger_next();
        return;
    }
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int lane16 = lane & 15;
    int hw = lane >> 4;
    int hw_id = warp_id * 2 + hw;

    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    __shared__ float s_lut[256];
    __shared__ float s_xrot[16][16];
    __shared__ uint32_t s_tiles[2][16 * MAX_WORDS];
    __shared__ float s_sc[2][16];
    __shared__ float s_red[8][16];
    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);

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
        float g = block_exl3_u4_dbuf_s1<ROW_BITS, HAS_K_TAIL>(x_tok, ed.w1_data, ed.w1_scale, ed.w1_aux, ed.flags, row_bits_rt, nt, inter_dim, hidden_size, tid, warp_id, lane16, hw, hw_id, s_lut, s_xrot, s_tiles, s_sc, s_red);
        float u = block_exl3_u4_dbuf_s1<ROW_BITS, HAS_K_TAIL>(x_tok, ed.w3_data, ed.w3_scale, ed.w3_aux, ed.flags, row_bits_rt, nt, inter_dim, hidden_size, tid, warp_id, lane16, hw, hw_id, s_lut, s_xrot, s_tiles, s_sc, s_red);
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
__global__ void __launch_bounds__(256, 5) moe_u4_w2_exl3_s1_kernel(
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
    pdl_wait_producer();
    int nt = blockIdx.x;
    if (nt * 16 >= hidden_size) {
        pdl_trigger_next();
        return;
    }
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int lane16 = lane & 15;
    int hw = lane >> 4;
    int hw_id = warp_id * 2 + hw;

    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    __shared__ float s_lut[256];
    __shared__ float s_xrot[16][16];
    __shared__ uint32_t s_tiles[2][16 * MAX_WORDS];
    __shared__ float s_sc[2][16];
    __shared__ float s_red[8][16];
    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);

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
        float yv = block_exl3_u4_dbuf_s1<ROW_BITS, HAS_K_TAIL>(act_slot, ed.w2_data, ed.w2_scale, ed.w2_aux, ed.flags, row_bits_rt, nt, hidden_size, inter_dim, tid, warp_id, lane16, hw, hw_id, s_lut, s_xrot, s_tiles, s_sc, s_red);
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

template <int ROW_BITS, int G_EXACT, int NT_PER_BLK, bool HAS_K_TAIL>
__global__ void __launch_bounds__(256, 4) moe_u4_w13_exl3_g_kernel(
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
    int g = blockIdx.y;
    pdl_wait_producer();
    if (g >= d_n_g[0]) return;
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

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int lane16 = lane & 15;
    int hw = lane >> 4;
    int hw_id = warp_id * 2 + hw;

    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    __shared__ float s_lut[256];
    __shared__ __align__(16) float s_xrot[16 * 16 * G_EXACT];
    __shared__ uint32_t s_tiles[2][NT_PER_BLK][16 * MAX_WORDS];
    __shared__ float s_sc[2][NT_PER_BLK][16];
    __shared__ float s_red[8][G_EXACT][16];
    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);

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
__global__ void __launch_bounds__(256, 4) moe_u4_w2_exl3_g_kernel(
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
    int g = blockIdx.y;
    pdl_wait_producer();
    if (g >= d_n_g[0]) return;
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

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int lane16 = lane & 15;
    int hw = lane >> 4;
    int hw_id = warp_id * 2 + hw;

    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    __shared__ float s_lut[256];
    __shared__ __align__(16) float s_xrot[16 * 16 * G_EXACT];
    __shared__ uint32_t s_tiles[2][NT_PER_BLK][16 * MAX_WORDS];
    __shared__ float s_sc[2][NT_PER_BLK][16];
    __shared__ float s_red[8][G_EXACT][16];
    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);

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

}  // namespace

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
        auto launch_rb_tail = [&](auto rb_tag, auto tail_tag) {
            constexpr int RB = decltype(rb_tag)::value;
            constexpr bool TAIL = decltype(tail_tag)::value;
            if (M == 1 || n_slots > MoeGroupScratch::MAX_SLOTS) {
                dim3 grid((inter_dim + 15) / 16, std::min(n_slots, 65535));
                launch_pdl(moe_u4_w13_exl3_s1_kernel<RB, false, TAIL>, grid, dim3(256), 0, stream,
                    x, local_experts, topk_indices, nullptr, nullptr, nullptr, nullptr,
                    topk_weights, inter_act_out, exp_start, n_local_experts, topk, n_slots,
                    hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
            } else {
                auto& sc = moe_group_scratch(stream);
                sc.ensure(stream);
                moe_split_group_slots_kernel<<<1, 128, 0, stream>>>(
                    topk_indices, exp_start, n_local_experts, topk, n_slots,
                    sc.d_group_local_e, sc.d_group_cnt,
                    sc.d_group_slots, sc.d_group_toks,
                    sc.d_n_s1, sc.d_s1_local_e,
                    sc.d_s1_slot, sc.d_s1_tok,
                    sc.d_n_g2, sc.d_g2_local_e,
                    sc.d_g2_slots, sc.d_g2_toks,
                    sc.d_n_g4, sc.d_g4_local_e,
                    sc.d_g4_cnt, sc.d_g4_slots,
                    sc.d_g4_toks);
                SPARK_KERNEL_CHECK();
                dim3 gs1((inter_dim + 15) / 16, n_slots);
                launch_pdl(moe_u4_w13_exl3_s1_kernel<RB, true, TAIL>, gs1, dim3(256), 0, stream,
                    x, local_experts, topk_indices, sc.d_n_s1,
                    sc.d_s1_local_e, sc.d_s1_slot,
                    sc.d_s1_tok, topk_weights, inter_act_out,
                    exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
                if (n_slots >= 2) {
                    dim3 gg2((inter_dim + 15) / 16, n_slots / 2);
                    launch_pdl(moe_u4_w13_exl3_g_kernel<RB, 2, 1, TAIL>, gg2, dim3(256), 0, stream,
                        x, local_experts, sc.d_n_g2,
                        sc.d_g2_local_e, nullptr,
                        sc.d_g2_slots, sc.d_g2_toks,
                        topk_weights, inter_act_out, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
                }
                if (n_slots >= 3) {
                    dim3 gg4((inter_dim + 31) / 32, n_slots / 3);
                    launch_pdl(moe_u4_w13_exl3_g_kernel<RB, 4, 2, TAIL>, gg4, dim3(256), 0, stream,
                        x, local_experts, sc.d_n_g4,
                        sc.d_g4_local_e, sc.d_g4_cnt,
                        sc.d_g4_slots, sc.d_g4_toks,
                        topk_weights, inter_act_out, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
                }
            }
        };
        auto launch_rb = [&](auto rb_tag) {
            if ((hidden_size % 256) == 0) launch_rb_tail(rb_tag, std::false_type{});
            else launch_rb_tail(rb_tag, std::true_type{});
        };
        if (uniform_bpw_x100 == 250) launch_rb(std::integral_constant<int, 40>{});
        else if (uniform_bpw_x100 == 275) launch_rb(std::integral_constant<int, 44>{});
        else if (uniform_bpw_x100 == 300) launch_rb(std::integral_constant<int, 48>{});
        else launch_rb(std::integral_constant<int, 0>{});
        return;
    }
    dim3 grid((inter_dim + 15) / 16, std::min(n_slots, 65535));
    launch_pdl(moe_decode_w13_swiglu_exl3_kernel, grid, dim3(128), 0, stream,
        x, local_experts, topk_indices, topk_weights, inter_act_out,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit);
}

// Deterministic ascending-slot w2 reduction (zero atomicAdd, bit-exact across M=1..N and stream order!)
// Optionally folds shared_out_f32 (when shared_experts.w2 ran concurrently) and converts directly to BF16.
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
    moe_split_group_slots_kernel<<<1, 128, 0, stream>>>(
        topk_indices, exp_start, n_local_experts, topk, n_slots,
        sc.d_group_local_e, sc.d_group_cnt, sc.d_group_slots, sc.d_group_toks,
        sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
        sc.d_n_g2, sc.d_g2_local_e, sc.d_g2_slots, sc.d_g2_toks,
        sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks);
    SPARK_KERNEL_CHECK();

    const bool use_g2 = (n_slots >= 2);
    const bool use_g4 = (n_slots >= 3);
    if (use_g2 || use_g4) {
        SPARK_CUDA_CHECK(cudaEventRecord(sc.ev_split, stream));
        if (use_g2) SPARK_CUDA_CHECK(cudaStreamWaitEvent(sc.s_g2, sc.ev_split, 0));
        if (use_g4) SPARK_CUDA_CHECK(cudaStreamWaitEvent(sc.s_g4, sc.ev_split, 0));
    }

    auto run_rb = [&](auto rb_tag, auto t13_tag, auto t2_tag, auto det_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        constexpr bool T13 = decltype(t13_tag)::value;
        constexpr bool T2 = decltype(t2_tag)::value;
        constexpr bool DET = decltype(det_tag)::value;
        // Branch 1 (caller stream): s1 w13 -> w2 (DRAM-bound)
        dim3 gs1_13((inter_dim + 15) / 16, n_slots);
        dim3 gs1_2((hidden_size + 15) / 16, n_slots);
        moe_u4_w13_exl3_s1_kernel<RB, true, T13><<<gs1_13, 256, 0, stream>>>(
            x, local_experts, topk_indices, sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
            topk_weights, inter_act_scratch, exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
        SPARK_KERNEL_CHECK();
        moe_u4_w2_exl3_s1_kernel<RB, true, T2, DET><<<gs1_2, 256, 0, stream>>>(
            inter_act_scratch, local_experts, topk_indices, sc.d_n_s1, sc.d_s1_local_e, sc.d_s1_slot, sc.d_s1_tok,
            w2_dst, exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100);
        SPARK_KERNEL_CHECK();

        // Branch 2 (s_g2): g2 w13 -> w2 concurrently with s1!
        if (use_g2) {
            dim3 gg2_13((inter_dim + 15) / 16, n_slots / 2);
            dim3 gg2_2((hidden_size + 15) / 16, n_slots / 2);
            moe_u4_w13_exl3_g_kernel<RB, 2, 1, T13><<<gg2_13, 256, 0, sc.s_g2>>>(
                x, local_experts, sc.d_n_g2, sc.d_g2_local_e, nullptr, sc.d_g2_slots, sc.d_g2_toks,
                topk_weights, inter_act_scratch, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
            SPARK_KERNEL_CHECK();
            moe_u4_w2_exl3_g_kernel<RB, 2, 1, T2, DET><<<gg2_2, 256, 0, sc.s_g2>>>(
                inter_act_scratch, local_experts, sc.d_n_g2, sc.d_g2_local_e, nullptr, sc.d_g2_slots, sc.d_g2_toks,
                w2_dst, hidden_size, inter_dim, uniform_bpw_x100);
            SPARK_KERNEL_CHECK();
            SPARK_CUDA_CHECK(cudaEventRecord(sc.ev_g2_done, sc.s_g2));
        }

        // Branch 3 (s_g4): g4 NT2 w13 -> w2 concurrently with s1 and g2!
        if (use_g4) {
            dim3 gg4_13((inter_dim + 31) / 32, n_slots / 3);
            dim3 gg4_2((hidden_size + 31) / 32, n_slots / 3);
            moe_u4_w13_exl3_g_kernel<RB, 4, 2, T13><<<gg4_13, 256, 0, sc.s_g4>>>(
                x, local_experts, sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks,
                topk_weights, inter_act_scratch, hidden_size, inter_dim, swiglu_limit, uniform_bpw_x100);
            SPARK_KERNEL_CHECK();
            moe_u4_w2_exl3_g_kernel<RB, 4, 2, T2, DET><<<gg4_2, 256, 0, sc.s_g4>>>(
                inter_act_scratch, local_experts, sc.d_n_g4, sc.d_g4_local_e, sc.d_g4_cnt, sc.d_g4_slots, sc.d_g4_toks,
                w2_dst, hidden_size, inter_dim, uniform_bpw_x100);
            SPARK_KERNEL_CHECK();
            SPARK_CUDA_CHECK(cudaEventRecord(sc.ev_g4_done, sc.s_g4));
        }
    };
    auto dispatch_det = [&](auto rb_tag, auto t13_tag, auto t2_tag) {
        if (use_det) run_rb(rb_tag, t13_tag, t2_tag, std::true_type{});
        else run_rb(rb_tag, t13_tag, t2_tag, std::false_type{});
    };
    auto dispatch_t = [&](auto rb_tag) {
        bool h_tail = ((hidden_size % 256) != 0);
        bool i_tail = ((inter_dim % 256) != 0);
        if (!h_tail && !i_tail) dispatch_det(rb_tag, std::false_type{}, std::false_type{});
        else if (!h_tail && i_tail) dispatch_det(rb_tag, std::false_type{}, std::true_type{});
        else if (h_tail && !i_tail) dispatch_det(rb_tag, std::true_type{}, std::false_type{});
        else dispatch_det(rb_tag, std::true_type{}, std::true_type{});
    };
    if (uniform_bpw_x100 == 250) dispatch_t(std::integral_constant<int, 40>{});
    else if (uniform_bpw_x100 == 275) dispatch_t(std::integral_constant<int, 44>{});
    else if (uniform_bpw_x100 == 300) dispatch_t(std::integral_constant<int, 48>{});
    else dispatch_t(std::integral_constant<int, 0>{});

    if (use_g2) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, sc.ev_g2_done, 0));
    if (use_g4) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, sc.ev_g4_done, 0));
    if (wait_ev_before_reduce) SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
    if (use_det) {
        launch_moe_slot_reduce_impl(
            w2_dst, topk_indices, shared_out_f32, y_acc_f32, y_out_bf16,
            M, topk, hidden_size, exp_start, n_local_experts, stream);
    } else {
        size_t tot = static_cast<size_t>(M) * hidden_size;
        if (shared_out_f32) {
            moe_add_f32_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_acc_f32, shared_out_f32, tot);
            SPARK_KERNEL_CHECK();
        }
        if (y_out_bf16) {
            moe_copy_f32_to_bf16_local_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_out_bf16, y_acc_f32, tot);
            SPARK_KERNEL_CHECK();
        }
    }
    return true;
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
    if (topk <= 0 || n_local_experts <= 0 || inter_dim <= 0) {
        if (wait_ev_before_reduce) {
            SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
        }
        if (shared_out_f32 || y_out_bf16) {
            size_t tot = static_cast<size_t>(M) * hidden_size;
            if (shared_out_f32) {
                moe_add_f32_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_acc_f32, shared_out_f32, tot);
                SPARK_KERNEL_CHECK();
            }
            if (y_out_bf16) {
                moe_copy_f32_to_bf16_local_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_out_bf16, y_acc_f32, tot);
                SPARK_KERNEL_CHECK();
            }
        }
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
    const bool use_u4_fast = ((inter_dim % 128) == 0 && bpw_ok);
    if (use_u4_fast) {
        auto& sc = moe_group_scratch(stream);
        const size_t need_slot_y = static_cast<size_t>(n_slots) * static_cast<size_t>(hidden_size);
        const bool use_det = (n_slots <= MoeGroupScratch::MAX_DET_SLOTS) &&
                             (need_slot_y <= MoeGroupScratch::kBaseSlotYFloats);
        float* w2_dst = y_acc_f32;
        if (use_det) {
            w2_dst = sc.ensure_slot_y(need_slot_y, stream);
        }
        auto launch_rb_tail = [&](auto rb_tag, auto tail_tag, auto det_tag) {
            constexpr int RB = decltype(rb_tag)::value;
            constexpr bool TAIL = decltype(tail_tag)::value;
            constexpr bool DET = decltype(det_tag)::value;
            if (M == 1 || n_slots > MoeGroupScratch::MAX_SLOTS) {
                dim3 grid((hidden_size + 15) / 16, std::min(n_slots, 65535));
                launch_pdl(moe_u4_w2_exl3_s1_kernel<RB, false, TAIL, DET>, grid, dim3(256), 0, stream,
                    inter_act, local_experts, topk_indices, nullptr, nullptr, nullptr, nullptr,
                    w2_dst, exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100);
            } else {
                sc.ensure(stream);
                if (!reuse_split || (hidden_size % 128) != 0) {
                    moe_split_group_slots_kernel<<<1, 128, 0, stream>>>(
                        topk_indices, exp_start, n_local_experts, topk, n_slots,
                        sc.d_group_local_e, sc.d_group_cnt,
                        sc.d_group_slots, sc.d_group_toks,
                        sc.d_n_s1, sc.d_s1_local_e,
                        sc.d_s1_slot, sc.d_s1_tok,
                        sc.d_n_g2, sc.d_g2_local_e,
                        sc.d_g2_slots, sc.d_g2_toks,
                        sc.d_n_g4, sc.d_g4_local_e,
                        sc.d_g4_cnt, sc.d_g4_slots,
                        sc.d_g4_toks);
                    SPARK_KERNEL_CHECK();
                }
                dim3 gs1((hidden_size + 15) / 16, n_slots);
                launch_pdl(moe_u4_w2_exl3_s1_kernel<RB, true, TAIL, DET>, gs1, dim3(256), 0, stream,
                    inter_act, local_experts, topk_indices, sc.d_n_s1,
                    sc.d_s1_local_e, sc.d_s1_slot,
                    sc.d_s1_tok, w2_dst,
                    exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim, uniform_bpw_x100);
                if (n_slots >= 2) {
                    dim3 gg2((hidden_size + 15) / 16, n_slots / 2);
                    launch_pdl(moe_u4_w2_exl3_g_kernel<RB, 2, 1, TAIL, DET>, gg2, dim3(256), 0, stream,
                        inter_act, local_experts, sc.d_n_g2,
                        sc.d_g2_local_e, nullptr,
                        sc.d_g2_slots, sc.d_g2_toks,
                        w2_dst, hidden_size, inter_dim, uniform_bpw_x100);
                }
                if (n_slots >= 3) {
                    dim3 gg4((hidden_size + 31) / 32, n_slots / 3);
                    launch_pdl(moe_u4_w2_exl3_g_kernel<RB, 4, 2, TAIL, DET>, gg4, dim3(256), 0, stream,
                        inter_act, local_experts, sc.d_n_g4,
                        sc.d_g4_local_e, sc.d_g4_cnt,
                        sc.d_g4_slots, sc.d_g4_toks,
                        w2_dst, hidden_size, inter_dim, uniform_bpw_x100);
                }
            }
        };
        auto launch_rb_d = [&](auto rb_tag, auto tail_tag) {
            if (use_det) launch_rb_tail(rb_tag, tail_tag, std::true_type{});
            else launch_rb_tail(rb_tag, tail_tag, std::false_type{});
        };
        auto launch_rb = [&](auto rb_tag) {
            if ((inter_dim % 256) == 0) launch_rb_d(rb_tag, std::false_type{});
            else launch_rb_d(rb_tag, std::true_type{});
        };
        if (uniform_bpw_x100 == 250) launch_rb(std::integral_constant<int, 40>{});
        else if (uniform_bpw_x100 == 275) launch_rb(std::integral_constant<int, 44>{});
        else if (uniform_bpw_x100 == 300) launch_rb(std::integral_constant<int, 48>{});
        else launch_rb(std::integral_constant<int, 0>{});
        if (wait_ev_before_reduce) {
            SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
        }
        if (use_det) {
            launch_moe_slot_reduce_impl(
                w2_dst, topk_indices, shared_out_f32, y_acc_f32, y_out_bf16,
                M, topk, hidden_size, exp_start, n_local_experts, stream);
        } else {
            size_t tot = static_cast<size_t>(M) * hidden_size;
            if (shared_out_f32) {
                moe_add_f32_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_acc_f32, shared_out_f32, tot);
                SPARK_KERNEL_CHECK();
            }
            if (y_out_bf16) {
                moe_copy_f32_to_bf16_local_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_out_bf16, y_acc_f32, tot);
                SPARK_KERNEL_CHECK();
            }
        }
        return;
    }
    dim3 grid((hidden_size + 15) / 16, std::min(n_slots, 65535));
    launch_pdl(moe_decode_w2_reduce_exl3_kernel, grid, dim3(128), 0, stream,
        inter_act, local_experts, topk_indices, y_acc_f32,
        exp_start, n_local_experts, topk, n_slots, hidden_size, inter_dim);
    if (wait_ev_before_reduce) {
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream, wait_ev_before_reduce, 0));
    }
    if (shared_out_f32 || y_out_bf16) {
        size_t tot = static_cast<size_t>(M) * hidden_size;
        if (shared_out_f32) {
            moe_add_f32_inplace_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_acc_f32, shared_out_f32, tot);
            SPARK_KERNEL_CHECK();
        }
        if (y_out_bf16) {
            moe_copy_f32_to_bf16_local_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(y_out_bf16, y_acc_f32, tot);
            SPARK_KERNEL_CHECK();
        }
    }
}


}  // namespace kernels
}  // namespace spark
