#include "moe_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

__global__ void moe_tc_hist_multi_cta_kernel(
    const int32_t* __restrict__ topk_indices,
    int exp_start,
    int n_local_experts,
    int n_slots,
    int32_t* __restrict__ counts) {
    __shared__ int32_t s_cnt[1024];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_local_experts; e += 256) s_cnt[e] = 0;
    __syncthreads();
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int s = static_cast<int>(blockIdx.x) * 256 + tid; s < n_slots; s += stride) {
        const int le = topk_indices[s] - exp_start;
        if (le >= 0 && le < n_local_experts) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();
    for (int e = tid; e < n_local_experts; e += 256) {
        if (s_cnt[e] > 0) atomicAdd(&counts[e], s_cnt[e]);
    }
}

template <int BM>
__global__ void moe_tc_count_and_tiles_kernel(
    const int32_t* __restrict__ topk_indices,
    int exp_start,
    int n_local_experts,
    int n_slots,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ num_tiles,
    int32_t* __restrict__ tile_e,
    int32_t* __restrict__ tile_m0,
    int32_t* __restrict__ tile_mc,
    bool counts_precomputed) {
    const int tid = threadIdx.x;
    __shared__ int32_t s_cnt[1024];
    const bool use_smem = (n_local_experts <= 1024);
    for (int e = tid; e < n_local_experts; e += 256) {
        if (counts_precomputed) {
            if (use_smem) s_cnt[e] = counts[e];
        } else {
            if (use_smem) s_cnt[e] = 0;
            else counts[e] = 0;
        }
        cursor[e] = 0;
    }
    __syncthreads();
    if (!counts_precomputed) {
        for (int s = tid; s < n_slots; s += 256) {
            int le = topk_indices[s] - exp_start;
            if (le >= 0 && le < n_local_experts) {
                if (use_smem) atomicAdd(&s_cnt[le], 1);
                else atomicAdd(&counts[le], 1);
            }
        }
        __syncthreads();
        if (use_smem) {
            for (int e = tid; e < n_local_experts; e += 256) counts[e] = s_cnt[e];
        }
        __syncthreads();
    }
    if (tid == 0) {
        int total = 0;
        int nt = 0;
        // 2-Pass Expert-Locality-Preserving LPT Schedule:
        //   Pass 1: Heavy experts (c > BM/2) with all tiles of expert `e` kept strictly contiguous
        //           and non-last tiles flagged with kTileKeepWInL2Flag so weights stay hot in 24 MiB L2!
        //   Pass 2: Short single-tile tail experts (1 <= c <= BM/2) back-filling SM wave slack!
        constexpr int kHalfBM = BM / 2;
        for (int e = 0; e < n_local_experts; ++e) {
            offsets[e] = total;
            const int c = use_smem ? s_cnt[e] : counts[e];
            if (c > kHalfBM) {
                for (int m0 = 0; m0 < c; m0 += BM) {
                    tile_e[nt] = e;
                    tile_m0[nt] = total + m0;
                    const int mc = (c - m0 < BM) ? (c - m0) : BM;
                    tile_mc[nt] = mc | ((m0 + BM < c) ? kTileKeepWInL2Flag : 0);
                    ++nt;
                }
            }
            total += c;
        }
        offsets[n_local_experts] = total;
        for (int e = 0; e < n_local_experts; ++e) {
            const int c = use_smem ? s_cnt[e] : counts[e];
            if (c > 0 && c <= kHalfBM) {
                tile_e[nt] = e;
                tile_m0[nt] = offsets[e];
                tile_mc[nt] = c;
                ++nt;
            }
        }
        *num_tiles = nt;
    }
}

__global__ void moe_tc_scatter_slots_kernel(
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_e,
    float* __restrict__ sorted_w) {
    int s = blockIdx.x * 256 + threadIdx.x;
    if (s >= n_slots) return;
    int le = topk_indices[s] - exp_start;
    if (le < 0 || le >= n_local_experts) return;
    int pos = offsets[le] + atomicAdd(&cursor[le], 1);
    sorted_tok[pos] = s / topk;
    sorted_e[pos] = le;
    sorted_w[pos] = topk_weights[s];
}

// ============================================================================
// Native MXFP4 (E2M1 + per-row per-32 UE8M0) -> Blackwell sm_121a m16n8k32 TC
// Grouped MoE Prefill (TP=3 / EP=3)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ uint32_t unpack_e2m1x4_for_mma(uint16_t pk2) {
    const uint32_t p = static_cast<uint32_t>(pk2);
    return __byte_perm((p << 2) & 0x3C3Cu, (p >> 2) & 0x3C3Cu, 0x5140u);
}
#else
static __device__ __forceinline__ uint32_t unpack_e2m1x4_for_mma(uint16_t pk2) {
    const uint32_t sel = static_cast<uint32_t>(pk2) & 0x7777u;
    const uint32_t mag = __byte_perm(0x3C383000u, 0x4C484440u, sel);
    const uint32_t sgn = __byte_perm(0x00008000u, 0u, (static_cast<uint32_t>(pk2) >> 3) & 0x1111u);
    return mag | sgn;
}
#endif

static __device__ __forceinline__ void mxfp4_shfl_unpack_k32(
    const uint4& cur_w,
    uint8_t cur_sc,
    int group,
    int tid4,
    int sub_s,
    uint32_t& b0,
    uint32_t& b1,
    uint32_t& sfb) {
    const int src_lane = (group << 2) | sub_s;
    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, cur_w.x, src_lane);
    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, cur_w.y, src_lane);
    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, cur_w.z, src_lane);
    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, cur_w.w, src_lane);
    const uint32_t sc_raw = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(cur_sc), src_lane);
    if (sc_raw == 255u) {
        b0 = 0u;
        b1 = 0u;
        sfb = 127u;
        return;
    }
    const uint32_t w01 = (tid4 & 2) ? wy : wx;
    const uint32_t w23 = (tid4 & 2) ? ww : wz;
    const uint16_t pk_lo = static_cast<uint16_t>((tid4 & 1) ? (w01 >> 16) : (w01 & 0xFFFFu));
    const uint16_t pk_hi = static_cast<uint16_t>((tid4 & 1) ? (w23 >> 16) : (w23 & 0xFFFFu));
    b0 = unpack_e2m1x4_for_mma(pk_lo);
    b1 = unpack_e2m1x4_for_mma(pk_hi);
    sfb = sc_raw;
}

__global__ void moe_mxfp4_quant_x_row32_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    int M,
    int K) {
    const int64_t k_blocks = K >> 5;
    const int64_t total_blks = static_cast<int64_t>(M) * k_blocks;
    const int tid = threadIdx.x;
    const int64_t b_idx = static_cast<int64_t>(blockIdx.x) * 64 + (tid >> 2);
    const int c8 = tid & 3;
    if (b_idx >= total_blks) return;
    const int64_t m = b_idx / k_blocks;
    const int64_t kb = b_idx % k_blocks;
    const __nv_bfloat16* xrow = x + static_cast<size_t>(m) * K + (kb << 5);
    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow) + c8);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f[4];
    float amax = 1e-12f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j] = __bfloat1622float2(x2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
    }
    const uint32_t mask4 = 0xFu << (tid & 28);
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
    uint8_t su8 = moe_ue8m0_ceil(amax / 448.0f);
    float sc_f = moe_ue8m0_decode(su8);
    float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    uint16_t q0 = moe_f32x2_to_e4m3x2(f[0].x * inv, f[0].y * inv);
    uint16_t q1 = moe_f32x2_to_e4m3x2(f[1].x * inv, f[1].y * inv);
    uint16_t q2 = moe_f32x2_to_e4m3x2(f[2].x * inv, f[2].y * inv);
    uint16_t q3 = moe_f32x2_to_e4m3x2(f[3].x * inv, f[3].y * inv);
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * K + (kb << 5) + c8 * 8) =
        make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                   static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
    if (c8 == 0) out_sc[static_cast<size_t>(m) * k_blocks + kb] = su8;
}

template <int BM, int RM, int SA_ST, int SA_STRIDE>
static __device__ __forceinline__ void mxfp4_tc_mma_w13_subk32(
    const uint8_t s_a[SA_ST][BM][SA_STRIDE],
    const uint8_t s_asc[SA_ST][2][BM],
    int cur,
    int ks,
    int k_off,
    int m_cnt,
    int group,
    int tid4,
    int sf_row_off,
    uint32_t b1_0,
    uint32_t b1_1,
    uint32_t sfb1,
    uint32_t b3_0,
    uint32_t b3_1,
    uint32_t sfb3,
    float g_acc[RM][4],
    float u_acc[RM][4]) {
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        if (mi * 16 >= m_cnt) break;
        const int rm0 = mi * 16 + group;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0][k_off + tid4 * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0 + 8][k_off + tid4 * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0][k_off + tid4 * 4 + 16]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0 + 8][k_off + tid4 * 4 + 16]);
        const uint32_t sfa = static_cast<uint32_t>(s_asc[cur][ks][mi * 16 + sf_row_off]);
        moe_mma_mxf8f4_m16n8k32(g_acc[mi][0], g_acc[mi][1], g_acc[mi][2], g_acc[mi][3],
                                a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1);
        moe_mma_mxf8f4_m16n8k32(u_acc[mi][0], u_acc[mi][1], u_acc[mi][2], u_acc[mi][3],
                                a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3);
    }
}

template <int RM, int BN>
static __device__ __forceinline__ void mxfp4_tc_w13_swiglu_epilogue(
    const float g_acc[RM][4],
    const float u_acc[RM][4],
    const float* __restrict__ s_rw,
    float s_act[16][BN + 4],
    uint8_t* __restrict__ out_x2_fp8,
    uint8_t* __restrict__ out_x2_sc,
    int m_start,
    int m_cnt,
    int n_blk,
    int N,
    int tid,
    int wn,
    int group,
    int tid4,
    float swiglu_limit) {
    auto swiglu_mul = [swiglu_limit](float gv, float uv, float rw) -> float {
        if (swiglu_limit > 0.0f) {
            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            gv = fminf(gv, swiglu_limit);
        }
        return (gv / (1.0f + expf(-gv))) * uv * rw;
    };

    const int n_blocks = N >> 5;
    const int q_r = tid >> 4;
    const int q_blk = (tid >> 3) & 1;
    const int q_c4 = (tid & 7) * 4;

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        const int m_chunk = mi * 16;
        if (m_chunk >= m_cnt) break;
        const int r0 = m_chunk + group;
        const int r1 = r0 + 8;
        const float rw0 = (r0 < m_cnt) ? s_rw[r0] : 0.0f;
        const float rw1 = (r1 < m_cnt) ? s_rw[r1] : 0.0f;
        const int ln0 = wn + tid4 * 2;
        s_act[group][ln0]         = swiglu_mul(g_acc[mi][0], u_acc[mi][0], rw0);
        s_act[group][ln0 + 1]     = swiglu_mul(g_acc[mi][1], u_acc[mi][1], rw0);
        s_act[group + 8][ln0]     = swiglu_mul(g_acc[mi][2], u_acc[mi][2], rw1);
        s_act[group + 8][ln0 + 1] = swiglu_mul(g_acc[mi][3], u_acc[mi][3], rw1);
        __syncthreads();

        const int lm = m_chunk + q_r;
        const int gn_blk0 = n_blk + q_blk * 32;
        if (lm < m_cnt && gn_blk0 < N) {
            const float* sp = &s_act[q_r][q_blk * 32 + q_c4];
            float v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            const uint32_t mask8 = 0xFFu << (tid & 24);
            amax = fmaxf(amax, __shfl_xor_sync(mask8, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(mask8, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(mask8, amax, 4));
            uint8_t su8 = moe_ue8m0_ceil(fmaxf(amax, 1e-12f) / 448.0f);
            float sc_f = moe_ue8m0_decode(su8);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            uint16_t q0 = moe_f32x2_to_e4m3x2(v0 * inv, v1 * inv);
            uint16_t q1 = moe_f32x2_to_e4m3x2(v2 * inv, v3 * inv);
            const size_t gm = static_cast<size_t>(m_start + lm);
            const uint32_t packed_q = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
            uint32_t* dst_q = reinterpret_cast<uint32_t*>(out_x2_fp8 + gm * N + gn_blk0 + q_c4);
            asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(dst_q), "r"(packed_q));
            if (q_c4 == 0) out_x2_sc[gm * n_blocks + (gn_blk0 >> 5)] = su8;
        }
        __syncthreads();
    }
}

template <int BM, int SA_ST, int SA_STRIDE>
static __device__ __forceinline__ void mxfp4_tc_load_x_tok_stage64(
    uint8_t s_a[SA_ST][BM][SA_STRIDE],
    uint8_t s_asc[SA_ST][2][BM],
    const int32_t* __restrict__ s_tok,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    int pair_idx,
    int st,
    int m_active_pad,
    int K,
    int k_blocks,
    int tid) {
    const int r_in = tid >> 2;
    const int c8 = tid & 3;
    const int ki = pair_idx << 1;
    const int k0 = ki << 5;
    const bool has_second = (ki + 1 < k_blocks);
    #pragma unroll
    for (int r0 = 0; r0 < BM; r0 += 64) {
        const int lr = r0 + r_in;
        if (lr < BM && lr < m_active_pad) {
            const int tok = s_tok[lr];
            if (tok >= 0 && (has_second || c8 < 2)) {
                moe_cp_async16(&s_a[st][lr][c8 * 16], x_fp8 + static_cast<size_t>(tok) * K + k0 + c8 * 16);
            } else {
                *reinterpret_cast<uint4*>(&s_a[st][lr][c8 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (c8 == 0) s_asc[st][0][lr] = (tok >= 0) ? __ldg(x_sc + static_cast<size_t>(tok) * k_blocks + ki) : 127u;
            else if (c8 == 1) s_asc[st][1][lr] = (tok >= 0 && has_second) ? __ldg(x_sc + static_cast<size_t>(tok) * k_blocks + ki + 1) : 127u;
        }
    }
}

template <int BM, int MIN_BLOCKS = (BM <= 96 ? 2 : 1)>
__global__ void __launch_bounds__(256, MIN_BLOCKS) mxfp4_grouped_tc_w13_swiglu_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    uint8_t* __restrict__ out_x2_fp8,
    uint8_t* __restrict__ out_x2_sc,
    int N,
    int K,
    float swiglu_limit) {
    static_assert(BM % 16 == 0 && BM <= 160, "BM must be a multiple of 16 up to 160");
    constexpr int BN = 64;
    constexpr int RM = BM / 16;
    constexpr int SA_ST = 3;
    constexpr int SA_STRIDE = 80;

    const int tile_idx = blockIdx.y;
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int n_blk = blockIdx.x * BN;
    const int wn = warp_id * 8;
    const int sf_row_off = (tid4 & 1) ? (group + 8) : group;

    const int le = tile_e[tile_idx];
    const int m_start = tile_m0[tile_idx];
    const int raw_mc = tile_mc[tile_idx];
    const int m_cnt = raw_mc & kTileCountMask;
    const bool keep_w_l2 = (raw_mc & kTileKeepWInL2Flag) != 0;
    const int m_active_pad = (m_cnt + 15) & ~15;
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w1p = static_cast<const uint8_t*>(ed.w1_data);
    const uint8_t* w1s = static_cast<const uint8_t*>(ed.w1_scale);
    const uint8_t* w3p = static_cast<const uint8_t*>(ed.w3_data);
    const uint8_t* w3s = static_cast<const uint8_t*>(ed.w3_scale);
    const int k_blocks = K >> 5;
    const int num_pairs = (k_blocks + 1) >> 1;
    const int k_half = K >> 1;

    union __align__(16) SmemW13 {
        struct {
            __align__(16) uint8_t s_a[SA_ST][BM][SA_STRIDE];
            uint8_t s_asc[SA_ST][2][BM];
        } main;
        float s_act[16][BN + 4];
    };
    __shared__ SmemW13 smem;
    __shared__ int32_t s_tok[BM];
    __shared__ float s_rw[BM];

    if (tid < BM) {
        s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
        s_rw[tid] = (tid < m_cnt) ? sorted_w[m_start + tid] : 0.0f;
    }
    __syncthreads();

    auto load_x_stage64 = [&](int pair_idx, int st) __attribute__((always_inline)) {
        mxfp4_tc_load_x_tok_stage64<BM, SA_ST, SA_STRIDE>(
            smem.main.s_a, smem.main.s_asc, s_tok, x_fp8, x_sc, pair_idx, st, m_active_pad, K, k_blocks, tid);
    };

    const int w_gn = n_blk + wn + group;
    const bool w_valid = (w_gn < N);
    const uint8_t* w1_row_b = w_valid ? (w1p + static_cast<size_t>(w_gn) * k_half) : nullptr;
    const uint8_t* w3_row_b = w_valid ? (w3p + static_cast<size_t>(w_gn) * k_half) : nullptr;
    const uint8_t* w1_sc_row = w_valid ? (w1s + static_cast<size_t>(w_gn) * k_blocks) : nullptr;
    const uint8_t* w3_sc_row = w_valid ? (w3s + static_cast<size_t>(w_gn) * k_blocks) : nullptr;
    const bool w_aligned16 = (((reinterpret_cast<uintptr_t>(w1p) | reinterpret_cast<uintptr_t>(w3p)) & 15u) == 0u);

    auto load_w13_vec = [&](int blk_idx, uint4& out1, uint4& out3) __attribute__((always_inline)) {
        if (w_aligned16) {
            out1 = moe_ld_u4_l2_hint(reinterpret_cast<const uint4*>(w1_row_b) + blk_idx, keep_w_l2);
            out3 = moe_ld_u4_l2_hint(reinterpret_cast<const uint4*>(w3_row_b) + blk_idx, keep_w_l2);
        } else {
            out1 = moe_ld_u4_l2_hint_safe(w1_row_b + static_cast<size_t>(blk_idx) * 16, keep_w_l2);
            out3 = moe_ld_u4_l2_hint_safe(w3_row_b + static_cast<size_t>(blk_idx) * 16, keep_w_l2);
        }
    };

    uint4 pf_w1 = make_uint4(0u, 0u, 0u, 0u), pf_w3 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t pf_sc1 = 255u, pf_sc3 = 255u;
    if (num_pairs > 0) {
        load_x_stage64(0, 0);
        moe_cp_async_commit();
        if (w_valid && tid4 < k_blocks) {
            load_w13_vec(tid4, pf_w1, pf_w3);
            pf_sc1 = __ldg(w1_sc_row + tid4);
            pf_sc3 = __ldg(w3_sc_row + tid4);
        }
    }

    float g_acc[RM][4], u_acc[RM][4];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        g_acc[mi][0] = g_acc[mi][1] = g_acc[mi][2] = g_acc[mi][3] = 0.0f;
        u_acc[mi][0] = u_acc[mi][1] = u_acc[mi][2] = u_acc[mi][3] = 0.0f;
    }

    int cur = 0;
    for (int ki4 = 0; ki4 < k_blocks; ki4 += 4) {
        const uint4 cur_w1 = pf_w1, cur_w3 = pf_w3;
        const uint8_t cur_sc1 = pf_sc1, cur_sc3 = pf_sc3;
        const int nki_blk = ki4 + 4 + tid4;
        if (w_valid && nki_blk < k_blocks) {
            load_w13_vec(nki_blk, pf_w1, pf_w3);
            pf_sc1 = __ldg(w1_sc_row + nki_blk);
            pf_sc3 = __ldg(w3_sc_row + nki_blk);
        } else {
            pf_w1 = make_uint4(0u, 0u, 0u, 0u); pf_w3 = make_uint4(0u, 0u, 0u, 0u);
            pf_sc1 = 255u; pf_sc3 = 255u;
        }

        #pragma unroll
        for (int p_sub = 0; p_sub < 2; ++p_sub) {
            const int ki0 = ki4 + p_sub * 2;
            if (ki0 >= k_blocks) break;
            const int pair_idx = ki0 >> 1;
            const int nxt = (cur + 1 == SA_ST) ? 0 : (cur + 1);
            if (pair_idx + 1 < num_pairs) { load_x_stage64(pair_idx + 1, nxt); moe_cp_async_commit(); }

            uint32_t b1_a0, b1_a1, sfb1_a, b3_a0, b3_a1, sfb3_a;
            mxfp4_shfl_unpack_k32(cur_w1, cur_sc1, group, tid4, p_sub * 2, b1_a0, b1_a1, sfb1_a);
            mxfp4_shfl_unpack_k32(cur_w3, cur_sc3, group, tid4, p_sub * 2, b3_a0, b3_a1, sfb3_a);
            uint32_t b1_b0 = 0u, b1_b1 = 0u, sfb1_b = 127u, b3_b0 = 0u, b3_b1 = 0u, sfb3_b = 127u;
            const bool has_ki1 = (ki0 + 1 < k_blocks);
            if (has_ki1) {
                mxfp4_shfl_unpack_k32(cur_w1, cur_sc1, group, tid4, p_sub * 2 + 1, b1_b0, b1_b1, sfb1_b);
                mxfp4_shfl_unpack_k32(cur_w3, cur_sc3, group, tid4, p_sub * 2 + 1, b3_b0, b3_b1, sfb3_b);
            }

            if (pair_idx + 1 < num_pairs) moe_cp_async_wait<1>();
            else moe_cp_async_wait<0>();
            __syncthreads();

            mxfp4_tc_mma_w13_subk32<BM, RM, SA_ST, SA_STRIDE>(
                smem.main.s_a, smem.main.s_asc, cur, 0, 0, m_cnt, group, tid4, sf_row_off,
                b1_a0, b1_a1, sfb1_a, b3_a0, b3_a1, sfb3_a, g_acc, u_acc);
            if (has_ki1) {
                mxfp4_tc_mma_w13_subk32<BM, RM, SA_ST, SA_STRIDE>(
                    smem.main.s_a, smem.main.s_asc, cur, 1, 32, m_cnt, group, tid4, sf_row_off,
                    b1_b0, b1_b1, sfb1_b, b3_b0, b3_b1, sfb3_b, g_acc, u_acc);
            }
            cur = nxt;
        }
    }

    __syncthreads();
    mxfp4_tc_w13_swiglu_epilogue<RM, BN>(
        g_acc, u_acc, s_rw, smem.s_act, out_x2_fp8, out_x2_sc,
        m_start, m_cnt, n_blk, N, tid, wn, group, tid4, swiglu_limit);
    pdl_trigger_next();
}

template <int BM, int RM, int RN, int SA_ST, int SA_STRIDE>
static __device__ __forceinline__ void mxfp4_tc_mma_w2_subk32(
    const uint8_t s_a[SA_ST][BM][SA_STRIDE],
    const uint8_t s_asc[SA_ST][2][BM],
    int cur,
    int ks,
    int k_off,
    int m_cnt,
    int group,
    int tid4,
    int sf_row_off,
    uint32_t b00,
    uint32_t b01,
    uint32_t sfb0,
    uint32_t b10,
    uint32_t b11,
    uint32_t sfb1,
    float acc[RM][RN][4]) {
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        if (mi * 16 >= m_cnt) break;
        const int rm0 = mi * 16 + group;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0][k_off + tid4 * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0 + 8][k_off + tid4 * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0][k_off + tid4 * 4 + 16]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0 + 8][k_off + tid4 * 4 + 16]);
        const uint32_t sfa = static_cast<uint32_t>(s_asc[cur][ks][mi * 16 + sf_row_off]);
        moe_mma_mxf8f4_m16n8k32(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                                a0, a1, a2, a3, b00, b01, sfa, sfb0);
        moe_mma_mxf8f4_m16n8k32(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                                a0, a1, a2, a3, b10, b11, sfa, sfb1);
    }
}

template <int RM, int RN>
static __device__ __forceinline__ void mxfp4_tc_w2_scatter_epilogue(
    const float acc[RM][RN][4],
    const int32_t* __restrict__ s_tok,
    float s_y[16][132],
    float* __restrict__ y_acc_f32,
    int m_cnt,
    int n_blk,
    int N,
    int tid,
    int wn,
    int group,
    int tid4) {
    const int s_row_off = tid >> 6;
    const int s_col2 = (tid & 63) * 2;
    const int gn2 = n_blk + s_col2;
    const bool y_aligned8 = ((reinterpret_cast<uintptr_t>(y_acc_f32) & 7u) == 0u);
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        const int m_chunk = mi * 16;
        if (m_chunk >= m_cnt) break;
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni) {
            const int ln0 = wn + ni * 8 + tid4 * 2;
            s_y[group][ln0]         = acc[mi][ni][0];
            s_y[group][ln0 + 1]     = acc[mi][ni][1];
            s_y[group + 8][ln0]     = acc[mi][ni][2];
            s_y[group + 8][ln0 + 1] = acc[mi][ni][3];
        }
        __syncthreads();
        if (gn2 < N) {
            #pragma unroll
            for (int r0 = 0; r0 < 16; r0 += 4) {
                const int lr = r0 + s_row_off;
                const int lm = m_chunk + lr;
                if (lm < m_cnt) {
                    const int tok = s_tok[lm];
                    if (tok >= 0) {
                        const float2 v = *reinterpret_cast<const float2*>(&s_y[lr][s_col2]);
                        float* dst = &y_acc_f32[static_cast<size_t>(tok) * N + gn2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                        if (y_aligned8) {
                            atomicAdd(reinterpret_cast<float2*>(dst), v);
                        } else {
                            atomicAdd(dst, v.x);
                            atomicAdd(dst + 1, v.y);
                        }
#else
                        atomicAdd(dst, v.x);
                        atomicAdd(dst + 1, v.y);
#endif
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BM, int MIN_BLOCKS = (BM <= 96 ? 2 : 1)>
__global__ void __launch_bounds__(256, MIN_BLOCKS) mxfp4_grouped_tc_w2_kernel(
    const uint8_t* __restrict__ x2_fp8,
    const uint8_t* __restrict__ x2_sc,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ y_acc_f32,
    int N,
    int K) {
    static_assert(BM % 16 == 0 && BM <= 160, "BM must be a multiple of 16 up to 160");
    constexpr int BN = 128;
    constexpr int RM = BM / 16;
    constexpr int RN = 2;
    constexpr int SA_ST = 3;
    constexpr int SA_STRIDE = 80;

    const int tile_idx = blockIdx.y;
    const int n_blk = (static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)) * BN;
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles || n_blk >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int wn = warp_id * 16;
    const int sf_row_off = (tid4 & 1) ? (group + 8) : group;

    const int le = tile_e[tile_idx];
    const int m_start = tile_m0[tile_idx];
    const int raw_mc = tile_mc[tile_idx];
    const int m_cnt = raw_mc & kTileCountMask;
    const bool keep_w_l2 = (raw_mc & kTileKeepWInL2Flag) != 0;
    const int m_active_pad = (m_cnt + 15) & ~15;
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w2p = static_cast<const uint8_t*>(ed.w2_data);
    const uint8_t* w2s = static_cast<const uint8_t*>(ed.w2_scale);
    const int k_blocks = K >> 5;
    const int num_pairs = (k_blocks + 1) >> 1;
    const int k_half = K >> 1;

    union __align__(16) SmemW2 {
        struct {
            __align__(16) uint8_t s_a[SA_ST][BM][SA_STRIDE];
            uint8_t s_asc[SA_ST][2][BM];
        } main;
        float s_y[16][132];
    };
    __shared__ SmemW2 smem;
    __shared__ int32_t s_tok[BM];

    if (tid < BM) s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
    __syncthreads();

    const int r_in = tid >> 2;
    const int c8 = tid & 3;
    auto load_x_stage64 = [&](int pair_idx, int st) __attribute__((always_inline)) {
        const int ki = pair_idx << 1;
        const int k0 = ki << 5;
        const bool has_second = (ki + 1 < k_blocks);
        #pragma unroll
        for (int r0 = 0; r0 < BM; r0 += 64) {
            const int lr = r0 + r_in;
            if (lr < BM && lr < m_active_pad) {
                const bool valid_r = (lr < m_cnt);
                const size_t gm = static_cast<size_t>(m_start + lr);
                if (valid_r && (has_second || c8 < 2)) {
                    moe_cp_async16(&smem.main.s_a[st][lr][c8 * 16], x2_fp8 + gm * K + k0 + c8 * 16);
                } else {
                    *reinterpret_cast<uint4*>(&smem.main.s_a[st][lr][c8 * 16]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (c8 == 0) smem.main.s_asc[st][0][lr] = valid_r ? __ldg(x2_sc + gm * k_blocks + ki) : 127u;
                else if (c8 == 1) smem.main.s_asc[st][1][lr] = (valid_r && has_second) ? __ldg(x2_sc + gm * k_blocks + ki + 1) : 127u;
            }
        }
    };

    const int w_gn0 = n_blk + wn + group, w_gn1 = w_gn0 + 8;
    const bool w_v0 = (w_gn0 < N), w_v1 = (w_gn1 < N);
    const uint8_t* w2_row0_b = w_v0 ? (w2p + static_cast<size_t>(w_gn0) * k_half) : nullptr;
    const uint8_t* w2_row1_b = w_v1 ? (w2p + static_cast<size_t>(w_gn1) * k_half) : nullptr;
    const uint8_t* w2_sc0_row = w_v0 ? (w2s + static_cast<size_t>(w_gn0) * k_blocks) : nullptr;
    const uint8_t* w2_sc1_row = w_v1 ? (w2s + static_cast<size_t>(w_gn1) * k_blocks) : nullptr;
    const bool w2_aligned16 = ((reinterpret_cast<uintptr_t>(w2p) & 15u) == 0u);

    auto load_w2_vec = [&](const uint8_t* row_b, int blk_idx) __attribute__((always_inline)) -> uint4 {
        return w2_aligned16 ? moe_ld_u4_l2_hint(reinterpret_cast<const uint4*>(row_b) + blk_idx, keep_w_l2)
                            : moe_ld_u4_l2_hint_safe(row_b + static_cast<size_t>(blk_idx) * 16, keep_w_l2);
    };

    uint4 pf_w0 = make_uint4(0u, 0u, 0u, 0u), pf_w1 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t pf_sc0 = 255u, pf_sc1 = 255u;
    if (num_pairs > 0) {
        load_x_stage64(0, 0);
        moe_cp_async_commit();
        if (w_v0 && tid4 < k_blocks) { pf_w0 = load_w2_vec(w2_row0_b, tid4); pf_sc0 = __ldg(w2_sc0_row + tid4); }
        if (w_v1 && tid4 < k_blocks) { pf_w1 = load_w2_vec(w2_row1_b, tid4); pf_sc1 = __ldg(w2_sc1_row + tid4); }
    }

    float acc[RM][RN][4];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi)
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int cur = 0;
    for (int ki4 = 0; ki4 < k_blocks; ki4 += 4) {
        const uint4 cur_w0 = pf_w0, cur_w1 = pf_w1;
        const uint8_t cur_sc0 = pf_sc0, cur_sc1 = pf_sc1;
        const int nki_blk = ki4 + 4 + tid4;
        if (w_v0 && nki_blk < k_blocks) { pf_w0 = load_w2_vec(w2_row0_b, nki_blk); pf_sc0 = __ldg(w2_sc0_row + nki_blk); }
        else { pf_w0 = make_uint4(0u, 0u, 0u, 0u); pf_sc0 = 255u; }
        if (w_v1 && nki_blk < k_blocks) { pf_w1 = load_w2_vec(w2_row1_b, nki_blk); pf_sc1 = __ldg(w2_sc1_row + nki_blk); }
        else { pf_w1 = make_uint4(0u, 0u, 0u, 0u); pf_sc1 = 255u; }

        #pragma unroll
        for (int p_sub = 0; p_sub < 2; ++p_sub) {
            const int ki0 = ki4 + p_sub * 2;
            if (ki0 >= k_blocks) break;
            const int pair_idx = ki0 >> 1;
            const int nxt = (cur + 1 == SA_ST) ? 0 : (cur + 1);
            if (pair_idx + 1 < num_pairs) { load_x_stage64(pair_idx + 1, nxt); moe_cp_async_commit(); }

            uint32_t b00_a, b01_a, sfb0_a, b10_a, b11_a, sfb1_a;
            mxfp4_shfl_unpack_k32(cur_w0, cur_sc0, group, tid4, p_sub * 2, b00_a, b01_a, sfb0_a);
            mxfp4_shfl_unpack_k32(cur_w1, cur_sc1, group, tid4, p_sub * 2, b10_a, b11_a, sfb1_a);
            uint32_t b00_b = 0u, b01_b = 0u, sfb0_b = 127u, b10_b = 0u, b11_b = 0u, sfb1_b = 127u;
            const bool has_ki1 = (ki0 + 1 < k_blocks);
            if (has_ki1) {
                mxfp4_shfl_unpack_k32(cur_w0, cur_sc0, group, tid4, p_sub * 2 + 1, b00_b, b01_b, sfb0_b);
                mxfp4_shfl_unpack_k32(cur_w1, cur_sc1, group, tid4, p_sub * 2 + 1, b10_b, b11_b, sfb1_b);
            }

            if (pair_idx + 1 < num_pairs) moe_cp_async_wait<1>();
            else moe_cp_async_wait<0>();
            __syncthreads();

            mxfp4_tc_mma_w2_subk32<BM, RM, RN, SA_ST, SA_STRIDE>(
                smem.main.s_a, smem.main.s_asc, cur, 0, 0, m_cnt, group, tid4, sf_row_off,
                b00_a, b01_a, sfb0_a, b10_a, b11_a, sfb1_a, acc);
            if (has_ki1) {
                mxfp4_tc_mma_w2_subk32<BM, RM, RN, SA_ST, SA_STRIDE>(
                    smem.main.s_a, smem.main.s_asc, cur, 1, 32, m_cnt, group, tid4, sf_row_off,
                    b00_b, b01_b, sfb0_b, b10_b, b11_b, sfb1_b, acc);
            }
            cur = nxt;
        }
    }

    __syncthreads();
    mxfp4_tc_w2_scatter_epilogue<RM, RN>(
        acc, s_tok, smem.s_y, y_acc_f32, m_cnt, n_blk, N, tid, wn, group, tid4);
    pdl_trigger_next();
}

template <int BM>
static void dispatch_mxfp4_tc_prefill_impl(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    uint8_t* x2_fp8_buf,
    uint8_t* x2_sc_buf,
    float* y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int M,
    int n_slots,
    cudaStream_t stream,
    const uint8_t* prequant_x_fp8,
    const uint8_t* prequant_x_sc) {
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / BM);
    auto& sc = moe_group_scratch(stream);
    sc.ensure_tc_prefill(n_local_experts, n_slots, max_tiles, stream);

    detail::launch_moe_tc_bucket_and_scatter(
        BM, topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots, sc, stream);

    const uint8_t* x_fp8_use = prequant_x_fp8;
    const uint8_t* x_sc_use = prequant_x_sc;
    if (!x_fp8_use || !x_sc_use) {
        sc.ensure_tc_x(static_cast<size_t>(M) * hidden_size, stream);
        const int qblks = static_cast<int>(((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64);
        moe_mxfp4_quant_x_row32_kernel<<<qblks, 256, 0, stream>>>(
            x, sc.d_tc_x_fp8, sc.d_tc_x_sc, M, hidden_size);
        SPARK_KERNEL_CHECK();
        x_fp8_use = sc.d_tc_x_fp8;
        x_sc_use = sc.d_tc_x_sc;
    }

    dim3 g13((inter_dim + 63) / 64, max_tiles);
    launch_pdl(mxfp4_grouped_tc_w13_swiglu_kernel<BM>, g13, dim3(256), 0, stream,
               x_fp8_use, x_sc_use,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               sc.d_tc_sorted_w, x2_fp8_buf, x2_sc_buf,
               inter_dim, hidden_size, swiglu_limit);

    const int n_tiles_w2 = (hidden_size + 127) / 128;
    const size_t y_bytes = static_cast<size_t>(M) * hidden_size * sizeof(float);
    const int l2_tiles = static_cast<int>((16ULL * 1024 * 1024) /
                                          (static_cast<size_t>(std::max(1, M)) * 128 * sizeof(float)));
    const int swz_w2 = (y_bytes > 20ULL * 1024 * 1024) ? std::clamp(l2_tiles, 4, n_tiles_w2) : n_tiles_w2;
    dim3 g2(swz_w2, max_tiles, (n_tiles_w2 + swz_w2 - 1) / swz_w2);
    launch_pdl(mxfp4_grouped_tc_w2_kernel<BM>, g2, dim3(256), 0, stream,
               x2_fp8_buf, x2_sc_buf,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               y_acc_f32, hidden_size, inter_dim);
}

}  // namespace

namespace detail {

void launch_moe_tc_bucket_and_scatter(
    int bm,
    const int32_t* topk_indices,
    const float* topk_weights,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    MoeGroupScratch& sc,
    cudaStream_t stream) {
    const bool multi_cta_hist = (n_slots > 4096 && n_local_experts <= 1024);
    if (multi_cta_hist) {
        SPARK_CUDA_CHECK(cudaMemsetAsync(sc.d_tc_counts, 0, static_cast<size_t>(n_local_experts) * sizeof(int32_t), stream));
        const int hblks = std::min((n_slots + 1023) / 1024, 64);
        moe_tc_hist_multi_cta_kernel<<<hblks, 256, 0, stream>>>(
            topk_indices, exp_start, n_local_experts, n_slots, sc.d_tc_counts);
        SPARK_KERNEL_CHECK();
    }
    auto run_count = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        moe_tc_count_and_tiles_kernel<BM><<<1, 256, 0, stream>>>(
            topk_indices, exp_start, n_local_experts, n_slots,
            sc.d_tc_counts, sc.d_tc_offsets,
            sc.d_tc_cursor, sc.d_tc_num_tiles,
            sc.d_tc_tile_e, sc.d_tc_tile_m0,
            sc.d_tc_tile_mc, multi_cta_hist);
        SPARK_KERNEL_CHECK();
    };
    if (bm == 128) run_count(std::integral_constant<int, 128>{});
    else if (bm == 96) run_count(std::integral_constant<int, 96>{});
    else if (bm == 80) run_count(std::integral_constant<int, 80>{});
    else if (bm == 64) run_count(std::integral_constant<int, 64>{});
    else if (bm == 48) run_count(std::integral_constant<int, 48>{});
    else if (bm == 32) run_count(std::integral_constant<int, 32>{});
    else run_count(std::integral_constant<int, 16>{});

    moe_tc_scatter_slots_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(
        topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots,
        sc.d_tc_offsets, sc.d_tc_cursor,
        sc.d_tc_sorted_tok, sc.d_tc_sorted_e,
        sc.d_tc_sorted_w);
    SPARK_KERNEL_CHECK();
}

}  // namespace detail

bool launch_moe_prefill_mxfp4_tc(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    uint8_t* x2_fp8_buf,
    uint8_t* x2_sc_buf,
    float* y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int M,
    cudaStream_t stream,
    const uint8_t* prequant_x_fp8,
    const uint8_t* prequant_x_sc,
    int n_total_experts,
    __nv_bfloat16* out_bf16,
    bool* out_wrote_bf16) {
    if (out_wrote_bf16) *out_wrote_bf16 = false;
    if (M <= 0 || topk <= 0 || n_local_experts <= 0 || n_local_experts > 1024) return false;
    if (hidden_size <= 0 || inter_dim <= 0 || (hidden_size % 32) != 0 || (inter_dim % 32) != 0) return false;
    const bool has_pre = (prequant_x_fp8 != nullptr && prequant_x_sc != nullptr);
    if ((!has_pre && !x) || !local_experts || !topk_indices || !topk_weights ||
        !x2_fp8_buf || !x2_sc_buf || !y_acc_f32) {
        return false;
    }
    if ((!has_pre && ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u)) ||
        (has_pre && ((reinterpret_cast<uintptr_t>(prequant_x_fp8) & 15u) != 0u)) ||
        ((reinterpret_cast<uintptr_t>(x2_fp8_buf) & 15u) != 0u)) {
        return false;
    }
    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 <= 0 || n_slots64 > INT_MAX) return false;
    const int64_t qblks64 = ((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64;
    if (qblks64 > INT_MAX) return false;
    const int n_slots = static_cast<int>(n_slots64);
    if (detail::try_launch_moe_large_m_mxfp4_tc(
            x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32,
            exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots,
            stream, prequant_x_fp8, prequant_x_sc, n_total_experts, out_bf16)) {
        if (out_wrote_bf16 && out_bf16 != nullptr) *out_wrote_bf16 = true;
        return true;
    }
    const int eff_total_exp = std::max(n_local_experts, n_total_experts);
    const int avg_slots = (n_slots + eff_total_exp - 1) / eff_total_exp;
    const int bm_sel = (avg_slots > 48) ? 96 :
                       (avg_slots > 36) ? 64 :
                       (avg_slots > 20) ? 48 :
                       (avg_slots > 10) ? 32 : 16;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / bm_sel);
    if (max_tiles > 65535) return false;
    if (bm_sel == 96) {
        dispatch_mxfp4_tc_prefill_impl<96>(x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp8, prequant_x_sc);
    } else if (bm_sel == 64) {
        dispatch_mxfp4_tc_prefill_impl<64>(x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp8, prequant_x_sc);
    } else if (bm_sel == 48) {
        dispatch_mxfp4_tc_prefill_impl<48>(x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp8, prequant_x_sc);
    } else if (bm_sel == 32) {
        dispatch_mxfp4_tc_prefill_impl<32>(x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp8, prequant_x_sc);
    } else {
        dispatch_mxfp4_tc_prefill_impl<16>(x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp8, prequant_x_sc);
    }
    return true;
}

}  // namespace kernels
}  // namespace spark
