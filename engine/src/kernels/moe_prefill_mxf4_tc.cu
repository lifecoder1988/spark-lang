#include "moe_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

static __device__ __forceinline__ uint8_t sw_f32_to_e2m1_nib(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if      (a <= 0.25f) mag = 0u;
    else if (a <  0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a <  1.75f) mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a <  3.50f) mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

static __device__ __forceinline__ uint8_t hw_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out16;
    asm("{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "cvt.u16.u8 %0, b0;\n\t"
        "}" : "=h"(out16) : "f"(b), "f"(a));
    return static_cast<uint8_t>(out16);
#else
    return static_cast<uint8_t>(sw_f32_to_e2m1_nib(a) | (sw_f32_to_e2m1_nib(b) << 4));
#endif
}

static __device__ __forceinline__ float sw_dot_e2m1x8_u32(uint32_t x, uint32_t y) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fx = hw_e2m1x2_to_f32x2(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
        const float2 fy = hw_e2m1x2_to_f32x2(static_cast<uint8_t>((y >> (i * 8)) & 0xFFu));
        s = fmaf(fx.x, fy.x, s);
        s = fmaf(fx.y, fy.y, s);
    }
    return s;
}

// Blackwell GB10 (sm_121a) 446.83 TFLOPS native MXFP4 x MXFP4 block-scaled m16n8k64 Tensor Core MMA.
static __device__ __forceinline__ void moe_mma_mxf4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
          "r"(sfb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#elif defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const uint32_t sfa_r0 = __shfl_sync(0xFFFFFFFFu, sfa, lane & ~1);
    const uint32_t sfa_r8 = __shfl_sync(0xFFFFFFFFu, sfa, (lane & ~1) | 1);
    const uint32_t sfb_c0 = __shfl_sync(0xFFFFFFFFu, sfb, (t4 * 2) << 2);
    const uint32_t sfb_c1 = __shfl_sync(0xFFFFFFFFu, sfb, (t4 * 2 + 1) << 2);
    const float sa00 = moe_ue8m0_decode(static_cast<uint8_t>(sfa_r0 & 0xFFu));
    const float sa01 = moe_ue8m0_decode(static_cast<uint8_t>((sfa_r0 >> 8) & 0xFFu));
    const float sa10 = moe_ue8m0_decode(static_cast<uint8_t>(sfa_r8 & 0xFFu));
    const float sa11 = moe_ue8m0_decode(static_cast<uint8_t>((sfa_r8 >> 8) & 0xFFu));
    const float sb00 = moe_ue8m0_decode(static_cast<uint8_t>(sfb_c0 & 0xFFu));
    const float sb01 = moe_ue8m0_decode(static_cast<uint8_t>((sfb_c0 >> 8) & 0xFFu));
    const float sb10 = moe_ue8m0_decode(static_cast<uint8_t>(sfb_c1 & 0xFFu));
    const float sb11 = moe_ue8m0_decode(static_cast<uint8_t>((sfb_c1 >> 8) & 0xFFu));
    #pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const int la = (grp << 2) | tt;
        const int lb0 = (t4 << 3) | tt;
        const int lb1 = lb0 + 4;
        const uint32_t qa0 = __shfl_sync(0xFFFFFFFFu, a0, la);
        const uint32_t qa1 = __shfl_sync(0xFFFFFFFFu, a1, la);
        const uint32_t qa2 = __shfl_sync(0xFFFFFFFFu, a2, la);
        const uint32_t qa3 = __shfl_sync(0xFFFFFFFFu, a3, la);
        const uint32_t qb0_c0 = __shfl_sync(0xFFFFFFFFu, b0, lb0);
        const uint32_t qb1_c0 = __shfl_sync(0xFFFFFFFFu, b1, lb0);
        const uint32_t qb0_c1 = __shfl_sync(0xFFFFFFFFu, b0, lb1);
        const uint32_t qb1_c1 = __shfl_sync(0xFFFFFFFFu, b1, lb1);
        d0 += sw_dot_e2m1x8_u32(qa0, qb0_c0) * (sa00 * sb00) + sw_dot_e2m1x8_u32(qa2, qb1_c0) * (sa01 * sb01);
        d1 += sw_dot_e2m1x8_u32(qa0, qb0_c1) * (sa00 * sb10) + sw_dot_e2m1x8_u32(qa2, qb1_c1) * (sa01 * sb11);
        d2 += sw_dot_e2m1x8_u32(qa1, qb0_c0) * (sa10 * sb00) + sw_dot_e2m1x8_u32(qa3, qb1_c0) * (sa11 * sb01);
        d3 += sw_dot_e2m1x8_u32(qa1, qb0_c1) * (sa10 * sb10) + sw_dot_e2m1x8_u32(qa3, qb1_c1) * (sa11 * sb11);
    }
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

static __device__ __forceinline__ uint32_t shfl_pick_u4_word(const uint4& v, int src_lane, int tid4) {
    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, v.x, src_lane);
    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, v.y, src_lane);
    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, v.z, src_lane);
    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, v.w, src_lane);
    return (tid4 < 2) ? ((tid4 == 0) ? wx : wy) : ((tid4 == 2) ? wz : ww);
}

// Direct zero-unpack register shuffle from .spkw MXFP4_UE8M0 packed layout into mxf4.m16n8k64 B operands!
static __device__ __forceinline__ void mxf4_shfl_pack_k64(
    const uint4& cur_w, uint8_t cur_sc, int group, int tid4, int p_sub,
    uint32_t& b0, uint32_t& b1, uint32_t& sfb) {
    const int sl0 = (group << 2) | (p_sub << 1);
    const int sl1 = sl0 + 1;
    uint32_t w0 = shfl_pick_u4_word(cur_w, sl0, tid4);
    uint32_t w1 = shfl_pick_u4_word(cur_w, sl1, tid4);
    uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(cur_sc), sl0);
    uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(cur_sc), sl1);
    if (s0 == 255u) { w0 = 0u; s0 = 127u; }
    if (s1 == 255u) { w1 = 0u; s1 = 127u; }
    b0 = w0;
    b1 = w1;
    sfb = s0 | (s1 << 8);
}

__global__ void moe_mxf4_quant_x_row32_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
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
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow) + c8);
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
    const uint8_t su8 = moe_ue8m0_ceil(amax * (1.0f / 7.0f));
    const float sc_f = moe_ue8m0_decode(su8);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    const uint8_t q0 = hw_f32x2_to_e2m1x2(f[0].x * inv, f[0].y * inv);
    const uint8_t q1 = hw_f32x2_to_e2m1x2(f[1].x * inv, f[1].y * inv);
    const uint8_t q2 = hw_f32x2_to_e2m1x2(f[2].x * inv, f[2].y * inv);
    const uint8_t q3 = hw_f32x2_to_e2m1x2(f[3].x * inv, f[3].y * inv);
    *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(m) * (K >> 1) + (kb << 4) + c8 * 4) =
        static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 8) |
        (static_cast<uint32_t>(q2) << 16) | (static_cast<uint32_t>(q3) << 24);
    if (c8 == 0) out_sc[static_cast<size_t>(m) * k_blocks + kb] = su8;
}

template <int BM, int SA_ST, int SA_STRIDE>
static __device__ __forceinline__ void mxf4_tc_load_x_tok_stage64(
    uint8_t s_a[SA_ST][BM][SA_STRIDE],
    uint16_t s_asc[SA_ST][BM],
    const int32_t* __restrict__ s_tok,
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    int pair_idx, int st, int m_active_pad, int k_half, int k_blocks, int tid) {
    const int lr = tid >> 1;
    const int c16 = tid & 1;
    const int ki = pair_idx << 1;
    const int kb_off = pair_idx << 5;
    if (lr < BM && lr < m_active_pad) {
        const int tok = s_tok[lr];
        if (tok >= 0) {
            moe_cp_async16(&s_a[st][lr][c16 * 16], x_fp4 + static_cast<size_t>(tok) * k_half + kb_off + c16 * 16);
        } else {
            *reinterpret_cast<uint4*>(&s_a[st][lr][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (c16 == 0) {
            if (tok >= 0) {
                const uint8_t* sp = x_sc + static_cast<size_t>(tok) * k_blocks + ki;
                s_asc[st][lr] = static_cast<uint16_t>(__ldg(sp)) | (static_cast<uint16_t>(__ldg(sp + 1)) << 8);
            } else {
                s_asc[st][lr] = static_cast<uint16_t>(127u | (127u << 8));
            }
        }
    }
}

template <int BM, int RM, int SA_ST, int SA_STRIDE>
static __device__ __forceinline__ void mxf4_tc_mma_w13_k64(
    const uint8_t s_a[SA_ST][BM][SA_STRIDE], const uint16_t s_asc[SA_ST][BM],
    int cur, int m_cnt, int group, int tid4, int sf_row_off,
    uint32_t b1_0, uint32_t b1_1, uint32_t sfb1,
    uint32_t b3_0, uint32_t b3_1, uint32_t sfb3,
    float g_acc[RM][4], float u_acc[RM][4]) {
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        if (mi * 16 >= m_cnt) break;
        const int rm0 = mi * 16 + group;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0][tid4 * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0 + 8][tid4 * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0][16 + tid4 * 4]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0 + 8][16 + tid4 * 4]);
        const uint32_t sfa = static_cast<uint32_t>(s_asc[cur][mi * 16 + sf_row_off]);
        moe_mma_mxf4_m16n8k64(g_acc[mi][0], g_acc[mi][1], g_acc[mi][2], g_acc[mi][3],
                              a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1);
        moe_mma_mxf4_m16n8k64(u_acc[mi][0], u_acc[mi][1], u_acc[mi][2], u_acc[mi][3],
                              a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3);
    }
}

template <int RM, int BN>
static __device__ __forceinline__ void mxf4_tc_w13_swiglu_epilogue(
    const float g_acc[RM][4], const float u_acc[RM][4], const float* __restrict__ s_rw,
    float s_act[16][BN + 4], uint8_t* __restrict__ out_x2_fp4, uint8_t* __restrict__ out_x2_sc,
    int m_start, int m_cnt, int n_blk, int N, int tid, int wn, int group, int tid4, float swiglu_limit) {
    auto swiglu_mul = [swiglu_limit](float gv, float uv, float rw) -> float {
        if (swiglu_limit > 0.0f) {
            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            gv = fminf(gv, swiglu_limit);
        }
        return (gv / (1.0f + expf(-gv))) * uv * rw;
    };
    const int n_half = N >> 1;
    const int n_blocks = N >> 5;
    const int q_r = tid >> 3;
    const int q_blk = (tid >> 2) & 1;
    const int q_c8 = (tid & 3) * 8;

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        const int m_chunk = mi * 16;
        if (m_chunk >= m_cnt) break;
        const int r0 = m_chunk + group, r1 = r0 + 8;
        const float rw0 = (r0 < m_cnt) ? s_rw[r0] : 0.0f;
        const float rw1 = (r1 < m_cnt) ? s_rw[r1] : 0.0f;
        const int ln0 = wn + tid4 * 2;
        s_act[group][ln0]         = swiglu_mul(g_acc[mi][0], u_acc[mi][0], rw0);
        s_act[group][ln0 + 1]     = swiglu_mul(g_acc[mi][1], u_acc[mi][1], rw0);
        s_act[group + 8][ln0]     = swiglu_mul(g_acc[mi][2], u_acc[mi][2], rw1);
        s_act[group + 8][ln0 + 1] = swiglu_mul(g_acc[mi][3], u_acc[mi][3], rw1);
        __syncthreads();

        if (tid < 128) {
            const int lm = m_chunk + q_r;
            const int gn_blk0 = n_blk + q_blk * 32;
            if (lm < m_cnt && gn_blk0 < N) {
                const float* sp = &s_act[q_r][q_blk * 32 + q_c8];
                float amax = 1e-12f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(sp[j]));
                const uint32_t mask4 = 0xFu << (tid & 28);
                amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
                const uint8_t su8 = moe_ue8m0_ceil(amax * (1.0f / 7.0f));
                const float sc_f = moe_ue8m0_decode(su8);
                const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                const uint8_t b0 = hw_f32x2_to_e2m1x2(sp[0] * inv, sp[1] * inv);
                const uint8_t b1 = hw_f32x2_to_e2m1x2(sp[2] * inv, sp[3] * inv);
                const uint8_t b2 = hw_f32x2_to_e2m1x2(sp[4] * inv, sp[5] * inv);
                const uint8_t b3 = hw_f32x2_to_e2m1x2(sp[6] * inv, sp[7] * inv);
                const size_t gm = static_cast<size_t>(m_start + lm);
                const uint32_t packed_q = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                                          (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
                uint32_t* dst_q = reinterpret_cast<uint32_t*>(out_x2_fp4 + gm * n_half + ((gn_blk0 + q_c8) >> 1));
                asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(dst_q), "r"(packed_q));
                if (q_c8 == 0) out_x2_sc[gm * n_blocks + (gn_blk0 >> 5)] = su8;
            }
        }
        __syncthreads();
    }
}

template <int BM>
__global__ void __launch_bounds__(256, 2) mxf4_grouped_tc_w13_swiglu_kernel(
    const uint8_t* __restrict__ x_fp4, const uint8_t* __restrict__ x_sc,
    const ExpertWeightDesc* __restrict__ local_experts, const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e, const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc, const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w, uint8_t* __restrict__ out_x2_fp4,
    uint8_t* __restrict__ out_x2_sc, int N, int K, float swiglu_limit) {
    static_assert(BM % 16 == 0 && BM <= 96, "BM must be a multiple of 16 up to 96");
    constexpr int BN = 64, RM = BM / 16, SA_ST = 3, SA_STRIDE = 48;

    const int tile_idx = blockIdx.y;
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, tid4 = lane & 3;
    const int n_blk = blockIdx.x * BN, wn = warp_id * 8;
    const int sf_row_off = (tid4 & 1) ? (group + 8) : group;

    const int le = tile_e[tile_idx], m_start = tile_m0[tile_idx];
    const int raw_mc = tile_mc[tile_idx];
    const int m_cnt = raw_mc & kTileCountMask;
    const bool keep_w_l2 = (raw_mc & kTileKeepWInL2Flag) != 0;
    const int m_active_pad = (m_cnt + 15) & ~15;
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w1p = static_cast<const uint8_t*>(ed.w1_data);
    const uint8_t* w1s = static_cast<const uint8_t*>(ed.w1_scale);
    const uint8_t* w3p = static_cast<const uint8_t*>(ed.w3_data);
    const uint8_t* w3s = static_cast<const uint8_t*>(ed.w3_scale);
    const int k_blocks = K >> 5, num_pairs = k_blocks >> 1, k_half = K >> 1;

    union __align__(16) SmemW13 {
        struct {
            __align__(16) uint8_t s_a[SA_ST][BM][SA_STRIDE];
            uint16_t s_asc[SA_ST][BM];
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
        mxf4_tc_load_x_tok_stage64<BM, SA_ST, SA_STRIDE>(
            smem.main.s_a, smem.main.s_asc, s_tok, x_fp4, x_sc, 0, 0, m_active_pad, k_half, k_blocks, tid);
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
            pf_w1 = make_uint4(0u, 0u, 0u, 0u); pf_sc1 = 255u;
            pf_w3 = make_uint4(0u, 0u, 0u, 0u); pf_sc3 = 255u;
        }
        #pragma unroll
        for (int p_sub = 0; p_sub < 2; ++p_sub) {
            const int ki0 = ki4 + p_sub * 2;
            if (ki0 >= k_blocks) break;
            const int pair_idx = ki0 >> 1;
            const int nxt = (cur + 1 == SA_ST) ? 0 : (cur + 1);
            if (pair_idx + 1 < num_pairs) {
                mxf4_tc_load_x_tok_stage64<BM, SA_ST, SA_STRIDE>(
                    smem.main.s_a, smem.main.s_asc, s_tok, x_fp4, x_sc,
                    pair_idx + 1, nxt, m_active_pad, k_half, k_blocks, tid);
                moe_cp_async_commit();
            }
            uint32_t b1_0, b1_1, sfb1, b3_0, b3_1, sfb3;
            mxf4_shfl_pack_k64(cur_w1, cur_sc1, group, tid4, p_sub, b1_0, b1_1, sfb1);
            mxf4_shfl_pack_k64(cur_w3, cur_sc3, group, tid4, p_sub, b3_0, b3_1, sfb3);
            if (pair_idx + 1 < num_pairs) moe_cp_async_wait<1>();
            else moe_cp_async_wait<0>();
            __syncthreads();
            mxf4_tc_mma_w13_k64<BM, RM, SA_ST, SA_STRIDE>(
                smem.main.s_a, smem.main.s_asc, cur, m_cnt, group, tid4, sf_row_off,
                b1_0, b1_1, sfb1, b3_0, b3_1, sfb3, g_acc, u_acc);
            cur = nxt;
        }
    }

    __syncthreads();
    mxf4_tc_w13_swiglu_epilogue<RM, BN>(
        g_acc, u_acc, s_rw, smem.s_act, out_x2_fp4, out_x2_sc,
        m_start, m_cnt, n_blk, N, tid, wn, group, tid4, swiglu_limit);
    pdl_trigger_next();
}

template <int BM, int RM, int RN, int SA_ST, int SA_STRIDE>
static __device__ __forceinline__ void mxf4_tc_mma_w2_k64(
    const uint8_t s_a[SA_ST][BM][SA_STRIDE], const uint16_t s_asc[SA_ST][BM],
    int cur, int m_cnt, int group, int tid4, int sf_row_off,
    uint32_t b00, uint32_t b01, uint32_t sfb0,
    uint32_t b10, uint32_t b11, uint32_t sfb1,
    float acc[RM][RN][4]) {
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        if (mi * 16 >= m_cnt) break;
        const int rm0 = mi * 16 + group;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0][tid4 * 4]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0 + 8][tid4 * 4]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0][16 + tid4 * 4]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][rm0 + 8][16 + tid4 * 4]);
        const uint32_t sfa = static_cast<uint32_t>(s_asc[cur][mi * 16 + sf_row_off]);
        moe_mma_mxf4_m16n8k64(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                              a0, a1, a2, a3, b00, b01, sfa, sfb0);
        moe_mma_mxf4_m16n8k64(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                              a0, a1, a2, a3, b10, b11, sfa, sfb1);
    }
}

template <int RM, int RN>
static __device__ __forceinline__ void mxf4_tc_w2_scatter_epilogue(
    const float acc[RM][RN][4], const int32_t* __restrict__ s_tok, float s_y[16][132],
    float* __restrict__ y_acc_f32, int m_cnt, int n_blk, int N, int tid, int wn, int group, int tid4) {
    const int s_row_off = tid >> 6, s_col2 = (tid & 63) * 2, gn2 = n_blk + s_col2;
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
                const int lr = r0 + s_row_off, lm = m_chunk + lr;
                if (lm < m_cnt) {
                    const int tok = s_tok[lm];
                    if (tok >= 0) {
                        const float2 v = *reinterpret_cast<const float2*>(&s_y[lr][s_col2]);
                        float* dst = &y_acc_f32[static_cast<size_t>(tok) * N + gn2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                        if (y_aligned8) atomicAdd(reinterpret_cast<float2*>(dst), v);
                        else { atomicAdd(dst, v.x); atomicAdd(dst + 1, v.y); }
#else
                        atomicAdd(dst, v.x); atomicAdd(dst + 1, v.y);
#endif
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BM>
__global__ void __launch_bounds__(256, 2) mxf4_grouped_tc_w2_kernel(
    const uint8_t* __restrict__ x2_fp4, const uint8_t* __restrict__ x2_sc,
    const ExpertWeightDesc* __restrict__ local_experts, const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e, const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc, const int32_t* __restrict__ sorted_tok,
    float* __restrict__ y_acc_f32, int N, int K) {
    static_assert(BM % 16 == 0 && BM <= 96, "BM must be a multiple of 16 up to 96");
    constexpr int BN = 128, RM = BM / 16, RN = 2, SA_ST = 3, SA_STRIDE = 48;

    const int tile_idx = blockIdx.y;
    const int n_blk = (static_cast<int>(blockIdx.z) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)) * BN;
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles || n_blk >= N) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, tid4 = lane & 3;
    const int wn = warp_id * 16, sf_row_off = (tid4 & 1) ? (group + 8) : group;

    const int le = tile_e[tile_idx], m_start = tile_m0[tile_idx];
    const int raw_mc = tile_mc[tile_idx];
    const int m_cnt = raw_mc & kTileCountMask;
    const bool keep_w_l2 = (raw_mc & kTileKeepWInL2Flag) != 0;
    const int m_active_pad = (m_cnt + 15) & ~15;
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w2p = static_cast<const uint8_t*>(ed.w2_data);
    const uint8_t* w2s = static_cast<const uint8_t*>(ed.w2_scale);
    const int k_blocks = K >> 5, num_pairs = k_blocks >> 1, k_half = K >> 1;

    union __align__(16) SmemW2 {
        struct {
            __align__(16) uint8_t s_a[SA_ST][BM][SA_STRIDE];
            uint16_t s_asc[SA_ST][BM];
        } main;
        float s_y[16][132];
    };
    __shared__ SmemW2 smem;
    __shared__ int32_t s_tok[BM];

    if (tid < BM) s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
    __syncthreads();

    const int lr = tid >> 1, c16 = tid & 1;
    auto load_x2_stage64 = [&](int pair_idx, int st) __attribute__((always_inline)) {
        const int ki = pair_idx << 1, kb_off = pair_idx << 5;
        if (lr < BM && lr < m_active_pad) {
            const bool valid_r = (lr < m_cnt);
            const size_t gm = static_cast<size_t>(m_start + lr);
            if (valid_r) {
                moe_cp_async16(&smem.main.s_a[st][lr][c16 * 16], x2_fp4 + gm * k_half + kb_off + c16 * 16);
            } else {
                *reinterpret_cast<uint4*>(&smem.main.s_a[st][lr][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (c16 == 0) {
                if (valid_r) {
                    const uint8_t* sp = x2_sc + gm * k_blocks + ki;
                    smem.main.s_asc[st][lr] = static_cast<uint16_t>(__ldg(sp)) | (static_cast<uint16_t>(__ldg(sp + 1)) << 8);
                } else {
                    smem.main.s_asc[st][lr] = static_cast<uint16_t>(127u | (127u << 8));
                }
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
        load_x2_stage64(0, 0);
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
            if (pair_idx + 1 < num_pairs) { load_x2_stage64(pair_idx + 1, nxt); moe_cp_async_commit(); }

            uint32_t b00, b01, sfb0, b10, b11, sfb1;
            mxf4_shfl_pack_k64(cur_w0, cur_sc0, group, tid4, p_sub, b00, b01, sfb0);
            mxf4_shfl_pack_k64(cur_w1, cur_sc1, group, tid4, p_sub, b10, b11, sfb1);

            if (pair_idx + 1 < num_pairs) moe_cp_async_wait<1>();
            else moe_cp_async_wait<0>();
            __syncthreads();

            mxf4_tc_mma_w2_k64<BM, RM, RN, SA_ST, SA_STRIDE>(
                smem.main.s_a, smem.main.s_asc, cur, m_cnt, group, tid4, sf_row_off,
                b00, b01, sfb0, b10, b11, sfb1, acc);
            cur = nxt;
        }
    }

    __syncthreads();
    mxf4_tc_w2_scatter_epilogue<RM, RN>(
        acc, s_tok, smem.s_y, y_acc_f32, m_cnt, n_blk, N, tid, wn, group, tid4);
    pdl_trigger_next();
}

template <int BM>
static void dispatch_mxf4_tc_prefill_impl(
    const __nv_bfloat16* x, const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices, const float* topk_weights,
    uint8_t* x2_fp4_buf, uint8_t* x2_sc_buf, float* y_acc_f32,
    int exp_start, int n_local_experts, int topk,
    int hidden_size, int inter_dim, float swiglu_limit,
    int M, int n_slots, cudaStream_t stream,
    const uint8_t* prequant_x_fp4, const uint8_t* prequant_x_fp4_sc) {
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / BM);
    auto& sc = moe_group_scratch(stream);
    sc.ensure_tc_prefill(n_local_experts, n_slots, max_tiles, stream);
    detail::launch_moe_tc_bucket_and_scatter(
        BM, topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots, sc, stream);

    const uint8_t* x_fp4_use = prequant_x_fp4;
    const uint8_t* x_sc_use = prequant_x_fp4_sc;
    if (!x_fp4_use || !x_sc_use) {
        sc.ensure_tc_x(static_cast<size_t>(M) * hidden_size, stream);
        const int qblks = static_cast<int>(((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64);
        moe_mxf4_quant_x_row32_kernel<<<qblks, 256, 0, stream>>>(
            x, sc.d_tc_x_fp8, sc.d_tc_x_sc, M, hidden_size);
        SPARK_KERNEL_CHECK();
        x_fp4_use = sc.d_tc_x_fp8;
        x_sc_use = sc.d_tc_x_sc;
    }

    dim3 g13((inter_dim + 63) / 64, max_tiles);
    launch_pdl(mxf4_grouped_tc_w13_swiglu_kernel<BM>, g13, dim3(256), 0, stream,
               x_fp4_use, x_sc_use, local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0, sc.d_tc_tile_mc,
               sc.d_tc_sorted_tok, sc.d_tc_sorted_w, x2_fp4_buf, x2_sc_buf,
               inter_dim, hidden_size, swiglu_limit);

    const int n_tiles_w2 = (hidden_size + 127) / 128;
    const size_t y_bytes = static_cast<size_t>(M) * hidden_size * sizeof(float);
    const int l2_tiles = static_cast<int>((16ULL * 1024 * 1024) /
                                          (static_cast<size_t>(std::max(1, M)) * 128 * sizeof(float)));
    const int swz_w2 = (y_bytes > 20ULL * 1024 * 1024) ? std::clamp(l2_tiles, 4, n_tiles_w2) : n_tiles_w2;
    dim3 g2(swz_w2, max_tiles, (n_tiles_w2 + swz_w2 - 1) / swz_w2);
    launch_pdl(mxf4_grouped_tc_w2_kernel<BM>, g2, dim3(256), 0, stream,
               x2_fp4_buf, x2_sc_buf, local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0, sc.d_tc_tile_mc,
               sc.d_tc_sorted_tok, y_acc_f32, hidden_size, inter_dim);
}

}  // namespace

bool launch_moe_prefill_mxf4_tc(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    uint8_t* x2_fp4_buf,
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
    int n_total_experts,
    __nv_bfloat16* out_bf16,
    bool* out_wrote_bf16,
    const uint8_t* prequant_x_fp4,
    const uint8_t* prequant_x_fp4_sc) {
    if (out_wrote_bf16) *out_wrote_bf16 = false;
    if (M <= 0 || topk <= 0 || n_local_experts <= 0 || n_local_experts > 1024) return false;
    if (hidden_size <= 0 || inter_dim <= 0 || (hidden_size % 64) != 0 || (inter_dim % 64) != 0) return false;
    const bool has_pre = (prequant_x_fp4 != nullptr && prequant_x_fp4_sc != nullptr);
    if ((!has_pre && !x) || !local_experts || !topk_indices || !topk_weights || !x2_fp4_buf || !x2_sc_buf || !y_acc_f32) return false;
    if ((!has_pre && ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u)) ||
        (has_pre && ((reinterpret_cast<uintptr_t>(prequant_x_fp4) & 15u) != 0u)) ||
        ((reinterpret_cast<uintptr_t>(x2_fp4_buf) & 15u) != 0u)) {
        return false;
    }
    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 <= 0 || n_slots64 > INT_MAX) return false;
    const int64_t qblks64 = ((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64;
    if (qblks64 > INT_MAX) return false;
    const int n_slots = static_cast<int>(n_slots64);
    if (detail::try_launch_moe_large_m_mxf4_tc(
            x, local_experts, topk_indices, topk_weights, x2_fp4_buf, x2_sc_buf, y_acc_f32,
            exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots,
            stream, n_total_experts, out_bf16, prequant_x_fp4, prequant_x_fp4_sc)) {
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
    if (bm_sel == 96) dispatch_mxf4_tc_prefill_impl<96>(x, local_experts, topk_indices, topk_weights, x2_fp4_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp4, prequant_x_fp4_sc);
    else if (bm_sel == 64) dispatch_mxf4_tc_prefill_impl<64>(x, local_experts, topk_indices, topk_weights, x2_fp4_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp4, prequant_x_fp4_sc);
    else if (bm_sel == 48) dispatch_mxf4_tc_prefill_impl<48>(x, local_experts, topk_indices, topk_weights, x2_fp4_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp4, prequant_x_fp4_sc);
    else if (bm_sel == 32) dispatch_mxf4_tc_prefill_impl<32>(x, local_experts, topk_indices, topk_weights, x2_fp4_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp4, prequant_x_fp4_sc);
    else dispatch_mxf4_tc_prefill_impl<16>(x, local_experts, topk_indices, topk_weights, x2_fp4_buf, x2_sc_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream, prequant_x_fp4, prequant_x_fp4_sc);
    return true;
}

}  // namespace kernels
}  // namespace spark
