#include "moe_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ uint32_t ws_unpack_e2m1x4_for_mma(uint16_t pk2) {
    const uint32_t p = static_cast<uint32_t>(pk2);
    return __byte_perm((p << 2) & 0x3C3Cu, (p >> 2) & 0x3C3Cu, 0x5140u);
}
#else
static __device__ __forceinline__ uint32_t ws_unpack_e2m1x4_for_mma(uint16_t pk2) {
    const uint32_t sel = static_cast<uint32_t>(pk2) & 0x7777u;
    const uint32_t mag = __byte_perm(0x3C383000u, 0x4C484440u, sel);
    const uint32_t sgn = __byte_perm(0x00008000u, 0u, (static_cast<uint32_t>(pk2) >> 3) & 0x1111u);
    return mag | sgn;
}
#endif

static __device__ __forceinline__ uint8_t ws_sw_f32_to_e2m1_nib(float v) {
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

static __device__ __forceinline__ uint8_t ws_hw_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out16;
    asm("{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "cvt.u16.u8 %0, b0;\n\t"
        "}" : "=h"(out16) : "f"(b), "f"(a));
    return static_cast<uint8_t>(out16);
#else
    return static_cast<uint8_t>(ws_sw_f32_to_e2m1_nib(a) | (ws_sw_f32_to_e2m1_nib(b) << 4));
#endif
}

static __device__ __forceinline__ void ws_mma_mxf4_m16n8k64(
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
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

static __device__ __forceinline__ uint64_t ws_make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ void ws_cp_async16_evict(void* smem_ptr, const void* gmem_ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem_ptr), "l"(policy));
#else
    (void)policy;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

// Single-pass dual-output activation quantizer for SPARK_FP4_TC_PREFILL=1:
// reads BF16 x_norm ONCE and produces both MXFP8 (for shared_experts) and MXFP4 (for routed MoE).
__global__ void moe_quant_bf16_to_mxfp8_and_mxfp4_row32_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_fp8_sc,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_fp4_sc,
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
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + (kb << 5)) + c8);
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

    const uint8_t s8 = moe_ue8m0_ceil(amax / 448.0f);
    const float sc8 = moe_ue8m0_decode(s8);
    const float inv8 = (sc8 > 0.0f) ? (1.0f / sc8) : 0.0f;
    const uint16_t q0 = moe_f32x2_to_e4m3x2(f[0].x * inv8, f[0].y * inv8);
    const uint16_t q1 = moe_f32x2_to_e4m3x2(f[1].x * inv8, f[1].y * inv8);
    const uint16_t q2 = moe_f32x2_to_e4m3x2(f[2].x * inv8, f[2].y * inv8);
    const uint16_t q3 = moe_f32x2_to_e4m3x2(f[3].x * inv8, f[3].y * inv8);
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * K + (kb << 5) + c8 * 8) =
        make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                   static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));

    const uint8_t s4 = moe_ue8m0_ceil(amax * (1.0f / 7.0f));
    const float sc4 = moe_ue8m0_decode(s4);
    const float inv4 = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;
    const uint8_t b0 = ws_hw_f32x2_to_e2m1x2(f[0].x * inv4, f[0].y * inv4);
    const uint8_t b1 = ws_hw_f32x2_to_e2m1x2(f[1].x * inv4, f[1].y * inv4);
    const uint8_t b2 = ws_hw_f32x2_to_e2m1x2(f[2].x * inv4, f[2].y * inv4);
    const uint8_t b3 = ws_hw_f32x2_to_e2m1x2(f[3].x * inv4, f[3].y * inv4);
    *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(m) * (K >> 1) + (kb << 4) + c8 * 4) =
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
        (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);

    if (c8 == 0) {
        out_fp8_sc[static_cast<size_t>(m) * k_blocks + kb] = s8;
        out_fp4_sc[static_cast<size_t>(m) * k_blocks + kb] = s4;
    }
}

static __device__ __forceinline__ void ws_w2_strip_epilogue_128x128(
    const float acc[2][4][4],
    const int32_t* __restrict__ s_tok,
    uint8_t* __restrict__ s_a_alias,
    float* __restrict__ y_strip,
    int m_cnt,
    int local_n_blk,
    int strip_cols,
    int global_n_blk,
    int N,
    int tid,
    int wm,
    int wn,
    int grp,
    int t4) {
    auto s_y = reinterpret_cast<float (*)[132]>(s_a_alias);
    const int s_row = tid >> 6;
    const int s_col2 = (tid & 63) * 2;
    const int dst_col = local_n_blk + s_col2;
    const bool col_ok = (dst_col + 1 <= strip_cols) && (global_n_blk + s_col2 < N);
    const bool y_aligned8 = ((reinterpret_cast<uintptr_t>(y_strip) & 7u) == 0u);
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r_base = pass * 32;
        if (r_base >= m_cnt) break;
        if (wm == r_base) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int lr0 = mi * 16 + grp, lr1 = lr0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int ln0 = wn + ni * 8 + t4 * 2;
                    s_y[lr0][ln0]     = acc[mi][ni][0];
                    s_y[lr0][ln0 + 1] = acc[mi][ni][1];
                    s_y[lr1][ln0]     = acc[mi][ni][2];
                    s_y[lr1][ln0 + 1] = acc[mi][ni][3];
                }
            }
        }
        __syncthreads();
        if (col_ok) {
            #pragma unroll
            for (int r0 = 0; r0 < 32; r0 += 8) {
                const int lr = r0 + s_row;
                const int lm = r_base + lr;
                if (lm < m_cnt) {
                    const int tok = s_tok[lm];
                    if (tok >= 0) {
                        const float2 v = *reinterpret_cast<const float2*>(&s_y[lr][s_col2]);
                        float* dst = &y_strip[static_cast<size_t>(tok) * strip_cols + dst_col];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                        if (y_aligned8 && (global_n_blk + s_col2 + 1 < N)) {
                            atomicAdd(reinterpret_cast<float2*>(dst), v);
                        } else {
                            atomicAdd(dst, v.x);
                            if (global_n_blk + s_col2 + 1 < N) atomicAdd(dst + 1, v.y);
                        }
#else
                        atomicAdd(dst, v.x);
                        if (global_n_blk + s_col2 + 1 < N) atomicAdd(dst + 1, v.y);
#endif
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool FP4_ACT, int SA_STR>
static __device__ __forceinline__ void ws_w2_mma_pair(
    const uint8_t (*s_a)[128][SA_STR],
    const uint8_t (*s_asc)[2][128],
    const uint8_t (*s_b2)[128][32],
    const uint8_t (*s_bsc2)[2][128],
    int cur,
    int pi,
    int m_cnt,
    int wm,
    int wn,
    int lane,
    int grp,
    int t4,
    int sf_row_off,
    float (&acc)[2][4][4]) {
    if constexpr (FP4_ACT) {
        uint32_t a_frag[2][4], sfa[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (wm + mi * 16 < m_cnt) {
                moe_ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                &s_a[cur][wm + mi * 16 + (lane & 15)][(lane >> 4) * 16]);
                const int r_sf = wm + mi * 16 + sf_row_off;
                sfa[mi] = static_cast<uint32_t>(s_asc[cur][0][r_sf]) |
                          (static_cast<uint32_t>(s_asc[cur][1][r_sf]) << 8);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int n_tile = wn + ni * 8, col_n = n_tile + grp;
            uint32_t b0, b1;
            moe_ldmatrix_x2(b0, b1, &s_b2[pi][n_tile + (lane & 7)][((lane >> 3) & 1) * 16]);
            uint32_t s0 = s_bsc2[pi][0][col_n], s1 = s_bsc2[pi][1][col_n];
            if (s0 == 255u) { b0 = 0u; s0 = 127u; }
            if (s1 == 255u) { b1 = 0u; s1 = 127u; }
            const uint32_t sfb = s0 | (s1 << 8);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm + mi * 16 < m_cnt) {
                    ws_mma_mxf4_m16n8k64(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                         a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1, sfa[mi], sfb);
                }
            }
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko_a = ks * 32, ko_b = ks * 16;
            uint32_t a_frag[2][4], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if (wm + mi * 16 < m_cnt) {
                    moe_ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                    &s_a[cur][wm + mi * 16 + (lane & 15)][ko_a + (lane >> 4) * 16]);
                    sfa[mi] = s_asc[cur][ks][wm + mi * 16 + sf_row_off];
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col_n = wn + ni * 8 + grp;
                const uint32_t raw_s2 = s_bsc2[pi][ks][col_n];
                const bool z2 = (raw_s2 == 255u);
                const uint16_t pk2_lo = z2 ? 0u : *reinterpret_cast<const uint16_t*>(&s_b2[pi][col_n][ko_b + t4 * 2]);
                const uint16_t pk2_hi = z2 ? 0u : *reinterpret_cast<const uint16_t*>(&s_b2[pi][col_n][ko_b + 8 + t4 * 2]);
                const uint32_t b0 = z2 ? 0u : ws_unpack_e2m1x4_for_mma(pk2_lo);
                const uint32_t b1 = z2 ? 0u : ws_unpack_e2m1x4_for_mma(pk2_hi);
                const uint32_t sfb = z2 ? 127u : raw_s2;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16 < m_cnt) {
                        moe_mma_mxf8f4_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                                a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1, sfa[mi], sfb);
                    }
                }
            }
        }
    }
}

// Wave 11B: Full-K (K==768, 3x Spark TP=3) Weight-Stationary MoE w2 strip kernel.
// Loads all 48 KiB of w2[n_blk..n_blk+128, 0..768] + 3 KiB scales ONCE into SMEM per expert,
// then iterates across all m_off tiles for that expert -> 0% Poisson double-weight-reads & 0 empty CTAs!
template <bool FP4_ACT>
__global__ void __launch_bounds__(512, 1) mxfp4_lm_w2_ws_k768_strip_kernel(
    const uint8_t* __restrict__ x2_act,
    const uint8_t* __restrict__ x2_sc,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ y_strip,
    int n_local_experts,
    int n_col_base,
    int strip_cols,
    int N) {
    constexpr int BM = 128, BN = 128, K = 768, NUM_PAIRS = 12, K_BLOCKS = 24, K_HALF = 384, SA_ST = 3;
    constexpr int SA_STR = FP4_ACT ? 48 : 80;
    constexpr int kOffB2 = (SA_ST * (BM * SA_STR + 2 * BM) + 127) & ~127;

    const int le = static_cast<int>(blockIdx.y);
    const int local_n_blk = static_cast<int>(blockIdx.x) * BN;
    const int n_blk = n_col_base + local_n_blk;
    pdl_wait_producer();
    if (le >= n_local_experts || n_blk >= N || local_n_blk >= strip_cols) return;
    const int total_c = counts[le];
    if (total_c <= 0) return;

    const int exp_m0 = offsets[le];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int wm = (wid >> 2) * 32, wn = (wid & 3) * 32;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;
    const uint64_t evict_policy = ws_make_evict_first_policy();
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w2p = static_cast<const uint8_t*>(ed.w2_data);
    const uint8_t* w2s = static_cast<const uint8_t*>(ed.w2_scale);

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    auto s_a    = reinterpret_cast<uint8_t (*)[BM][SA_STR]>(dyn_smem);
    auto s_asc  = reinterpret_cast<uint8_t (*)[2][BM]>(dyn_smem + SA_ST * BM * SA_STR);
    auto s_b2   = reinterpret_cast<uint8_t (*)[BN][32]>(dyn_smem + kOffB2);
    auto s_bsc2 = reinterpret_cast<uint8_t (*)[2][BN]>(dyn_smem + kOffB2 + NUM_PAIRS * BN * 32);
    __shared__ int32_t s_tok[BM];

    // Phase 0: Load full K=768 weight slice [BN, K_HALF] (48 KiB) + scales (3 KiB) ONCE into SMEM!
    const int p_hi = tid >> 8;
    const int r_ld = (tid & 255) >> 1;
    const int bc16 = (tid & 1) * 16;
    const int ks_ld = tid & 1;
    const int gn_ld = n_blk + r_ld;
    #pragma unroll
    for (int p0 = 0; p0 < NUM_PAIRS; p0 += 2) {
        const int p = p0 + p_hi;
        if (gn_ld < N) {
            const uint8_t* src = w2p + static_cast<size_t>(gn_ld) * K_HALF + (p << 5) + bc16;
            if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
                ws_cp_async16_evict(&s_b2[p][r_ld][bc16], src, evict_policy);
            } else {
                *reinterpret_cast<uint4*>(&s_b2[p][r_ld][bc16]) = moe_ld_cs_u4_safe(src);
            }
            s_bsc2[p][ks_ld][r_ld] = __ldg(w2s + static_cast<size_t>(gn_ld) * K_BLOCKS + (p << 1) + ks_ld);
        } else {
            *reinterpret_cast<uint4*>(&s_b2[p][r_ld][bc16]) = make_uint4(0u, 0u, 0u, 0u);
            s_bsc2[p][ks_ld][r_ld] = 255u;
        }
    }
    moe_cp_async_commit();
    moe_cp_async_wait<0>();
    __syncthreads();

    const int ar = tid >> 2, ac = (tid & 3) * 16;
    const int br = tid >> 1, br_c16 = (tid & 1) * 16;
    for (int m_off = 0; m_off < total_c; m_off += BM) {
        const int m_start = exp_m0 + m_off;
        const int m_cnt = min(BM, total_c - m_off);
        if (tid < BM) s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
        __syncthreads();

        auto load_x_stage = [&](int pair_idx, int st) __attribute__((always_inline)) {
            const int ki = pair_idx << 1, kb_off = pair_idx << 5;
            if constexpr (FP4_ACT) {
                if (tid < 256) {
                    const bool vr = (br < m_cnt);
                    const size_t gm = static_cast<size_t>(m_start + br);
                    if (vr) moe_cp_async16(&s_a[st][br][br_c16], x2_act + gm * K_HALF + kb_off + br_c16);
                    else *reinterpret_cast<uint4*>(&s_a[st][br][br_c16]) = make_uint4(0u, 0u, 0u, 0u);
                    if (br_c16 == 0) {
                        s_asc[st][0][br] = vr ? __ldg(x2_sc + gm * K_BLOCKS + ki) : 127u;
                        s_asc[st][1][br] = vr ? __ldg(x2_sc + gm * K_BLOCKS + ki + 1) : 127u;
                    }
                }
            } else {
                const int k0 = ki << 5;
                const bool vr = (ar < m_cnt);
                const size_t gm = static_cast<size_t>(m_start + ar);
                if (vr) moe_cp_async16(&s_a[st][ar][ac], x2_act + gm * K + k0 + ac);
                else *reinterpret_cast<uint4*>(&s_a[st][ar][ac]) = make_uint4(0u, 0u, 0u, 0u);
                if (ac == 0) s_asc[st][0][ar] = vr ? __ldg(x2_sc + gm * K_BLOCKS + ki) : 127u;
                else if (ac == 16) s_asc[st][1][ar] = vr ? __ldg(x2_sc + gm * K_BLOCKS + ki + 1) : 127u;
            }
            moe_cp_async_commit();
        };

        load_x_stage(0, 0);
        float acc[2][4][4] = {};
        for (int pi = 0; pi < NUM_PAIRS; ++pi) {
            const int cur = pi % SA_ST;
            if (pi + 1 < NUM_PAIRS) { load_x_stage(pi + 1, (pi + 1) % SA_ST); moe_cp_async_wait<1>(); }
            else moe_cp_async_wait<0>();
            __syncthreads();
            ws_w2_mma_pair<FP4_ACT, SA_STR>(
                s_a, s_asc, s_b2, s_bsc2, cur, pi, m_cnt, wm, wn, lane, grp, t4, sf_row_off, acc);
        }
        __syncthreads();
        ws_w2_strip_epilogue_128x128(acc, s_tok, dyn_smem, y_strip, m_cnt, local_n_blk,
                                     strip_cols, n_blk, N, tid, wm, wn, grp, t4);
    }
    pdl_trigger_next();
}

template <bool FP4_ACT>
static bool ensure_ws_w2_smem_attr() {
    constexpr int SA_STR = FP4_ACT ? 48 : 80;
    constexpr int kOffB2 = (3 * (128 * SA_STR + 256) + 127) & ~127;
    constexpr int kSmemWs = kOffB2 + 12 * 128 * 32 + 12 * 2 * 128;
    static bool ok = []() {
        cudaError_t err = cudaFuncSetAttribute(
            mxfp4_lm_w2_ws_k768_strip_kernel<FP4_ACT>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemWs);
        if (err != cudaSuccess) { cudaGetLastError(); return false; }
        return true;
    }();
    return ok;
}

}  // namespace

namespace detail {

bool try_launch_moe_ws_w2_k768_strip(
    bool fp4_act,
    const uint8_t* x2_act,
    const uint8_t* x2_sc,
    const ExpertWeightDesc* local_experts,
    const int32_t* counts,
    const int32_t* offsets,
    const int32_t* sorted_tok,
    float* y_strip,
    int n_local_experts,
    int cur_tiles,
    int col0,
    int strip_cols,
    int N,
    int K,
    cudaStream_t stream) {
    if (K != 768 || n_local_experts <= 0 || n_local_experts > 1024 || cur_tiles <= 0) return false;
    if (fp4_act) {
        if (!ensure_ws_w2_smem_attr<true>()) return false;
        constexpr int kOffB2 = (3 * (128 * 48 + 256) + 127) & ~127;
        constexpr int kSmemWs = kOffB2 + 12 * 128 * 32 + 12 * 2 * 128;
        launch_pdl(mxfp4_lm_w2_ws_k768_strip_kernel<true>, dim3(cur_tiles, n_local_experts), dim3(512), kSmemWs, stream,
                   x2_act, x2_sc, local_experts, counts, offsets, sorted_tok, y_strip,
                   n_local_experts, col0, strip_cols, N);
    } else {
        if (!ensure_ws_w2_smem_attr<false>()) return false;
        constexpr int kOffB2 = (3 * (128 * 80 + 256) + 127) & ~127;
        constexpr int kSmemWs = kOffB2 + 12 * 128 * 32 + 12 * 2 * 128;
        launch_pdl(mxfp4_lm_w2_ws_k768_strip_kernel<false>, dim3(cur_tiles, n_local_experts), dim3(512), kSmemWs, stream,
                   x2_act, x2_sc, local_experts, counts, offsets, sorted_tok, y_strip,
                   n_local_experts, col0, strip_cols, N);
    }
    return true;
}

}  // namespace detail

void launch_quant_bf16_to_mxfp8_and_mxfp4_row32(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    uint8_t* out_fp8_sc,
    uint8_t* out_fp4,
    uint8_t* out_fp4_sc,
    int M,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0 || (K % 32) != 0) return;
    const int qblks = static_cast<int>(((static_cast<int64_t>(M) * (K >> 5)) + 63) / 64);
    moe_quant_bf16_to_mxfp8_and_mxfp4_row32_kernel<<<qblks, 256, 0, stream>>>(
        x, out_fp8, out_fp8_sc, out_fp4, out_fp4_sc, M, K);
    SPARK_KERNEL_CHECK();
}

}  // namespace kernels
}  // namespace spark
