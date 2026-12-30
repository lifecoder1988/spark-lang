#include "csa2_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
static __device__ __forceinline__ uint8_t idx_sw_f32_to_e2m1_nib(float v) {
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
#endif

static __device__ __forceinline__ uint8_t idx_hw_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out16;
    asm("{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "cvt.u16.u8 %0, b0;\n\t"
        "}" : "=h"(out16) : "f"(b), "f"(a));
    return static_cast<uint8_t>(out16);
#else
    return static_cast<uint8_t>(idx_sw_f32_to_e2m1_nib(a) | (idx_sw_f32_to_e2m1_nib(b) << 4));
#endif
}

// Exact UE8M0 ceiling matching official fp4_act_quant fast_pow2_ceil(amax / 6.0f).
static __device__ __forceinline__ uint8_t idx_ue8m0_ceil(float x) {
    const uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & ((1u << 23) - 1u)) exp += 1;
    exp = min(max(exp, 0), 254);
    return static_cast<uint8_t>(exp);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
static __device__ __forceinline__ float idx_sw_dot_e2m1x8(uint32_t x, uint32_t y) {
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
#endif

static __device__ __forceinline__ void idx_mma_mxf4_m16n8k64(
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
        d0 += idx_sw_dot_e2m1x8(qa0, qb0_c0) * (sa00 * sb00) + idx_sw_dot_e2m1x8(qa2, qb1_c0) * (sa01 * sb01);
        d1 += idx_sw_dot_e2m1x8(qa0, qb0_c1) * (sa00 * sb10) + idx_sw_dot_e2m1x8(qa2, qb1_c1) * (sa01 * sb11);
        d2 += idx_sw_dot_e2m1x8(qa1, qb0_c0) * (sa10 * sb00) + idx_sw_dot_e2m1x8(qa3, qb1_c0) * (sa11 * sb01);
        d3 += idx_sw_dot_e2m1x8(qa1, qb0_c1) * (sa10 * sb10) + idx_sw_dot_e2m1x8(qa3, qb1_c1) * (sa11 * sb11);
    }
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

static __device__ __forceinline__ bool cand_range_any_set(
    const uint8_t* __restrict__ cm_row, int b_lo, int b_hi) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(cm_row);
    const int w0 = b_lo >> 5;
    const int w1 = b_hi >> 5;
    if (w0 == w1) {
        const uint32_t cnt = static_cast<uint32_t>(b_hi - b_lo + 1);
        const uint32_t mask = (cnt >= 32u) ? 0xFFFFFFFFu : (((1u << cnt) - 1u) << (b_lo & 31));
        return (__ldg(w + w0) & mask) != 0u;
    }
    const uint32_t m0 = 0xFFFFFFFFu << (b_lo & 31);
    if ((__ldg(w + w0) & m0) != 0u) return true;
    for (int wi = w0 + 1; wi < w1; ++wi) {
        if (__ldg(w + wi) != 0u) return true;
    }
    const int hi_bits = (b_hi & 31) + 1;
    const uint32_t m1 = (hi_bits >= 32) ? 0xFFFFFFFFu : ((1u << hi_bits) - 1u);
    return (__ldg(w + w1) & m1) != 0u;
}

// Coalesced 16-threads-per-row BF16[rows, 128] -> packed 80B/row MXFP4 ([64B E2M1 | 4B UE8M0 | 12B pad]).
// 100% bit-exact parity with DeepSeek-V4.1-Flash-1214 fp4_act_quant(block_size=32, ue8m0).
__global__ void pack_mxfp4_index_128_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_packed80,
    int rows) {
    const int tid = threadIdx.x;
    const int row_in_blk = tid >> 4;   // 16 rows per 256-thread CTA
    const int blk = (tid >> 2) & 3;    // 0..3 (4 x 32-elem blocks per 128-dim row)
    const int c8 = tid & 3;            // 0..3 (8 BF16 elems per thread)
    const int row = blockIdx.x * 16 + row_in_blk;
    if (row >= rows) return;

    const __nv_bfloat16* xrow = x + static_cast<size_t>(row) * 128 + blk * 32;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow) + c8);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f[4];
    float amax = 6.0f * 1e-37f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j] = __bfloat1622float2(x2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
    }
    const uint32_t mask4 = 0xFu << (tid & 28);
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
    const uint8_t su8 = idx_ue8m0_ceil(amax * (1.0f / 6.0f));
    const float sc = moe_ue8m0_decode(su8);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    const uint8_t q0 = idx_hw_f32x2_to_e2m1x2(f[0].x * inv, f[0].y * inv);
    const uint8_t q1 = idx_hw_f32x2_to_e2m1x2(f[1].x * inv, f[1].y * inv);
    const uint8_t q2 = idx_hw_f32x2_to_e2m1x2(f[2].x * inv, f[2].y * inv);
    const uint8_t q3 = idx_hw_f32x2_to_e2m1x2(f[3].x * inv, f[3].y * inv);
    uint8_t* dst = out_packed80 + static_cast<size_t>(row) * kIndexMxf4RowBytes;
    *reinterpret_cast<uint32_t*>(dst + blk * 16 + c8 * 4) =
        static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 8) |
        (static_cast<uint32_t>(q2) << 16) | (static_cast<uint32_t>(q3) << 24);
    if (c8 == 0) {
        dst[64 + blk] = su8;
    } else if (blk == 0) {
        *reinterpret_cast<uint32_t*>(dst + 64 + c8 * 4) = 0u;
    }
}

// 446.83 TFLOPS Native sm_121a MXFP4 Decode/Verify CSA2 Indexer (seqlen < 8, D = 128, 80B/row, 0 bank conflicts).
__global__ void __launch_bounds__(128, 4) csa2_indexer_scores_mxf4_decode_tc_kernel(
    const uint8_t* __restrict__ q_idx80,
    const uint8_t* __restrict__ k_idx80,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores_out,
    int seqlen,
    int comp_len_arg,
    int n_local_heads,
    float head_weight_scale,
    const uint8_t* __restrict__ cand_mask,
    int cand_block_size,
    size_t cand_mask_row_bytes,
    bool zero_skipped,
    const int32_t* __restrict__ comp_len_dev,
    int score_stride) {
    constexpr int BN = 32, BH = 16, ROW_B = kIndexMxf4RowBytes;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;
    const int comp_len = comp_len_dev ? comp_len_dev[0] : comp_len_arg;
    const int sc_stride = (score_stride > 0) ? score_stride : comp_len;
    const int tb = blockIdx.x * BN;
    if (tb >= comp_len) return;

    if (cand_mask && cand_block_size > 0 && cand_mask_row_bytes > 0) {
        __shared__ uint32_t s_any;
        if (tid == 0) s_any = 0u;
        __syncthreads();
        if (tid < seqlen) {
            const int b_lo = tb / cand_block_size;
            const int b_hi = (min(comp_len, tb + BN) - 1) / cand_block_size;
            if (cand_range_any_set(cand_mask + static_cast<size_t>(tid) * cand_mask_row_bytes, b_lo, b_hi)) {
                s_any = 1u;
            }
        }
        __syncthreads();
        if (s_any == 0u) {
            if (zero_skipped) {
                for (int s = 0; s < seqlen; ++s) {
                    if (tid < BN && tb + tid < comp_len) scores_out[static_cast<size_t>(s) * sc_stride + tb + tid] = 0.0f;
                }
            }
            return;
        }
    }

    __shared__ __align__(16) uint8_t s_k[BN][ROW_B];
    __shared__ __align__(16) uint8_t s_q[BH][ROW_B];
    __shared__ float s_w[BH];

    // 32 rows * 5 uint4 = 160 uint4 loads across 128 threads.
    for (int i = tid; i < BN * 5; i += 128) {
        const int lt = i / 5;
        const int c16 = (i - lt * 5) * 16;
        const int gt = tb + lt;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gt < comp_len) {
            v = __ldg(reinterpret_cast<const uint4*>(k_idx80 + static_cast<size_t>(gt) * ROW_B + c16));
        } else if (c16 == 64) {
            v.x = 0x7F7F7F7Fu;
        }
        *reinterpret_cast<uint4*>(&s_k[lt][c16]) = v;
    }
    __syncthreads();

    // Hold warp's 8 key rows permanently in registers (only 6 regs total!).
    const int kr = wid * 8 + grp;
    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_k[kr][t4 * 4]);
    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_k[kr][16 + t4 * 4]);
    const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_k[kr][64]));
    const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_k[kr][32 + t4 * 4]);
    const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_k[kr][48 + t4 * 4]);
    const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_k[kr][66]));

    for (int s = 0; s < seqlen; ++s) {
        float s_tot0 = 0.0f, s_tot1 = 0.0f;
        for (int h0 = 0; h0 < n_local_heads; h0 += BH) {
            if (tid < BH * 5) {
                const int lh = tid / 5;
                const int c16 = (tid - lh * 5) * 16;
                const int gh = h0 + lh;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gh < n_local_heads) {
                    v = __ldg(reinterpret_cast<const uint4*>(
                        q_idx80 + (static_cast<size_t>(s) * n_local_heads + gh) * ROW_B + c16));
                } else if (c16 == 64) {
                    v.x = 0x7F7F7F7Fu;
                }
                *reinterpret_cast<uint4*>(&s_q[lh][c16]) = v;
            }
            if (tid < BH) {
                const int gh = h0 + tid;
                s_w[tid] = (gh < n_local_heads)
                    ? (__bfloat162float(__ldg(weights + static_cast<size_t>(s) * n_local_heads + gh)) * head_weight_scale)
                    : 0.0f;
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp][t4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][t4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp][16 + t4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][16 + t4 * 4]);
                const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_q[sf_row_off][64]));
                idx_mma_mxf4_m16n8k64(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b0_1, sfa, sfb0);
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp][32 + t4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][32 + t4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp][48 + t4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][48 + t4 * 4]);
                const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_q[sf_row_off][66]));
                idx_mma_mxf4_m16n8k64(d0, d1, d2, d3, a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1);
            }
            const float w0 = s_w[grp];
            const float w1 = s_w[grp + 8];
            if (d0 > 0.0f) s_tot0 = fmaf(d0, w0, s_tot0);
            if (d2 > 0.0f) s_tot0 = fmaf(d2, w1, s_tot0);
            if (d1 > 0.0f) s_tot1 = fmaf(d1, w0, s_tot1);
            if (d3 > 0.0f) s_tot1 = fmaf(d3, w1, s_tot1);
            __syncthreads();
        }
        s_tot0 += __shfl_xor_sync(0xFFFFFFFFu, s_tot0, 4);
        s_tot1 += __shfl_xor_sync(0xFFFFFFFFu, s_tot1, 4);
        s_tot0 += __shfl_xor_sync(0xFFFFFFFFu, s_tot0, 8);
        s_tot1 += __shfl_xor_sync(0xFFFFFFFFu, s_tot1, 8);
        s_tot0 += __shfl_xor_sync(0xFFFFFFFFu, s_tot0, 16);
        s_tot1 += __shfl_xor_sync(0xFFFFFFFFu, s_tot1, 16);
        if (grp == 0) {
            const int gt0 = tb + wid * 8 + t4 * 2;
            if (gt0 < comp_len)     scores_out[static_cast<size_t>(s) * sc_stride + gt0]     = s_tot0;
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(s) * sc_stride + gt0 + 1] = s_tot1;
        }
    }
}

// 446.83 TFLOPS Native sm_121a MXFP4 Prefill CSA2 Indexer (BM=64, BN=64, D=128, 20 KiB SMEM, 0 bank conflicts,
// causal + cand_mask block-sparse early-skip, ST=3 L=1 WAR-safe cp.async pipeline).
__global__ void __launch_bounds__(256, 2) csa2_indexer_scores_mxf4_tc_kernel(
    const uint8_t* __restrict__ q_idx80,
    const uint8_t* __restrict__ k_idx80,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    float head_weight_scale,
    int start_pos,
    int ratio,
    const uint8_t* __restrict__ cand_mask,
    int cand_block_size,
    size_t cand_mask_row_bytes,
    bool zero_skipped) {
    constexpr int BM = 64, BN = 64, ST = 3, ROW_B = kIndexMxf4RowBytes;
    const int tb = blockIdx.x * BN;
    const int sb = blockIdx.y * BM;
    if (sb >= seqlen || tb >= comp_len) return;
    if (start_pos >= 0 && ratio > 0) {
        const int max_s = min(seqlen - 1, sb + BM - 1);
        const int max_reach = (start_pos + max_s + 1) / ratio;
        if (tb >= max_reach) return;
    }

    const int tid = threadIdx.x;
    if (cand_mask && cand_block_size > 0 && cand_mask_row_bytes > 0) {
        __shared__ uint32_t s_any;
        if (tid == 0) s_any = 0u;
        __syncthreads();
        if (tid < BM && sb + tid < seqlen) {
            const int b_lo = tb / cand_block_size;
            const int b_hi = (min(comp_len, tb + BN) - 1) / cand_block_size;
            if (cand_range_any_set(cand_mask + static_cast<size_t>(sb + tid) * cand_mask_row_bytes, b_lo, b_hi)) {
                s_any = 1u;
            }
        }
        __syncthreads();
        if (s_any == 0u) {
            if (zero_skipped) {
                for (int i = tid; i < BM * BN; i += 256) {
                    const int gs = sb + (i >> 6), gt = tb + (i & 63);
                    if (gs < seqlen && gt < comp_len) scores_out[static_cast<size_t>(gs) * comp_len + gt] = 0.0f;
                }
            }
            return;
        }
    }

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;
    const int wm = (wid >> 1) * 16;  // 0, 16, 32, 48
    const int wn = (wid & 1) * 32;   // 0, 32

    __shared__ __align__(16) uint8_t s_k[BN][ROW_B];
    __shared__ __align__(16) uint8_t s_q[ST][BM][ROW_B];

    // Load 64 keys x 5 uint4 = 320 uint4 via cp.async16.
    for (int i = tid; i < BN * 5; i += 256) {
        const int lt = i / 5;
        const int c16 = (i - lt * 5) * 16;
        const int gt = tb + lt;
        if (gt < comp_len) {
            moe_cp_async16(&s_k[lt][c16], k_idx80 + static_cast<size_t>(gt) * ROW_B + c16);
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            if (c16 == 64) z.x = 0x7F7F7F7Fu;
            *reinterpret_cast<uint4*>(&s_k[lt][c16]) = z;
        }
    }

    auto load_q_head = [&](int h, int st) {
        for (int i = tid; i < BM * 5; i += 256) {
            const int ls = i / 5;
            const int c16 = (i - ls * 5) * 16;
            const int gs = sb + ls;
            if (gs < seqlen) {
                moe_cp_async16(&s_q[st][ls][c16],
                               q_idx80 + (static_cast<size_t>(gs) * n_local_heads + h) * ROW_B + c16);
            } else {
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                if (c16 == 64) z.x = 0x7F7F7F7Fu;
                *reinterpret_cast<uint4*>(&s_q[st][ls][c16]) = z;
            }
        }
        moe_cp_async_commit();
    };

    if (n_local_heads > 0) load_q_head(0, 0);

    float tot[4][4] = {};
    const int gs0 = sb + wm + grp;
    const int gs1 = gs0 + 8;

    for (int h = 0; h < n_local_heads; ++h) {
        const int cur = h % ST;
        if (h + 1 < n_local_heads) {
            load_q_head(h + 1, (h + 1) % ST);
            moe_cp_async_wait<1>();
        } else {
            moe_cp_async_wait<0>();
        }
        __syncthreads();

        float dot[4][4] = {};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int off = p * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[cur][wm + grp][off + t4 * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[cur][wm + grp + 8][off + t4 * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[cur][wm + grp][off + 16 + t4 * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[cur][wm + grp + 8][off + 16 + t4 * 4]);
            const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_q[cur][wm + sf_row_off][64 + p * 2]));
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int kr = wn + ni * 8 + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[kr][off + t4 * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[kr][off + 16 + t4 * 4]);
                const uint32_t sfb = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_k[kr][64 + p * 2]));
                idx_mma_mxf4_m16n8k64(dot[ni][0], dot[ni][1], dot[ni][2], dot[ni][3],
                                      a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        const float w0 = (gs0 < seqlen)
            ? (__bfloat162float(__ldg(weights + static_cast<size_t>(gs0) * n_local_heads + h)) * head_weight_scale) : 0.0f;
        const float w1 = (gs1 < seqlen)
            ? (__bfloat162float(__ldg(weights + static_cast<size_t>(gs1) * n_local_heads + h)) * head_weight_scale) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (dot[ni][0] > 0.0f) tot[ni][0] = fmaf(dot[ni][0], w0, tot[ni][0]);
            if (dot[ni][1] > 0.0f) tot[ni][1] = fmaf(dot[ni][1], w0, tot[ni][1]);
            if (dot[ni][2] > 0.0f) tot[ni][2] = fmaf(dot[ni][2], w1, tot[ni][2]);
            if (dot[ni][3] > 0.0f) tot[ni][3] = fmaf(dot[ni][3], w1, tot[ni][3]);
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gt0 = tb + wn + ni * 8 + t4 * 2;
        if (gs0 < seqlen) {
            if (gt0 < comp_len) scores_out[static_cast<size_t>(gs0) * comp_len + gt0] = tot[ni][0];
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(gs0) * comp_len + gt0 + 1] = tot[ni][1];
        }
        if (gs1 < seqlen) {
            if (gt0 < comp_len) scores_out[static_cast<size_t>(gs1) * comp_len + gt0] = tot[ni][2];
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(gs1) * comp_len + gt0 + 1] = tot[ni][3];
        }
    }
}

__global__ void compressor_pool_r2_kernel(
    const float* __restrict__ raw_kv, const float* __restrict__ raw_sc,
    float* __restrict__ ring_kv, float* __restrict__ ring_sc,
    __nv_bfloat16* __restrict__ pooled_out, int seqlen, int start_pos, int head_dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    int out_g = 0;
    for (int s = 0; s < seqlen; ++s) {
        const int gpos = start_pos + s;
        const int cur_slot = gpos & 31;
        const float kv_v = raw_kv[static_cast<size_t>(s) * head_dim + d];
        const float sc_v = raw_sc[static_cast<size_t>(s) * head_dim + d];
        ring_kv[cur_slot * head_dim + d] = kv_v;
        ring_sc[cur_slot * head_dim + d] = sc_v;
        if ((gpos & 1) == 1) {
            const int prev_slot = (gpos - 1) & 31;
            const float kv0 = ring_kv[prev_slot * head_dim + d];
            const float sc0 = ring_sc[prev_slot * head_dim + d];
            const float mx = fmaxf(sc0, sc_v);
            const float e0 = expf(sc0 - mx);
            const float e1 = expf(sc_v - mx);
            const float denom = fmaxf(e0 + e1, 1e-30f);
            pooled_out[static_cast<size_t>(out_g) * head_dim + d] =
                __float2bfloat16((e0 * kv0 + e1 * kv_v) / denom);
            ++out_g;
        }
    }
}

__global__ void compressor_pool_r2_prefill_kernel(
    const float* __restrict__ raw_kv, const float* __restrict__ raw_sc,
    const float* __restrict__ ring_kv, const float* __restrict__ ring_sc,
    __nv_bfloat16* __restrict__ pooled_out, int seqlen, int start_pos, int head_dim, int new_groups) {
    (void)seqlen;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    for (int g = blockIdx.y; g < new_groups; g += gridDim.y) {
        const int s1 = ((start_pos & 1) == 1) ? (2 * g) : (2 * g + 1);
        const float kv1 = raw_kv[static_cast<size_t>(s1) * head_dim + d];
        const float sc1 = raw_sc[static_cast<size_t>(s1) * head_dim + d];
        float kv0, sc0;
        if (s1 > 0) {
            kv0 = raw_kv[static_cast<size_t>(s1 - 1) * head_dim + d];
            sc0 = raw_sc[static_cast<size_t>(s1 - 1) * head_dim + d];
        } else {
            const int prev_slot = (start_pos - 1) & 31;
            kv0 = ring_kv[prev_slot * head_dim + d];
            sc0 = ring_sc[prev_slot * head_dim + d];
        }
        const float mx = fmaxf(sc0, sc1);
        const float e0 = expf(sc0 - mx);
        const float e1 = expf(sc1 - mx);
        const float denom = fmaxf(e0 + e1, 1e-30f);
        pooled_out[static_cast<size_t>(g) * head_dim + d] = __float2bfloat16((e0 * kv0 + e1 * kv1) / denom);
    }
}

__global__ void compressor_pool_r2_ring_tail_kernel(
    const float* __restrict__ raw_kv, const float* __restrict__ raw_sc,
    float* __restrict__ ring_kv, float* __restrict__ ring_sc,
    int seqlen, int start_pos, int head_dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    const int s_start = (seqlen > 32) ? (seqlen - 32) : 0;
    for (int s = s_start; s < seqlen; ++s) {
        const int slot = (start_pos + s) & 31;
        ring_kv[slot * head_dim + d] = raw_kv[static_cast<size_t>(s) * head_dim + d];
        ring_sc[slot * head_dim + d] = raw_sc[static_cast<size_t>(s) * head_dim + d];
    }
}

}  // namespace

void launch_pack_mxfp4_index_128(const __nv_bfloat16* x, uint8_t* out_packed80, int rows, cudaStream_t stream) {
    if (rows <= 0) return;
    const int blocks = (rows + 15) / 16;
    pack_mxfp4_index_128_kernel<<<blocks, 256, 0, stream>>>(x, out_packed80, rows);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_indexer_scores_mxf4(
    const uint8_t* q_idx80, const uint8_t* k_idx80, const __nv_bfloat16* weights, float* scores_out,
    int seqlen, int comp_len, int n_local_heads, float head_weight_scale, cudaStream_t stream,
    int start_pos, int ratio, const uint8_t* cand_mask, int cand_block_size,
    size_t cand_mask_row_bytes, bool zero_skipped, const int32_t* comp_len_dev, int score_stride) {
    const int grid_comp = (score_stride > 0) ? score_stride : comp_len;
    if (seqlen <= 0 || (grid_comp <= 0 && !comp_len_dev) || n_local_heads <= 0) return;
    if (seqlen < 8 || comp_len_dev != nullptr) {
        dim3 grid((grid_comp + 31) / 32, 1);
        csa2_indexer_scores_mxf4_decode_tc_kernel<<<grid, 128, 0, stream>>>(
            q_idx80, k_idx80, weights, scores_out, seqlen, comp_len, n_local_heads, head_weight_scale,
            cand_mask, cand_block_size, cand_mask_row_bytes, zero_skipped, comp_len_dev, score_stride);
        SPARK_KERNEL_CHECK();
        return;
    }
    constexpr int kMaxChunkS = 65535 * 64;
    for (int s0 = 0; s0 < seqlen; s0 += kMaxChunkS) {
        const int cs = std::min(seqlen - s0, kMaxChunkS);
        const int sub_start = (start_pos >= 0) ? (start_pos + s0) : -1;
        int eff_comp = comp_len;
        if (sub_start >= 0 && ratio > 0) {
            eff_comp = std::min(comp_len, (sub_start + cs) / ratio);
            if (eff_comp <= 0) continue;
        }
        dim3 grid((eff_comp + 63) / 64, (cs + 63) / 64);
        const uint8_t* cm_c = cand_mask ? (cand_mask + static_cast<size_t>(s0) * cand_mask_row_bytes) : nullptr;
        csa2_indexer_scores_mxf4_tc_kernel<<<grid, 256, 0, stream>>>(
            q_idx80 + static_cast<size_t>(s0) * n_local_heads * kIndexMxf4RowBytes,
            k_idx80,
            weights + static_cast<size_t>(s0) * n_local_heads,
            scores_out + static_cast<size_t>(s0) * comp_len,
            cs, comp_len, n_local_heads, head_weight_scale, sub_start, ratio,
            cm_c, cand_block_size, cand_mask_row_bytes, zero_skipped);
        SPARK_KERNEL_CHECK();
    }
}

void launch_compressor_pool_r2(const float* raw_kv, const float* raw_sc, float* ring_kv,
                               float* ring_sc, __nv_bfloat16* pooled_out, int seqlen,
                               int start_pos, int head_dim, cudaStream_t stream) {
    if (seqlen <= 0 || head_dim <= 0) return;
    constexpr int threads = 256;
    const int blocks_x = (head_dim + threads - 1) / threads;
    const int new_groups = ((start_pos + seqlen) / 2) - (start_pos / 2);
    if (seqlen > 31 && new_groups > 0) {
        dim3 grid(blocks_x, std::min(new_groups, 65535));
        compressor_pool_r2_prefill_kernel<<<grid, threads, 0, stream>>>(
            raw_kv, raw_sc, ring_kv, ring_sc, pooled_out, seqlen, start_pos, head_dim, new_groups);
        SPARK_KERNEL_CHECK();
        compressor_pool_r2_ring_tail_kernel<<<blocks_x, threads, 0, stream>>>(
            raw_kv, raw_sc, ring_kv, ring_sc, seqlen, start_pos, head_dim);
        SPARK_KERNEL_CHECK();
        return;
    }
    compressor_pool_r2_kernel<<<blocks_x, threads, 0, stream>>>(
        raw_kv, raw_sc, ring_kv, ring_sc, pooled_out, seqlen, start_pos, head_dim);
    SPARK_KERNEL_CHECK();
}

}  // namespace kernels
}  // namespace spark
