#include "moe_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ uint32_t lm_unpack_e2m1x4_for_mma(uint16_t pk2) {
    const uint32_t p = static_cast<uint32_t>(pk2);
    return __byte_perm((p << 2) & 0x3C3Cu, (p >> 2) & 0x3C3Cu, 0x5140u);
}
#else
static __device__ __forceinline__ uint32_t lm_unpack_e2m1x4_for_mma(uint16_t pk2) {
    const uint32_t sel = static_cast<uint32_t>(pk2) & 0x7777u;
    const uint32_t mag = __byte_perm(0x3C383000u, 0x4C484440u, sel);
    const uint32_t sgn = __byte_perm(0x00008000u, 0u, (static_cast<uint32_t>(pk2) >> 3) & 0x1111u);
    return mag | sgn;
}
#endif

static __device__ __forceinline__ uint8_t lm_sw_f32_to_e2m1_nib(float v) {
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

static __device__ __forceinline__ uint8_t lm_hw_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out16;
    asm("{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "cvt.u16.u8 %0, b0;\n\t"
        "}" : "=h"(out16) : "f"(b), "f"(a));
    return static_cast<uint8_t>(out16);
#else
    return static_cast<uint8_t>(lm_sw_f32_to_e2m1_nib(a) | (lm_sw_f32_to_e2m1_nib(b) << 4));
#endif
}

static __device__ __forceinline__ void lm_mma_mxf4_m16n8k64(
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

static __device__ __forceinline__ uint64_t lm_make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ void lm_cp_async16_evict(void* smem_ptr, const void* gmem_ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem_ptr), "l"(policy));
#else
    (void)policy;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void lm_cp_async16_w_hint(
    void* dst_smem, const uint8_t* src_gmem, bool keep_in_l2, uint64_t evict_policy) {
    if ((reinterpret_cast<uintptr_t>(src_gmem) & 15u) == 0u) {
        if (keep_in_l2) moe_cp_async16(dst_smem, src_gmem);
        else lm_cp_async16_evict(dst_smem, src_gmem, evict_policy);
    } else {
        *reinterpret_cast<uint4*>(dst_smem) = moe_ld_u4_l2_hint_safe(src_gmem, keep_in_l2);
    }
}

__global__ void moe_lm_quant_x_fp8_row32_kernel(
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
    const uint8_t su8 = moe_ue8m0_ceil(amax / 448.0f);
    const float sc_f = moe_ue8m0_decode(su8);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    const uint16_t q0 = moe_f32x2_to_e4m3x2(f[0].x * inv, f[0].y * inv);
    const uint16_t q1 = moe_f32x2_to_e4m3x2(f[1].x * inv, f[1].y * inv);
    const uint16_t q2 = moe_f32x2_to_e4m3x2(f[2].x * inv, f[2].y * inv);
    const uint16_t q3 = moe_f32x2_to_e4m3x2(f[3].x * inv, f[3].y * inv);
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * K + (kb << 5) + c8 * 8) =
        make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                   static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
    if (c8 == 0) out_sc[static_cast<size_t>(m) * k_blocks + kb] = su8;
}

__global__ void moe_lm_quant_x_fp4_row32_kernel(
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
    const uint8_t su8 = moe_ue8m0_ceil(amax * (1.0f / 7.0f));
    const float sc_f = moe_ue8m0_decode(su8);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    const uint8_t b0 = lm_hw_f32x2_to_e2m1x2(f[0].x * inv, f[0].y * inv);
    const uint8_t b1 = lm_hw_f32x2_to_e2m1x2(f[1].x * inv, f[1].y * inv);
    const uint8_t b2 = lm_hw_f32x2_to_e2m1x2(f[2].x * inv, f[2].y * inv);
    const uint8_t b3 = lm_hw_f32x2_to_e2m1x2(f[3].x * inv, f[3].y * inv);
    *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(m) * (K >> 1) + (kb << 4) + c8 * 4) =
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
        (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
    if (c8 == 0) out_sc[static_cast<size_t>(m) * k_blocks + kb] = su8;
}

__global__ void moe_flush_and_zero_y_strip_kernel(
    float* __restrict__ y_acc,
    float* __restrict__ y_strip,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int N,
    int col0,
    int strip_cols,
    bool zero_next) {
    pdl_wait_producer();
    const size_t total_v4 = (static_cast<size_t>(M) * strip_cols) >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_v4) {
        const int strip_v4 = strip_cols >> 2;
        const int m = static_cast<int>(idx / strip_v4);
        const int c4 = static_cast<int>(idx % strip_v4) * 4;
        const float4 sv = reinterpret_cast<const float4*>(y_strip)[idx];
        if (zero_next) {
            reinterpret_cast<float4*>(y_strip)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        const int gc = col0 + c4;
        const bool aligned_v4 = (gc + 3 < N && ((reinterpret_cast<uintptr_t>(y_acc) & 15u) == 0u) && ((N & 3) == 0));
        if (out_bf16 != nullptr) {
            if (aligned_v4 && ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u)) {
                const float4 dv = *reinterpret_cast<const float4*>(&y_acc[static_cast<size_t>(m) * N + gc]);
                __nv_bfloat162 b0 = __floats2bfloat162_rn(dv.x + sv.x, dv.y + sv.y);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(dv.z + sv.z, dv.w + sv.w);
                uint32_t w0, w1;
                memcpy(&w0, &b0, sizeof(w0));
                memcpy(&w1, &b1, sizeof(w1));
                *reinterpret_cast<uint2*>(&out_bf16[static_cast<size_t>(m) * N + gc]) = make_uint2(w0, w1);
            } else {
                const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (gc + j < N) {
                        const size_t o = static_cast<size_t>(m) * N + gc + j;
                        out_bf16[o] = __float2bfloat16(y_acc[o] + vals[j]);
                    }
                }
            }
        } else if (aligned_v4) {
            float4* dp = reinterpret_cast<float4*>(&y_acc[static_cast<size_t>(m) * N + gc]);
            float4 dv = *dp;
            dv.x += sv.x; dv.y += sv.y; dv.z += sv.z; dv.w += sv.w;
            *dp = dv;
        } else {
            const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (gc + j < N) y_acc[static_cast<size_t>(m) * N + gc + j] += vals[j];
            }
        }
    }
    pdl_trigger_next();
}

template <bool FP4_ACT>
static __device__ __forceinline__ void lm_w13_epilogue_128x128(
    const float g_acc[2][4][4],
    const float u_acc[2][4][4],
    const float* __restrict__ s_rw,
    uint8_t* __restrict__ dyn_smem,
    uint8_t* __restrict__ out_x2,
    uint8_t* __restrict__ out_x2s,
    int m_start,
    int m_cnt,
    int n_blk,
    int N,
    int tid,
    int wm,
    int wn,
    int grp,
    int t4,
    float swiglu_limit) {
    auto s_act = reinterpret_cast<float (*)[132]>(dyn_smem);
    const int n_blocks = N >> 5;
    const int n_half = N >> 1;
    const int qr = tid >> 4;
    const int q_blk = (tid >> 2) & 3;
    const int q_c8 = (tid & 3) * 8;
    auto sw = [swiglu_limit](float g, float u, float r) -> float {
        if (swiglu_limit > 0.0f) {
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
            g = fminf(g, swiglu_limit);
        }
        return (g / (1.0f + expf(-g))) * u * r;
    };
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r_base = pass * 32;
        if (r_base >= m_cnt) break;
        if (wm == r_base) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int lr0 = mi * 16 + grp, lr1 = lr0 + 8;
                const float rw0 = (r_base + lr0 < m_cnt) ? s_rw[r_base + lr0] : 0.0f;
                const float rw1 = (r_base + lr1 < m_cnt) ? s_rw[r_base + lr1] : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int ln0 = wn + ni * 8 + t4 * 2;
                    s_act[lr0][ln0]     = sw(g_acc[mi][ni][0], u_acc[mi][ni][0], rw0);
                    s_act[lr0][ln0 + 1] = sw(g_acc[mi][ni][1], u_acc[mi][ni][1], rw0);
                    s_act[lr1][ln0]     = sw(g_acc[mi][ni][2], u_acc[mi][ni][2], rw1);
                    s_act[lr1][ln0 + 1] = sw(g_acc[mi][ni][3], u_acc[mi][ni][3], rw1);
                }
            }
        }
        __syncthreads();
        const int lm = r_base + qr;
        const int gn_b0 = n_blk + q_blk * 32;
        if (lm < m_cnt && gn_b0 < N) {
            const float* sp = &s_act[qr][q_blk * 32 + q_c8];
            float v[8], amax = 1e-12f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = sp[j]; amax = fmaxf(amax, fabsf(v[j])); }
            const uint32_t m4 = 0xFu << (tid & 28);
            amax = fmaxf(amax, __shfl_xor_sync(m4, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(m4, amax, 2));
            const uint8_t su8 = moe_ue8m0_ceil(FP4_ACT ? (amax * (1.0f / 7.0f)) : (amax / 448.0f));
            const float sc_f = moe_ue8m0_decode(su8);
            const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            const size_t gm = static_cast<size_t>(m_start + lm);
            if constexpr (FP4_ACT) {
                const uint8_t b0 = lm_hw_f32x2_to_e2m1x2(v[0] * inv, v[1] * inv);
                const uint8_t b1 = lm_hw_f32x2_to_e2m1x2(v[2] * inv, v[3] * inv);
                const uint8_t b2 = lm_hw_f32x2_to_e2m1x2(v[4] * inv, v[5] * inv);
                const uint8_t b3 = lm_hw_f32x2_to_e2m1x2(v[6] * inv, v[7] * inv);
                const uint32_t pq = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) |
                                    (static_cast<uint32_t>(b2) << 16) | (static_cast<uint32_t>(b3) << 24);
                uint32_t* dq = reinterpret_cast<uint32_t*>(out_x2 + gm * n_half + ((gn_b0 + q_c8) >> 1));
                asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(dq), "r"(pq));
            } else {
                const uint16_t q0 = moe_f32x2_to_e4m3x2(v[0] * inv, v[1] * inv);
                const uint16_t q1 = moe_f32x2_to_e4m3x2(v[2] * inv, v[3] * inv);
                const uint16_t q2 = moe_f32x2_to_e4m3x2(v[4] * inv, v[5] * inv);
                const uint16_t q3 = moe_f32x2_to_e4m3x2(v[6] * inv, v[7] * inv);
                const uint2 pq = make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                                            static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
                uint2* dq = reinterpret_cast<uint2*>(out_x2 + gm * N + gn_b0 + q_c8);
                asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(dq), "r"(pq.x), "r"(pq.y));
            }
            if (q_c8 == 0) out_x2s[gm * n_blocks + (gn_b0 >> 5)] = su8;
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ void lm_w2_strip_epilogue_128x128(
    const float acc[2][4][4],
    const int32_t* __restrict__ s_tok,
    uint8_t* __restrict__ dyn_smem,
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
    auto s_y = reinterpret_cast<float (*)[132]>(dyn_smem);
    const int s_row = tid >> 6;          // 0..7 (8 rows per vector pass)
    const int s_col2 = (tid & 63) * 2;   // 0..126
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

// 512-thread 128x128 3-stage cp.async + ldmatrix MoE w13 (FP8xFP4 lossless or FP4xFP4 opt-in).
template <bool FP4_ACT>
__global__ void __launch_bounds__(512, 1) mxfp4_lm_w13_128x128_512t_kernel(
    const uint8_t* __restrict__ x_act,
    const uint8_t* __restrict__ x_sc,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    uint8_t* __restrict__ out_x2,
    uint8_t* __restrict__ out_x2s,
    int N,
    int K,
    float swiglu_limit) {
    constexpr int BM = 128, BN = 128, SA_ST = 3;
    constexpr int SA_STR = FP4_ACT ? 48 : 80;
    constexpr int SB_STR = 48;
    const int tile_idx = blockIdx.y, n_blk = blockIdx.x * BN;
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles || n_blk >= N) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int wm = (wid >> 2) * 32, wn = (wid & 3) * 32;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;
    const int le = tile_e[tile_idx], m_start = tile_m0[tile_idx];
    const int raw_mc = tile_mc[tile_idx];
    const int m_cnt = raw_mc & kTileCountMask;
    const bool keep_w_l2 = (raw_mc & kTileKeepWInL2Flag) != 0;
    const uint64_t evict_policy = lm_make_evict_first_policy();
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w1p = static_cast<const uint8_t*>(ed.w1_data);
    const uint8_t* w1s = static_cast<const uint8_t*>(ed.w1_scale);
    const uint8_t* w3p = static_cast<const uint8_t*>(ed.w3_data);
    const uint8_t* w3s = static_cast<const uint8_t*>(ed.w3_scale);
    const int k_blocks = K >> 5, num_pairs = k_blocks >> 1, k_half = K >> 1;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint8_t (*)[BM][SA_STR]>(dyn_smem);
    auto s_b1 = reinterpret_cast<uint8_t (*)[BN][SB_STR]>(dyn_smem + SA_ST * BM * SA_STR);
    auto s_b3 = reinterpret_cast<uint8_t (*)[BN][SB_STR]>(dyn_smem + SA_ST * (BM * SA_STR + BN * SB_STR));
    auto s_asc = reinterpret_cast<uint8_t (*)[2][BM]>(dyn_smem + SA_ST * (BM * SA_STR + 2 * BN * SB_STR));
    auto s_bsc1 = reinterpret_cast<uint8_t (*)[2][BN]>(dyn_smem + SA_ST * (BM * SA_STR + 2 * BN * SB_STR + 2 * BM));
    auto s_bsc3 = reinterpret_cast<uint8_t (*)[2][BN]>(dyn_smem + SA_ST * (BM * SA_STR + 2 * BN * SB_STR + 2 * BM + 2 * BN));

    __shared__ int32_t s_tok[BM];
    __shared__ float s_rw[BM];
    if (tid < BM) {
        s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
        s_rw[tid] = (tid < m_cnt) ? sorted_w[m_start + tid] : 0.0f;
    }
    __syncthreads();

    const int ar = tid >> 2, ac = (tid & 3) * 16;
    const int br = tid >> 1, bc16 = (tid & 1) * 16;
    auto load_stage = [&](int pair_idx, int st) __attribute__((always_inline)) {
        const int ki = pair_idx << 1, kb_off = pair_idx << 5;
        if constexpr (FP4_ACT) {
            if (tid < 256) {
                const int tok = (br < m_cnt) ? s_tok[br] : -1;
                if (tok >= 0) moe_cp_async16(&s_a[st][br][bc16], x_act + static_cast<size_t>(tok) * k_half + kb_off + bc16);
                else *reinterpret_cast<uint4*>(&s_a[st][br][bc16]) = make_uint4(0u, 0u, 0u, 0u);
                if (bc16 == 0) {
                    s_asc[st][0][br] = (tok >= 0) ? __ldg(x_sc + static_cast<size_t>(tok) * k_blocks + ki) : 127u;
                    s_asc[st][1][br] = (tok >= 0) ? __ldg(x_sc + static_cast<size_t>(tok) * k_blocks + ki + 1) : 127u;
                }
            }
        } else {
            const int k0 = ki << 5;
            const int tok = (ar < m_cnt) ? s_tok[ar] : -1;
            if (tok >= 0) moe_cp_async16(&s_a[st][ar][ac], x_act + static_cast<size_t>(tok) * K + k0 + ac);
            else *reinterpret_cast<uint4*>(&s_a[st][ar][ac]) = make_uint4(0u, 0u, 0u, 0u);
            if (ac == 0) s_asc[st][0][ar] = (tok >= 0) ? __ldg(x_sc + static_cast<size_t>(tok) * k_blocks + ki) : 127u;
            else if (ac == 16) s_asc[st][1][ar] = (tok >= 0) ? __ldg(x_sc + static_cast<size_t>(tok) * k_blocks + ki + 1) : 127u;
        }
        if (tid < 256) {
            const int gn = n_blk + br;
            if (gn < N) {
                lm_cp_async16_w_hint(&s_b1[st][br][bc16], w1p + static_cast<size_t>(gn) * k_half + kb_off + bc16, keep_w_l2, evict_policy);
                lm_cp_async16_w_hint(&s_b3[st][br][bc16], w3p + static_cast<size_t>(gn) * k_half + kb_off + bc16, keep_w_l2, evict_policy);
            } else {
                *reinterpret_cast<uint4*>(&s_b1[st][br][bc16]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_b3[st][br][bc16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const int sr = (tid - 256) >> 1, ks = tid & 1, gn = n_blk + sr;
            s_bsc1[st][ks][sr] = (gn < N) ? __ldg(w1s + static_cast<size_t>(gn) * k_blocks + ki + ks) : 255u;
            s_bsc3[st][ks][sr] = (gn < N) ? __ldg(w3s + static_cast<size_t>(gn) * k_blocks + ki + ks) : 255u;
        }
        moe_cp_async_commit();
    };

    if (num_pairs > 0) load_stage(0, 0);

    float g_acc[2][4][4] = {}, u_acc[2][4][4] = {};
    for (int pi = 0; pi < num_pairs; ++pi) {
        const int cur = pi % SA_ST;
        if (pi + 1 < num_pairs) { load_stage(pi + 1, (pi + 1) % SA_ST); moe_cp_async_wait<1>(); }
        else moe_cp_async_wait<0>();
        __syncthreads();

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
                uint32_t b1_0, b1_1, b3_0, b3_1;
                moe_ldmatrix_x2(b1_0, b1_1, &s_b1[cur][n_tile + (lane & 7)][((lane >> 3) & 1) * 16]);
                moe_ldmatrix_x2(b3_0, b3_1, &s_b3[cur][n_tile + (lane & 7)][((lane >> 3) & 1) * 16]);
                uint32_t s10 = s_bsc1[cur][0][col_n], s11 = s_bsc1[cur][1][col_n];
                uint32_t s30 = s_bsc3[cur][0][col_n], s31 = s_bsc3[cur][1][col_n];
                if (s10 == 255u) { b1_0 = 0u; s10 = 127u; }
                if (s11 == 255u) { b1_1 = 0u; s11 = 127u; }
                if (s30 == 255u) { b3_0 = 0u; s30 = 127u; }
                if (s31 == 255u) { b3_1 = 0u; s31 = 127u; }
                const uint32_t sfb1 = s10 | (s11 << 8), sfb3 = s30 | (s31 << 8);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16 < m_cnt) {
                        lm_mma_mxf4_m16n8k64(g_acc[mi][ni][0], g_acc[mi][ni][1], g_acc[mi][ni][2], g_acc[mi][ni][3],
                                             a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b1_0, b1_1, sfa[mi], sfb1);
                        lm_mma_mxf4_m16n8k64(u_acc[mi][ni][0], u_acc[mi][ni][1], u_acc[mi][ni][2], u_acc[mi][ni][3],
                                             a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b3_0, b3_1, sfa[mi], sfb3);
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
                    const uint32_t raw_s1 = s_bsc1[cur][ks][col_n];
                    const uint32_t raw_s3 = s_bsc3[cur][ks][col_n];
                    const bool z1 = (raw_s1 == 255u), z3 = (raw_s3 == 255u);
                    const uint16_t pk1_lo = z1 ? 0u : *reinterpret_cast<const uint16_t*>(&s_b1[cur][col_n][ko_b + t4 * 2]);
                    const uint16_t pk1_hi = z1 ? 0u : *reinterpret_cast<const uint16_t*>(&s_b1[cur][col_n][ko_b + 8 + t4 * 2]);
                    const uint16_t pk3_lo = z3 ? 0u : *reinterpret_cast<const uint16_t*>(&s_b3[cur][col_n][ko_b + t4 * 2]);
                    const uint16_t pk3_hi = z3 ? 0u : *reinterpret_cast<const uint16_t*>(&s_b3[cur][col_n][ko_b + 8 + t4 * 2]);
                    const uint32_t b1_0 = z1 ? 0u : lm_unpack_e2m1x4_for_mma(pk1_lo);
                    const uint32_t b1_1 = z1 ? 0u : lm_unpack_e2m1x4_for_mma(pk1_hi);
                    const uint32_t b3_0 = z3 ? 0u : lm_unpack_e2m1x4_for_mma(pk3_lo);
                    const uint32_t b3_1 = z3 ? 0u : lm_unpack_e2m1x4_for_mma(pk3_hi);
                    const uint32_t sfb1 = z1 ? 127u : raw_s1, sfb3 = z3 ? 127u : raw_s3;
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        if (wm + mi * 16 < m_cnt) {
                            moe_mma_mxf8f4_m16n8k32(g_acc[mi][ni][0], g_acc[mi][ni][1], g_acc[mi][ni][2], g_acc[mi][ni][3],
                                                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b1_0, b1_1, sfa[mi], sfb1);
                            moe_mma_mxf8f4_m16n8k32(u_acc[mi][ni][0], u_acc[mi][ni][1], u_acc[mi][ni][2], u_acc[mi][ni][3],
                                                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b3_0, b3_1, sfa[mi], sfb3);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    lm_w13_epilogue_128x128<FP4_ACT>(g_acc, u_acc, s_rw, dyn_smem, out_x2, out_x2s,
                                     m_start, m_cnt, n_blk, N, tid, wm, wn, grp, t4, swiglu_limit);
    pdl_trigger_next();
}

// 512-thread 128x128 3-stage cp.async + ldmatrix L2-locked strip MoE w2 (FP8xFP4 lossless or FP4xFP4 opt-in).
template <bool FP4_ACT>
__global__ void __launch_bounds__(512, 1) mxfp4_lm_w2_128x128_512t_strip_kernel(
    const uint8_t* __restrict__ x2_act,
    const uint8_t* __restrict__ x2_sc,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ y_strip,
    int n_col_base,
    int strip_cols,
    int N,
    int K) {
    constexpr int BM = 128, BN = 128, SA_ST = 3;
    constexpr int SA_STR = FP4_ACT ? 48 : 80;
    constexpr int SB_STR = 48;
    const int tile_idx = blockIdx.y;
    const int local_n_blk = blockIdx.x * BN;
    const int n_blk = n_col_base + local_n_blk;
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles || n_blk >= N || local_n_blk >= strip_cols) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int wm = (wid >> 2) * 32, wn = (wid & 3) * 32;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;
    const int le = tile_e[tile_idx], m_start = tile_m0[tile_idx];
    const int raw_mc = tile_mc[tile_idx];
    const int m_cnt = raw_mc & kTileCountMask;
    const bool keep_w_l2 = (raw_mc & kTileKeepWInL2Flag) != 0;
    const uint64_t evict_policy = lm_make_evict_first_policy();
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w2p = static_cast<const uint8_t*>(ed.w2_data);
    const uint8_t* w2s = static_cast<const uint8_t*>(ed.w2_scale);
    const int k_blocks = K >> 5, num_pairs = k_blocks >> 1, k_half = K >> 1;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    auto s_a = reinterpret_cast<uint8_t (*)[BM][SA_STR]>(dyn_smem);
    auto s_b2 = reinterpret_cast<uint8_t (*)[BN][SB_STR]>(dyn_smem + SA_ST * BM * SA_STR);
    auto s_asc = reinterpret_cast<uint8_t (*)[2][BM]>(dyn_smem + SA_ST * (BM * SA_STR + BN * SB_STR));
    auto s_bsc2 = reinterpret_cast<uint8_t (*)[2][BN]>(dyn_smem + SA_ST * (BM * SA_STR + BN * SB_STR + 2 * BM));

    __shared__ int32_t s_tok[BM];
    if (tid < BM) s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
    __syncthreads();

    const int ar = tid >> 2, ac = (tid & 3) * 16;
    const int br = tid >> 1, bc16 = (tid & 1) * 16;
    auto load_stage = [&](int pair_idx, int st) __attribute__((always_inline)) {
        const int ki = pair_idx << 1, kb_off = pair_idx << 5;
        if constexpr (FP4_ACT) {
            if (tid < 256) {
                const bool vr = (br < m_cnt);
                const size_t gm = static_cast<size_t>(m_start + br);
                if (vr) moe_cp_async16(&s_a[st][br][bc16], x2_act + gm * k_half + kb_off + bc16);
                else *reinterpret_cast<uint4*>(&s_a[st][br][bc16]) = make_uint4(0u, 0u, 0u, 0u);
                if (bc16 == 0) {
                    s_asc[st][0][br] = vr ? __ldg(x2_sc + gm * k_blocks + ki) : 127u;
                    s_asc[st][1][br] = vr ? __ldg(x2_sc + gm * k_blocks + ki + 1) : 127u;
                }
            }
        } else {
            const int k0 = ki << 5;
            const bool vr = (ar < m_cnt);
            const size_t gm = static_cast<size_t>(m_start + ar);
            if (vr) moe_cp_async16(&s_a[st][ar][ac], x2_act + gm * K + k0 + ac);
            else *reinterpret_cast<uint4*>(&s_a[st][ar][ac]) = make_uint4(0u, 0u, 0u, 0u);
            if (ac == 0) s_asc[st][0][ar] = vr ? __ldg(x2_sc + gm * k_blocks + ki) : 127u;
            else if (ac == 16) s_asc[st][1][ar] = vr ? __ldg(x2_sc + gm * k_blocks + ki + 1) : 127u;
        }
        if (tid < 256) {
            const int gn = n_blk + br;
            if (gn < N) lm_cp_async16_w_hint(&s_b2[st][br][bc16], w2p + static_cast<size_t>(gn) * k_half + kb_off + bc16, keep_w_l2, evict_policy);
            else *reinterpret_cast<uint4*>(&s_b2[st][br][bc16]) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const int sr = (tid - 256) >> 1, ks = tid & 1, gn = n_blk + sr;
            s_bsc2[st][ks][sr] = (gn < N) ? __ldg(w2s + static_cast<size_t>(gn) * k_blocks + ki + ks) : 255u;
        }
        moe_cp_async_commit();
    };

    if (num_pairs > 0) load_stage(0, 0);

    float acc[2][4][4] = {};
    for (int pi = 0; pi < num_pairs; ++pi) {
        const int cur = pi % SA_ST;
        if (pi + 1 < num_pairs) { load_stage(pi + 1, (pi + 1) % SA_ST); moe_cp_async_wait<1>(); }
        else moe_cp_async_wait<0>();
        __syncthreads();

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
                moe_ldmatrix_x2(b0, b1, &s_b2[cur][n_tile + (lane & 7)][((lane >> 3) & 1) * 16]);
                uint32_t s0 = s_bsc2[cur][0][col_n], s1 = s_bsc2[cur][1][col_n];
                if (s0 == 255u) { b0 = 0u; s0 = 127u; }
                if (s1 == 255u) { b1 = 0u; s1 = 127u; }
                const uint32_t sfb = s0 | (s1 << 8);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16 < m_cnt) {
                        lm_mma_mxf4_m16n8k64(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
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
                    const uint32_t raw_s2 = s_bsc2[cur][ks][col_n];
                    const bool z2 = (raw_s2 == 255u);
                    const uint16_t pk2_lo = z2 ? 0u : *reinterpret_cast<const uint16_t*>(&s_b2[cur][col_n][ko_b + t4 * 2]);
                    const uint16_t pk2_hi = z2 ? 0u : *reinterpret_cast<const uint16_t*>(&s_b2[cur][col_n][ko_b + 8 + t4 * 2]);
                    const uint32_t b0 = z2 ? 0u : lm_unpack_e2m1x4_for_mma(pk2_lo);
                    const uint32_t b1 = z2 ? 0u : lm_unpack_e2m1x4_for_mma(pk2_hi);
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
    __syncthreads();
    lm_w2_strip_epilogue_128x128(acc, s_tok, dyn_smem, y_strip, m_cnt, local_n_blk,
                                 strip_cols, n_blk, N, tid, wm, wn, grp, t4);
    pdl_trigger_next();
}

template <bool FP4_ACT>
static bool ensure_lm_smem_attrs() {
    constexpr int SA_STR = FP4_ACT ? 48 : 80;
    constexpr int kSmemW13 = 3 * (128 * SA_STR + 2 * 128 * 48 + 2 * 128 + 4 * 128);
    constexpr int kSmemW2  = 3 * (128 * SA_STR + 128 * 48 + 2 * 128 + 2 * 128);
    static bool ok = []() {
        cudaError_t e1 = cudaFuncSetAttribute(
            mxfp4_lm_w13_128x128_512t_kernel<FP4_ACT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemW13);
        cudaError_t e2 = cudaFuncSetAttribute(
            mxfp4_lm_w2_128x128_512t_strip_kernel<FP4_ACT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemW2);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }();
    return ok;
}

}  // namespace

namespace detail {

void set_moe_persisting_l2_window(cudaStream_t stream, void* base_ptr, size_t num_bytes) {
    // Keep GB10's full 24 MiB L2 cache unpartitioned across Decode, CSA2, mHC, and MoE:
    // `y_strip` [M, strip_cols] (<= 16 MiB) is dense-contiguous and naturally hashes across 100% of L2 sets
    // while `x2_act` and `w2` stream via `cp.async.cg` / `ld.global.cs` without carving out `cudaLimitPersistingL2CacheSize`.
    (void)stream;
    (void)base_ptr;
    (void)num_bytes;
}

void launch_moe_flush_and_zero_y_strip(
    float* y_acc_f32,
    float* y_strip,
    int M,
    int N,
    int col0,
    int strip_cols,
    bool zero_next,
    cudaStream_t stream,
    __nv_bfloat16* out_bf16) {
    const size_t total_v4 = (static_cast<size_t>(M) * strip_cols) >> 2;
    if (total_v4 == 0) return;
    const int blks = static_cast<int>((total_v4 + 255) / 256);
    launch_pdl(moe_flush_and_zero_y_strip_kernel, dim3(blks), dim3(256), 0, stream,
               y_acc_f32, y_strip, out_bf16, M, N, col0, strip_cols, zero_next);
}

bool try_launch_moe_large_m_mxfp4_tc(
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
    const uint8_t* prequant_x_sc,
    int n_total_experts,
    __nv_bfloat16* out_bf16) {
    const int eff_total_exp = std::max(n_local_experts, n_total_experts);
    const int avg_slots = (n_slots + eff_total_exp - 1) / eff_total_exp;
    if (M < 512 || avg_slots < 60 || (hidden_size % 128) != 0 || (inter_dim % 128) != 0) return false;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / 128);
    if (max_tiles > 65535 || !ensure_lm_smem_attrs<false>()) return false;

    auto& sc = moe_group_scratch(stream);
    sc.ensure_tc_prefill(n_local_experts, n_slots, max_tiles, stream);
    launch_moe_tc_bucket_and_scatter(
        128, topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots, sc, stream);

    const uint8_t* x_fp8_use = prequant_x_fp8;
    const uint8_t* x_sc_use = prequant_x_sc;
    if (!x_fp8_use || !x_sc_use) {
        sc.ensure_tc_x(static_cast<size_t>(M) * hidden_size, stream);
        const int qblks = static_cast<int>(((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64);
        moe_lm_quant_x_fp8_row32_kernel<<<qblks, 256, 0, stream>>>(
            x, sc.d_tc_x_fp8, sc.d_tc_x_sc, M, hidden_size);
        SPARK_KERNEL_CHECK();
        x_fp8_use = sc.d_tc_x_fp8;
        x_sc_use = sc.d_tc_x_sc;
    }

    constexpr int kSmemW13 = 3 * (128 * 80 + 2 * 128 * 48 + 2 * 128 + 4 * 128);
    constexpr int kSmemW2  = 3 * (128 * 80 + 128 * 48 + 2 * 128 + 2 * 128);
    launch_pdl(mxfp4_lm_w13_128x128_512t_kernel<false>, dim3(inter_dim / 128, max_tiles), dim3(512), kSmemW13, stream,
               x_fp8_use, x_sc_use, local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0, sc.d_tc_tile_mc,
               sc.d_tc_sorted_tok, sc.d_tc_sorted_w, x2_fp8_buf, x2_sc_buf,
               inter_dim, hidden_size, swiglu_limit);

    const int n_tiles_w2 = hidden_size / 128;
    const int l2_tiles = static_cast<int>((20ULL * 1024 * 1024) /
                                          (static_cast<size_t>(M) * 128 * sizeof(float)));
    const int strip_tiles = std::clamp(l2_tiles, 1, n_tiles_w2);
    const int strip_cols = strip_tiles * 128;
    const size_t strip_floats = static_cast<size_t>(M) * strip_cols;
    float* y_strip = sc.ensure_tc_y_strip(strip_floats, stream);
    set_moe_persisting_l2_window(stream, y_strip, strip_floats * sizeof(float));
    SPARK_CUDA_CHECK(cudaMemsetAsync(y_strip, 0, strip_floats * sizeof(float), stream));
    for (int c0 = 0; c0 < hidden_size; c0 += strip_cols) {
        const int cur_cols = std::min(strip_cols, hidden_size - c0);
        const int cur_tiles = (cur_cols + 127) / 128;
        if (!try_launch_moe_ws_w2_k768_strip(
                false, x2_fp8_buf, x2_sc_buf, local_experts, sc.d_tc_counts, sc.d_tc_offsets,
                sc.d_tc_sorted_tok, y_strip, n_local_experts, cur_tiles, c0, strip_cols,
                hidden_size, inter_dim, stream)) {
            launch_pdl(mxfp4_lm_w2_128x128_512t_strip_kernel<false>, dim3(cur_tiles, max_tiles), dim3(512), kSmemW2, stream,
                       x2_fp8_buf, x2_sc_buf, local_experts, sc.d_tc_num_tiles,
                       sc.d_tc_tile_e, sc.d_tc_tile_m0, sc.d_tc_tile_mc,
                       sc.d_tc_sorted_tok, y_strip, c0, strip_cols, hidden_size, inter_dim);
        }
        launch_moe_flush_and_zero_y_strip(y_acc_f32, y_strip, M, hidden_size, c0, strip_cols,
                                          (c0 + strip_cols < hidden_size), stream, out_bf16);
    }
    set_moe_persisting_l2_window(stream, nullptr, 0);
    return true;
}

bool try_launch_moe_large_m_mxf4_tc(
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
    int n_slots,
    cudaStream_t stream,
    int n_total_experts,
    __nv_bfloat16* out_bf16,
    const uint8_t* prequant_x_fp4,
    const uint8_t* prequant_x_fp4_sc) {
    const int eff_total_exp = std::max(n_local_experts, n_total_experts);
    const int avg_slots = (n_slots + eff_total_exp - 1) / eff_total_exp;
    if (M < 512 || avg_slots < 60 || (hidden_size % 128) != 0 || (inter_dim % 128) != 0) return false;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / 128);
    if (max_tiles > 65535 || !ensure_lm_smem_attrs<true>()) return false;

    auto& sc = moe_group_scratch(stream);
    sc.ensure_tc_prefill(n_local_experts, n_slots, max_tiles, stream);
    launch_moe_tc_bucket_and_scatter(
        128, topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots, sc, stream);

    const uint8_t* x_fp4_use = prequant_x_fp4;
    const uint8_t* x_sc_use = prequant_x_fp4_sc;
    if (!x_fp4_use || !x_sc_use) {
        sc.ensure_tc_x(static_cast<size_t>(M) * hidden_size, stream);
        const int qblks = static_cast<int>(((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64);
        moe_lm_quant_x_fp4_row32_kernel<<<qblks, 256, 0, stream>>>(
            x, sc.d_tc_x_fp8, sc.d_tc_x_sc, M, hidden_size);
        SPARK_KERNEL_CHECK();
        x_fp4_use = sc.d_tc_x_fp8;
        x_sc_use = sc.d_tc_x_sc;
    }

    constexpr int kSmemW13 = 3 * (128 * 48 + 2 * 128 * 48 + 2 * 128 + 4 * 128);
    constexpr int kSmemW2  = 3 * (128 * 48 + 128 * 48 + 2 * 128 + 2 * 128);
    launch_pdl(mxfp4_lm_w13_128x128_512t_kernel<true>, dim3(inter_dim / 128, max_tiles), dim3(512), kSmemW13, stream,
               x_fp4_use, x_sc_use, local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0, sc.d_tc_tile_mc,
               sc.d_tc_sorted_tok, sc.d_tc_sorted_w, x2_fp4_buf, x2_sc_buf,
               inter_dim, hidden_size, swiglu_limit);

    const int n_tiles_w2 = hidden_size / 128;
    const int l2_tiles = static_cast<int>((20ULL * 1024 * 1024) /
                                          (static_cast<size_t>(M) * 128 * sizeof(float)));
    const int strip_tiles = std::clamp(l2_tiles, 1, n_tiles_w2);
    const int strip_cols = strip_tiles * 128;
    const size_t strip_floats = static_cast<size_t>(M) * strip_cols;
    float* y_strip = sc.ensure_tc_y_strip(strip_floats, stream);
    set_moe_persisting_l2_window(stream, y_strip, strip_floats * sizeof(float));
    SPARK_CUDA_CHECK(cudaMemsetAsync(y_strip, 0, strip_floats * sizeof(float), stream));
    for (int c0 = 0; c0 < hidden_size; c0 += strip_cols) {
        const int cur_cols = std::min(strip_cols, hidden_size - c0);
        const int cur_tiles = (cur_cols + 127) / 128;
        if (!try_launch_moe_ws_w2_k768_strip(
                true, x2_fp4_buf, x2_sc_buf, local_experts, sc.d_tc_counts, sc.d_tc_offsets,
                sc.d_tc_sorted_tok, y_strip, n_local_experts, cur_tiles, c0, strip_cols,
                hidden_size, inter_dim, stream)) {
            launch_pdl(mxfp4_lm_w2_128x128_512t_strip_kernel<true>, dim3(cur_tiles, max_tiles), dim3(512), kSmemW2, stream,
                       x2_fp4_buf, x2_sc_buf, local_experts, sc.d_tc_num_tiles,
                       sc.d_tc_tile_e, sc.d_tc_tile_m0, sc.d_tc_tile_mc,
                       sc.d_tc_sorted_tok, y_strip, c0, strip_cols, hidden_size, inter_dim);
        }
        launch_moe_flush_and_zero_y_strip(y_acc_f32, y_strip, M, hidden_size, c0, strip_cols,
                                          (c0 + strip_cols < hidden_size), stream, out_bf16);
    }
    set_moe_persisting_l2_window(stream, nullptr, 0);
    return true;
}

}  // namespace detail
}  // namespace kernels
}  // namespace spark
