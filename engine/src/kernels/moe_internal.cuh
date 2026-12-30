#pragma once

#include "device_primitives.cuh"
#include "spark/kernels.cuh"
#include "spark/exl3_codebook.cuh"
#include "spark/memory.hpp"
#include "spark/pdl.cuh"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace spark {
namespace kernels {

namespace detail {

// Thin aliases onto shared device_primitives.cuh (preserves existing MoE kernel call sites).
static __device__ __forceinline__ float moe_ue8m0_decode(uint8_t u) { return ue8m0_decode(u); }
static __device__ __forceinline__ float moe_warp_sum(float v) { return warp_sum(v); }
static __device__ __forceinline__ float moe_fwht16(float v, int lane16) { return fwht16_exact(v, lane16); }
static __device__ __forceinline__ uint4 moe_ld_cs_u4(const uint4* p) { return ld_cs_u4(p); }
static __device__ __forceinline__ void moe_extract_smem_u32x2(const uint32_t* st, int n_words, int bit_off, uint32_t& lo, uint32_t& hi) { extract_smem_u32x2(st, n_words, bit_off, lo, hi); }
static __device__ __forceinline__ uint64_t moe_extract_smem_u64(const uint32_t* st, int n_words, int bit_off) { return extract_smem_u64(st, n_words, bit_off); }

static __device__ __forceinline__ uint8_t moe_ue8m0_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & ((1u << 23) - 1u)) exp += 1;
    exp = min(max(exp, 0), 254);
    return static_cast<uint8_t>(exp);
}

static __device__ __forceinline__ uint16_t moe_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
    return out;
#else
    __nv_fp8_e4m3 qa(a), qb(b);
    return static_cast<uint16_t>(qa.__x) | (static_cast<uint16_t>(qb.__x) << 8);
#endif
}

static constexpr int32_t kTileKeepWInL2Flag = 0x40000000;
static constexpr int32_t kTileCountMask = 0x3FFFFFFF;

static __device__ __forceinline__ uint4 moe_ld_u4_l2_hint(const uint4* p, bool keep_in_l2) {
    return keep_in_l2 ? __ldg(p) : moe_ld_cs_u4(p);
}

static __device__ __forceinline__ uint4 moe_ld_cs_u4_safe(const void* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        return moe_ld_cs_u4(static_cast<const uint4*>(ptr));
    }
    const uint8_t* b = static_cast<const uint8_t*>(ptr);
    auto rd32 = [&](int off) -> uint32_t {
        if ((reinterpret_cast<uintptr_t>(b + off) & 3u) == 0u) {
            return __ldcs(reinterpret_cast<const uint32_t*>(b + off));
        }
        return static_cast<uint32_t>(__ldg(b + off + 0)) |
               (static_cast<uint32_t>(__ldg(b + off + 1)) << 8) |
               (static_cast<uint32_t>(__ldg(b + off + 2)) << 16) |
               (static_cast<uint32_t>(__ldg(b + off + 3)) << 24);
    };
    return make_uint4(rd32(0), rd32(4), rd32(8), rd32(12));
}

static __device__ __forceinline__ uint4 moe_ld_u4_l2_hint_safe(const void* ptr, bool keep_in_l2) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        return moe_ld_u4_l2_hint(static_cast<const uint4*>(ptr), keep_in_l2);
    }
    return moe_ld_cs_u4_safe(ptr);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
static __device__ __forceinline__ float moe_dot_e4m3x4_sw(uint32_t x, uint32_t y) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 fx, fy;
        fx.__x = static_cast<uint8_t>((x >> (i * 8)) & 0xFFu);
        fy.__x = static_cast<uint8_t>((y >> (i * 8)) & 0xFFu);
        s = fmaf(static_cast<float>(fx), static_cast<float>(fy), s);
    }
    return s;
}

static __device__ __forceinline__ void moe_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const int la = (group << 2) | tt;
        const int lb0 = (tid4 << 3) | tt;
        const int lb1 = lb0 + 4;
        const uint32_t qa0 = __shfl_sync(0xffffffff, a0, la);
        const uint32_t qa1 = __shfl_sync(0xffffffff, a1, la);
        const uint32_t qa2 = __shfl_sync(0xffffffff, a2, la);
        const uint32_t qa3 = __shfl_sync(0xffffffff, a3, la);
        const uint32_t qb0_c0 = __shfl_sync(0xffffffff, b0, lb0);
        const uint32_t qb1_c0 = __shfl_sync(0xffffffff, b1, lb0);
        const uint32_t qb0_c1 = __shfl_sync(0xffffffff, b0, lb1);
        const uint32_t qb1_c1 = __shfl_sync(0xffffffff, b1, lb1);
        d0 += moe_dot_e4m3x4_sw(qa0, qb0_c0) + moe_dot_e4m3x4_sw(qa2, qb1_c0);
        d1 += moe_dot_e4m3x4_sw(qa0, qb0_c1) + moe_dot_e4m3x4_sw(qa2, qb1_c1);
        d2 += moe_dot_e4m3x4_sw(qa1, qb0_c0) + moe_dot_e4m3x4_sw(qa3, qb1_c0);
        d3 += moe_dot_e4m3x4_sw(qa1, qb0_c1) + moe_dot_e4m3x4_sw(qa3, qb1_c1);
    }
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
#endif

static __device__ __forceinline__ void moe_mma_mxf8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
          "r"(sfb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#elif defined(__CUDA_ARCH__)
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    moe_mma_m16n8k32_e4m3(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
    const int lane = threadIdx.x & 31;
    const int tid4 = lane & 3;
    const float sfa_row0 = moe_ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfa, lane & ~1)));
    const float sfa_row8 = moe_ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfa, (lane & ~1) | 1)));
    const float sfb_c0   = moe_ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfb, (tid4 * 2) << 2)));
    const float sfb_c1   = moe_ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfb, (tid4 * 2 + 1) << 2)));
    d0 = fmaf(t0, sfa_row0 * sfb_c0, d0);
    d1 = fmaf(t1, sfa_row0 * sfb_c1, d1);
    d2 = fmaf(t2, sfa_row8 * sfb_c0, d2);
    d3 = fmaf(t3, sfa_row8 * sfb_c1, d3);
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

static __device__ __forceinline__ void moe_mma_mxf8f4_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
          "r"(sfb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
    moe_mma_mxf8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
#endif
}

static __device__ __forceinline__ void moe_cp_async8(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint2*>(smem_ptr) = *reinterpret_cast<const uint2*>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void moe_cp_async16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void moe_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

static __device__ __forceinline__ void moe_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)smem_ptr; r0 = r1 = 0u;
#endif
}

static __device__ __forceinline__ void moe_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void moe_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// High-bandwidth 128-bit vectorized MXFP4 matvec (Blackwell hardware FP4 decode + streaming loads).
static __device__ __forceinline__ float mxfp4_dot_block32(const uint4 (&xv)[4], uint4 pk, float sc) {
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
    float blk_acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv[g]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = hw_e2m1x2_to_f32x2(pb[g * 4 + j]);
            blk_acc = fmaf(xf.x, wf.x, blk_acc);
            blk_acc = fmaf(xf.y, wf.y, blk_acc);
        }
    }
    return blk_acc * sc;
}

static __device__ __forceinline__ float warp_mxfp4_row(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wp,
    const uint8_t* __restrict__ ws,
    int row_n,
    int K,
    int lane) {
    const uint4* wn16 = reinterpret_cast<const uint4*>(wp + static_cast<size_t>(row_n) * (K >> 1));
    const int k_blocks = K >> 5;
    const uint8_t* srow = ws + static_cast<size_t>(row_n) * k_blocks;
    const uint4* xm8 = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int kb = lane; kb < k_blocks; kb += 32) {
        uint4 pk = moe_ld_cs_u4(wn16 + kb);
        float sc = moe_ue8m0_decode(__ldg(srow + kb));
        uint4 xv[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) xv[g] = __ldg(xm8 + kb * 4 + g);
        acc += mxfp4_dot_block32(xv, pk, sc);
    }
    return moe_warp_sum(acc);
}

// Single-pass fused w1 + w3 MXFP4 matvec (reads activation x ONCE for both w1 and w3 + 1-step register prefetch!).
static __device__ __forceinline__ void warp_mxfp4_row_w13(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1p,
    const uint8_t* __restrict__ w1s,
    const uint8_t* __restrict__ w3p,
    const uint8_t* __restrict__ w3s,
    int row_n,
    int K,
    int lane,
    float& out_g,
    float& out_u) {
    const int k_blocks = K >> 5;
    const size_t w_row_off = static_cast<size_t>(row_n) * (K >> 1);
    const size_t s_row_off = static_cast<size_t>(row_n) * k_blocks;
    const uint4* w1n16 = reinterpret_cast<const uint4*>(w1p + w_row_off);
    const uint4* w3n16 = reinterpret_cast<const uint4*>(w3p + w_row_off);
    const uint8_t* s1row = w1s + s_row_off;
    const uint8_t* s3row = w3s + s_row_off;
    const uint4* xm8 = reinterpret_cast<const uint4*>(x);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (lane < k_blocks) {
        uint4 pk1 = moe_ld_cs_u4(w1n16 + lane);
        uint8_t s1_b = __ldg(s1row + lane);
        uint4 pk3 = moe_ld_cs_u4(w3n16 + lane);
        uint8_t s3_b = __ldg(s3row + lane);
        for (int kb = lane; kb < k_blocks; kb += 32) {
            const int nkb = kb + 32;
            uint4 pk1_n = make_uint4(0, 0, 0, 0), pk3_n = make_uint4(0, 0, 0, 0);
            uint8_t s1_n = 255u, s3_n = 255u;
            if (nkb < k_blocks) {
                pk1_n = moe_ld_cs_u4(w1n16 + nkb); s1_n = __ldg(s1row + nkb);
                pk3_n = moe_ld_cs_u4(w3n16 + nkb); s3_n = __ldg(s3row + nkb);
            }
            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&pk1);
            const uint8_t* p3 = reinterpret_cast<const uint8_t*>(&pk3);
            float bg = 0.0f, bu = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 xv = __ldg(xm8 + kb * 4 + g);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    const float2 w1f = hw_e2m1x2_to_f32x2(p1[g * 4 + j]);
                    const float2 w3f = hw_e2m1x2_to_f32x2(p3[g * 4 + j]);
                    bg = fmaf(xf.x, w1f.x, bg); bg = fmaf(xf.y, w1f.y, bg);
                    bu = fmaf(xf.x, w3f.x, bu); bu = fmaf(xf.y, w3f.y, bu);
                }
            }
            g_acc = fmaf(bg, moe_ue8m0_decode(s1_b), g_acc);
            u_acc = fmaf(bu, moe_ue8m0_decode(s3_b), u_acc);
            pk1 = pk1_n; s1_b = s1_n;
            pk3 = pk3_n; s3_b = s3_n;
        }
    }
    out_g = moe_warp_sum(g_acc);
    out_u = moe_warp_sum(u_acc);
}

// Specialized zero-spill register-only grouped MXFP4 matvec (exact G_EXACT tokens, STRIDE = 4, 8, 16, or 32 lanes/row).
template <int G_EXACT, int STRIDE>
static __device__ __forceinline__ void mxfp4_row_grouped_exact(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ row_ids,
    const uint8_t* __restrict__ wp,
    const uint8_t* __restrict__ ws,
    int row_n,
    int K,
    int lane,
    float out[G_EXACT]) {
    const int k_blocks = K >> 5;
    const uint4* wn16 = reinterpret_cast<const uint4*>(wp + static_cast<size_t>(row_n) * (K >> 1));
    const uint8_t* srow = ws + static_cast<size_t>(row_n) * k_blocks;
    const int lane_in = (STRIDE == 4) ? (lane & 3) : ((STRIDE == 8) ? (lane & 7) : ((STRIDE == 16) ? (lane & 15) : lane));

    const uint4* xm[G_EXACT];
    float acc[G_EXACT];
    #pragma unroll
    for (int j = 0; j < G_EXACT; ++j) {
        xm[j] = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row_ids[j]) * K);
        acc[j] = 0.0f;
    }

    if (lane_in < k_blocks) {
        uint4 pk = moe_ld_cs_u4(wn16 + lane_in);
        uint8_t sc_b = __ldg(srow + lane_in);
        for (int kb = lane_in; kb < k_blocks; kb += STRIDE) {
            const int nkb = kb + STRIDE;
            uint4 pk_n = make_uint4(0, 0, 0, 0);
            uint8_t sc_n = 255u;
            if (nkb < k_blocks) {
                pk_n = moe_ld_cs_u4(wn16 + nkb);
                sc_n = __ldg(srow + nkb);
            }
            float sc = moe_ue8m0_decode(sc_b);
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
            float b_acc[G_EXACT];
            #pragma unroll
            for (int j = 0; j < G_EXACT; ++j) b_acc[j] = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float2 wf0 = hw_e2m1x2_to_f32x2(pb[g * 4 + 0]);
                float2 wf1 = hw_e2m1x2_to_f32x2(pb[g * 4 + 1]);
                float2 wf2 = hw_e2m1x2_to_f32x2(pb[g * 4 + 2]);
                float2 wf3 = hw_e2m1x2_to_f32x2(pb[g * 4 + 3]);
                #pragma unroll
                for (int j = 0; j < G_EXACT; ++j) {
                    uint4 xv = __ldg(xm[j] + kb * 4 + g);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 xf0 = __bfloat1622float2(x2[0]);
                    float2 xf1 = __bfloat1622float2(x2[1]);
                    float2 xf2 = __bfloat1622float2(x2[2]);
                    float2 xf3 = __bfloat1622float2(x2[3]);
                    float s = b_acc[j];
                    s = fmaf(xf0.x, wf0.x, s); s = fmaf(xf0.y, wf0.y, s);
                    s = fmaf(xf1.x, wf1.x, s); s = fmaf(xf1.y, wf1.y, s);
                    s = fmaf(xf2.x, wf2.x, s); s = fmaf(xf2.y, wf2.y, s);
                    s = fmaf(xf3.x, wf3.x, s); s = fmaf(xf3.y, wf3.y, s);
                    b_acc[j] = s;
                }
            }
            #pragma unroll
            for (int j = 0; j < G_EXACT; ++j) acc[j] = fmaf(b_acc[j], sc, acc[j]);
            pk = pk_n;
            sc_b = sc_n;
        }
    }
    #pragma unroll
    for (int j = 0; j < G_EXACT; ++j) {
        out[j] = (STRIDE == 4) ? eighth_warp_sum(acc[j]) : ((STRIDE == 8) ? quarter_warp_sum(acc[j])
                               : ((STRIDE == 16) ? half_warp_sum(acc[j], lane) : moe_warp_sum(acc[j])));
    }
}

// Single-pass fused w1 + w3 grouped MXFP4 matvec (reads each token's x ONCE for both w1 and w3 + 1-step prefetch!).
template <int G_EXACT>
static __device__ __forceinline__ void warp_mxfp4_row_w13_grouped_exact(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ row_ids,
    const uint8_t* __restrict__ w1p,
    const uint8_t* __restrict__ w1s,
    const uint8_t* __restrict__ w3p,
    const uint8_t* __restrict__ w3s,
    int row_n,
    int K,
    int lane,
    float out_g[G_EXACT],
    float out_u[G_EXACT]) {
    const int k_blocks = K >> 5;
    const size_t w_row_off = static_cast<size_t>(row_n) * (K >> 1);
    const size_t s_row_off = static_cast<size_t>(row_n) * k_blocks;
    const uint4* w1n16 = reinterpret_cast<const uint4*>(w1p + w_row_off);
    const uint4* w3n16 = reinterpret_cast<const uint4*>(w3p + w_row_off);
    const uint8_t* s1row = w1s + s_row_off;
    const uint8_t* s3row = w3s + s_row_off;

    const uint4* xm[G_EXACT];
    float g_acc[G_EXACT], u_acc[G_EXACT];
    #pragma unroll
    for (int j = 0; j < G_EXACT; ++j) {
        xm[j] = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row_ids[j]) * K);
        g_acc[j] = 0.0f;
        u_acc[j] = 0.0f;
    }

    if (lane < k_blocks) {
        uint4 pk1 = moe_ld_cs_u4(w1n16 + lane);
        uint8_t s1_b = __ldg(s1row + lane);
        uint4 pk3 = moe_ld_cs_u4(w3n16 + lane);
        uint8_t s3_b = __ldg(s3row + lane);
        for (int kb = lane; kb < k_blocks; kb += 32) {
            const int nkb = kb + 32;
            uint4 pk1_n = make_uint4(0, 0, 0, 0), pk3_n = make_uint4(0, 0, 0, 0);
            uint8_t s1_n = 255u, s3_n = 255u;
            if (nkb < k_blocks) {
                pk1_n = moe_ld_cs_u4(w1n16 + nkb); s1_n = __ldg(s1row + nkb);
                pk3_n = moe_ld_cs_u4(w3n16 + nkb); s3_n = __ldg(s3row + nkb);
            }
            float sc1 = moe_ue8m0_decode(s1_b);
            float sc3 = moe_ue8m0_decode(s3_b);
            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&pk1);
            const uint8_t* p3 = reinterpret_cast<const uint8_t*>(&pk3);

            float bg[G_EXACT], bu[G_EXACT];
            #pragma unroll
            for (int j = 0; j < G_EXACT; ++j) { bg[j] = 0.0f; bu[j] = 0.0f; }

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float2 w1_0 = hw_e2m1x2_to_f32x2(p1[g * 4 + 0]);
                float2 w1_1 = hw_e2m1x2_to_f32x2(p1[g * 4 + 1]);
                float2 w1_2 = hw_e2m1x2_to_f32x2(p1[g * 4 + 2]);
                float2 w1_3 = hw_e2m1x2_to_f32x2(p1[g * 4 + 3]);
                float2 w3_0 = hw_e2m1x2_to_f32x2(p3[g * 4 + 0]);
                float2 w3_1 = hw_e2m1x2_to_f32x2(p3[g * 4 + 1]);
                float2 w3_2 = hw_e2m1x2_to_f32x2(p3[g * 4 + 2]);
                float2 w3_3 = hw_e2m1x2_to_f32x2(p3[g * 4 + 3]);
                #pragma unroll
                for (int j = 0; j < G_EXACT; ++j) {
                    uint4 xv = __ldg(xm[j] + kb * 4 + g);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 xf0 = __bfloat1622float2(x2[0]);
                    float2 xf1 = __bfloat1622float2(x2[1]);
                    float2 xf2 = __bfloat1622float2(x2[2]);
                    float2 xf3 = __bfloat1622float2(x2[3]);
                    float sg = bg[j], su = bu[j];
                    sg = fmaf(xf0.x, w1_0.x, sg); sg = fmaf(xf0.y, w1_0.y, sg);
                    sg = fmaf(xf1.x, w1_1.x, sg); sg = fmaf(xf1.y, w1_1.y, sg);
                    sg = fmaf(xf2.x, w1_2.x, sg); sg = fmaf(xf2.y, w1_2.y, sg);
                    sg = fmaf(xf3.x, w1_3.x, sg); sg = fmaf(xf3.y, w1_3.y, sg);
                    su = fmaf(xf0.x, w3_0.x, su); su = fmaf(xf0.y, w3_0.y, su);
                    su = fmaf(xf1.x, w3_1.x, su); su = fmaf(xf1.y, w3_1.y, su);
                    su = fmaf(xf2.x, w3_2.x, su); su = fmaf(xf2.y, w3_2.y, su);
                    su = fmaf(xf3.x, w3_3.x, su); su = fmaf(xf3.y, w3_3.y, su);
                    bg[j] = sg; bu[j] = su;
                }
            }
            #pragma unroll
            for (int j = 0; j < G_EXACT; ++j) {
                g_acc[j] = fmaf(bg[j], sc1, g_acc[j]);
                u_acc[j] = fmaf(bu[j], sc3, u_acc[j]);
            }
            pk1 = pk1_n; s1_b = s1_n;
            pk3 = pk3_n; s3_b = s3_n;
        }
    }
    #pragma unroll
    for (int j = 0; j < G_EXACT; ++j) {
        out_g[j] = moe_warp_sum(g_acc[j]);
        out_u[j] = moe_warp_sum(u_acc[j]);
    }
}

template <int MAX_G, int STRIDE = 32>
static __device__ __forceinline__ void warp_mxfp4_row_grouped(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ row_ids,
    int cnt,
    const uint8_t* __restrict__ wp,
    const uint8_t* __restrict__ ws,
    int row_n,
    int K,
    int lane,
    float out[MAX_G]) {
    if (cnt == 1) { mxfp4_row_grouped_exact<1, STRIDE>(x, row_ids, wp, ws, row_n, K, lane, out); return; }
    if (cnt == 2) { mxfp4_row_grouped_exact<2, STRIDE>(x, row_ids, wp, ws, row_n, K, lane, out); return; }
    if (cnt == 3) { mxfp4_row_grouped_exact<3, STRIDE>(x, row_ids, wp, ws, row_n, K, lane, out); return; }
    if (cnt == 4) { mxfp4_row_grouped_exact<4, STRIDE>(x, row_ids, wp, ws, row_n, K, lane, out); return; }
    const uint4* wn16 = reinterpret_cast<const uint4*>(wp + static_cast<size_t>(row_n) * (K >> 1));
    const int k_blocks = K >> 5;
    const uint8_t* srow = ws + static_cast<size_t>(row_n) * k_blocks;
    const int lane_in = (STRIDE == 4) ? (lane & 3) : ((STRIDE == 8) ? (lane & 7) : ((STRIDE == 16) ? (lane & 15) : lane));

    float acc[MAX_G];
    #pragma unroll
    for (int j = 0; j < MAX_G; ++j) acc[j] = 0.0f;

    for (int kb = lane_in; kb < k_blocks; kb += STRIDE) {
        uint4 pk = moe_ld_cs_u4(wn16 + kb);
        float sc = moe_ue8m0_decode(__ldg(srow + kb));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
        float b_acc[MAX_G];
        #pragma unroll
        for (int j = 0; j < MAX_G; ++j) b_acc[j] = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 wf0 = hw_e2m1x2_to_f32x2(pb[g * 4 + 0]);
            float2 wf1 = hw_e2m1x2_to_f32x2(pb[g * 4 + 1]);
            float2 wf2 = hw_e2m1x2_to_f32x2(pb[g * 4 + 2]);
            float2 wf3 = hw_e2m1x2_to_f32x2(pb[g * 4 + 3]);
            for (int j = 0; j < cnt; ++j) {
                const uint4* xm8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row_ids[j]) * K);
                uint4 xv = __ldg(xm8 + kb * 4 + g);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(x2[0]);
                float2 xf1 = __bfloat1622float2(x2[1]);
                float2 xf2 = __bfloat1622float2(x2[2]);
                float2 xf3 = __bfloat1622float2(x2[3]);
                float s = b_acc[j];
                s = fmaf(xf0.x, wf0.x, s); s = fmaf(xf0.y, wf0.y, s);
                s = fmaf(xf1.x, wf1.x, s); s = fmaf(xf1.y, wf1.y, s);
                s = fmaf(xf2.x, wf2.x, s); s = fmaf(xf2.y, wf2.y, s);
                s = fmaf(xf3.x, wf3.x, s); s = fmaf(xf3.y, wf3.y, s);
                b_acc[j] = s;
            }
        }
        for (int j = 0; j < cnt; ++j) acc[j] = fmaf(b_acc[j], sc, acc[j]);
    }
    for (int j = 0; j < cnt; ++j) {
        out[j] = (STRIDE == 4) ? eighth_warp_sum(acc[j]) : ((STRIDE == 8) ? quarter_warp_sum(acc[j])
                               : ((STRIDE == 16) ? half_warp_sum(acc[j], lane) : moe_warp_sum(acc[j])));
    }
}

// 4-Warp Split-K Coalesced Row-Trellis EXL3 + 16-pt RHT evaluator for 16 output rows (nt) per block!
template <int ROW_BITS_T>
static __device__ __forceinline__ float block_exl3_tile16(
    const __nv_bfloat16* __restrict__ x,
    const void* w_data,
    const void* w_scale,
    const void* w_aux,
    uint32_t bpw_x100,
    uint32_t flags,
    int nt,
    int N,
    int K,
    int warp_id,
    int lane,
    float s_xrot[4][2][16],
    uint32_t s_tile[4][2][32],
    float s_red[4][16]) {
    int lane16 = lane & 15;
    int half_warp = lane >> 4;
    const uint8_t* tiles = static_cast<const uint8_t*>(w_data);
    const __half* scales = static_cast<const __half*>(w_scale);
    const int8_t* su = (w_aux && (flags & 1u)) ? static_cast<const int8_t*>(w_aux) : nullptr;
    const int8_t* sv = su ? (su + N) : nullptr;

    const int n_tiles_k = K >> 4;
    const int row_bits  = (ROW_BITS_T > 0) ? ROW_BITS_T : ((16 * static_cast<int>(bpw_x100)) / 100);
    const int tile_bytes = (16 * row_bits) >> 3;
    const int n_words    = tile_bytes >> 2;
    const size_t row_tile_base = static_cast<size_t>(nt) * n_tiles_k;
    const int hw_id = warp_id * 2 + half_warp;

    float y_rot = 0.0f;
    for (int kt = hw_id; kt < n_tiles_k; kt += 8) {
        float xv = __bfloat162float(x[kt * 16 + lane16]);
        if (sv) xv *= static_cast<float>(sv[kt * 16 + lane16]);
        s_xrot[warp_id][half_warp][lane16] = moe_fwht16(xv, lane16);

        size_t tidx = row_tile_base + kt;
        const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tiles + tidx * tile_bytes);
        uint32_t* st = s_tile[warp_id][half_warp];
        if (lane16 < n_words) st[lane16] = __ldg(t32 + lane16);
        if (lane16 + 16 < n_words) st[lane16 + 16] = __ldg(t32 + lane16 + 16);
        __syncwarp(half_warp ? 0xFFFF0000u : 0x0000FFFFu);

        float sc = __half2float(__ldg(scales + tidx));
        uint64_t rword = moe_extract_smem_u64(st, n_words, lane16 * row_bits);

        const float* xr = s_xrot[warp_id][half_warp];
        uint32_t state = kExl3InitState;
        float dot = 0.0f;
        if constexpr (ROW_BITS_T > 0) {
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int prev_b = exl3_col_bit_offset(c, ROW_BITS_T);
                const int next_b = exl3_col_bit_offset(c + 1, ROW_BITS_T);
                const int kbits  = next_b - prev_b;
                const uint32_t mask = (1u << kbits) - 1u;
                uint32_t bits = static_cast<uint32_t>(rword >> prev_b) & mask;
                state = ((state << kbits) | bits) & 0xFFFFu;
                dot = fmaf(exl3_lut_decode(state), xr[c], dot);
            }
        } else {
            int prev_b = 0;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                int next_b = exl3_col_bit_offset(c + 1, row_bits);
                int kbits  = next_b - prev_b;
                uint32_t bits = static_cast<uint32_t>((rword >> prev_b) & ((1ULL << kbits) - 1ULL));
                prev_b = next_b;
                state = ((state << kbits) | bits) & 0xFFFFu;
                dot = fmaf(exl3_lut_decode(state), xr[c], dot);
            }
        }
        y_rot = fmaf(dot, sc, y_rot);
    }

    y_rot += __shfl_down_sync(0xffffffff, y_rot, 16);
    if (half_warp == 0) s_red[warp_id][lane16] = y_rot;
    __syncthreads();

    float yv = 0.0f;
    if (warp_id == 0) {
        float tot = (half_warp == 0)
            ? (s_red[0][lane16] + s_red[1][lane16] + s_red[2][lane16] + s_red[3][lane16])
            : 0.0f;
        yv = moe_fwht16(tot, lane16);
        if (half_warp == 0 && su && (nt * 16 + lane16) < N) {
            yv *= static_cast<float>(su[nt * 16 + lane16]);
        }
    }
    __syncthreads();
    return yv;
}

// ============================================================================
// High-Bandwidth 228+ GB/s Double-Buffered 128-bit Coalesced EXL3 MoE Engine
// ============================================================================
struct MoeGroupScratch {
    static constexpr int MAX_SLOTS = 4096;
    static constexpr int MAX_DET_SLOTS = 256;
    static constexpr int MAX_G = 4;
    int32_t* d_n_groups = nullptr;
    int32_t* d_group_local_e = nullptr;
    int32_t* d_group_cnt = nullptr;
    int32_t* d_group_slots = nullptr;
    int32_t* d_group_toks = nullptr;
    int32_t* d_n_s1 = nullptr;
    int32_t* d_s1_local_e = nullptr;
    int32_t* d_s1_slot = nullptr;
    int32_t* d_s1_tok = nullptr;
    int32_t* d_n_g2 = nullptr;
    int32_t* d_g2_local_e = nullptr;
    int32_t* d_g2_slots = nullptr;
    int32_t* d_g2_toks = nullptr;
    int32_t* d_n_g4 = nullptr;
    int32_t* d_g4_local_e = nullptr;
    int32_t* d_g4_cnt = nullptr;
    int32_t* d_g4_slots = nullptr;
    int32_t* d_g4_toks = nullptr;

    static constexpr size_t kBaseSlotYFloats = static_cast<size_t>(MAX_DET_SLOTS) * 5120ULL;
    float* d_slot_y_base = nullptr;
    float* d_slot_y_large = nullptr;
    size_t slot_y_large_cap = 0;

    int32_t* d_tc_counts = nullptr;
    int32_t* d_tc_offsets = nullptr;
    int32_t* d_tc_cursor = nullptr;
    int32_t* d_tc_num_tiles = nullptr;
    int32_t* d_tc_sorted_tok = nullptr;
    int32_t* d_tc_sorted_e = nullptr;
    float* d_tc_sorted_w = nullptr;
    int32_t* d_tc_tile_e = nullptr;
    int32_t* d_tc_tile_m0 = nullptr;
    int32_t* d_tc_tile_mc = nullptr;
    uint8_t* d_tc_x_fp8 = nullptr;
    uint8_t* d_tc_x_sc = nullptr;
    float* d_tc_y_strip = nullptr;
    size_t tc_x_cap = 0;
    size_t tc_y_strip_cap = 0;
    int tc_exp_cap = 0;
    int tc_slot_cap = 0;
    int tc_tile_cap = 0;

    cudaStream_t s_g2 = nullptr;
    cudaStream_t s_g4 = nullptr;
    cudaEvent_t ev_split = nullptr;
    cudaEvent_t ev_g2_done = nullptr;
    cudaEvent_t ev_g4_done = nullptr;

    std::atomic<bool> inited{false};
    std::atomic<bool> base_slot_y_ready{false};
    std::mutex mu;

    static void check_not_capturing(cudaStream_t stream, const char* what) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            throw std::runtime_error(std::string("MoeGroupScratch: cannot allocate ") + what + " during CUDA Graph capture");
        }
    }

    void ensure(cudaStream_t stream) {
        if (inited.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu);
        if (inited.load(std::memory_order_relaxed)) return;
        check_not_capturing(stream, "group buffers");
        SPARK_CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_group_local_e, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_group_cnt, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_group_slots, MAX_SLOTS * MAX_G * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_group_toks, MAX_SLOTS * MAX_G * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_n_s1, sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_s1_local_e, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_s1_slot, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_s1_tok, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_n_g2, sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g2_local_e, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g2_slots, MAX_SLOTS * 2 * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g2_toks, MAX_SLOTS * 2 * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_n_g4, sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g4_local_e, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g4_cnt, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g4_slots, MAX_SLOTS * MAX_G * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g4_toks, MAX_SLOTS * MAX_G * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaStreamCreateWithFlags(&s_g2, cudaStreamNonBlocking));
        SPARK_CUDA_CHECK(cudaStreamCreateWithFlags(&s_g4, cudaStreamNonBlocking));
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_split, cudaEventDisableTiming));
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_g2_done, cudaEventDisableTiming));
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_g4_done, cudaEventDisableTiming));
        inited.store(true, std::memory_order_release);
    }
    float* ensure_slot_y(size_t need_floats, cudaStream_t stream) {
        if (need_floats <= kBaseSlotYFloats) {
            if (base_slot_y_ready.load(std::memory_order_acquire)) return d_slot_y_base;
            std::lock_guard<std::mutex> lk(mu);
            if (!base_slot_y_ready.load(std::memory_order_relaxed)) {
                check_not_capturing(stream, "d_slot_y_base");
                SPARK_CUDA_CHECK(cudaMalloc(&d_slot_y_base, kBaseSlotYFloats * sizeof(float)));
                base_slot_y_ready.store(true, std::memory_order_release);
            }
            return d_slot_y_base;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (need_floats > slot_y_large_cap || !d_slot_y_large) {
            check_not_capturing(stream, "d_slot_y_large");
            if (d_slot_y_large) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaFree(d_slot_y_large);
                d_slot_y_large = nullptr;
                slot_y_large_cap = 0;
            }
            SPARK_CUDA_CHECK(cudaMalloc(&d_slot_y_large, need_floats * sizeof(float)));
            slot_y_large_cap = need_floats;
        }
        return d_slot_y_large;
    }
    void ensure_tc_prefill(int n_exp, int n_slots, int max_tiles, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        bool synced = false;
        auto sync_once = [&]() {
            if (!synced) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                synced = true;
            }
        };
        if (n_exp > tc_exp_cap) {
            check_not_capturing(stream, "tc_exp");
            if (d_tc_counts) {
                sync_once();
                cudaFree(d_tc_counts); d_tc_counts = nullptr;
                cudaFree(d_tc_offsets); d_tc_offsets = nullptr;
                cudaFree(d_tc_cursor); d_tc_cursor = nullptr;
                cudaFree(d_tc_num_tiles); d_tc_num_tiles = nullptr;
                tc_exp_cap = 0;
            }
            int new_cap = std::max(n_exp, 512);
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_counts, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_offsets, (new_cap + 1) * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_cursor, new_cap * sizeof(int32_t)));
            // [0]=num_tiles, [1]=w13 persistent work-steal idx, [2]=w2 persistent work-steal idx, [3]=reserved
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_num_tiles, 4 * sizeof(int32_t)));
            tc_exp_cap = new_cap;
        }
        if (n_slots > tc_slot_cap) {
            check_not_capturing(stream, "tc_slots");
            if (d_tc_sorted_tok) {
                sync_once();
                cudaFree(d_tc_sorted_tok); d_tc_sorted_tok = nullptr;
                cudaFree(d_tc_sorted_e); d_tc_sorted_e = nullptr;
                cudaFree(d_tc_sorted_w); d_tc_sorted_w = nullptr;
                tc_slot_cap = 0;
            }
            int new_cap = std::max(n_slots, 16384);
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_sorted_tok, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_sorted_e, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_sorted_w, new_cap * sizeof(float)));
            tc_slot_cap = new_cap;
        }
        if (max_tiles > tc_tile_cap) {
            check_not_capturing(stream, "tc_tiles");
            if (d_tc_tile_e) {
                sync_once();
                cudaFree(d_tc_tile_e); d_tc_tile_e = nullptr;
                cudaFree(d_tc_tile_m0); d_tc_tile_m0 = nullptr;
                cudaFree(d_tc_tile_mc); d_tc_tile_mc = nullptr;
                tc_tile_cap = 0;
            }
            int new_cap = std::max(max_tiles, 2048);
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_tile_e, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_tile_m0, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_tile_mc, new_cap * sizeof(int32_t)));
            tc_tile_cap = new_cap;
        }
    }
    void ensure_tc_x(size_t elems, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (elems > tc_x_cap || !d_tc_x_fp8) {
            check_not_capturing(stream, "tc_x");
            if (d_tc_x_fp8 || d_tc_x_sc) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (d_tc_x_fp8) { cudaFree(d_tc_x_fp8); d_tc_x_fp8 = nullptr; }
                if (d_tc_x_sc) { cudaFree(d_tc_x_sc); d_tc_x_sc = nullptr; }
                tc_x_cap = 0;
            }
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_x_fp8, elems));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_x_sc, (elems + 31) / 32));
            tc_x_cap = elems;
        }
    }
    float* ensure_tc_y_strip(size_t need_floats, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (need_floats > tc_y_strip_cap || !d_tc_y_strip) {
            check_not_capturing(stream, "tc_y_strip");
            if (d_tc_y_strip) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaFree(d_tc_y_strip);
                d_tc_y_strip = nullptr;
                tc_y_strip_cap = 0;
            }
            size_t alloc_f = std::max<size_t>(need_floats, 4ULL * 1024 * 1024);
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_y_strip, alloc_f * sizeof(float)));
            tc_y_strip_cap = alloc_f;
        }
        return d_tc_y_strip;
    }
    void release_resources(cudaStream_t owner_stream) {
        std::lock_guard<std::mutex> lk(mu);
        (void)cudaStreamSynchronize(owner_stream);
        if (s_g2) (void)cudaStreamSynchronize(s_g2);
        if (s_g4) (void)cudaStreamSynchronize(s_g4);

        auto free_ptr = [](auto*& p) {
            if (p) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        free_ptr(d_n_groups); free_ptr(d_group_local_e); free_ptr(d_group_cnt);
        free_ptr(d_group_slots); free_ptr(d_group_toks);
        free_ptr(d_n_s1); free_ptr(d_s1_local_e); free_ptr(d_s1_slot); free_ptr(d_s1_tok);
        free_ptr(d_n_g2); free_ptr(d_g2_local_e); free_ptr(d_g2_slots); free_ptr(d_g2_toks);
        free_ptr(d_n_g4); free_ptr(d_g4_local_e); free_ptr(d_g4_cnt);
        free_ptr(d_g4_slots); free_ptr(d_g4_toks);
        free_ptr(d_slot_y_base); free_ptr(d_slot_y_large);
        slot_y_large_cap = 0;

        free_ptr(d_tc_counts); free_ptr(d_tc_offsets); free_ptr(d_tc_cursor); free_ptr(d_tc_num_tiles);
        free_ptr(d_tc_sorted_tok); free_ptr(d_tc_sorted_e); free_ptr(d_tc_sorted_w);
        free_ptr(d_tc_tile_e); free_ptr(d_tc_tile_m0); free_ptr(d_tc_tile_mc);
        free_ptr(d_tc_x_fp8); free_ptr(d_tc_x_sc); free_ptr(d_tc_y_strip);
        tc_x_cap = 0; tc_y_strip_cap = 0; tc_exp_cap = 0; tc_slot_cap = 0; tc_tile_cap = 0;

        if (ev_split) { (void)cudaEventDestroy(ev_split); ev_split = nullptr; }
        if (ev_g2_done) { (void)cudaEventDestroy(ev_g2_done); ev_g2_done = nullptr; }
        if (ev_g4_done) { (void)cudaEventDestroy(ev_g4_done); ev_g4_done = nullptr; }
        if (s_g2) { (void)cudaStreamDestroy(s_g2); s_g2 = nullptr; }
        if (s_g4) { (void)cudaStreamDestroy(s_g4); s_g4 = nullptr; }

        base_slot_y_ready.store(false, std::memory_order_release);
        inited.store(false, std::memory_order_release);
    }
};

static __host__ __device__ __forceinline__ constexpr bool is_supported_exl3_bpw(int bpw_x100) {
    return bpw_x100 == 200 || bpw_x100 == 225 || bpw_x100 == 250 ||
           bpw_x100 == 275 || bpw_x100 == 300 || bpw_x100 == 350 ||
           bpw_x100 == 400;
}

MoeGroupScratch& moe_group_scratch(cudaStream_t stream);
void launch_moe_tc_bucket_and_scatter(
    int bm,
    const int32_t* topk_indices,
    const float* topk_weights,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    MoeGroupScratch& sc,
    cudaStream_t stream);
void launch_moe_flush_and_zero_y_strip(
    float* y_acc_f32,
    float* y_strip,
    int M,
    int N,
    int col0,
    int strip_cols,
    bool zero_next,
    cudaStream_t stream,
    __nv_bfloat16* out_bf16 = nullptr);
void set_moe_persisting_l2_window(cudaStream_t stream, void* base_ptr, size_t num_bytes);
bool try_launch_moe_large_m_mxfp4_tc(
    const __nv_bfloat16* x, const ExpertWeightDesc* local_experts, const int32_t* topk_indices,
    const float* topk_weights, uint8_t* x2_fp8_buf, uint8_t* x2_sc_buf, float* y_acc_f32,
    int exp_start, int n_local_experts, int topk, int hidden_size, int inter_dim, float swiglu_limit,
    int M, int n_slots, cudaStream_t stream, const uint8_t* prequant_x_fp8, const uint8_t* prequant_x_sc,
    int n_total_experts, __nv_bfloat16* out_bf16 = nullptr);
bool try_launch_moe_ws_w2_k768_strip(
    bool fp4_act, const uint8_t* x2_act, const uint8_t* x2_sc,
    const ExpertWeightDesc* local_experts, const int32_t* counts,
    const int32_t* offsets, const int32_t* sorted_tok, float* y_strip,
    int n_local_experts, int cur_tiles, int col0, int strip_cols,
    int N, int K, cudaStream_t stream);
bool try_launch_moe_large_m_mxf4_tc(
    const __nv_bfloat16* x, const ExpertWeightDesc* local_experts, const int32_t* topk_indices,
    const float* topk_weights, uint8_t* x2_fp4_buf, uint8_t* x2_sc_buf, float* y_acc_f32,
    int exp_start, int n_local_experts, int topk, int hidden_size, int inter_dim, float swiglu_limit,
    int M, int n_slots, cudaStream_t stream, int n_total_experts, __nv_bfloat16* out_bf16 = nullptr,
    const uint8_t* prequant_x_fp4 = nullptr, const uint8_t* prequant_x_fp4_sc = nullptr);
void release_moe_group_scratch(cudaStream_t stream);
void release_hc_scratch(cudaStream_t stream);
void release_gemv_splitk_scratch(cudaStream_t stream);
void release_mxfp8_act_scratch(cudaStream_t stream);
void release_mxfp8_tma_scratch(cudaStream_t stream);
void release_csa2_splitk_scratch(cudaStream_t stream);

}  // namespace detail
}  // namespace kernels
}  // namespace spark
