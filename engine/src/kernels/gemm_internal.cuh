#pragma once

#include "device_primitives.cuh"
#include "spark/kernels.cuh"
#include "spark/exl3_codebook.cuh"
#include "spark/pdl.cuh"
#include "spark/memory.hpp"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace spark {
namespace kernels {

void launch_exl3_trellis_gemm(
    const __nv_bfloat16* x,
    const uint8_t* tiles_packed,
    const __half* tile_scales,
    const int8_t* su_signs,
    const int8_t* sv_signs,
    __nv_bfloat16* y,
    int M, int N, int K,
    int bpw_x100,
    bool accumulate,
    cudaStream_t stream);

namespace detail {

static __device__ __forceinline__ uint4 qg_ld_cs_u4(const uint4* p) { return ld_cs_u4(p); }

static __device__ __forceinline__ float4 qg_ld_cs_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// Blackwell sm_121a single-cycle hardware PTX FP8 E4M3x2 -> FP32x2 decode (200+ GB/s, zero LUT!)
static __device__ __forceinline__ float2 hw_e4m3x2_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    __nv_fp8_e4m3 lo, hi;
    lo.__x = static_cast<uint8_t>(raw2 & 0xFFu);
    hi.__x = static_cast<uint8_t>(raw2 >> 8);
    return make_float2(static_cast<float>(lo), static_cast<float>(hi));
#endif
}

static __device__ __forceinline__ void qg_cp_async16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

static __device__ __forceinline__ void qg_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
static __device__ __forceinline__ void qg_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

template <typename OutT>
static __device__ __forceinline__ void gemm_store_idx(
    OutT* __restrict__ y, size_t idx, float val, bool accumulate) {
    if constexpr (std::is_same_v<OutT, float>) {
        y[idx] = accumulate ? (y[idx] + val) : val;
    } else {
        float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
        y[idx] = __float2bfloat16(prev + val);
    }
}

template <typename OutT>
static __device__ __forceinline__ void tc_store_out_elem(
    OutT* __restrict__ y, int gm, int gn, int M, int N, float val, bool accumulate) {
    if (gm < M && gn < N) {
        gemm_store_idx(y, static_cast<size_t>(gm) * N + gn, val, accumulate);
    }
}

static __device__ __forceinline__ void mxfp8_decode_u4(uint4 wv, float2 (&wf)[8]) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&wv);
    #pragma unroll
    for (int j = 0; j < 8; ++j) wf[j] = hw_e4m3x2_to_f32x2(p[j]);
}

static __device__ __forceinline__ float mxfp8_dot16_bf16(uint4 xv0, uint4 xv1, const float2 (&wf)[8]) {
    const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    float blk = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xa = __bfloat1622float2(x2a[j]);
        blk = fmaf(xa.x, wf[j].x, blk);
        blk = fmaf(xa.y, wf[j].y, blk);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xb = __bfloat1622float2(x2b[j]);
        blk = fmaf(xb.x, wf[4 + j].x, blk);
        blk = fmaf(xb.y, wf[4 + j].y, blk);
    }
    return blk;
}

static __device__ __forceinline__ float bf16_dot8_u4(uint4 xv, const float2 (&wf)[4], float acc) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(x2[j]);
        acc = fmaf(xf.x, wf[j].x, acc);
        acc = fmaf(xf.y, wf[j].y, acc);
    }
    return acc;
}

// ============================================================================
// S2: Blackwell sm_121a Tensor Core Batched GEMM (mma.sync.aligned.m16n8k16)
// for DSpark Multi-Token Speculative Verify (M=4..8) & Prefill (M=16..512)!
// ============================================================================
static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

static __device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float x, float y) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

static __device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    // PTX cvt.e4m3x2.f32 packs operand 1 into high byte [15:8] and operand 2 into low byte [7:0]
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
    return out;
#else
    __nv_fp8_e4m3 qa(a), qb(b);
    return static_cast<uint16_t>(qa.__x) | (static_cast<uint16_t>(qb.__x) << 8);
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
static __device__ __forceinline__ float dot_e4m3x4_sw(uint32_t x, uint32_t y) {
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

static __device__ __forceinline__ void mma_m16n8k32_e4m3(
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
        d0 += dot_e4m3x4_sw(qa0, qb0_c0) + dot_e4m3x4_sw(qa2, qb1_c0);
        d1 += dot_e4m3x4_sw(qa0, qb0_c1) + dot_e4m3x4_sw(qa2, qb1_c1);
        d2 += dot_e4m3x4_sw(qa1, qb0_c0) + dot_e4m3x4_sw(qa3, qb1_c0);
        d3 += dot_e4m3x4_sw(qa1, qb0_c1) + dot_e4m3x4_sw(qa3, qb1_c1);
    }
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
#endif

static __device__ __forceinline__ uint8_t qg_ue8m0_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & ((1u << 23) - 1u)) exp += 1;
    exp = min(max(exp, 0), 254);
    return static_cast<uint8_t>(exp);
}

static __device__ __forceinline__ void mma_mxf8_m16n8k32(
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
    mma_m16n8k32_e4m3(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
    const int lane = threadIdx.x & 31;
    const int tid4 = lane & 3;
    const float sfa_row0 = ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfa, lane & ~1)));
    const float sfa_row8 = ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfa, (lane & ~1) | 1)));
    const float sfb_c0   = ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfb, (tid4 * 2) << 2)));
    const float sfb_c1   = ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfb, (tid4 * 2 + 1) << 2)));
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

// Internal Tensor Core & MXFP4 GEMV launchers implemented in tc_gemm.cu / tc_gemm_mxfp4.cu
void launch_tc_batched_gemm_bf16(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                 __nv_bfloat16* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream);
void launch_tc_batched_gemm_f32(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                float* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream);
void launch_mxfp4_gemv_bf16(const __nv_bfloat16* x, const uint8_t* w_packed, const uint8_t* w_scale,
                            __nv_bfloat16* y, int M, int N, int K, bool accumulate, cudaStream_t stream);
void launch_mxfp4_gemv_f32(const __nv_bfloat16* x, const uint8_t* w_packed, const uint8_t* w_scale,
                           float* y, int M, int N, int K, bool accumulate, cudaStream_t stream);
void launch_mxfp8_tc_gemm_bf16(const __nv_bfloat16* x, const uint8_t* wd, const uint8_t* ws,
                               __nv_bfloat16* y, int M, int N, int K, bool accumulate, cudaStream_t stream);
void launch_mxfp8_tc_gemm_f32(const __nv_bfloat16* x, const uint8_t* wd, const uint8_t* ws,
                              float* y, int M, int N, int K, bool accumulate, cudaStream_t stream);
void launch_mxfp8_grouped_wo_a_tc(const __nv_bfloat16* o, const uint8_t* wd, const uint8_t* ws,
                                  __nv_bfloat16* out, int M, int n_local_groups, int o_lora_rank, int group_in_dim,
                                  cudaStream_t stream);
bool try_launch_mxfp8_128x128x64_ldm_bf16(const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd,
                                          const uint8_t* ws, __nv_bfloat16* y, int M, int N, int K,
                                          int G, int R, bool grouped, bool accumulate, cudaStream_t stream);
bool try_launch_mxfp8_128x128x64_ldm_f32(const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd,
                                         const uint8_t* ws, float* y, int M, int N, int K,
                                         bool accumulate, cudaStream_t stream);
bool try_launch_mxfp8_tma_or_splitk_bf16(const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd,
                                         const uint8_t* ws, __nv_bfloat16* y, int M, int N, int K,
                                         bool accumulate, cudaStream_t stream);
bool try_launch_mxfp8_tma_or_splitk_f32(const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd,
                                        const uint8_t* ws, float* y, int M, int N, int K,
                                        bool accumulate, cudaStream_t stream);
void release_mxfp8_tma_scratch(cudaStream_t stream);

}  // namespace detail
}  // namespace kernels
}  // namespace spark
