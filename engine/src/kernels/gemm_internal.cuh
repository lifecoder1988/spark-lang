#pragma once

#include "spark/kernels.cuh"
#include "spark/exl3_codebook.cuh"
#include "spark/pdl.cuh"
#include "spark/memory.hpp"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <atomic>
#include <mutex>
#include <stdexcept>

namespace spark {
namespace kernels {

namespace detail {

// L1D read-only (__ldg) FP4 table avoids 16-way __constant__ serialization on random weights!
__device__ static const float kFP4Table[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Blackwell sm_121a single-cycle hardware PTX FP8 E4M3x2 -> FP32x2 decode (200+ GB/s, zero LUT!)
__device__ __forceinline__ uint4 qg_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ float2 hw_e4m3x2_to_f32x2(uint16_t raw2) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float ue8m0_decode(uint8_t u) {
    return (u == 255) ? 0.0f : __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float fwht16_exact(float v, int lane16) {
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int stride = 1; stride < 16; stride <<= 1) {
        float peer = __shfl_xor_sync(hw_mask, v, stride);
        v = (lane16 & stride) ? (peer - v) : (v + peer);
    }
    return v * 0.25f;
}

__device__ __forceinline__ uint64_t extract_smem_u64(const uint32_t* st, int n_words, int bit_off) {
    int wi = bit_off >> 5;
    int br = bit_off & 31;
    uint32_t w0 = st[wi];
    uint32_t w1 = (wi + 1 < n_words) ? st[wi + 1] : 0u;
    uint32_t w2 = (wi + 2 < n_words) ? st[wi + 2] : 0u;
    uint32_t lo = __funnelshift_r(w0, w1, br);
    uint32_t hi = __funnelshift_r(w1, w2, br);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}


// ============================================================================
// S2: Blackwell sm_121a Tensor Core Batched GEMM (mma.sync.aligned.m16n8k16)
// for DSpark Multi-Token Speculative Verify (M=4..8) & Prefill (M=16..512)!
// Loads weights ONCE per 16 tokens (6x less BW on DSpark verify, 16x less on Prefill!)
// Grid: (ceil(N / 32), ceil(M / 16)), Block: 128 threads (4 warps, 8 rows/warp = 32 rows/block)
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float x, float y) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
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
__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
#endif

__device__ __forceinline__ uint8_t qg_ue8m0_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & ((1u << 23) - 1u)) exp += 1;
    exp = min(max(exp, 0), 254);
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ void mma_mxf8_m16n8k32(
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
#else
    (void)sfa; (void)sfb;
    mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#endif
}


// Internal Tensor Core GEMM launchers implemented in tc_gemm.cu
void launch_tc_batched_gemm_bf16(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                 __nv_bfloat16* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream);
void launch_tc_batched_gemm_f32(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                float* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream);
void launch_mxfp8_tc_gemm_bf16(const __nv_bfloat16* x, const uint8_t* wd, const uint8_t* ws,
                               __nv_bfloat16* y, int M, int N, int K, bool accumulate, cudaStream_t stream);
void launch_mxfp8_tc_gemm_f32(const __nv_bfloat16* x, const uint8_t* wd, const uint8_t* ws,
                              float* y, int M, int N, int K, bool accumulate, cudaStream_t stream);
void launch_mxfp8_grouped_wo_a_tc(const __nv_bfloat16* o, const uint8_t* wd, const uint8_t* ws,
                                  __nv_bfloat16* out, int M, int n_local_groups, int o_lora_rank, int group_in_dim,
                                  cudaStream_t stream);

}  // namespace detail
}  // namespace kernels
}  // namespace spark
