#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace spark {
namespace kernels {
namespace detail {

// L1D read-only (__ldg) FP4 E2M1 lookup table (avoids 16-way __constant__ serialization on random weights).
__device__ static const float kFP4Table[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Streaming cache-bypassing 128-bit global load (for weight matrices that should not evict activations from L2).
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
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

__device__ __forceinline__ void extract_smem_u32x2(
    const uint32_t* st, int n_words, int bit_off, uint32_t& lo, uint32_t& hi) {
    int wi = bit_off >> 5;
    int br = bit_off & 31;
    uint32_t w0 = st[wi];
    uint32_t w1 = (wi + 1 < n_words) ? st[wi + 1] : 0u;
    uint32_t w2 = (wi + 2 < n_words) ? st[wi + 2] : 0u;
    lo = __funnelshift_r(w0, w1, br);
    hi = __funnelshift_r(w1, w2, br);
}

__device__ __forceinline__ uint64_t extract_smem_u64(const uint32_t* st, int n_words, int bit_off) {
    uint32_t lo, hi;
    extract_smem_u32x2(st, n_words, bit_off, lo, hi);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

}  // namespace detail
}  // namespace kernels
}  // namespace spark
