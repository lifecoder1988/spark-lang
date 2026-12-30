#pragma once

#include "moe_internal.cuh"
#include "spark/kernels.cuh"
#include "spark/memory.hpp"
#include "spark/pdl.cuh"

#include <cuda_fp8.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace spark {
namespace kernels {
namespace detail {

static __device__ __forceinline__ float e2m1_nibble_to_f32(uint8_t nib) {
    const uint8_t m = nib & 0x0Fu;
    return (m == 8u) ? 0.0f : hw_e2m1x2_to_f32x2(m).x;
}

static __device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    __nv_fp8_e4m3 v;
    v.__x = raw;
    return static_cast<float>(v);
}

static __device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 x = __nv_fp8_e4m3(v);
    return x.__x;
}

// Quantize a single float in [-6, 6] to nearest E2M1 nibble (exact round-to-nearest-even matching FP4)
static __device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag = 0;
    if      (a <= 0.25f) mag = 0;
    else if (a <  0.75f) mag = 1;
    else if (a <= 1.25f) mag = 2;
    else if (a <  1.75f) mag = 3;
    else if (a <= 2.50f) mag = 4;
    else if (a <  3.50f) mag = 5;
    else if (a <= 5.00f) mag = 6;
    else                 mag = 7;
    return sign | mag;
}

// Quantize a pair of floats in [-6, 6] to packed E2M1x2 byte (hardware cvt.rn.satfinite.e2m1x2.f32 on sm_121a).
static __device__ __forceinline__ uint8_t csa2_hw_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint16_t out16;
    asm("{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "cvt.u16.u8 %0, b0;\n\t"
        "}" : "=h"(out16) : "f"(b), "f"(a));
    return static_cast<uint8_t>(out16);
#else
    return static_cast<uint8_t>(f32_to_e2m1_nibble(a) | (f32_to_e2m1_nibble(b) << 4));
#endif
}

// Vectorized 16-BF16 -> 8B E2M1 + 1B E4M3 scale packer (single 128-bit load x 2 + 64-bit store).
static __device__ __forceinline__ void csa2_pack_fp4_block16(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4_8b,
    uint8_t& dst_scale) {
    float2 f[8];
    float amax = 6.0f * (1.0f / 512.0f);
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(src));
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(src) + 1);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = __bfloat1622float2(b0[i]);
            f[i + 4] = __bfloat1622float2(b1[i]);
            amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
            amax = fmaxf(amax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = make_float2(__bfloat162float(src[2 * i]), __bfloat162float(src[2 * i + 1]));
            amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
        }
    }
    const uint8_t sc_raw = f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
    const float sc = fp8_e4m3_to_f32(sc_raw);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    dst_scale = sc_raw;
    uint32_t lo32 = 0u, hi32 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t q_lo = csa2_hw_f32x2_to_e2m1x2(f[i].x * inv, f[i].y * inv);
        const uint8_t q_hi = csa2_hw_f32x2_to_e2m1x2(f[i + 4].x * inv, f[i + 4].y * inv);
        lo32 |= static_cast<uint32_t>(q_lo) << (i * 8);
        hi32 |= static_cast<uint32_t>(q_hi) << (i * 8);
    }
    if ((reinterpret_cast<uintptr_t>(dst_fp4_8b) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst_fp4_8b) = make_uint2(lo32, hi32);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst_fp4_8b[i] = static_cast<uint8_t>((lo32 >> (i * 8)) & 0xFFu);
            dst_fp4_8b[i + 4] = static_cast<uint8_t>((hi32 >> (i * 8)) & 0xFFu);
        }
    }
}

static __device__ __forceinline__ float fast_pow2_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & ((1u << 23) - 1u)) exp += 1;
    exp = min(max(exp, 0), 254);
    if (exp == 0) return __uint_as_float(0x00400000u);
    uint32_t out_bits = static_cast<uint32_t>(exp) << 23;
    return __uint_as_float(out_bits);
}

static __device__ __forceinline__ void csa2_mma_m16n8k16_bf16(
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

static __device__ __forceinline__ void csa2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

static __device__ __forceinline__ void csa2_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

static __device__ __forceinline__ void csa2_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

static __device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

template <typename ValidFn, typename KeyFn>
static __device__ __forceinline__ void csa2_radix_select_kth_u32(
    int limit, int k_keep, int tid, int* s_hist,
    ValidFn&& is_valid, KeyFn&& get_key, uint32_t& out_thresh, int& out_rem_ties) {
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ int s_wsum[8];
    uint32_t prefix = 0u;
    int rem_k = k_keep;
    bool underfull = false;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = (3 - pass) * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        s_hist[tid] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < limit; i0 += 256) {
            const int i = i0 + tid;
            bool active = false;
            uint32_t b = 0u;
            if (i < limit && is_valid(i)) {
                const uint32_t u = get_key(i);
                if (pass == 0 || (u & mask) == prefix) {
                    active = true;
                    b = (u >> shift) & 0xFFu;
                }
            }
            const uint32_t act_mask = __ballot_sync(0xFFFFFFFFu, active);
            if (active) {
                const uint32_t peer_mask = __match_any_sync(act_mask, b);
                if (lane == (__ffs(peer_mask) - 1)) atomicAdd(&s_hist[b], __popc(peer_mask));
            }
        }
        __syncthreads();
        const int val = s_hist[255 - tid];
        int inc = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, inc, off);
            if (lane >= off) inc += up;
        }
        if (lane == 31) s_wsum[wid] = inc;
        __syncthreads();
        if (wid == 0 && lane < 8) {
            int wv = s_wsum[lane];
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xFFu, wv, off);
                if (lane >= off) wv += up;
            }
            s_wsum[lane] = wv;
        }
        __syncthreads();
        if (tid == 0) { s_hist[2] = 0; }
        __syncthreads();
        const int wbase = (wid > 0) ? s_wsum[wid - 1] : 0;
        const int tot_inc = wbase + inc;
        const int tot_exc = tot_inc - val;
        if (tot_exc < rem_k && tot_inc >= rem_k) {
            s_hist[0] = 255 - tid;
            s_hist[1] = tot_exc;
            s_hist[2] = 1;
        }
        __syncthreads();
        if (s_hist[2] == 0) { underfull = true; break; }
        const uint32_t bucket = static_cast<uint32_t>(s_hist[0]);
        rem_k -= s_hist[1];
        prefix |= (bucket << shift);
        __syncthreads();
    }
    out_thresh = underfull ? 0u : prefix;
    out_rem_ties = underfull ? k_keep : rem_k;
}

bool try_launch_csa2_sparse_attn_tc(
    const __nv_bfloat16* q,
    const __nv_bfloat16* sw_kv,
    const uint8_t* comp_kv_fp4,
    const uint8_t* comp_kv_scale,
    const float* attn_sink,
    const int32_t* topk_idxs,
    __nv_bfloat16* out,
    float* partial_o,
    float* partial_ml,
    int seqlen,
    int n_heads,
    int sw_len,
    int comp_len,
    int total_topk,
    int split_k,
    float softmax_scale,
    cudaStream_t stream);

bool try_launch_csa2_batched_sparse_attn_tc(
    const __nv_bfloat16* q,
    const BatchAttnTokenDesc* descs,
    const float* attn_sink,
    __nv_bfloat16* out,
    float* partial_o,
    float* partial_ml,
    int total_tokens,
    int n_heads,
    int max_total_topk,
    int split_k,
    float softmax_scale,
    cudaStream_t stream);

}  // namespace detail
}  // namespace kernels
}  // namespace spark
