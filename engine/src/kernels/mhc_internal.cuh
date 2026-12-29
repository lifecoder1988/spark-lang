#pragma once

#include "moe_internal.cuh"
#include "spark/kernels.cuh"
#include "spark/memory.hpp"
#include "spark/pdl.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace spark {
namespace kernels {
namespace detail {

inline constexpr int kHcSplitK = 8;
inline constexpr int kHcWarpSplitK = 40;  // 24 x 40 = 960 warps = 240 CTAs = 5.0 x 48 GB10 SMs for M<=8 decode!

static __device__ __forceinline__ float hc_warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float hc_block_reduce_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = hc_warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) v = hc_warp_reduce_sum(v);
    __syncthreads();
    return v;
}

static __device__ __forceinline__ float4 hc_ld_cs_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint4 hc_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ void hc_mma_m16n8k16_bf16(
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

template <int STEPS = 4, int BLOCK_T = 256>
static __device__ __forceinline__ void hc_rmsnorm_apply_reg_vec8(
    const uint4 (&q_reg)[STEPS],
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    uint4* __restrict__ yn8,
    int tid,
    int d8,
    float rstd) {
    if (w_f32 == nullptr && w_bf16 != nullptr) {
        const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16);
        #pragma unroll
        for (int step = 0; step < STEPS; ++step) {
            const int i = tid + step * BLOCK_T;
            if (i < d8) {
                uint4 qv = q_reg[step];
                uint4 wv = __ldg(w8 + i);
                uint4 ov;
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 qf = __bfloat1622float2(q2[j]);
                    float2 wf = __bfloat1622float2(w2[j]);
                    o2[j] = __floats2bfloat162_rn((qf.x * rstd) * wf.x, (qf.y * rstd) * wf.y);
                }
                yn8[i] = ov;
            }
        }
    } else {
        const float4* wf4 = reinterpret_cast<const float4*>(w_f32);
        #pragma unroll
        for (int step = 0; step < STEPS; ++step) {
            const int i = tid + step * BLOCK_T;
            if (i < d8) {
                uint4 qv = q_reg[step];
                float4 wa = __ldg(wf4 + i * 2);
                float4 wb = __ldg(wf4 + i * 2 + 1);
                uint4 ov;
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                float2 q0 = __bfloat1622float2(q2[0]); o2[0] = __floats2bfloat162_rn((q0.x * rstd) * wa.x, (q0.y * rstd) * wa.y);
                float2 q1 = __bfloat1622float2(q2[1]); o2[1] = __floats2bfloat162_rn((q1.x * rstd) * wa.z, (q1.y * rstd) * wa.w);
                float2 q2f = __bfloat1622float2(q2[2]); o2[2] = __floats2bfloat162_rn((q2f.x * rstd) * wb.x, (q2f.y * rstd) * wb.y);
                float2 q3 = __bfloat1622float2(q2[3]); o2[3] = __floats2bfloat162_rn((q3.x * rstd) * wb.z, (q3.y * rstd) * wb.w);
                yn8[i] = ov;
            }
        }
    }
}

static __device__ __forceinline__ void hc_rmsnorm_apply_reg4_vec8(
    const uint4 (&q_reg)[4],
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    uint4* __restrict__ yn8,
    int tid,
    int d8,
    float rstd) {
    hc_rmsnorm_apply_reg_vec8<4, 256>(q_reg, w_bf16, w_f32, yn8, tid, d8, rstd);
}

static __device__ __forceinline__ void hc_rmsnorm_apply_gmem_vec8(
    uint4* __restrict__ y8,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    int d8,
    float rstd) {
    if (w_f32 == nullptr && w_bf16 != nullptr) {
        const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16);
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 qv = y8[i];
            uint4 wv = __ldg(w8 + i);
            uint4 ov;
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 qf = __bfloat1622float2(q2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                o2[j] = __floats2bfloat162_rn((qf.x * rstd) * wf.x, (qf.y * rstd) * wf.y);
            }
            y8[i] = ov;
        }
    } else {
        const float4* wf4 = reinterpret_cast<const float4*>(w_f32);
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 qv = y8[i];
            float4 wa = __ldg(wf4 + i * 2);
            float4 wb = __ldg(wf4 + i * 2 + 1);
            uint4 ov;
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
            float2 q0 = __bfloat1622float2(q2[0]); o2[0] = __floats2bfloat162_rn((q0.x * rstd) * wa.x, (q0.y * rstd) * wa.y);
            float2 q1 = __bfloat1622float2(q2[1]); o2[1] = __floats2bfloat162_rn((q1.x * rstd) * wa.z, (q1.y * rstd) * wa.w);
            float2 q2f = __bfloat1622float2(q2[2]); o2[2] = __floats2bfloat162_rn((q2f.x * rstd) * wb.x, (q2f.y * rstd) * wb.y);
            float2 q3 = __bfloat1622float2(q2[3]); o2[3] = __floats2bfloat162_rn((q3.x * rstd) * wb.z, (q3.y * rstd) * wb.w);
            y8[i] = ov;
        }
    }
}

void launch_hc_mixes_proj_multi(
    const __nv_bfloat16* x,
    const float* hc_fn,
    float* raw_mix,
    int n_tokens,
    int dim,
    int hc_mult,
    int mix_hc,
    bool aligned16,
    cudaStream_t stream);

void launch_hc_post_vec4_impl(
    const __nv_bfloat16* sub,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,
    const float* pre_mix_src,
    int n_tokens,
    int dim8,
    cudaStream_t stream);

}  // namespace detail
}  // namespace kernels
}  // namespace spark
