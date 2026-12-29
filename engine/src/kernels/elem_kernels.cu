#include "spark/kernels_elem.cuh"
#include "spark/memory.hpp"
#include "spark/pdl.cuh"

#include <cstdint>

namespace spark {
namespace kernels {

namespace {

__global__ void add_bf16_inplace_vec_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n) {
    size_t n8 = n >> 3;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n8) {
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4 dv = d8[i];
        uint4 sv = s8[i];
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 df = __bfloat1622float2(d2[j]);
            float2 sf = __bfloat1622float2(s2[j]);
            d2[j] = __float22bfloat162_rn(make_float2(df.x + sf.x, df.y + sf.y));
        }
        d8[i] = dv;
    } else if (i == n8) {
        for (size_t k = n8 << 3; k < n; ++k) {
            dst[k] = __float2bfloat16_rn(__bfloat162float(dst[k]) + __bfloat162float(src[k]));
        }
    }
}

__global__ void add_bf16_inplace_scalar_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void add_f32_inplace_vec_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n) {
    size_t n4 = n >> 2;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4 dv = d4[i];
        float4 sv = s4[i];
        dv.x += sv.x; dv.y += sv.y; dv.z += sv.z; dv.w += sv.w;
        d4[i] = dv;
    } else if (i == n4) {
        for (size_t k = n4 << 2; k < n; ++k) {
            dst[k] += src[k];
        }
    }
}

__global__ void add_f32_inplace_scalar_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__device__ __forceinline__ float sum3_ordered(float d, float a, float b, int pos) {
    if (pos == 0) return (d + a) + b;
    if (pos == 1) return (a + d) + b;
    return (a + b) + d;
}

__global__ void add3_bf16_inplace_vec_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ p0,
    const __nv_bfloat16* __restrict__ p1,
    size_t n,
    int dst_rank_pos) {
    size_t n8 = n >> 3;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n8) {
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* a8 = reinterpret_cast<const uint4*>(p0);
        const uint4* b8 = reinterpret_cast<const uint4*>(p1);
        uint4 dv = d8[i];
        uint4 av = a8[i];
        uint4 bv = b8[i];
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 df = __bfloat1622float2(d2[j]);
            float2 af = __bfloat1622float2(a2[j]);
            float2 bf = __bfloat1622float2(b2[j]);
            d2[j] = __float22bfloat162_rn(make_float2(
                sum3_ordered(df.x, af.x, bf.x, dst_rank_pos),
                sum3_ordered(df.y, af.y, bf.y, dst_rank_pos)));
        }
        d8[i] = dv;
    } else if (i == n8) {
        for (size_t k = n8 << 3; k < n; ++k) {
            dst[k] = __float2bfloat16_rn(sum3_ordered(
                __bfloat162float(dst[k]), __bfloat162float(p0[k]), __bfloat162float(p1[k]), dst_rank_pos));
        }
    }
}

__global__ void add3_bf16_inplace_scalar_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ p0,
    const __nv_bfloat16* __restrict__ p1,
    size_t n,
    int dst_rank_pos) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16_rn(sum3_ordered(
            __bfloat162float(dst[i]), __bfloat162float(p0[i]), __bfloat162float(p1[i]), dst_rank_pos));
    }
}

__global__ void add3_f32_inplace_vec_kernel(
    float* __restrict__ dst,
    const float* __restrict__ p0,
    const float* __restrict__ p1,
    size_t n,
    int dst_rank_pos) {
    size_t n4 = n >> 2;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* a4 = reinterpret_cast<const float4*>(p0);
        const float4* b4 = reinterpret_cast<const float4*>(p1);
        float4 dv = d4[i];
        float4 av = a4[i];
        float4 bv = b4[i];
        dv.x = sum3_ordered(dv.x, av.x, bv.x, dst_rank_pos);
        dv.y = sum3_ordered(dv.y, av.y, bv.y, dst_rank_pos);
        dv.z = sum3_ordered(dv.z, av.z, bv.z, dst_rank_pos);
        dv.w = sum3_ordered(dv.w, av.w, bv.w, dst_rank_pos);
        d4[i] = dv;
    } else if (i == n4) {
        for (size_t k = n4 << 2; k < n; ++k) {
            dst[k] = sum3_ordered(dst[k], p0[k], p1[k], dst_rank_pos);
        }
    }
}

__global__ void add3_f32_inplace_scalar_kernel(
    float* __restrict__ dst,
    const float* __restrict__ p0,
    const float* __restrict__ p1,
    size_t n,
    int dst_rank_pos) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = sum3_ordered(dst[i], p0[i], p1[i], dst_rank_pos);
    }
}

__device__ __forceinline__ void copy_bytes_cta512(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t bytes) {
    if (bytes == 0 || !src || !dst) return;
    const int tid = threadIdx.x;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const size_t n16 = bytes >> 4;
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        uint4* d16 = reinterpret_cast<uint4*>(dst);
        for (size_t i = static_cast<size_t>(tid); i < n16; i += 512) {
            d16[i] = s16[i];
        }
        const size_t rem_base = n16 << 4;
        for (size_t k = rem_base + static_cast<size_t>(tid); k < bytes; k += 512) {
            dst[k] = src[k];
        }
    } else {
        for (size_t k = static_cast<size_t>(tid); k < bytes; k += 512) {
            dst[k] = src[k];
        }
    }
}

__device__ __forceinline__ void signal_doorbell_release_sys(uint64_t* __restrict__ doorbell_dev, uint64_t seq) {
    if (doorbell_dev == nullptr) return;
    const unsigned long long seq_ull = static_cast<unsigned long long>(seq);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;\n" :: "l"(doorbell_dev), "l"(seq_ull) : "memory");
#else
    __threadfence_system();
    atomicExch_system(reinterpret_cast<unsigned long long*>(doorbell_dev), seq_ull);
#endif
}

__device__ __forceinline__ void copy_bytes_grid512(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t bytes) {
    if (bytes == 0 || !src || !dst) return;
    const size_t gid = static_cast<size_t>(blockIdx.x) * 512u + static_cast<size_t>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * 512u;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const size_t n16 = bytes >> 4;
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        uint4* d16 = reinterpret_cast<uint4*>(dst);
        for (size_t i = gid; i < n16; i += stride) {
            d16[i] = s16[i];
        }
        const size_t rem_base = n16 << 4;
        for (size_t k = rem_base + gid; k < bytes; k += stride) {
            dst[k] = src[k];
        }
    } else {
        for (size_t k = gid; k < bytes; k += stride) {
            dst[k] = src[k];
        }
    }
}

__global__ void __launch_bounds__(512, 1) stage_and_signal_sys_kernel(
    const uint8_t* __restrict__ src0,
    uint8_t* __restrict__ dst0,
    size_t b0,
    const uint8_t* __restrict__ src1,
    uint8_t* __restrict__ dst1,
    size_t b1,
    uint64_t* __restrict__ doorbell_dev,
    uint64_t seq) {
    copy_bytes_cta512(src0, dst0, b0);
    if (b1 > 0) {
        copy_bytes_cta512(src1, dst1, b1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        signal_doorbell_release_sys(doorbell_dev, seq);
    }
}

__global__ void __launch_bounds__(512, 2) stage_and_signal_sys_multi_kernel(
    const uint8_t* __restrict__ src0,
    uint8_t* __restrict__ dst0,
    size_t b0,
    const uint8_t* __restrict__ src1,
    uint8_t* __restrict__ dst1,
    size_t b1,
    uint32_t* __restrict__ blk_cnt_dev,
    uint64_t* __restrict__ doorbell_dev,
    uint64_t seq) {
    copy_bytes_grid512(src0, dst0, b0);
    if (b1 > 0) {
        copy_bytes_grid512(src1, dst1, b1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (blk_cnt_dev != nullptr && doorbell_dev != nullptr) {
            const uint32_t prev = atomicAdd(blk_cnt_dev, 1u);
            if (prev + 1u == gridDim.x) {
                *blk_cnt_dev = 0u;
                signal_doorbell_release_sys(doorbell_dev, seq);
            }
        }
    }
}

__device__ __forceinline__ uint64_t load_acquire_sys_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned long long v = 0ULL;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr) : "memory");
    return static_cast<uint64_t>(v);
#else
    __threadfence_system();
    return *static_cast<const volatile uint64_t*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t load_acquire_sys_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *static_cast<const volatile uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ bool cta_wait_c2c_rx_or_abort(
    const uint64_t* __restrict__ rx_seq_dev,
    const uint32_t* __restrict__ abort_dev,
    uint64_t target_seq,
    uint32_t& s_aborted) {
    if (threadIdx.x == 0) {
        uint32_t aborted = 0u;
        if (rx_seq_dev != nullptr) {
            for (;;) {
                const uint64_t cur = load_acquire_sys_u64(rx_seq_dev);
                if (cur >= target_seq) {
                    if (cur == UINT64_MAX || (abort_dev != nullptr && load_acquire_sys_u32(abort_dev) != 0u)) {
                        aborted = 1u;
                    }
                    break;
                }
                if (abort_dev != nullptr && load_acquire_sys_u32(abort_dev) != 0u) {
                    aborted = 1u;
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("nanosleep.u32 64;\n");
#endif
            }
        }
        s_aborted = aborted;
    }
    __syncthreads();
    return s_aborted == 0u;
}

__global__ void c2c_wait_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n,
    const uint64_t* __restrict__ rx_seq_dev,
    const uint32_t* __restrict__ abort_dev,
    uint64_t target_seq,
    bool vec8) {
    __shared__ uint32_t s_aborted;
    if (!cta_wait_c2c_rx_or_abort(rx_seq_dev, abort_dev, target_seq, s_aborted)) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (vec8) {
        const size_t n8 = n >> 3;
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 dv = d8[i];
            const uint4 sv = s8[i];
            __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 df = __bfloat1622float2(d2[j]);
                const float2 sf = __bfloat1622float2(s2[j]);
                d2[j] = __float22bfloat162_rn(make_float2(df.x + sf.x, df.y + sf.y));
            }
            d8[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n8 << 3; k < n; ++k) {
                dst[k] = __float2bfloat16_rn(__bfloat162float(dst[k]) + __bfloat162float(src[k]));
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
        }
    }
}

__global__ void c2c_wait_add_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n,
    const uint64_t* __restrict__ rx_seq_dev,
    const uint32_t* __restrict__ abort_dev,
    uint64_t target_seq,
    bool vec4) {
    __shared__ uint32_t s_aborted;
    if (!cta_wait_c2c_rx_or_abort(rx_seq_dev, abort_dev, target_seq, s_aborted)) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (vec4) {
        const size_t n4 = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (size_t i = tid; i < n4; i += stride) {
            float4 dv = d4[i];
            const float4 sv = s4[i];
            dv.x += sv.x; dv.y += sv.y; dv.z += sv.z; dv.w += sv.w;
            d4[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n4 << 2; k < n; ++k) dst[k] += src[k];
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] += src[i];
        }
    }
}

__global__ void c2c_wait_add3_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ p0,
    const __nv_bfloat16* __restrict__ p1,
    size_t n,
    int dst_rank_pos,
    const uint64_t* __restrict__ rx_seq_dev,
    const uint32_t* __restrict__ abort_dev,
    uint64_t target_seq,
    bool vec8) {
    __shared__ uint32_t s_aborted;
    if (!cta_wait_c2c_rx_or_abort(rx_seq_dev, abort_dev, target_seq, s_aborted)) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (vec8) {
        const size_t n8 = n >> 3;
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* a8 = reinterpret_cast<const uint4*>(p0);
        const uint4* b8 = reinterpret_cast<const uint4*>(p1);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 dv = d8[i];
            const uint4 av = a8[i];
            const uint4 bv = b8[i];
            __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 df = __bfloat1622float2(d2[j]);
                const float2 af = __bfloat1622float2(a2[j]);
                const float2 bf = __bfloat1622float2(b2[j]);
                d2[j] = __float22bfloat162_rn(make_float2(
                    sum3_ordered(df.x, af.x, bf.x, dst_rank_pos),
                    sum3_ordered(df.y, af.y, bf.y, dst_rank_pos)));
            }
            d8[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n8 << 3; k < n; ++k) {
                dst[k] = __float2bfloat16_rn(sum3_ordered(
                    __bfloat162float(dst[k]), __bfloat162float(p0[k]), __bfloat162float(p1[k]), dst_rank_pos));
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = __float2bfloat16_rn(sum3_ordered(
                __bfloat162float(dst[i]), __bfloat162float(p0[i]), __bfloat162float(p1[i]), dst_rank_pos));
        }
    }
}

__global__ void c2c_wait_add3_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ p0,
    const float* __restrict__ p1,
    size_t n,
    int dst_rank_pos,
    const uint64_t* __restrict__ rx_seq_dev,
    const uint32_t* __restrict__ abort_dev,
    uint64_t target_seq,
    bool vec4) {
    __shared__ uint32_t s_aborted;
    if (!cta_wait_c2c_rx_or_abort(rx_seq_dev, abort_dev, target_seq, s_aborted)) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (vec4) {
        const size_t n4 = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* a4 = reinterpret_cast<const float4*>(p0);
        const float4* b4 = reinterpret_cast<const float4*>(p1);
        for (size_t i = tid; i < n4; i += stride) {
            float4 dv = d4[i];
            const float4 av = a4[i];
            const float4 bv = b4[i];
            dv.x = sum3_ordered(dv.x, av.x, bv.x, dst_rank_pos);
            dv.y = sum3_ordered(dv.y, av.y, bv.y, dst_rank_pos);
            dv.z = sum3_ordered(dv.z, av.z, bv.z, dst_rank_pos);
            dv.w = sum3_ordered(dv.w, av.w, bv.w, dst_rank_pos);
            d4[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n4 << 2; k < n; ++k) {
                dst[k] = sum3_ordered(dst[k], p0[k], p1[k], dst_rank_pos);
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = sum3_ordered(dst[i], p0[i], p1[i], dst_rank_pos);
        }
    }
}

__global__ void __launch_bounds__(32, 1) c2c_wait_doorbell_kernel(
    const uint64_t* __restrict__ rx_seq_dev,
    uint64_t target_seq) {
    if (threadIdx.x == 0 && rx_seq_dev != nullptr) {
        for (;;) {
            const uint64_t cur = load_acquire_sys_u64(rx_seq_dev);
            if (cur >= target_seq) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("nanosleep.u32 64;\n");
#endif
        }
    }
    pdl_trigger_next();
}

__device__ __forceinline__ void add2_bf16_slice(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n,
    size_t tid,
    size_t stride) {
    if (n == 0) return;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const size_t n8 = n >> 3;
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 dv = d8[i];
            const uint4 sv = s8[i];
            __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 df = __bfloat1622float2(d2[j]);
                const float2 sf = __bfloat1622float2(s2[j]);
                d2[j] = __float22bfloat162_rn(make_float2(df.x + sf.x, df.y + sf.y));
            }
            d8[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n8 << 3; k < n; ++k) {
                dst[k] = __float2bfloat16_rn(__bfloat162float(dst[k]) + __bfloat162float(src[k]));
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
        }
    }
}

__device__ __forceinline__ void add2_f32_slice(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n,
    size_t tid,
    size_t stride) {
    if (n == 0) return;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const size_t n4 = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (size_t i = tid; i < n4; i += stride) {
            float4 dv = d4[i];
            const float4 sv = s4[i];
            dv.x += sv.x; dv.y += sv.y; dv.z += sv.z; dv.w += sv.w;
            d4[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n4 << 2; k < n; ++k) dst[k] += src[k];
        }
    } else {
        for (size_t i = tid; i < n; i += stride) dst[i] += src[i];
    }
}

__device__ __forceinline__ void add3_bf16_slice(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ p0,
    const __nv_bfloat16* __restrict__ p1,
    size_t n,
    int dst_rank_pos,
    size_t tid,
    size_t stride) {
    if (n == 0) return;
    const uintptr_t al = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(p0) | reinterpret_cast<uintptr_t>(p1);
    if ((al & 15u) == 0u) {
        const size_t n8 = n >> 3;
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* a8 = reinterpret_cast<const uint4*>(p0);
        const uint4* b8 = reinterpret_cast<const uint4*>(p1);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 dv = d8[i];
            const uint4 av = a8[i];
            const uint4 bv = b8[i];
            __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 df = __bfloat1622float2(d2[j]);
                const float2 af = __bfloat1622float2(a2[j]);
                const float2 bf = __bfloat1622float2(b2[j]);
                d2[j] = __float22bfloat162_rn(make_float2(
                    sum3_ordered(df.x, af.x, bf.x, dst_rank_pos),
                    sum3_ordered(df.y, af.y, bf.y, dst_rank_pos)));
            }
            d8[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n8 << 3; k < n; ++k) {
                dst[k] = __float2bfloat16_rn(sum3_ordered(
                    __bfloat162float(dst[k]), __bfloat162float(p0[k]), __bfloat162float(p1[k]), dst_rank_pos));
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = __float2bfloat16_rn(sum3_ordered(
                __bfloat162float(dst[i]), __bfloat162float(p0[i]), __bfloat162float(p1[i]), dst_rank_pos));
        }
    }
}

__device__ __forceinline__ void add3_f32_slice(
    float* __restrict__ dst,
    const float* __restrict__ p0,
    const float* __restrict__ p1,
    size_t n,
    int dst_rank_pos,
    size_t tid,
    size_t stride) {
    if (n == 0) return;
    const uintptr_t al = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(p0) | reinterpret_cast<uintptr_t>(p1);
    if ((al & 15u) == 0u) {
        const size_t n4 = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* a4 = reinterpret_cast<const float4*>(p0);
        const float4* b4 = reinterpret_cast<const float4*>(p1);
        for (size_t i = tid; i < n4; i += stride) {
            float4 dv = d4[i];
            const float4 av = a4[i];
            const float4 bv = b4[i];
            dv.x = sum3_ordered(dv.x, av.x, bv.x, dst_rank_pos);
            dv.y = sum3_ordered(dv.y, av.y, bv.y, dst_rank_pos);
            dv.z = sum3_ordered(dv.z, av.z, bv.z, dst_rank_pos);
            dv.w = sum3_ordered(dv.w, av.w, bv.w, dst_rank_pos);
            d4[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n4 << 2; k < n; ++k) dst[k] = sum3_ordered(dst[k], p0[k], p1[k], dst_rank_pos);
        }
    } else {
        for (size_t i = tid; i < n; i += stride) dst[i] = sum3_ordered(dst[i], p0[i], p1[i], dst_rank_pos);
    }
}

__global__ void c2c_add2_dual_bf16_kernel(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ rx0, size_t c0,
    const __nv_bfloat16* __restrict__ rx1, size_t c1, const uint64_t* __restrict__ rx_seq_dev) {
    pdl_wait_producer();
    if (rx_seq_dev && load_acquire_sys_u64(rx_seq_dev) == UINT64_MAX) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    add2_bf16_slice(dst, rx0, c0, tid, stride);
    if (c1 > 0 && rx1 != nullptr) add2_bf16_slice(dst + c0, rx1, c1, tid, stride);
}

__global__ void c2c_add2_dual_f32_kernel(
    float* __restrict__ dst, const float* __restrict__ rx0, size_t c0,
    const float* __restrict__ rx1, size_t c1, const uint64_t* __restrict__ rx_seq_dev) {
    pdl_wait_producer();
    if (rx_seq_dev && load_acquire_sys_u64(rx_seq_dev) == UINT64_MAX) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    add2_f32_slice(dst, rx0, c0, tid, stride);
    if (c1 > 0 && rx1 != nullptr) add2_f32_slice(dst + c0, rx1, c1, tid, stride);
}

__global__ void c2c_add3_dual_bf16_kernel(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ lo0, const __nv_bfloat16* __restrict__ hi0, size_t c0,
    const __nv_bfloat16* __restrict__ lo1, const __nv_bfloat16* __restrict__ hi1, size_t c1,
    int dst_rank_pos, const uint64_t* __restrict__ rx_seq_dev) {
    pdl_wait_producer();
    if (rx_seq_dev && load_acquire_sys_u64(rx_seq_dev) == UINT64_MAX) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    add3_bf16_slice(dst, lo0, hi0, c0, dst_rank_pos, tid, stride);
    if (c1 > 0 && lo1 != nullptr && hi1 != nullptr) add3_bf16_slice(dst + c0, lo1, hi1, c1, dst_rank_pos, tid, stride);
}

__global__ void c2c_add3_dual_f32_kernel(
    float* __restrict__ dst, const float* __restrict__ lo0, const float* __restrict__ hi0, size_t c0,
    const float* __restrict__ lo1, const float* __restrict__ hi1, size_t c1,
    int dst_rank_pos, const uint64_t* __restrict__ rx_seq_dev) {
    pdl_wait_producer();
    if (rx_seq_dev && load_acquire_sys_u64(rx_seq_dev) == UINT64_MAX) return;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    add3_f32_slice(dst, lo0, hi0, c0, dst_rank_pos, tid, stride);
    if (c1 > 0 && lo1 != nullptr && hi1 != nullptr) add3_f32_slice(dst + c0, lo1, hi1, c1, dst_rank_pos, tid, stride);
}

__global__ void c2c_copy2_bytes_kernel(
    uint8_t* __restrict__ dst0, const uint8_t* __restrict__ src0, size_t b0,
    uint8_t* __restrict__ dst1, const uint8_t* __restrict__ src1, size_t b1,
    const uint64_t* __restrict__ rx_seq_dev) {
    pdl_wait_producer();
    if (rx_seq_dev && load_acquire_sys_u64(rx_seq_dev) == UINT64_MAX) return;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    auto copy_one = [&](uint8_t* d, const uint8_t* s, size_t bytes) {
        if (bytes == 0 || !d || !s) return;
        if (((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(s)) & 15u) == 0u) {
            const size_t n16 = bytes >> 4;
            uint4* d16 = reinterpret_cast<uint4*>(d);
            const uint4* s16 = reinterpret_cast<const uint4*>(s);
            for (size_t i = gid; i < n16; i += stride) d16[i] = s16[i];
            for (size_t k = (n16 << 4) + gid; k < bytes; k += stride) d[k] = s[k];
        } else {
            for (size_t k = gid; k < bytes; k += stride) d[k] = s[k];
        }
    };
    copy_one(dst0, src0, b0);
    copy_one(dst1, src1, b1);
}

}  // namespace

void launch_add_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    size_t n,
    cudaStream_t stream) {
    if (n == 0) return;
    constexpr int threads = 256;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        size_t n8 = n >> 3;
        size_t work = n8 + ((n & 7u) ? 1u : 0u);
        int blocks = static_cast<int>((work + threads - 1) / threads);
        add_bf16_inplace_vec_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
        SPARK_KERNEL_CHECK();
    } else {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        add_bf16_inplace_scalar_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
        SPARK_KERNEL_CHECK();
    }
}

void launch_add_f32_inplace(
    float* dst,
    const float* src,
    size_t n,
    cudaStream_t stream) {
    if (n == 0) return;
    constexpr int threads = 256;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        size_t n4 = n >> 2;
        size_t work = n4 + ((n & 3u) ? 1u : 0u);
        int blocks = static_cast<int>((work + threads - 1) / threads);
        add_f32_inplace_vec_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
        SPARK_KERNEL_CHECK();
    } else {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        add_f32_inplace_scalar_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
        SPARK_KERNEL_CHECK();
    }
}

void launch_add3_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* p0,
    const __nv_bfloat16* p1,
    size_t n,
    int dst_rank_pos,
    cudaStream_t stream) {
    if (n == 0) return;
    constexpr int threads = 256;
    uintptr_t align_or = reinterpret_cast<uintptr_t>(dst) |
                         reinterpret_cast<uintptr_t>(p0) |
                         reinterpret_cast<uintptr_t>(p1);
    if ((align_or & 15u) == 0u) {
        size_t n8 = n >> 3;
        size_t work = n8 + ((n & 7u) ? 1u : 0u);
        int blocks = static_cast<int>((work + threads - 1) / threads);
        add3_bf16_inplace_vec_kernel<<<blocks, threads, 0, stream>>>(dst, p0, p1, n, dst_rank_pos);
        SPARK_KERNEL_CHECK();
    } else {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        add3_bf16_inplace_scalar_kernel<<<blocks, threads, 0, stream>>>(dst, p0, p1, n, dst_rank_pos);
        SPARK_KERNEL_CHECK();
    }
}

void launch_add3_f32_inplace(
    float* dst,
    const float* p0,
    const float* p1,
    size_t n,
    int dst_rank_pos,
    cudaStream_t stream) {
    if (n == 0) return;
    constexpr int threads = 256;
    uintptr_t align_or = reinterpret_cast<uintptr_t>(dst) |
                         reinterpret_cast<uintptr_t>(p0) |
                         reinterpret_cast<uintptr_t>(p1);
    if ((align_or & 15u) == 0u) {
        size_t n4 = n >> 2;
        size_t work = n4 + ((n & 3u) ? 1u : 0u);
        int blocks = static_cast<int>((work + threads - 1) / threads);
        add3_f32_inplace_vec_kernel<<<blocks, threads, 0, stream>>>(dst, p0, p1, n, dst_rank_pos);
        SPARK_KERNEL_CHECK();
    } else {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        add3_f32_inplace_scalar_kernel<<<blocks, threads, 0, stream>>>(dst, p0, p1, n, dst_rank_pos);
        SPARK_KERNEL_CHECK();
    }
}

void launch_stage_and_signal_sys(
    const void* src0,
    void* dst0,
    size_t b0,
    const void* src1,
    void* dst1,
    size_t b1,
    uint64_t* doorbell_dev,
    uint64_t seq,
    cudaStream_t stream,
    uint32_t* blk_cnt_dev) {
    const size_t total_b = b0 + b1;
    if ((blk_cnt_dev != nullptr || doorbell_dev == nullptr) && total_b > 65536u) {
        const size_t want_blks = (total_b + 65535u) / 65536u;
        const int n_blocks = static_cast<int>(want_blks > 32u ? 32u : (want_blks < 2u ? 2u : want_blks));
        stage_and_signal_sys_multi_kernel<<<n_blocks, 512, 0, stream>>>(
            static_cast<const uint8_t*>(src0),
            static_cast<uint8_t*>(dst0),
            b0,
            static_cast<const uint8_t*>(src1),
            static_cast<uint8_t*>(dst1),
            b1,
            blk_cnt_dev,
            doorbell_dev,
            seq);
        SPARK_KERNEL_CHECK();
        return;
    }
    stage_and_signal_sys_kernel<<<1, 512, 0, stream>>>(
        static_cast<const uint8_t*>(src0),
        static_cast<uint8_t*>(dst0),
        b0,
        static_cast<const uint8_t*>(src1),
        static_cast<uint8_t*>(dst1),
        b1,
        doorbell_dev,
        seq);
    SPARK_KERNEL_CHECK();
}

void launch_c2c_wait_and_add_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    size_t n,
    const uint64_t* rx_seq_dev,
    const uint32_t* abort_dev,
    uint64_t target_seq,
    cudaStream_t stream) {
    if (n == 0) return;
    constexpr int threads = 256;
    const bool vec8 = (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u);
    const size_t work = vec8 ? ((n >> 3) + ((n & 7u) ? 1u : 0u)) : n;
    const size_t raw_blocks = (work + threads - 1) / threads;
    const int blocks = static_cast<int>(raw_blocks > 192u ? 192u : (raw_blocks < 1u ? 1u : raw_blocks));
    c2c_wait_add_bf16_kernel<<<blocks, threads, 0, stream>>>(
        dst, src, n, rx_seq_dev, abort_dev, target_seq, vec8);
    SPARK_KERNEL_CHECK();
}

void launch_c2c_wait_and_add_f32_inplace(
    float* dst,
    const float* src,
    size_t n,
    const uint64_t* rx_seq_dev,
    const uint32_t* abort_dev,
    uint64_t target_seq,
    cudaStream_t stream) {
    if (n == 0) return;
    constexpr int threads = 256;
    const bool vec4 = (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u);
    const size_t work = vec4 ? ((n >> 2) + ((n & 3u) ? 1u : 0u)) : n;
    const size_t raw_blocks = (work + threads - 1) / threads;
    const int blocks = static_cast<int>(raw_blocks > 192u ? 192u : (raw_blocks < 1u ? 1u : raw_blocks));
    c2c_wait_add_f32_kernel<<<blocks, threads, 0, stream>>>(
        dst, src, n, rx_seq_dev, abort_dev, target_seq, vec4);
    SPARK_KERNEL_CHECK();
}

void launch_c2c_wait_and_add3_bf16_inplace(
    __nv_bfloat16* dst,
    const __nv_bfloat16* p0,
    const __nv_bfloat16* p1,
    size_t n,
    int dst_rank_pos,
    const uint64_t* rx_seq_dev,
    const uint32_t* abort_dev,
    uint64_t target_seq,
    cudaStream_t stream) {
    if (n == 0) return;
    constexpr int threads = 256;
    const uintptr_t align_or = reinterpret_cast<uintptr_t>(dst) |
                               reinterpret_cast<uintptr_t>(p0) |
                               reinterpret_cast<uintptr_t>(p1);
    const bool vec8 = ((align_or & 15u) == 0u);
    const size_t work = vec8 ? ((n >> 3) + ((n & 7u) ? 1u : 0u)) : n;
    const size_t raw_blocks = (work + threads - 1) / threads;
    const int blocks = static_cast<int>(raw_blocks > 192u ? 192u : (raw_blocks < 1u ? 1u : raw_blocks));
    c2c_wait_add3_bf16_kernel<<<blocks, threads, 0, stream>>>(
        dst, p0, p1, n, dst_rank_pos, rx_seq_dev, abort_dev, target_seq, vec8);
    SPARK_KERNEL_CHECK();
}

void launch_c2c_wait_and_add3_f32_inplace(
    float* dst,
    const float* p0,
    const float* p1,
    size_t n,
    int dst_rank_pos,
    const uint64_t* rx_seq_dev,
    const uint32_t* abort_dev,
    uint64_t target_seq,
    cudaStream_t stream) {
    if (n == 0) return;
    constexpr int threads = 256;
    const uintptr_t align_or = reinterpret_cast<uintptr_t>(dst) |
                               reinterpret_cast<uintptr_t>(p0) |
                               reinterpret_cast<uintptr_t>(p1);
    const bool vec4 = ((align_or & 15u) == 0u);
    const size_t work = vec4 ? ((n >> 2) + ((n & 3u) ? 1u : 0u)) : n;
    const size_t raw_blocks = (work + threads - 1) / threads;
    const int blocks = static_cast<int>(raw_blocks > 192u ? 192u : (raw_blocks < 1u ? 1u : raw_blocks));
    c2c_wait_add3_f32_kernel<<<blocks, threads, 0, stream>>>(
        dst, p0, p1, n, dst_rank_pos, rx_seq_dev, abort_dev, target_seq, vec4);
    SPARK_KERNEL_CHECK();
}

void launch_c2c_wait_doorbell(const uint64_t* rx_seq_dev, uint64_t target_seq, cudaStream_t stream) {
    launch_pdl(c2c_wait_doorbell_kernel, dim3(1), dim3(32), 0, stream, rx_seq_dev, target_seq);
}

static inline int dual_reduce_blocks(size_t max_c, size_t vec_shift) {
    constexpr size_t kThreads = 256;
    const size_t work = (max_c >> vec_shift) + 1u;
    const size_t raw = (work + kThreads - 1u) / kThreads;
    return static_cast<int>(raw > 192u ? 192u : (raw < 1u ? 1u : raw));
}

void launch_c2c_add2_dual_bf16_inplace(
    __nv_bfloat16* dst, const __nv_bfloat16* rx0, size_t c0,
    const __nv_bfloat16* rx1, size_t c1, const uint64_t* rx_seq_dev, cudaStream_t stream) {
    if (c0 == 0 && c1 == 0) return;
    const int blocks = dual_reduce_blocks(c0 > c1 ? c0 : c1, 3u);
    launch_pdl(c2c_add2_dual_bf16_kernel, dim3(blocks), dim3(256), 0, stream, dst, rx0, c0, rx1, c1, rx_seq_dev);
}

void launch_c2c_add2_dual_f32_inplace(
    float* dst, const float* rx0, size_t c0,
    const float* rx1, size_t c1, const uint64_t* rx_seq_dev, cudaStream_t stream) {
    if (c0 == 0 && c1 == 0) return;
    const int blocks = dual_reduce_blocks(c0 > c1 ? c0 : c1, 2u);
    launch_pdl(c2c_add2_dual_f32_kernel, dim3(blocks), dim3(256), 0, stream, dst, rx0, c0, rx1, c1, rx_seq_dev);
}

void launch_c2c_add3_dual_bf16_inplace(
    __nv_bfloat16* dst, const __nv_bfloat16* lo0, const __nv_bfloat16* hi0, size_t c0,
    const __nv_bfloat16* lo1, const __nv_bfloat16* hi1, size_t c1,
    int dst_rank_pos, const uint64_t* rx_seq_dev, cudaStream_t stream) {
    if (c0 == 0 && c1 == 0) return;
    const int blocks = dual_reduce_blocks(c0 > c1 ? c0 : c1, 3u);
    launch_pdl(c2c_add3_dual_bf16_kernel, dim3(blocks), dim3(256), 0, stream,
               dst, lo0, hi0, c0, lo1, hi1, c1, dst_rank_pos, rx_seq_dev);
}

void launch_c2c_add3_dual_f32_inplace(
    float* dst, const float* lo0, const float* hi0, size_t c0,
    const float* lo1, const float* hi1, size_t c1,
    int dst_rank_pos, const uint64_t* rx_seq_dev, cudaStream_t stream) {
    if (c0 == 0 && c1 == 0) return;
    const int blocks = dual_reduce_blocks(c0 > c1 ? c0 : c1, 2u);
    launch_pdl(c2c_add3_dual_f32_kernel, dim3(blocks), dim3(256), 0, stream,
               dst, lo0, hi0, c0, lo1, hi1, c1, dst_rank_pos, rx_seq_dev);
}

void launch_c2c_copy2_bytes(
    void* dst0, const void* src0, size_t b0,
    void* dst1, const void* src1, size_t b1,
    const uint64_t* rx_seq_dev, cudaStream_t stream) {
    if (b0 == 0 && b1 == 0) return;
    const int blocks = dual_reduce_blocks(b0 > b1 ? b0 : b1, 4u);
    launch_pdl(c2c_copy2_bytes_kernel, dim3(blocks), dim3(256), 0, stream,
               static_cast<uint8_t*>(dst0), static_cast<const uint8_t*>(src0), b0,
               static_cast<uint8_t*>(dst1), static_cast<const uint8_t*>(src1), b1, rx_seq_dev);
}

}  // namespace kernels
}  // namespace spark
