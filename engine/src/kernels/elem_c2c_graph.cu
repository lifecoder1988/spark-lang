#include "spark/kernels_elem.cuh"
#include "spark/pdl.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace spark {
namespace kernels {

namespace {

inline void check_elem_graph_cuda(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error at ") + file + ":" + std::to_string(line) +
                                 ": " + cudaGetErrorString(err));
    }
}

#define SPARK_ELEM_GRAPH_CHECK() check_elem_graph_cuda(cudaGetLastError(), __FILE__, __LINE__)

__device__ __forceinline__ void copy_bytes_slice_rel(
    void* __restrict__ dst,
    const void* __restrict__ src,
    size_t bytes,
    size_t tid,
    size_t stride) {
    if (bytes == 0) return;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const size_t n16 = bytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n16; i += stride) d4[i] = s4[i];
        if (tid == 0) {
            uint8_t* db = static_cast<uint8_t*>(dst);
            const uint8_t* sb = static_cast<const uint8_t*>(src);
            for (size_t i = n16 << 4; i < bytes; ++i) db[i] = sb[i];
        }
    } else {
        uint8_t* db = static_cast<uint8_t*>(dst);
        const uint8_t* sb = static_cast<const uint8_t*>(src);
        for (size_t i = tid; i < bytes; i += stride) db[i] = sb[i];
    }
}

__device__ __forceinline__ void store_release_sys_u64_rel(uint64_t* ptr, uint64_t seq) {
    const unsigned long long seq_ull = static_cast<unsigned long long>(seq);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;\n" :: "l"(ptr), "l"(seq_ull) : "memory");
#else
    __threadfence_system();
    atomicExch_system(reinterpret_cast<unsigned long long*>(ptr), seq_ull);
#endif
}

__device__ __forceinline__ uint64_t load_acquire_sys_u64_rel(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned long long val = 0;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];\n" : "=l"(val) : "l"(ptr) : "memory");
    return static_cast<uint64_t>(val);
#else
    return static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long*>(ptr));
#endif
}

__global__ void __launch_bounds__(32, 1) set_u64_device_kernel(
    uint64_t* __restrict__ dst_dev,
    uint64_t val) {
    if (threadIdx.x == 0 && dst_dev != nullptr) {
        *dst_dev = val;
    }
    pdl_trigger_next();
}

__global__ void stage_and_signal_sys_rel_kernel(
    const void* __restrict__ src0,
    void* __restrict__ dst0,
    size_t b0,
    const void* __restrict__ src1,
    void* __restrict__ dst1,
    size_t b1,
    uint64_t* __restrict__ doorbell_dev,
    const uint64_t* __restrict__ base_seq_dev,
    uint64_t rel_offset) {
    pdl_wait_producer();
    const size_t tid = threadIdx.x;
    const size_t stride = blockDim.x;
    copy_bytes_slice_rel(dst0, src0, b0, tid, stride);
    if (b1 > 0 && src1 != nullptr && dst1 != nullptr) {
        copy_bytes_slice_rel(dst1, src1, b1, tid, stride);
    }
    __syncthreads();
    if (tid == 0 && doorbell_dev != nullptr && base_seq_dev != nullptr) {
        store_release_sys_u64_rel(doorbell_dev, (*base_seq_dev) + rel_offset);
    }
}

__global__ void stage_and_signal_sys_multi_rel_kernel(
    const void* __restrict__ src0,
    void* __restrict__ dst0,
    size_t b0,
    const void* __restrict__ src1,
    void* __restrict__ dst1,
    size_t b1,
    uint64_t* __restrict__ doorbell_dev,
    const uint64_t* __restrict__ base_seq_dev,
    uint64_t rel_offset,
    uint32_t* __restrict__ blk_cnt_dev) {
    __shared__ uint32_t s_is_last;
    pdl_wait_producer();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    copy_bytes_slice_rel(dst0, src0, b0, tid, stride);
    if (b1 > 0 && src1 != nullptr && dst1 != nullptr) {
        copy_bytes_slice_rel(dst1, src1, b1, tid, stride);
    }
    __syncthreads();
    if (threadIdx.x == 0 && doorbell_dev != nullptr && blk_cnt_dev != nullptr) {
        __threadfence_system();
        const uint32_t prev = atomicAdd(blk_cnt_dev, 1u);
        s_is_last = (prev + 1u == gridDim.x) ? 1u : 0u;
        if (s_is_last) {
            *blk_cnt_dev = 0u;
            if (base_seq_dev != nullptr) {
                store_release_sys_u64_rel(doorbell_dev, (*base_seq_dev) + rel_offset);
            }
        }
    }
}

__global__ void __launch_bounds__(32, 1) c2c_wait_doorbell_rel_kernel(
    const uint64_t* __restrict__ rx_seq_dev,
    const uint64_t* __restrict__ base_seq_dev,
    uint64_t rel_offset) {
    if (threadIdx.x == 0 && rx_seq_dev != nullptr && base_seq_dev != nullptr) {
        const uint64_t target_seq = (*base_seq_dev) + rel_offset;
        for (;;) {
            const uint64_t cur = load_acquire_sys_u64_rel(rx_seq_dev);
            if (cur >= target_seq) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("nanosleep.u32 64;\n");
#endif
        }
    }
    pdl_trigger_next();
}

static __device__ __forceinline__ float sum3_ordered_rel(float self_v, float p0_v, float p1_v, int dst_rank_pos) {
    if (dst_rank_pos == 0) return (self_v + p0_v) + p1_v;
    if (dst_rank_pos == 1) return (p0_v + self_v) + p1_v;
    return (p0_v + p1_v) + self_v;
}

static __device__ __forceinline__ bool cta_wait_doorbell_opt_rel(
    const uint64_t* rx_seq_dev,
    const uint64_t* base_seq_dev,
    uint64_t seq_or_rel,
    uint32_t& s_aborted) {
    if (threadIdx.x == 0) {
        uint32_t ab = 0u;
        if (rx_seq_dev != nullptr) {
            const uint64_t target = (base_seq_dev != nullptr) ? ((*base_seq_dev) + seq_or_rel) : seq_or_rel;
            for (;;) {
                const uint64_t cur = load_acquire_sys_u64_rel(rx_seq_dev);
                if (cur == UINT64_MAX) { ab = 1u; break; }
                if (cur >= target) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("nanosleep.u32 64;\n");
#endif
            }
        }
        s_aborted = ab;
    }
    __syncthreads();
    return s_aborted == 0u;
}

static __device__ __forceinline__ void add2_bf16_slice(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ rx, size_t n, size_t tid, size_t stride) {
    if (n == 0 || !rx) return;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(rx)) & 15u) == 0u) {
        const size_t n8 = n >> 3;
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* s8 = reinterpret_cast<const uint4*>(rx);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 dv = d8[i], sv = s8[i];
            __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 df = __bfloat1622float2(d2[j]);
                const float2 sf = __bfloat1622float2(s2[j]);
                d2[j] = __floats2bfloat162_rn(df.x + sf.x, df.y + sf.y);
            }
            d8[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n8 << 3; k < n; ++k) {
                dst[k] = __float2bfloat16_rn(__bfloat162float(dst[k]) + __bfloat162float(rx[k]));
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(rx[i]));
        }
    }
}

static __device__ __forceinline__ void add3_bf16_slice(
    __nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ lo,
    const __nv_bfloat16* __restrict__ hi, size_t n, int dst_rank_pos, size_t tid, size_t stride) {
    if (n == 0 || !lo || !hi) return;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(lo) |
          reinterpret_cast<uintptr_t>(hi)) & 15u) == 0u) {
        const size_t n8 = n >> 3;
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        const uint4* a8 = reinterpret_cast<const uint4*>(lo);
        const uint4* b8 = reinterpret_cast<const uint4*>(hi);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 dv = d8[i], av = a8[i], bv = b8[i];
            __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(&dv);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 df = __bfloat1622float2(d2[j]);
                const float2 af = __bfloat1622float2(a2[j]);
                const float2 bf = __bfloat1622float2(b2[j]);
                d2[j] = __floats2bfloat162_rn(
                    sum3_ordered_rel(df.x, af.x, bf.x, dst_rank_pos),
                    sum3_ordered_rel(df.y, af.y, bf.y, dst_rank_pos));
            }
            d8[i] = dv;
        }
        if (tid == 0) {
            for (size_t k = n8 << 3; k < n; ++k) {
                dst[k] = __float2bfloat16_rn(sum3_ordered_rel(
                    __bfloat162float(dst[k]), __bfloat162float(lo[k]), __bfloat162float(hi[k]), dst_rank_pos));
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = __float2bfloat16_rn(sum3_ordered_rel(
                __bfloat162float(dst[i]), __bfloat162float(lo[i]), __bfloat162float(hi[i]), dst_rank_pos));
        }
    }
}

__global__ void c2c_wait_add2_dual_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ rx0,
    size_t c0,
    const __nv_bfloat16* __restrict__ rx1,
    size_t c1,
    const uint64_t* __restrict__ rx_seq_dev,
    const uint64_t* __restrict__ base_seq_dev,
    uint64_t seq_or_rel) {
    __shared__ uint32_t s_aborted;
    if (!cta_wait_doorbell_opt_rel(rx_seq_dev, base_seq_dev, seq_or_rel, s_aborted)) {
        pdl_trigger_next();
        return;
    }
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    add2_bf16_slice(dst, rx0, c0, tid, stride);
    if (c1 > 0 && rx1 != nullptr) add2_bf16_slice(dst + c0, rx1, c1, tid, stride);
    pdl_trigger_next();
}

__global__ void c2c_wait_add3_dual_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ lo0,
    const __nv_bfloat16* __restrict__ hi0,
    size_t c0,
    const __nv_bfloat16* __restrict__ lo1,
    const __nv_bfloat16* __restrict__ hi1,
    size_t c1,
    int dst_rank_pos,
    const uint64_t* __restrict__ rx_seq_dev,
    const uint64_t* __restrict__ base_seq_dev,
    uint64_t seq_or_rel) {
    __shared__ uint32_t s_aborted;
    if (!cta_wait_doorbell_opt_rel(rx_seq_dev, base_seq_dev, seq_or_rel, s_aborted)) {
        pdl_trigger_next();
        return;
    }
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    add3_bf16_slice(dst, lo0, hi0, c0, dst_rank_pos, tid, stride);
    if (c1 > 0 && lo1 != nullptr && hi1 != nullptr) {
        add3_bf16_slice(dst + c0, lo1, hi1, c1, dst_rank_pos, tid, stride);
    }
    pdl_trigger_next();
}

}  // namespace

void launch_set_u64_device(uint64_t* dst_dev, uint64_t val, cudaStream_t stream) {
    if (!dst_dev) return;
    launch_pdl(set_u64_device_kernel, dim3(1), dim3(32), 0, stream, dst_dev, val);
    SPARK_ELEM_GRAPH_CHECK();
}

void launch_stage_and_signal_sys_rel(
    const void* src0,
    void* dst0,
    size_t b0,
    const void* src1,
    void* dst1,
    size_t b1,
    uint64_t* doorbell_dev,
    const uint64_t* base_seq_dev,
    uint64_t rel_offset,
    cudaStream_t stream,
    uint32_t* blk_cnt_dev) {
    const size_t total_b = b0 + b1;
    if (total_b > 65536u && blk_cnt_dev != nullptr) {
        const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>(32u, (total_b + 65535u) / 65536u));
        launch_pdl(stage_and_signal_sys_multi_rel_kernel, dim3(blocks), dim3(256), 0, stream,
                   src0, dst0, b0, src1, dst1, b1, doorbell_dev, base_seq_dev, rel_offset, blk_cnt_dev);
        SPARK_ELEM_GRAPH_CHECK();
        return;
    }
    const unsigned int threads = (total_b >= 32768u) ? 512u : 256u;
    launch_pdl(stage_and_signal_sys_rel_kernel, dim3(1), dim3(threads), 0, stream,
               src0, dst0, b0, src1, dst1, b1, doorbell_dev, base_seq_dev, rel_offset);
    SPARK_ELEM_GRAPH_CHECK();
}

void launch_c2c_wait_doorbell_rel(
    const uint64_t* rx_seq_dev,
    const uint64_t* base_seq_dev,
    uint64_t rel_offset,
    cudaStream_t stream) {
    if (!rx_seq_dev || !base_seq_dev) return;
    launch_pdl(c2c_wait_doorbell_rel_kernel, dim3(1), dim3(32), 0, stream, rx_seq_dev, base_seq_dev, rel_offset);
    SPARK_ELEM_GRAPH_CHECK();
}

void launch_c2c_wait_add2_dual_bf16_rel(
    __nv_bfloat16* dst, const __nv_bfloat16* rx0, size_t c0,
    const __nv_bfloat16* rx1, size_t c1, const uint64_t* rx_seq_dev,
    const uint64_t* base_seq_dev, uint64_t rel_offset, cudaStream_t stream) {
    const size_t tot = c0 + c1;
    if (tot == 0) return;
    const unsigned int blks = static_cast<unsigned int>(std::clamp<size_t>((tot + 8191u) / 8192u, 1u, 16u));
    launch_pdl(c2c_wait_add2_dual_bf16_kernel, dim3(blks), dim3(256), 0, stream,
               dst, rx0, c0, rx1, c1, rx_seq_dev, base_seq_dev, rel_offset);
    SPARK_ELEM_GRAPH_CHECK();
}

void launch_c2c_wait_add3_dual_bf16_rel(
    __nv_bfloat16* dst, const __nv_bfloat16* lo0, const __nv_bfloat16* hi0, size_t c0,
    const __nv_bfloat16* lo1, const __nv_bfloat16* hi1, size_t c1, int dst_rank_pos,
    const uint64_t* rx_seq_dev, const uint64_t* base_seq_dev, uint64_t rel_offset, cudaStream_t stream) {
    const size_t tot = c0 + c1;
    if (tot == 0) return;
    const unsigned int blks = static_cast<unsigned int>(std::clamp<size_t>((tot + 8191u) / 8192u, 1u, 16u));
    launch_pdl(c2c_wait_add3_dual_bf16_kernel, dim3(blks), dim3(256), 0, stream,
               dst, lo0, hi0, c0, lo1, hi1, c1, dst_rank_pos, rx_seq_dev, base_seq_dev, rel_offset);
    SPARK_ELEM_GRAPH_CHECK();
}

void launch_c2c_wait_add2_dual_bf16_abs(
    __nv_bfloat16* dst, const __nv_bfloat16* rx0, size_t c0,
    const __nv_bfloat16* rx1, size_t c1, const uint64_t* rx_seq_dev,
    uint64_t target_seq, cudaStream_t stream) {
    const size_t tot = c0 + c1;
    if (tot == 0) return;
    const unsigned int blks = static_cast<unsigned int>(std::clamp<size_t>((tot + 8191u) / 8192u, 1u, 16u));
    launch_pdl(c2c_wait_add2_dual_bf16_kernel, dim3(blks), dim3(256), 0, stream,
               dst, rx0, c0, rx1, c1, rx_seq_dev, nullptr, target_seq);
    SPARK_ELEM_GRAPH_CHECK();
}

void launch_c2c_wait_add3_dual_bf16_abs(
    __nv_bfloat16* dst, const __nv_bfloat16* lo0, const __nv_bfloat16* hi0, size_t c0,
    const __nv_bfloat16* lo1, const __nv_bfloat16* hi1, size_t c1, int dst_rank_pos,
    const uint64_t* rx_seq_dev, uint64_t target_seq, cudaStream_t stream) {
    const size_t tot = c0 + c1;
    if (tot == 0) return;
    const unsigned int blks = static_cast<unsigned int>(std::clamp<size_t>((tot + 8191u) / 8192u, 1u, 16u));
    launch_pdl(c2c_wait_add3_dual_bf16_kernel, dim3(blks), dim3(256), 0, stream,
               dst, lo0, hi0, c0, lo1, hi1, c1, dst_rank_pos, rx_seq_dev, nullptr, target_seq);
    SPARK_ELEM_GRAPH_CHECK();
}

}  // namespace kernels
}  // namespace spark
