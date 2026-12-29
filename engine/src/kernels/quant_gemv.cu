#include "gemm_internal.cuh"
#include "moe_internal.cuh"

#include <algorithm>

namespace spark {
namespace kernels {
using namespace detail;

namespace {

// ============================================================================
// High-MLP Multi-Row-per-Warp Vectorized 128-bit GEMV for BF16, FP32, FP16, MXFP8
// ============================================================================

template <typename OutT, int ROWS_PER_WARP>
__global__ void bf16_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int row_base = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    int row_m    = blockIdx.y;
    if (row_base >= N || row_m >= M) return;

    const __nv_bfloat16* xm = x + static_cast<size_t>(row_m) * K;
    const bool use_vec4 = ((K & 7) == 0) &&
                          (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0);
    int k8 = use_vec4 ? (K >> 3) : 0;

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    if (use_vec4) {
        const uint4* xm4 = reinterpret_cast<const uint4*>(xm);
        for (int i = lane; i < k8; i += 32) {
            uint4 xv = xm4[i];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) xf[j] = __bfloat1622float2(x2[j]);

            uint4 wv[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int rn = row_base + r;
                if (rn < N) {
                    wv[r] = qg_ld_cs_u4(reinterpret_cast<const uint4*>(w + static_cast<size_t>(rn) * K) + i);
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (row_base + r < N) acc[r] = bf16_dot8_u4(wv[r], xf, acc[r]);
            }
        }
    }
    int rem_start = k8 << 3;
    for (int k = rem_start + lane; k < K; k += 32) {
        float xv = __bfloat162float(xm[k]);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int rn = row_base + r;
            if (rn < N) acc[r] = fmaf(xv, __bfloat162float(w[static_cast<size_t>(rn) * K + k]), acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int rn = row_base + r;
        if (rn < N) {
            float v = warp_sum(acc[r]);
            if (lane == 0) gemm_store_idx(y, static_cast<size_t>(row_m) * N + rn, v, accumulate);
        }
    }
}

template <typename OutT>
__global__ void fp32_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row_n   = blockIdx.x * 4 + warp_id;
    int row_m   = blockIdx.y;
    if (row_n >= N || row_m >= M) return;

    const __nv_bfloat16* xm = x + static_cast<size_t>(row_m) * K;
    const float* wn = w + static_cast<size_t>(row_n) * K;

    float acc = 0.0f;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(wn) & 15u) == 0u);
    if ((K & 7) == 0 && aligned16) {
        const int k8 = K >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(xm);
        const float4* w4 = reinterpret_cast<const float4*>(wn);
        for (int i = lane; i < k8; i += 32) {
            uint4 xv = __ldg(x8 + i);
            float4 wv0 = __ldg(w4 + i * 2);
            float4 wv1 = __ldg(w4 + i * 2 + 1);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 a0 = __bfloat1622float2(x2[0]);
            float2 a1 = __bfloat1622float2(x2[1]);
            float2 a2 = __bfloat1622float2(x2[2]);
            float2 a3 = __bfloat1622float2(x2[3]);
            acc = fmaf(a0.x, wv0.x, acc); acc = fmaf(a0.y, wv0.y, acc);
            acc = fmaf(a1.x, wv0.z, acc); acc = fmaf(a1.y, wv0.w, acc);
            acc = fmaf(a2.x, wv1.x, acc); acc = fmaf(a2.y, wv1.y, acc);
            acc = fmaf(a3.x, wv1.z, acc); acc = fmaf(a3.y, wv1.w, acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(xm[k]), __ldg(wn + k), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) gemm_store_idx(y, static_cast<size_t>(row_m) * N + row_n, acc, accumulate);
}

// Per-stream deterministic Split-K partial scratch (max M=8, N=1280 @ SK=4, or N<=384 @ SK=8, or N<=64 @ SK=16 ->
// 160 KiB/stream, zero atomicAdd, CUDA-Graph safe, race-free across concurrent streams!).
constexpr int kGemvSplitK = 4;
constexpr int kGemvSplitKMaxM = 8;
constexpr int kGemvSplitKMaxN = 1280;
struct GemvSplitKScratch {
    static constexpr int kMaxStreams = 16;
    struct Slot {
        bool used = false;
        cudaStream_t stream = nullptr;
        float* buf = nullptr;
    };
    Slot slots[kMaxStreams];
    std::mutex mu;

    float* get(cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < kMaxStreams; ++i) {
            if (slots[i].used && slots[i].stream == stream) return slots[i].buf;
        }
        for (int i = 0; i < kMaxStreams; ++i) {
            if (!slots[i].used) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
                    return nullptr;
                }
                float* p = nullptr;
                size_t bytes = static_cast<size_t>(kGemvSplitKMaxM) * kGemvSplitKMaxN * kGemvSplitK * sizeof(float);
                if (cudaMalloc(&p, bytes) != cudaSuccess) {
                    cudaGetLastError();
                    return nullptr;
                }
                slots[i].stream = stream;
                slots[i].buf = p;
                slots[i].used = true;
                return p;
            }
        }
        return nullptr;
    }

    void release(cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < kMaxStreams; ++i) {
            if (slots[i].used && slots[i].stream == stream) {
                (void)cudaStreamSynchronize(stream);
                if (slots[i].buf) { (void)cudaFree(slots[i].buf); slots[i].buf = nullptr; }
                slots[i].stream = nullptr;
                slots[i].used = false;
            }
        }
    }
};
static GemvSplitKScratch g_gemv_splitk_scratch;

template <typename OutT, int SPLIT_K>
__global__ void gemv_splitk_reduce_kernel(
    const float* __restrict__ partial,
    OutT* __restrict__ y,
    int total,
    bool accumulate) {
    pdl_wait_producer();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float* p = partial + static_cast<size_t>(i) * SPLIT_K;
        float s = 0.0f;
        if constexpr (SPLIT_K >= 4 && (SPLIT_K % 4 == 0)) {
            const float4* p4 = reinterpret_cast<const float4*>(p);
            #pragma unroll
            for (int k4 = 0; k4 < SPLIT_K / 4; ++k4) {
                const float4 v = p4[k4];
                s += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < SPLIT_K; ++k) s += p[k];
        }
        gemm_store_idx(y, static_cast<size_t>(i), s, accumulate);
    }
    pdl_trigger_next();
}

template <int M_TILE, int SPLIT_K = kGemvSplitK>
__global__ void mxfp8_batched_gemv_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ partial,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 4 + warp_id;
    const int ks      = blockIdx.y;
    pdl_wait_producer();
    if (row_n < N) {
        const int k_blocks = (K + 31) >> 5;
        const uint8_t* srow = w_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
        const int n_chunks16 = K >> 4;
        const int c_chunk = (n_chunks16 + SPLIT_K - 1) / SPLIT_K;
        const int c_beg = ks * c_chunk;
        const int c_end = min(n_chunks16, c_beg + c_chunk);
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);
        const uint4* x_base = reinterpret_cast<const uint4*>(x);
        const size_t x_stride = static_cast<size_t>(K) >> 3;

        float acc[M_TILE];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

        if (c_beg + lane < c_end) {
            uint4 wv = qg_ld_cs_u4(w_ptr + c_beg + lane);
            uint8_t sc_b = __ldg(srow + ((c_beg + lane) >> 1));
            for (int ci = c_beg + lane; ci < c_end; ci += 32) {
                const int nci = ci + 32;
                uint4 wv_n = make_uint4(0, 0, 0, 0);
                uint8_t sc_n = 255u;
                if (nci < c_end) {
                    wv_n = qg_ld_cs_u4(w_ptr + nci);
                    sc_n = __ldg(srow + (nci >> 1));
                }
                float sc = ue8m0_decode(sc_b);
                float2 wf[8];
                mxfp8_decode_u4(wv, wf);

                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        const uint4* xm8 = x_base + static_cast<size_t>(m) * x_stride;
                        uint4 xv0 = __ldg(xm8 + ci * 2);
                        uint4 xv1 = __ldg(xm8 + ci * 2 + 1);
                        acc[m] = fmaf(mxfp8_dot16_bf16(xv0, xv1, wf), sc, acc[m]);
                    }
                }
                wv = wv_n;
                sc_b = sc_n;
            }
        }

        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < M) {
                float v = warp_sum(acc[m]);
                if (lane == 0) partial[(static_cast<size_t>(m) * N + row_n) * SPLIT_K + ks] = v;
            }
        }
    }
    pdl_trigger_next();
}

template <int M_TILE, int SPLIT_K = kGemvSplitK>
__global__ void bf16_batched_gemv_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 4 + warp_id;
    const int ks      = blockIdx.y;
    pdl_wait_producer();
    if (row_n < N) {
        const int k8 = K >> 3;
        const int c_chunk = (k8 + SPLIT_K - 1) / SPLIT_K;
        const int c_beg = ks * c_chunk;
        const int c_end = min(k8, c_beg + c_chunk);
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);
        const uint4* x_base = reinterpret_cast<const uint4*>(x);
        const size_t x_stride = static_cast<size_t>(K) >> 3;

        float acc[M_TILE];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

        if (c_beg + lane < c_end) {
            uint4 wv = qg_ld_cs_u4(w_ptr + c_beg + lane);
            for (int i = c_beg + lane; i < c_end; i += 32) {
                const int ni = i + 32;
                uint4 wv_n = (ni < c_end) ? qg_ld_cs_u4(w_ptr + ni) : make_uint4(0, 0, 0, 0);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 wf[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        acc[m] = bf16_dot8_u4(__ldg(x_base + static_cast<size_t>(m) * x_stride + i), wf, acc[m]);
                    }
                }
                wv = wv_n;
            }
        }

        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < M) {
                float v = warp_sum(acc[m]);
                if (lane == 0) partial[(static_cast<size_t>(m) * N + row_n) * SPLIT_K + ks] = v;
            }
        }
    }
    pdl_trigger_next();
}

// High-MLP Native Blackwell FP8x2 Hardware Decode MXFP8 Linear Kernel
template <typename OutT, int ROWS_PER_WARP>
__global__ void mxfp8_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int row_base = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    int row_m    = blockIdx.y;
    if (row_base >= N || row_m >= M) return;

    const __nv_bfloat16* xm = x + static_cast<size_t>(row_m) * K;
    const int k_blocks = (K + 31) >> 5;
    const uint8_t* srow = w_scale + static_cast<size_t>(row_base >> 5) * k_blocks;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w + static_cast<size_t>(row_base) * K) & 15u) == 0u) &&
        (ROWS_PER_WARP == 1 || (K & 15) == 0);
    const int n_chunks16 = vec_aligned ? (K >> 4) : 0;

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    pdl_wait_producer();
    if (n_chunks16 > 0) {
        const uint4* xm8 = reinterpret_cast<const uint4*>(xm);
        for (int ci = lane; ci < n_chunks16; ci += 32) {
            uint4 xv0 = xm8[ci * 2];
            uint4 xv1 = xm8[ci * 2 + 1];
            float sc  = ue8m0_decode(__ldg(srow + (ci >> 1)));

            uint4 wv[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int rn = row_base + r;
                if (rn < N) {
                    wv[r] = qg_ld_cs_u4(reinterpret_cast<const uint4*>(w + static_cast<size_t>(rn) * K) + ci);
                }
            }

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (row_base + r < N) {
                    float2 wf[8];
                    mxfp8_decode_u4(wv[r], wf);
                    acc[r] = fmaf(mxfp8_dot16_bf16(xv0, xv1, wf), sc, acc[r]);
                }
            }
        }
    }
    for (int k = (n_chunks16 << 4) + lane; k < K; k += 32) {
        float xv = __bfloat162float(xm[k]);
        float sc = ue8m0_decode(__ldg(srow + (k >> 5)));
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int rn = row_base + r;
            if (rn < N) {
                __nv_fp8_e4m3 wb;
                wb.__x = __ldg(w + static_cast<size_t>(rn) * K + k);
                acc[r] = fmaf(xv, static_cast<float>(wb) * sc, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int rn = row_base + r;
        if (rn < N) {
            float v = warp_sum(acc[r]);
            if (lane == 0) gemm_store_idx(y, static_cast<size_t>(row_m) * N + rn, v, accumulate);
        }
    }
    pdl_trigger_next();
}

// Coalesced 128-bit Multi-Token MXFP8 GEMV (M = 1..16; HW16=true uses 16-lane half-warps when (K/16)%32 != 0).
template <typename OutT, int M_TILE, bool EXACT_M = false, bool HW16 = false>
__global__ void __launch_bounds__(256, 2) mxfp8_batched_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    constexpr int kStep = HW16 ? 16 : 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int lane_in = HW16 ? (lane & 15) : lane;
    const int row_n   = HW16 ? (blockIdx.x * 16 + warp_id * 2 + (lane >> 4))
                             : (blockIdx.x * 8 + warp_id);
    const int m_base  = blockIdx.y * M_TILE;
    if (row_n >= N || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);

    const int k_blocks = (K + 31) >> 5;
    const uint8_t* srow = w_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
    const int n_chunks16 = K >> 4;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);
    const uint4* x_base = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base) * K);
    const size_t x_stride = static_cast<size_t>(K) >> 3;

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    pdl_wait_producer();
    if (lane_in < n_chunks16) {
        uint4 wv = qg_ld_cs_u4(w_ptr + lane_in);
        uint8_t sc_b = __ldg(srow + (lane_in >> 1));
        for (int ci = lane_in; ci < n_chunks16; ci += kStep) {
            const int next_ci = ci + kStep;
            uint4 wv_next = make_uint4(0, 0, 0, 0);
            uint8_t sc_next = 0;
            if (next_ci < n_chunks16) {
                wv_next = qg_ld_cs_u4(w_ptr + next_ci);
                sc_next = __ldg(srow + (next_ci >> 1));
            }
            float sc = ue8m0_decode(sc_b);
            float2 wf[8];
            mxfp8_decode_u4(wv, wf);

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (EXACT_M || m < m_cnt) {
                    const uint4* xm8 = x_base + static_cast<size_t>(m) * x_stride;
                    uint4 xv0 = __ldg(xm8 + ci * 2);
                    uint4 xv1 = __ldg(xm8 + ci * 2 + 1);
                    acc[m] = fmaf(mxfp8_dot16_bf16(xv0, xv1, wf), sc, acc[m]);
                }
            }
            wv = wv_next;
            sc_b = sc_next;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (EXACT_M || m < m_cnt) {
            float v = acc[m];
            if constexpr (HW16) {
                v += __shfl_xor_sync(0xffffffff, v, 8);
                v += __shfl_xor_sync(0xffffffff, v, 4);
                v += __shfl_xor_sync(0xffffffff, v, 2);
                v += __shfl_xor_sync(0xffffffff, v, 1);
            } else {
                v = warp_sum(v);
            }
            if (lane_in == 0) {
                gemm_store_idx(y, static_cast<size_t>(m_base + m) * N + row_n, v, accumulate);
            }
        }
    }
    pdl_trigger_next();
}

template <typename OutT, int M_TILE, bool EXACT_M = false>
__global__ void __launch_bounds__(256, 2) bf16_batched_gemv_1row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 8 + warp_id;
    const int m_base  = blockIdx.y * M_TILE;
    if (row_n >= N || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);

    const int k8 = K >> 3;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);
    const uint4* x_base = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base) * K);
    const size_t x_stride = static_cast<size_t>(K) >> 3;

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    pdl_wait_producer();
    if (lane < k8) {
        uint4 wv = qg_ld_cs_u4(w_ptr + lane);
        for (int i = lane; i < k8; i += 32) {
            const int next_i = i + 32;
            uint4 wv_next = (next_i < k8) ? qg_ld_cs_u4(w_ptr + next_i) : make_uint4(0, 0, 0, 0);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (EXACT_M || m < m_cnt) {
                    acc[m] = bf16_dot8_u4(__ldg(x_base + static_cast<size_t>(m) * x_stride + i), wf, acc[m]);
                }
            }
            wv = wv_next;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (EXACT_M || m < m_cnt) {
            float v = warp_sum(acc[m]);
            if (lane == 0) gemm_store_idx(y, static_cast<size_t>(m_base + m) * N + row_n, v, accumulate);
        }
    }
    pdl_trigger_next();
}

template <typename OutT, int M_TILE>
__global__ void fp32_batched_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int row_base = (blockIdx.x * 4 + warp_id) * 2;
    int m_base   = blockIdx.y * M_TILE;
    if (row_base >= N || m_base >= M) return;
    int m_cnt = min(M_TILE, M - m_base);

    const int k8 = K >> 3;
    const bool has_r1 = (row_base + 1 < N);
    const float4* w0_ptr = reinterpret_cast<const float4*>(w + static_cast<size_t>(row_base) * K);
    const float4* w1_ptr = has_r1 ? reinterpret_cast<const float4*>(w + static_cast<size_t>(row_base + 1) * K) : w0_ptr;

    float acc0[M_TILE];
    float acc1[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    pdl_wait_producer();
    for (int i = lane; i < k8; i += 32) {
        float4 w0a = __ldg(w0_ptr + i * 2);
        float4 w0b = __ldg(w0_ptr + i * 2 + 1);
        float4 w1a = has_r1 ? __ldg(w1_ptr + i * 2) : make_float4(0, 0, 0, 0);
        float4 w1b = has_r1 ? __ldg(w1_ptr + i * 2 + 1) : make_float4(0, 0, 0, 0);

        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_cnt) {
                const uint4* xm8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base + m) * K);
                uint4 xv = __ldg(xm8 + i);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 a0 = __bfloat1622float2(x2[0]);
                float2 a1 = __bfloat1622float2(x2[1]);
                float2 a2 = __bfloat1622float2(x2[2]);
                float2 a3 = __bfloat1622float2(x2[3]);
                float s0 = acc0[m], s1 = acc1[m];
                s0 = fmaf(a0.x, w0a.x, s0); s0 = fmaf(a0.y, w0a.y, s0);
                s0 = fmaf(a1.x, w0a.z, s0); s0 = fmaf(a1.y, w0a.w, s0);
                s0 = fmaf(a2.x, w0b.x, s0); s0 = fmaf(a2.y, w0b.y, s0);
                s0 = fmaf(a3.x, w0b.z, s0); s0 = fmaf(a3.y, w0b.w, s0);
                if (has_r1) {
                    s1 = fmaf(a0.x, w1a.x, s1); s1 = fmaf(a0.y, w1a.y, s1);
                    s1 = fmaf(a1.x, w1a.z, s1); s1 = fmaf(a1.y, w1a.w, s1);
                    s1 = fmaf(a2.x, w1b.x, s1); s1 = fmaf(a2.y, w1b.y, s1);
                    s1 = fmaf(a3.x, w1b.z, s1); s1 = fmaf(a3.y, w1b.w, s1);
                }
                acc0[m] = s0;
                acc1[m] = s1;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < m_cnt) {
            float v0 = warp_sum(acc0[m]);
            float v1 = has_r1 ? warp_sum(acc1[m]) : 0.0f;
            if (lane == 0) {
                size_t i0 = static_cast<size_t>(m_base + m) * N + row_base;
                gemm_store_idx(y, i0, v0, accumulate);
                if (has_r1) gemm_store_idx(y, i0 + 1, v1, accumulate);
            }
        }
    }
    pdl_trigger_next();
}

// Deterministic Split-K FP32 GEMV for narrow small-M router / confidence-head projections (streaming cs + 1-step prefetch + PDL).
template <int M_TILE, int SPLIT_K = kGemvSplitK>
__global__ void fp32_batched_gemv_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ partial,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 4 + warp_id;
    const int ks      = blockIdx.y;
    pdl_wait_producer();
    if (row_n < N) {
        const int k8 = K >> 3;
        const int chunk = (k8 + SPLIT_K - 1) / SPLIT_K;
        const int i_beg = ks * chunk;
        const int i_end = min(k8, i_beg + chunk);
        const float4* w_ptr = reinterpret_cast<const float4*>(w + static_cast<size_t>(row_n) * K);
        const uint4* x_base = reinterpret_cast<const uint4*>(x);
        const size_t x_stride = static_cast<size_t>(K) >> 3;

        float acc[M_TILE];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

        if (i_beg + lane < i_end) {
            float4 wa = qg_ld_cs_f4(w_ptr + (i_beg + lane) * 2);
            float4 wb = qg_ld_cs_f4(w_ptr + (i_beg + lane) * 2 + 1);
            for (int i = i_beg + lane; i < i_end; i += 32) {
                const int ni = i + 32;
                float4 wa_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 wb_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (ni < i_end) {
                    wa_n = qg_ld_cs_f4(w_ptr + ni * 2);
                    wb_n = qg_ld_cs_f4(w_ptr + ni * 2 + 1);
                }
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (m < M) {
                        uint4 xv = __ldg(x_base + static_cast<size_t>(m) * x_stride + i);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        float2 a0 = __bfloat1622float2(x2[0]);
                        float2 a1 = __bfloat1622float2(x2[1]);
                        float2 a2 = __bfloat1622float2(x2[2]);
                        float2 a3 = __bfloat1622float2(x2[3]);
                        float s = acc[m];
                        s = fmaf(a0.x, wa.x, s); s = fmaf(a0.y, wa.y, s);
                        s = fmaf(a1.x, wa.z, s); s = fmaf(a1.y, wa.w, s);
                        s = fmaf(a2.x, wb.x, s); s = fmaf(a2.y, wb.y, s);
                        s = fmaf(a3.x, wb.z, s); s = fmaf(a3.y, wb.w, s);
                        acc[m] = s;
                    }
                }
                wa = wa_n;
                wb = wb_n;
            }
        }
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < M) {
                float v = warp_sum(acc[m]);
                if (lane == 0) partial[(static_cast<size_t>(m) * N + row_n) * SPLIT_K + ks] = v;
            }
        }
    }
    pdl_trigger_next();
}

// Generic FP16 weight linear kernel (FP32 accumulation; satisfies MTP Confidence Head BF16/F16 contract).
template <typename OutT>
__global__ void fp16_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __half* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row_n   = blockIdx.x * 4 + warp_id;
    int row_m   = blockIdx.y;
    if (row_n >= N || row_m >= M) return;

    const __nv_bfloat16* xm = x + static_cast<size_t>(row_m) * K;
    const __half* wn = w + static_cast<size_t>(row_n) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(xm[k]), __half2float(wn[k]), acc);
    }
    float sum = warp_sum(acc);
    if (lane == 0) gemm_store_idx(y, static_cast<size_t>(row_m) * N + row_n, sum, accumulate);
}

template <typename OutT, typename LaunchSplitKFn>
void run_dynamic_splitk(
    int M, int N, float* partial, OutT* y, bool accumulate, cudaStream_t stream, LaunchSplitKFn&& launch_fn) {
    auto run_for_sk = [&](auto sk_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        if (M == 1) launch_fn(std::integral_constant<int, 1>{}, sk_tag);
        else if (M == 2) launch_fn(std::integral_constant<int, 2>{}, sk_tag);
        else if (M == 3) launch_fn(std::integral_constant<int, 3>{}, sk_tag);
        else if (M == 4) launch_fn(std::integral_constant<int, 4>{}, sk_tag);
        else if (M == 5) launch_fn(std::integral_constant<int, 5>{}, sk_tag);
        else if (M == 6) launch_fn(std::integral_constant<int, 6>{}, sk_tag);
        else if (M == 7) launch_fn(std::integral_constant<int, 7>{}, sk_tag);
        else launch_fn(std::integral_constant<int, 8>{}, sk_tag);
        const int tot = M * N;
        launch_pdl(gemv_splitk_reduce_kernel<OutT, SK>, dim3((tot + 255) / 256), dim3(256), 0, stream,
                   partial, y, tot, accumulate);
    };
    if (N <= 64) run_for_sk(std::integral_constant<int, 16>{});
    else if (N <= 384) run_for_sk(std::integral_constant<int, 8>{});
    else run_for_sk(std::integral_constant<int, 4>{});
}

template <typename OutT>
void dispatch_bf16_linear(
    const __nv_bfloat16* x, const MappedTensor& weight, OutT* y,
    int M, int N, int K, bool aligned16, bool accumulate, cudaStream_t stream) {
    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight.data);
    if (aligned16 && M >= 1 && M <= kGemvSplitKMaxM && N <= kGemvSplitKMaxN && K >= 2048 && (K % 8 == 0)) {
        if (float* partial = g_gemv_splitk_scratch.get(stream)) {
            run_dynamic_splitk<OutT>(M, N, partial, y, accumulate, stream, [&](auto m_tag, auto sk_tag) {
                constexpr int MT = decltype(m_tag)::value;
                constexpr int SK = decltype(sk_tag)::value;
                launch_pdl(bf16_batched_gemv_splitk_kernel<MT, SK>, dim3((N + 3) / 4, SK), dim3(128), 0, stream, x, w_bf16, partial, M, N, K);
            });
            return;
        }
    }
    if (aligned16 && ((M == 1 && N >= 1024) || (M >= 2 && (M <= 8 || (M <= 16 && (K % 32 != 0))))) && (K % 8 == 0)) {
        auto run_b = [&](auto m_tag, auto exact_tag) {
            constexpr int MT = decltype(m_tag)::value;
            constexpr bool EX = decltype(exact_tag)::value;
            dim3 grid((N + 7) / 8, (M + MT - 1) / MT);
            launch_pdl(bf16_batched_gemv_1row_kernel<OutT, MT, EX>, grid, dim3(256), 0, stream,
                x, w_bf16, y, M, N, K, accumulate);
        };
        if (M == 1) run_b(std::integral_constant<int, 1>{}, std::true_type{});
        else if (M == 2) run_b(std::integral_constant<int, 2>{}, std::true_type{});
        else if (M == 3) run_b(std::integral_constant<int, 3>{}, std::true_type{});
        else if (M == 4) run_b(std::integral_constant<int, 4>{}, std::true_type{});
        else if (M == 5) run_b(std::integral_constant<int, 5>{}, std::true_type{});
        else if (M == 6) run_b(std::integral_constant<int, 6>{}, std::true_type{});
        else if (M == 7) run_b(std::integral_constant<int, 7>{}, std::true_type{});
        else if (M == 8) run_b(std::integral_constant<int, 8>{}, std::true_type{});
        else run_b(std::integral_constant<int, 8>{}, std::false_type{});
        return;
    }
    if (M > 8 && (K % 32 == 0)) {
        if constexpr (std::is_same_v<OutT, float>) {
            detail::launch_tc_batched_gemm_f32(x, weight.data, nullptr, y, M, N, K, 0, accumulate, stream);
        } else {
            detail::launch_tc_batched_gemm_bf16(x, weight.data, nullptr, y, M, N, K, 0, accumulate, stream);
        }
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 65535) {
        int cm = std::min(M - m0, 65535);
        const __nv_bfloat16* xc = x + static_cast<size_t>(m0) * K;
        OutT* yc = y + static_cast<size_t>(m0) * N;
        if (N >= 2048 && (N % 4 == 0)) {
            bf16_linear_kernel<OutT, 4><<<dim3((N + 15) / 16, cm), 128, 0, stream>>>(xc, w_bf16, yc, cm, N, K, accumulate);
        } else if (N >= 512 && (N % 2 == 0)) {
            bf16_linear_kernel<OutT, 2><<<dim3((N + 7) / 8, cm), 128, 0, stream>>>(xc, w_bf16, yc, cm, N, K, accumulate);
        } else {
            bf16_linear_kernel<OutT, 1><<<dim3((N + 3) / 4, cm), 128, 0, stream>>>(xc, w_bf16, yc, cm, N, K, accumulate);
        }
        SPARK_KERNEL_CHECK();
    }
}

template <typename OutT>
void dispatch_fp32_linear(
    const __nv_bfloat16* x, const MappedTensor& weight, OutT* y,
    int M, int N, int K, bool aligned16, bool accumulate, cudaStream_t stream) {
    const auto* w_f32 = static_cast<const float*>(weight.data);
    if constexpr (std::is_same_v<OutT, float>) {
        if (aligned16 && M >= 1 && M <= kGemvSplitKMaxM && N <= kGemvSplitKMaxN && K >= 2048 && (K % 8 == 0)) {
            if (float* partial = g_gemv_splitk_scratch.get(stream)) {
                run_dynamic_splitk<OutT>(M, N, partial, y, accumulate, stream, [&](auto m_tag, auto sk_tag) {
                    constexpr int MT = decltype(m_tag)::value;
                    constexpr int SK = decltype(sk_tag)::value;
                    launch_pdl(fp32_batched_gemv_splitk_kernel<MT, SK>, dim3((N + 3) / 4, SK), dim3(128), 0, stream, x, w_f32, partial, M, N, K);
                });
                return;
            }
        }
    }
    if (aligned16 && M >= 2 && M <= 16 && (K % 8 == 0)) {
        dim3 grid((N + 7) / 8, (M + 7) / 8);
        launch_pdl(fp32_batched_gemv_kernel<OutT, 8>, grid, dim3(128), 0, stream,
            x, w_f32, y, M, N, K, accumulate);
    } else {
        for (int m0 = 0; m0 < M; m0 += 65535) {
            int cm = std::min(M - m0, 65535);
            fp32_linear_kernel<OutT><<<dim3((N + 3) / 4, cm), 128, 0, stream>>>(
                x + static_cast<size_t>(m0) * K, w_f32, y + static_cast<size_t>(m0) * N, cm, N, K, accumulate);
            SPARK_KERNEL_CHECK();
        }
    }
}

template <typename OutT>
void dispatch_mxfp8_linear(
    const __nv_bfloat16* x, const MappedTensor& weight, OutT* y,
    int M, int N, int K, bool aligned16, bool accumulate, cudaStream_t stream) {
    const auto* wd = static_cast<const uint8_t*>(weight.data);
    const auto* ws = static_cast<const uint8_t*>(weight.scale);
    if (aligned16 && M >= 1 && M <= kGemvSplitKMaxM && N <= kGemvSplitKMaxN && K >= 2048 && (K % 16 == 0)) {
        if (float* partial = g_gemv_splitk_scratch.get(stream)) {
            run_dynamic_splitk<OutT>(M, N, partial, y, accumulate, stream, [&](auto m_tag, auto sk_tag) {
                constexpr int MT = decltype(m_tag)::value;
                constexpr int SK = decltype(sk_tag)::value;
                launch_pdl(mxfp8_batched_gemv_splitk_kernel<MT, SK>, dim3((N + 3) / 4, SK), dim3(128), 0, stream, x, wd, ws, partial, M, N, K);
            });
            return;
        }
    }
    const bool use_hw16 = aligned16 && ((K % 16) == 0) && (((K >> 4) % 32) != 0) && (((K >> 4) % 16) == 0) && (N >= 1024);
    if (M == 1 && use_hw16) {
        launch_pdl(mxfp8_batched_gemv_kernel<OutT, 1, true, true>, dim3((N + 15) / 16, 1), dim3(256), 0, stream,
            x, wd, ws, y, M, N, K, accumulate);
        return;
    }
    if (aligned16 && ((M == 1 && N >= 2048) || (M >= 2 && (M <= 8 || (M <= 16 && (K % 32 != 0))))) && (K % 16 == 0)) {
        auto run_b = [&](auto m_tag, auto exact_tag) {
            constexpr int MT = decltype(m_tag)::value;
            constexpr bool EX = decltype(exact_tag)::value;
            if (use_hw16) {
                launch_pdl(mxfp8_batched_gemv_kernel<OutT, MT, EX, true>, dim3((N + 15) / 16, (M + MT - 1) / MT), dim3(256), 0, stream,
                    x, wd, ws, y, M, N, K, accumulate);
            } else {
                launch_pdl(mxfp8_batched_gemv_kernel<OutT, MT, EX, false>, dim3((N + 7) / 8, (M + MT - 1) / MT), dim3(256), 0, stream,
                    x, wd, ws, y, M, N, K, accumulate);
            }
        };
        if (M == 1) run_b(std::integral_constant<int, 1>{}, std::true_type{});
        else if (M == 2) run_b(std::integral_constant<int, 2>{}, std::true_type{});
        else if (M == 3) run_b(std::integral_constant<int, 3>{}, std::true_type{});
        else if (M == 4) run_b(std::integral_constant<int, 4>{}, std::true_type{});
        else if (M == 5) run_b(std::integral_constant<int, 5>{}, std::true_type{});
        else if (M == 6) run_b(std::integral_constant<int, 6>{}, std::true_type{});
        else if (M == 7) run_b(std::integral_constant<int, 7>{}, std::true_type{});
        else if (M == 8) run_b(std::integral_constant<int, 8>{}, std::true_type{});
        else run_b(std::integral_constant<int, 8>{}, std::false_type{});
        return;
    }
    if (M > 8 && (K % 32 == 0)) {
        if constexpr (std::is_same_v<OutT, float>) {
            detail::launch_mxfp8_tc_gemm_f32(x, wd, ws, y, M, N, K, accumulate, stream);
        } else {
            detail::launch_mxfp8_tc_gemm_bf16(x, wd, ws, y, M, N, K, accumulate, stream);
        }
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 65535) {
        int cm = std::min(M - m0, 65535);
        const __nv_bfloat16* xc = x + static_cast<size_t>(m0) * K;
        OutT* yc = y + static_cast<size_t>(m0) * N;
        if (N >= 2048 && (N % 4 == 0)) {
            launch_pdl(mxfp8_linear_kernel<OutT, 4>, dim3((N + 15) / 16, cm), dim3(128), 0, stream, xc, wd, ws, yc, cm, N, K, accumulate);
        } else if (N >= 512 && (N % 2 == 0)) {
            launch_pdl(mxfp8_linear_kernel<OutT, 2>, dim3((N + 7) / 8, cm), dim3(128), 0, stream, xc, wd, ws, yc, cm, N, K, accumulate);
        } else {
            launch_pdl(mxfp8_linear_kernel<OutT, 1>, dim3((N + 3) / 4, cm), dim3(128), 0, stream, xc, wd, ws, yc, cm, N, K, accumulate);
        }
    }
}

}  // namespace

namespace detail {
void release_gemv_splitk_scratch(cudaStream_t stream) {
    g_gemv_splitk_scratch.release(stream);
}
}  // namespace detail

template <typename OutT>
static void dispatch_linear_impl(
    const __nv_bfloat16* x,
    const MappedTensor& weight,
    OutT* y,
    int M, int N, int K,
    bool accumulate,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(weight.data) & 15u) == 0u);
    switch (weight.dtype) {
        case TensorDType::BF16:
            dispatch_bf16_linear<OutT>(x, weight, y, M, N, K, aligned16, accumulate, stream);
            break;
        case TensorDType::FP16:
            for (int m0 = 0; m0 < M; m0 += 65535) {
                int cm = std::min(M - m0, 65535);
                fp16_linear_kernel<OutT><<<dim3((N + 3) / 4, cm), 128, 0, stream>>>(
                    x + static_cast<size_t>(m0) * K, static_cast<const __half*>(weight.data),
                    y + static_cast<size_t>(m0) * N, cm, N, K, accumulate);
                SPARK_KERNEL_CHECK();
            }
            break;
        case TensorDType::FP32:
            dispatch_fp32_linear<OutT>(x, weight, y, M, N, K, aligned16, accumulate, stream);
            break;
        case TensorDType::MXFP8_UE8M0:
            dispatch_mxfp8_linear<OutT>(x, weight, y, M, N, K, aligned16, accumulate, stream);
            break;
        case TensorDType::MXFP4_UE8M0: {
            if ((K % 32) != 0) {
                throw std::invalid_argument("launch_linear(MXFP4_UE8M0): K must be a multiple of 32: " + weight.name);
            }
            const auto* wp = static_cast<const uint8_t*>(weight.data);
            const auto* ws = static_cast<const uint8_t*>(weight.scale);
            if (M > 8) {
                if constexpr (std::is_same_v<OutT, float>) {
                    detail::launch_tc_batched_gemm_f32(x, wp, ws, y, M, N, K, 2, accumulate, stream);
                } else {
                    detail::launch_tc_batched_gemm_bf16(x, wp, ws, y, M, N, K, 2, accumulate, stream);
                }
            } else {
                if constexpr (std::is_same_v<OutT, float>) {
                    detail::launch_mxfp4_gemv_f32(x, wp, ws, y, M, N, K, accumulate, stream);
                } else {
                    detail::launch_mxfp4_gemv_bf16(x, wp, ws, y, M, N, K, accumulate, stream);
                }
            }
            break;
        }
        case TensorDType::EXL3_TRELLIS: {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                const int8_t* su = nullptr;
                const int8_t* sv = nullptr;
                if (weight.aux && (weight.flags & 1u)) {
                    su = static_cast<const int8_t*>(weight.aux);
                    sv = su + N;
                }
                launch_exl3_trellis_gemm(
                    x, static_cast<const uint8_t*>(weight.data),
                    static_cast<const __half*>(weight.scale),
                    su, sv, y, M, N, K, static_cast<int>(weight.bpw_x100), accumulate, stream);
                break;
            }
            throw std::runtime_error("EXL3_TRELLIS requires BF16 output: " + weight.name);
        }
        default:
            throw std::runtime_error("Unsupported tensor dtype in launch_linear: " + weight.name);
    }
}

void launch_linear(
    const __nv_bfloat16* x,
    const MappedTensor& weight,
    __nv_bfloat16* y,
    int M, int N, int K,
    bool accumulate,
    cudaStream_t stream) {
    dispatch_linear_impl<__nv_bfloat16>(x, weight, y, M, N, K, accumulate, stream);
}

void launch_linear_f32_out(
    const __nv_bfloat16* x,
    const MappedTensor& weight,
    float* y,
    int M, int N, int K,
    bool accumulate,
    cudaStream_t stream) {
    dispatch_linear_impl<float>(x, weight, y, M, N, K, accumulate, stream);
}

}  // namespace kernels
}  // namespace spark
