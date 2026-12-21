#include "gemm_internal.cuh"
#include "moe_internal.cuh"

#include <algorithm>

namespace spark {
namespace kernels {
using namespace detail;

namespace {

// ============================================================================
// High-MLP Multi-Row-per-Warp Vectorized 128-bit GEMV for BF16, FP32, MXFP8, MXFP4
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
                if (row_base + r < N) {
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv[r]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = __bfloat1622float2(w2[j]);
                        acc[r] = fmaf(xf[j].x, wf.x, acc[r]);
                        acc[r] = fmaf(xf[j].y, wf.y, acc[r]);
                    }
                }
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
            if (lane == 0) {
                size_t idx = static_cast<size_t>(row_m) * N + rn;
                if constexpr (std::is_same_v<OutT, float>) {
                    y[idx] = accumulate ? (y[idx] + v) : v;
                } else {
                    float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                    y[idx] = __float2bfloat16(prev + v);
                }
            }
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
            acc = fmaf(a0.x, wv0.x, acc);
            acc = fmaf(a0.y, wv0.y, acc);
            acc = fmaf(a1.x, wv0.z, acc);
            acc = fmaf(a1.y, wv0.w, acc);
            acc = fmaf(a2.x, wv1.x, acc);
            acc = fmaf(a2.y, wv1.y, acc);
            acc = fmaf(a3.x, wv1.z, acc);
            acc = fmaf(a3.y, wv1.w, acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(xm[k]), __ldg(wn + k), acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        size_t idx = static_cast<size_t>(row_m) * N + row_n;
        if constexpr (std::is_same_v<OutT, float>) {
            y[idx] = accumulate ? (y[idx] + acc) : acc;
        } else {
            float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
            y[idx] = __float2bfloat16(prev + acc);
        }
    }
}

// Per-stream deterministic Split-K=4 partial scratch (max M=8, N=1024 -> 128 KiB/stream, zero atomicAdd,
// CUDA-Graph safe, race-free across concurrent streams such as stream_ and shared_stream_!).
constexpr int kGemvSplitK = 4;
constexpr int kGemvSplitKMaxM = 8;
constexpr int kGemvSplitKMaxN = 1024;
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
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float* p = partial + i * SPLIT_K;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < SPLIT_K; ++k) s += p[k];
    if constexpr (std::is_same_v<OutT, float>) {
        y[i] = accumulate ? (y[i] + s) : s;
    } else {
        float prev = accumulate ? __bfloat162float(y[i]) : 0.0f;
        y[i] = __float2bfloat16(prev + s);
    }
}

template <int M_TILE>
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
    if (row_n >= N) return;

    const int k_blocks = (K + 31) >> 5;
    const uint8_t* srow = w_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
    const int n_chunks16 = K >> 4;
    const int c_chunk = (n_chunks16 + kGemvSplitK - 1) / kGemvSplitK;
    const int c_beg = ks * c_chunk;
    const int c_end = min(n_chunks16, c_beg + c_chunk);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);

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
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&wv);
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = hw_e4m3x2_to_f32x2(p[j]);

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (m < M) {
                    const uint4* xm8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
                    uint4 xv0 = __ldg(xm8 + ci * 2);
                    uint4 xv1 = __ldg(xm8 + ci * 2 + 1);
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
                    acc[m] = fmaf(blk, sc, acc[m]);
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
            if (lane == 0) partial[(m * N + row_n) * kGemvSplitK + ks] = v;
        }
    }
}

template <int M_TILE>
__global__ void bf16_batched_gemv_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial,
    int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 4 + warp_id;
    const int ks      = blockIdx.y;
    if (row_n >= N) return;

    const int k8 = K >> 3;
    const int c_chunk = (k8 + kGemvSplitK - 1) / kGemvSplitK;
    const int c_beg = ks * c_chunk;
    const int c_end = min(k8, c_beg + c_chunk);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);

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
                    const uint4* xm4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
                    uint4 xv = __ldg(xm4 + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float s = acc[m];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        s = fmaf(xf.x, wf[j].x, s);
                        s = fmaf(xf.y, wf[j].y, s);
                    }
                    acc[m] = s;
                }
            }
            wv = wv_n;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) partial[(m * N + row_n) * kGemvSplitK + ks] = v;
        }
    }
}

// High-MLP Native Blackwell FP8x2 Hardware Decode MXFP8 Linear Kernel
// Zero LUT, zero constant-cache replay: uses hardware cvt.rn.f16x2.e4m3x2!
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

            const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float2 xfa[4], xfb[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                xfa[j] = __bfloat1622float2(x2a[j]);
                xfb[j] = __bfloat1622float2(x2b[j]);
            }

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
                    const uint16_t* w2p = reinterpret_cast<const uint16_t*>(&wv[r]);
                    float blk_acc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = hw_e4m3x2_to_f32x2(w2p[j]);
                        blk_acc = fmaf(xfa[j].x, wf.x, blk_acc);
                        blk_acc = fmaf(xfa[j].y, wf.y, blk_acc);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = hw_e4m3x2_to_f32x2(w2p[4 + j]);
                        blk_acc = fmaf(xfb[j].x, wf.x, blk_acc);
                        blk_acc = fmaf(xfb[j].y, wf.y, blk_acc);
                    }
                    acc[r] = fmaf(blk_acc, sc, acc[r]);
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
            if (lane == 0) {
                size_t idx = static_cast<size_t>(row_m) * N + rn;
                if constexpr (std::is_same_v<OutT, float>) {
                    y[idx] = accumulate ? (y[idx] + v) : v;
                } else {
                    float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                    y[idx] = __float2bfloat16(prev + v);
                }
            }
        }
    }
    pdl_trigger_next();
}

// Vectorized 128-bit MXFP4 (E2M1 packed [N, K/2] + UE8M0 scale [N, K/32])
// Uses __shared__ s_fp4[16] to avoid constant-cache serialization!
template <typename OutT, int ROWS_PER_WARP>
__global__ void mxfp4_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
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
    const int k_blocks = K >> 5;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_packed) & 15u) == 0u);

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    if (vec_aligned) {
        const uint4* xm8 = reinterpret_cast<const uint4*>(xm);
        for (int kb = lane; kb < k_blocks; kb += 32) {
            uint4 xv[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) xv[g] = xm8[kb * 4 + g];

            uint4 pk[ROWS_PER_WARP];
            float sc[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int rn = row_base + r;
                if (rn < N) {
                    pk[r] = __ldg(reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(rn) * (K >> 1)) + kb);
                    sc[r] = ue8m0_decode(__ldg(w_scale + static_cast<size_t>(rn) * k_blocks + kb));
                }
            }

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (row_base + r < N) {
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk[r]);
                    float blk_acc = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv[g]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint8_t byte_v = pb[g * 4 + j];
                            float2 xf = __bfloat1622float2(x2[j]);
                            float2 wf = hw_e2m1x2_to_f32x2(byte_v);
                            blk_acc = fmaf(xf.x, wf.x, blk_acc);
                            blk_acc = fmaf(xf.y, wf.y, blk_acc);
                        }
                    }
                    acc[r] = fmaf(blk_acc, sc[r], acc[r]);
                }
            }
        }
    } else {
        for (int kb = lane; kb < k_blocks; kb += 32) {
            const __nv_bfloat16* xb = xm + (kb << 5);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int rn = row_base + r;
                if (rn < N) {
                    const uint8_t* wb = w_packed + static_cast<size_t>(rn) * (K >> 1) + (kb << 4);
                    float sc = ue8m0_decode(__ldg(w_scale + static_cast<size_t>(rn) * k_blocks + kb));
                    float blk_acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        float2 wf = hw_e2m1x2_to_f32x2(__ldg(wb + i));
                        blk_acc = fmaf(__bfloat162float(xb[2 * i]), wf.x, blk_acc);
                        blk_acc = fmaf(__bfloat162float(xb[2 * i + 1]), wf.y, blk_acc);
                    }
                    acc[r] = fmaf(blk_acc, sc, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int rn = row_base + r;
        if (rn < N) {
            float v = warp_sum(acc[r]);
            if (lane == 0) {
                size_t idx = static_cast<size_t>(row_m) * N + rn;
                if constexpr (std::is_same_v<OutT, float>) {
                    y[idx] = accumulate ? (y[idx] + v) : v;
                } else {
                    float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                    y[idx] = __float2bfloat16(prev + v);
                }
            }
        }
    }
}

// ============================================================================
// 4-WARP SPLIT-K COALESCED ROW-TRELLIS EXL3/QTIP + 16-PT RHT GEMV/GEMM!
//   - Loads kExl3GaussLut[256] into __shared__ s_lut[256] ONCE per block ->
//     32-bank parallel lookups, ZERO constant-cache serialization!
// ============================================================================
template <int ROW_BITS_T>
__global__ void exl3_trellis_rht_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ tiles_packed,
    const __half* __restrict__ tile_scales,
    const int8_t* __restrict__ su_signs,
    const int8_t* __restrict__ sv_signs,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K,
    int bpw_x100,
    bool accumulate) {
    int warp_id   = threadIdx.x >> 5;
    int lane      = threadIdx.x & 31;
    int lane16    = lane & 15;
    int half_warp = lane >> 4;
    int nt        = blockIdx.x;
    int row_m     = blockIdx.y;
    if (nt * 16 >= N || row_m >= M) return;

    const int n_tiles_k = K >> 4;
    const int row_bits  = (ROW_BITS_T > 0) ? ROW_BITS_T : ((16 * bpw_x100) / 100);
    const int tile_bytes = (16 * row_bits) >> 3;
    const int n_words    = tile_bytes >> 2;

    __shared__ float s_xrot[4][2][16];
    __shared__ uint32_t s_tile[4][2][32];
    __shared__ float s_red[4][16];

    float y_rot_acc = 0.0f;
    const __nv_bfloat16* xm = x + static_cast<size_t>(row_m) * K;
    const size_t row_tile_base = static_cast<size_t>(nt) * n_tiles_k;
    const int hw_id = warp_id * 2 + half_warp;

    for (int kt = hw_id; kt < n_tiles_k; kt += 8) {
        float xv = __bfloat162float(xm[kt * 16 + lane16]);
        if (sv_signs) xv *= static_cast<float>(sv_signs[kt * 16 + lane16]);
        s_xrot[warp_id][half_warp][lane16] = fwht16_exact(xv, lane16);

        size_t tile_idx = row_tile_base + kt;
        const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tiles_packed + tile_idx * tile_bytes);
        uint32_t* st = s_tile[warp_id][half_warp];
        if (lane16 < n_words) st[lane16] = __ldg(t32 + lane16);
        if (lane16 + 16 < n_words) st[lane16 + 16] = __ldg(t32 + lane16 + 16);
        __syncwarp(half_warp ? 0xFFFF0000u : 0x0000FFFFu);

        float sc = __half2float(__ldg(tile_scales + tile_idx));
        uint64_t rword = extract_smem_u64(st, n_words, lane16 * row_bits);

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
        y_rot_acc = fmaf(dot, sc, y_rot_acc);
    }

    y_rot_acc += __shfl_down_sync(0xffffffff, y_rot_acc, 16);
    if (half_warp == 0) s_red[warp_id][lane16] = y_rot_acc;
    __syncthreads();

    if (warp_id == 0) {
        float tot = (half_warp == 0)
            ? (s_red[0][lane16] + s_red[1][lane16] + s_red[2][lane16] + s_red[3][lane16])
            : 0.0f;
        float y_val = fwht16_exact(tot, lane16);
        if (half_warp == 0) {
            int out_n = nt * 16 + lane16;
            if (out_n < N) {
                if (su_signs) y_val *= static_cast<float>(su_signs[out_n]);
                size_t idx = static_cast<size_t>(row_m) * N + out_n;
                float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                y[idx] = __float2bfloat16(prev + y_val);
            }
        }
    }
}

// ============================================================================
// Coalesced 128-bit Multi-Token GEMV (M = 2..16: DSpark draft M=5, verify M=6, short prefill!)
// Reads each 16-byte uint4 weight vector ONCE at ~200+ GB/s (32 lanes * 16B = 512B coalesced!),
// decodes FP8 via single-cycle Blackwell PTX cvt.rn.f16x2.e4m3x2, and reuses across up to 8 tokens
// in registers (ZERO __syncthreads(), ZERO smem, ~3x faster than scattered TC for M <= 16!).
// ============================================================================
template <typename OutT, int M_TILE, bool EXACT_M = false>
__global__ void mxfp8_batched_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 8 + warp_id;  // 8 warps/block -> 2x in-flight LPDDR5X MLP!
    const int m_base  = blockIdx.y * M_TILE;
    if (row_n >= N || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);

    const int k_blocks = (K + 31) >> 5;
    const uint8_t* srow = w_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
    const int n_chunks16 = K >> 4;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);

    const uint4* x_ptrs[M_TILE];
    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        int gm = (EXACT_M || m < m_cnt) ? (m_base + m) : m_base;
        x_ptrs[m] = reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K);
        acc[m] = 0.0f;
    }

    pdl_wait_producer();
    if (lane < n_chunks16) {
        uint4 wv = qg_ld_cs_u4(w_ptr + lane);
        uint8_t sc_b = __ldg(srow + (lane >> 1));
        for (int ci = lane; ci < n_chunks16; ci += 32) {
            const int next_ci = ci + 32;
            uint4 wv_next = make_uint4(0, 0, 0, 0);
            uint8_t sc_next = 0;
            if (next_ci < n_chunks16) {
                wv_next = qg_ld_cs_u4(w_ptr + next_ci);
                sc_next = __ldg(srow + (next_ci >> 1));
            }
            float sc = ue8m0_decode(sc_b);
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&wv);
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wf[j] = hw_e4m3x2_to_f32x2(p[j]);
            }

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (EXACT_M || m < m_cnt) {
                    const uint4* xm8 = x_ptrs[m];
                    uint4 xv0 = __ldg(xm8 + ci * 2);
                    uint4 xv1 = __ldg(xm8 + ci * 2 + 1);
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
                    acc[m] = fmaf(blk, sc, acc[m]);
                }
            }
            wv = wv_next;
            sc_b = sc_next;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (EXACT_M || m < m_cnt) {
            float v = warp_sum(acc[m]);
            if (lane == 0) {
                size_t i0 = static_cast<size_t>(m_base + m) * N + row_n;
                if constexpr (std::is_same_v<OutT, float>) {
                    y[i0] = accumulate ? (y[i0] + v) : v;
                } else {
                    float p0 = accumulate ? __bfloat162float(y[i0]) : 0.0f;
                    y[i0] = __float2bfloat16(p0 + v);
                }
            }
        }
    }
    pdl_trigger_next();
}

// Half-warp (16-lane) MXFP8 GEMV for K where (K/16) % 32 != 0 && (K/16) % 16 == 0
// (e.g. wq_b K=1280 -> 80 chunks = 5 exact 16-lane iterations with 0% idle lanes!).
template <typename OutT, int M_TILE, bool EXACT_M = false>
__global__ void mxfp8_batched_gemv_hw16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int lane16  = lane & 15;
    const int hw      = lane >> 4;
    const int row_n   = blockIdx.x * 16 + warp_id * 2 + hw;  // 16 rows per 256-thread block!
    const int m_base  = blockIdx.y * M_TILE;
    if (row_n >= N || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);

    const int k_blocks = (K + 31) >> 5;
    const uint8_t* srow = w_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
    const int n_chunks16 = K >> 4;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);

    const uint4* x_ptrs[M_TILE];
    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        int gm = (EXACT_M || m < m_cnt) ? (m_base + m) : m_base;
        x_ptrs[m] = reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K);
        acc[m] = 0.0f;
    }

    pdl_wait_producer();
    if (lane16 < n_chunks16) {
        uint4 wv = qg_ld_cs_u4(w_ptr + lane16);
        uint8_t sc_b = __ldg(srow + (lane16 >> 1));
        for (int ci = lane16; ci < n_chunks16; ci += 16) {
            const int next_ci = ci + 16;
            uint4 wv_next = make_uint4(0, 0, 0, 0);
            uint8_t sc_next = 0;
            if (next_ci < n_chunks16) {
                wv_next = qg_ld_cs_u4(w_ptr + next_ci);
                sc_next = __ldg(srow + (next_ci >> 1));
            }
            float sc = ue8m0_decode(sc_b);
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&wv);
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wf[j] = hw_e4m3x2_to_f32x2(p[j]);
            }

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (EXACT_M || m < m_cnt) {
                    const uint4* xm8 = x_ptrs[m];
                    uint4 xv0 = __ldg(xm8 + ci * 2);
                    uint4 xv1 = __ldg(xm8 + ci * 2 + 1);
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
                    acc[m] = fmaf(blk, sc, acc[m]);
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
            v += __shfl_xor_sync(0xffffffff, v, 8);
            v += __shfl_xor_sync(0xffffffff, v, 4);
            v += __shfl_xor_sync(0xffffffff, v, 2);
            v += __shfl_xor_sync(0xffffffff, v, 1);
            if (lane16 == 0) {
                size_t i0 = static_cast<size_t>(m_base + m) * N + row_n;
                if constexpr (std::is_same_v<OutT, float>) {
                    y[i0] = accumulate ? (y[i0] + v) : v;
                } else {
                    float p0 = accumulate ? __bfloat162float(y[i0]) : 0.0f;
                    y[i0] = __float2bfloat16(p0 + v);
                }
            }
        }
    }
    pdl_trigger_next();
}

template <typename OutT, int M_TILE, bool EXACT_M = false>
__global__ void bf16_batched_gemv_1row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 8 + warp_id;  // 8 warps/block + streaming cs load (441MB head.weight!)
    const int m_base  = blockIdx.y * M_TILE;
    if (row_n >= N || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);

    const int k8 = K >> 3;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_n) * K);

    const uint4* x_ptrs[M_TILE];
    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        int gm = (EXACT_M || m < m_cnt) ? (m_base + m) : m_base;
        x_ptrs[m] = reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K);
        acc[m] = 0.0f;
    }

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
                    uint4 xv = __ldg(x_ptrs[m] + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float s = acc[m];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        s = fmaf(xf.x, wf[j].x, s);
                        s = fmaf(xf.y, wf[j].y, s);
                    }
                    acc[m] = s;
                }
            }
            wv = wv_next;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (EXACT_M || m < m_cnt) {
            float v = warp_sum(acc[m]);
            if (lane == 0) {
                size_t i0 = static_cast<size_t>(m_base + m) * N + row_n;
                if constexpr (std::is_same_v<OutT, float>) {
                    y[i0] = accumulate ? (y[i0] + v) : v;
                } else {
                    float p0 = accumulate ? __bfloat162float(y[i0]) : 0.0f;
                    y[i0] = __float2bfloat16(p0 + v);
                }
            }
        }
    }
    pdl_trigger_next();
}

// Fused Single-Pass Shared-Expert w1 + w3 + Clamped SwiGLU MXFP8 GEMV (8 warps/block + software-pipelined prefetch).
// Reads activation x[0..M-1] ONCE and computes bf16((silu(clamp(w1*x, max=limit))) * clamp(w3*x, -limit, limit)).
template <int M_TILE, bool EXACT_M = false>
__global__ void mxfp8_fused_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3,
    const uint8_t* __restrict__ w3_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K,
    float swiglu_limit) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 8 + warp_id;
    const int m_base  = blockIdx.y * M_TILE;
    if (row_n >= N || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);

    const int k_blocks = (K + 31) >> 5;
    const uint8_t* s1row = w1_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
    const uint8_t* s3row = w3_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
    const int n_chunks16 = K >> 4;
    const uint4* w1_ptr = reinterpret_cast<const uint4*>(w1 + static_cast<size_t>(row_n) * K);
    const uint4* w3_ptr = reinterpret_cast<const uint4*>(w3 + static_cast<size_t>(row_n) * K);

    const uint4* x_ptrs[M_TILE];
    float g_acc[M_TILE], u_acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        int gm = (EXACT_M || m < m_cnt) ? (m_base + m) : m_base;
        x_ptrs[m] = reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K);
        g_acc[m] = 0.0f;
        u_acc[m] = 0.0f;
    }

    pdl_wait_producer();
    if (lane < n_chunks16) {
        uint4 wv1 = qg_ld_cs_u4(w1_ptr + lane);
        uint8_t s1_b = __ldg(s1row + (lane >> 1));
        uint4 wv3 = qg_ld_cs_u4(w3_ptr + lane);
        uint8_t s3_b = __ldg(s3row + (lane >> 1));
        for (int ci = lane; ci < n_chunks16; ci += 32) {
            const int nci = ci + 32;
            uint4 wv1_n = make_uint4(0, 0, 0, 0);
            uint4 wv3_n = make_uint4(0, 0, 0, 0);
            uint8_t s1_n = 255u, s3_n = 255u;
            if (nci < n_chunks16) {
                wv1_n = qg_ld_cs_u4(w1_ptr + nci);
                s1_n  = __ldg(s1row + (nci >> 1));
                wv3_n = qg_ld_cs_u4(w3_ptr + nci);
                s3_n  = __ldg(s3row + (nci >> 1));
            }
            float sc1 = ue8m0_decode(s1_b);
            float sc3 = ue8m0_decode(s3_b);
            const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&wv1);
            const uint16_t* p3 = reinterpret_cast<const uint16_t*>(&wv3);
            float2 wf1[8], wf3[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wf1[j] = hw_e4m3x2_to_f32x2(p1[j]);
                wf3[j] = hw_e4m3x2_to_f32x2(p3[j]);
            }

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (EXACT_M || m < m_cnt) {
                    const uint4* xm8 = x_ptrs[m];
                    uint4 xv0 = __ldg(xm8 + ci * 2);
                    uint4 xv1 = __ldg(xm8 + ci * 2 + 1);
                    const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    float bg = 0.0f, bu = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xa = __bfloat1622float2(x2a[j]);
                        bg = fmaf(xa.x, wf1[j].x, bg);
                        bg = fmaf(xa.y, wf1[j].y, bg);
                        bu = fmaf(xa.x, wf3[j].x, bu);
                        bu = fmaf(xa.y, wf3[j].y, bu);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xb = __bfloat1622float2(x2b[j]);
                        bg = fmaf(xb.x, wf1[4 + j].x, bg);
                        bg = fmaf(xb.y, wf1[4 + j].y, bg);
                        bu = fmaf(xb.x, wf3[4 + j].x, bu);
                        bu = fmaf(xb.y, wf3[4 + j].y, bu);
                    }
                    g_acc[m] = fmaf(bg, sc1, g_acc[m]);
                    u_acc[m] = fmaf(bu, sc3, u_acc[m]);
                }
            }
            wv1 = wv1_n; s1_b = s1_n;
            wv3 = wv3_n; s3_b = s3_n;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (EXACT_M || m < m_cnt) {
            float gv = warp_sum(g_acc[m]);
            float uv = warp_sum(u_acc[m]);
            if (lane == 0) {
                // Preserve exact BF16 intermediate rounding of separate w1(x)->BF16 & w3(x)->BF16 projections!
                gv = __bfloat162float(__float2bfloat16(gv));
                uv = __bfloat162float(__float2bfloat16(uv));
                if (swiglu_limit > 0.0f) {
                    uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                    gv = fminf(gv, swiglu_limit);
                }
                out[static_cast<size_t>(m_base + m) * N + row_n] =
                    __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
            }
        }
    }
    pdl_trigger_next();
}

template <typename OutT, int M_TILE>
__global__ void bf16_batched_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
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
    const uint4* w0_ptr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_base) * K);
    const uint4* w1_ptr = has_r1 ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(row_base + 1) * K) : w0_ptr;

    float acc0[M_TILE];
    float acc1[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    pdl_wait_producer();
    for (int i = lane; i < k8; i += 32) {
        uint4 wv0 = __ldg(w0_ptr + i);
        uint4 wv1 = has_r1 ? __ldg(w1_ptr + i) : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* w20 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* w21 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        float2 wf0[4], wf1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf0[j] = __bfloat1622float2(w20[j]);
            if (has_r1) wf1[j] = __bfloat1622float2(w21[j]);
        }

        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < m_cnt) {
                const uint4* xm4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base + m) * K);
                uint4 xv = __ldg(xm4 + i);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float s0 = acc0[m], s1 = acc1[m];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    s0 = fmaf(xf.x, wf0[j].x, s0);
                    s0 = fmaf(xf.y, wf0[j].y, s0);
                    if (has_r1) {
                        s1 = fmaf(xf.x, wf1[j].x, s1);
                        s1 = fmaf(xf.y, wf1[j].y, s1);
                    }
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
                if constexpr (std::is_same_v<OutT, float>) {
                    y[i0] = accumulate ? (y[i0] + v0) : v0;
                    if (has_r1) y[i0 + 1] = accumulate ? (y[i0 + 1] + v1) : v1;
                } else {
                    float p0 = accumulate ? __bfloat162float(y[i0]) : 0.0f;
                    y[i0] = __float2bfloat16(p0 + v0);
                    if (has_r1) {
                        float p1 = accumulate ? __bfloat162float(y[i0 + 1]) : 0.0f;
                        y[i0 + 1] = __float2bfloat16(p1 + v1);
                    }
                }
            }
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
                if constexpr (std::is_same_v<OutT, float>) {
                    y[i0] = accumulate ? (y[i0] + v0) : v0;
                    if (has_r1) y[i0 + 1] = accumulate ? (y[i0 + 1] + v1) : v1;
                } else {
                    float p0 = accumulate ? __bfloat162float(y[i0]) : 0.0f;
                    y[i0] = __float2bfloat16(p0 + v0);
                    if (has_r1) {
                        float p1 = accumulate ? __bfloat162float(y[i0 + 1]) : 0.0f;
                        y[i0 + 1] = __float2bfloat16(p1 + v1);
                    }
                }
            }
        }
    }
    pdl_trigger_next();
}

// High-occupancy Split-K FP32 batched GEMV (1 row/warp, split_k in blockIdx.z)
// Eliminates low-occupancy stall on MoE router gate.weight [384, 5120] (384/4*4 = 384 blocks on 48 SMs!)
// Deterministic Split-K FP32 GEMV for narrow small-M router / confidence-head projections:
// Writes per-(m, n, ks) partial sums into g_gemv_splitk_scratch (ZERO atomicAdd, 100% rank-deterministic!).
template <int M_TILE>
__global__ void fp32_batched_gemv_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ partial,
    int M, int N, int K) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row_n   = blockIdx.x * 4 + warp_id;
    int ks      = blockIdx.y;
    if (row_n >= N) return;

    const int k8 = K >> 3;
    const int chunk = (k8 + kGemvSplitK - 1) / kGemvSplitK;
    const int i_beg = ks * chunk;
    const int i_end = min(k8, i_beg + chunk);
    const float4* w_ptr = reinterpret_cast<const float4*>(w + static_cast<size_t>(row_n) * K);

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int i = i_beg + lane; i < i_end; i += 32) {
        float4 wa = __ldg(w_ptr + i * 2);
        float4 wb = __ldg(w_ptr + i * 2 + 1);
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (m < M) {
                const uint4* xm8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K);
                uint4 xv = __ldg(xm8 + i);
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
    }
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) {
                partial[(static_cast<size_t>(m) * N + row_n) * kGemvSplitK + ks] = v;
            }
        }
    }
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
    if (lane == 0) {
        size_t idx = static_cast<size_t>(row_m) * N + row_n;
        if constexpr (std::is_same_v<OutT, float>) {
            y[idx] = accumulate ? (y[idx] + sum) : sum;
        } else {
            float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
            y[idx] = __float2bfloat16(prev + sum);
        }
    }
}

}  // namespace

namespace detail {
void release_gemv_splitk_scratch(cudaStream_t stream) {
    g_gemv_splitk_scratch.release(stream);
}
}  // namespace detail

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
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K % 16) != 0) {
        throw std::invalid_argument("launch_exl3_trellis_gemm: K must be a multiple of 16");
    }
    int row_bits = (16 * bpw_x100) / 100;
    for (int m0 = 0; m0 < M; m0 += 65535) {
        int cm = std::min(M - m0, 65535);
        const __nv_bfloat16* xc = x + static_cast<size_t>(m0) * K;
        __nv_bfloat16* yc = y + static_cast<size_t>(m0) * N;
        dim3 grid((N + 15) / 16, cm);
        if (row_bits == 44) {
            exl3_trellis_rht_gemm_kernel<44><<<grid, 128, 0, stream>>>(
                xc, tiles_packed, tile_scales, su_signs, sv_signs, yc, cm, N, K, bpw_x100, accumulate);
        } else if (row_bits == 48) {
            exl3_trellis_rht_gemm_kernel<48><<<grid, 128, 0, stream>>>(
                xc, tiles_packed, tile_scales, su_signs, sv_signs, yc, cm, N, K, bpw_x100, accumulate);
        } else if (row_bits == 40) {
            exl3_trellis_rht_gemm_kernel<40><<<grid, 128, 0, stream>>>(
                xc, tiles_packed, tile_scales, su_signs, sv_signs, yc, cm, N, K, bpw_x100, accumulate);
        } else {
            exl3_trellis_rht_gemm_kernel<0><<<grid, 128, 0, stream>>>(
                xc, tiles_packed, tile_scales, su_signs, sv_signs, yc, cm, N, K, bpw_x100, accumulate);
        }
        SPARK_KERNEL_CHECK();
    }
}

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
        case TensorDType::BF16: {
            if (aligned16 && M >= 1 && M <= kGemvSplitKMaxM && N <= kGemvSplitKMaxN && K >= 2048 && (K % 8 == 0)) {
                if (float* partial = g_gemv_splitk_scratch.get(stream)) {
                    auto run_bf16_sk = [&](auto m_tag) {
                        constexpr int MT = decltype(m_tag)::value;
                        dim3 grid((N + 3) / 4, kGemvSplitK);
                        bf16_batched_gemv_splitk_kernel<MT><<<grid, 128, 0, stream>>>(
                            x, static_cast<const __nv_bfloat16*>(weight.data), partial, M, N, K);
                        SPARK_KERNEL_CHECK();
                    };
                    if (M == 1) run_bf16_sk(std::integral_constant<int, 1>{});
                    else if (M == 2) run_bf16_sk(std::integral_constant<int, 2>{});
                    else if (M == 3) run_bf16_sk(std::integral_constant<int, 3>{});
                    else if (M == 4) run_bf16_sk(std::integral_constant<int, 4>{});
                    else if (M == 5) run_bf16_sk(std::integral_constant<int, 5>{});
                    else if (M == 6) run_bf16_sk(std::integral_constant<int, 6>{});
                    else run_bf16_sk(std::integral_constant<int, 8>{});
                    int tot = M * N;
                    gemv_splitk_reduce_kernel<OutT, kGemvSplitK><<<(tot + 255) / 256, 256, 0, stream>>>(
                        partial, y, tot, accumulate);
                    SPARK_KERNEL_CHECK();
                    break;
                }
            }
            if (aligned16 && ((M == 1 && N >= 1024) || (M >= 2 && (M <= 8 || (M <= 16 && (K % 32 != 0))))) && (K % 8 == 0)) {
                auto run_bf16_b = [&](auto m_tag, auto exact_tag) {
                    constexpr int MT = decltype(m_tag)::value;
                    constexpr bool EX = decltype(exact_tag)::value;
                    dim3 grid((N + 7) / 8, (M + MT - 1) / MT);
                    launch_pdl(bf16_batched_gemv_1row_kernel<OutT, MT, EX>, grid, dim3(256), 0, stream,
                        x, static_cast<const __nv_bfloat16*>(weight.data), y, M, N, K, accumulate);
                };
                if (M == 1) run_bf16_b(std::integral_constant<int, 1>{}, std::true_type{});
                else if (M == 2) run_bf16_b(std::integral_constant<int, 2>{}, std::true_type{});
                else if (M == 3) run_bf16_b(std::integral_constant<int, 3>{}, std::true_type{});
                else if (M == 4) run_bf16_b(std::integral_constant<int, 4>{}, std::true_type{});
                else if (M == 5) run_bf16_b(std::integral_constant<int, 5>{}, std::true_type{});
                else if (M == 6) run_bf16_b(std::integral_constant<int, 6>{}, std::true_type{});
                else run_bf16_b(std::integral_constant<int, 8>{}, std::false_type{});
            } else if (M > 8 && (K % 32 == 0)) {
                if constexpr (std::is_same_v<OutT, float>) {
                    detail::launch_tc_batched_gemm_f32(x, weight.data, nullptr, y, M, N, K, 0, accumulate, stream);
                } else {
                    detail::launch_tc_batched_gemm_bf16(x, weight.data, nullptr, y, M, N, K, 0, accumulate, stream);
                }
            } else {
                for (int m0 = 0; m0 < M; m0 += 65535) {
                    int cm = std::min(M - m0, 65535);
                    const __nv_bfloat16* xc = x + static_cast<size_t>(m0) * K;
                    OutT* yc = y + static_cast<size_t>(m0) * N;
                    if (N >= 2048 && (N % 4 == 0)) {
                        dim3 grid((N + 15) / 16, cm);
                        bf16_linear_kernel<OutT, 4><<<grid, 128, 0, stream>>>(
                            xc, static_cast<const __nv_bfloat16*>(weight.data), yc, cm, N, K, accumulate);
                    } else if (N >= 512 && (N % 2 == 0)) {
                        dim3 grid((N + 7) / 8, cm);
                        bf16_linear_kernel<OutT, 2><<<grid, 128, 0, stream>>>(
                            xc, static_cast<const __nv_bfloat16*>(weight.data), yc, cm, N, K, accumulate);
                    } else {
                        dim3 grid((N + 3) / 4, cm);
                        bf16_linear_kernel<OutT, 1><<<grid, 128, 0, stream>>>(
                            xc, static_cast<const __nv_bfloat16*>(weight.data), yc, cm, N, K, accumulate);
                    }
                    SPARK_KERNEL_CHECK();
                }
            }
            break;
        }
        case TensorDType::FP16: {
            for (int m0 = 0; m0 < M; m0 += 65535) {
                int cm = std::min(M - m0, 65535);
                dim3 grid((N + 3) / 4, cm);
                fp16_linear_kernel<OutT><<<grid, 128, 0, stream>>>(
                    x + static_cast<size_t>(m0) * K, static_cast<const __half*>(weight.data),
                    y + static_cast<size_t>(m0) * N, cm, N, K, accumulate);
                SPARK_KERNEL_CHECK();
            }
            break;
        }
        case TensorDType::FP32: {
            if constexpr (std::is_same_v<OutT, float>) {
                if (aligned16 && M >= 1 && M <= kGemvSplitKMaxM && N <= kGemvSplitKMaxN && K >= 2048 && (K % 8 == 0)) {
                    if (float* partial = g_gemv_splitk_scratch.get(stream)) {
                        auto run_fp32_sk = [&](auto m_tag) {
                            constexpr int MT = decltype(m_tag)::value;
                            dim3 grid((N + 3) / 4, kGemvSplitK);
                            fp32_batched_gemv_splitk_kernel<MT><<<grid, 128, 0, stream>>>(
                                x, static_cast<const float*>(weight.data), partial, M, N, K);
                            SPARK_KERNEL_CHECK();
                        };
                        if (M == 1) run_fp32_sk(std::integral_constant<int, 1>{});
                        else if (M == 2) run_fp32_sk(std::integral_constant<int, 2>{});
                        else if (M == 3) run_fp32_sk(std::integral_constant<int, 3>{});
                        else if (M == 4) run_fp32_sk(std::integral_constant<int, 4>{});
                        else if (M == 5) run_fp32_sk(std::integral_constant<int, 5>{});
                        else if (M == 6) run_fp32_sk(std::integral_constant<int, 6>{});
                        else run_fp32_sk(std::integral_constant<int, 8>{});
                        int tot = M * N;
                        gemv_splitk_reduce_kernel<OutT, kGemvSplitK><<<(tot + 255) / 256, 256, 0, stream>>>(
                            partial, y, tot, accumulate);
                        SPARK_KERNEL_CHECK();
                        break;
                    }
                }
            }
            if (aligned16 && M >= 2 && M <= 16 && (K % 8 == 0)) {
                dim3 grid((N + 7) / 8, (M + 7) / 8);
                launch_pdl(fp32_batched_gemv_kernel<OutT, 8>, grid, dim3(128), 0, stream,
                    x, static_cast<const float*>(weight.data), y, M, N, K, accumulate);
            } else {
                for (int m0 = 0; m0 < M; m0 += 65535) {
                    int cm = std::min(M - m0, 65535);
                    dim3 grid((N + 3) / 4, cm);
                    fp32_linear_kernel<OutT><<<grid, 128, 0, stream>>>(
                        x + static_cast<size_t>(m0) * K, static_cast<const float*>(weight.data),
                        y + static_cast<size_t>(m0) * N, cm, N, K, accumulate);
                    SPARK_KERNEL_CHECK();
                }
            }
            break;
        }
        case TensorDType::MXFP8_UE8M0: {
            if (aligned16 && M >= 2 && M <= kGemvSplitKMaxM && N <= kGemvSplitKMaxN && K >= 2048 && (K % 16 == 0)) {
                if (float* partial = g_gemv_splitk_scratch.get(stream)) {
                    auto run_mxfp8_sk = [&](auto m_tag) {
                        constexpr int MT = decltype(m_tag)::value;
                        dim3 grid((N + 3) / 4, kGemvSplitK);
                        mxfp8_batched_gemv_splitk_kernel<MT><<<grid, 128, 0, stream>>>(
                            x, static_cast<const uint8_t*>(weight.data),
                            static_cast<const uint8_t*>(weight.scale), partial, M, N, K);
                        SPARK_KERNEL_CHECK();
                    };
                    if (M == 1) run_mxfp8_sk(std::integral_constant<int, 1>{});
                    else if (M == 2) run_mxfp8_sk(std::integral_constant<int, 2>{});
                    else if (M == 3) run_mxfp8_sk(std::integral_constant<int, 3>{});
                    else if (M == 4) run_mxfp8_sk(std::integral_constant<int, 4>{});
                    else if (M == 5) run_mxfp8_sk(std::integral_constant<int, 5>{});
                    else if (M == 6) run_mxfp8_sk(std::integral_constant<int, 6>{});
                    else run_mxfp8_sk(std::integral_constant<int, 8>{});
                    int tot = M * N;
                    gemv_splitk_reduce_kernel<OutT, kGemvSplitK><<<(tot + 255) / 256, 256, 0, stream>>>(
                        partial, y, tot, accumulate);
                    SPARK_KERNEL_CHECK();
                    break;
                }
            }
            const bool use_hw16 = aligned16 && ((K % 16) == 0) && (((K >> 4) % 32) != 0) && (((K >> 4) % 16) == 0) && (N >= 1024);
            if (M == 1 && use_hw16) {
                dim3 grid((N + 15) / 16, 1);
                launch_pdl(mxfp8_batched_gemv_hw16_kernel<OutT, 1, true>, grid, dim3(256), 0, stream,
                    x, static_cast<const uint8_t*>(weight.data),
                    static_cast<const uint8_t*>(weight.scale), y, M, N, K, accumulate);
            } else if (aligned16 && ((M == 1 && N >= 2048) || (M >= 2 && (M <= 8 || (M <= 16 && (K % 32 != 0))))) && (K % 16 == 0)) {
                auto run_mxfp8_b = [&](auto m_tag, auto exact_tag) {
                    constexpr int MT = decltype(m_tag)::value;
                    constexpr bool EX = decltype(exact_tag)::value;
                    if (use_hw16) {
                        dim3 grid((N + 15) / 16, (M + MT - 1) / MT);
                        launch_pdl(mxfp8_batched_gemv_hw16_kernel<OutT, MT, EX>, grid, dim3(256), 0, stream,
                            x, static_cast<const uint8_t*>(weight.data),
                            static_cast<const uint8_t*>(weight.scale), y, M, N, K, accumulate);
                    } else {
                        dim3 grid((N + 7) / 8, (M + MT - 1) / MT);
                        launch_pdl(mxfp8_batched_gemv_kernel<OutT, MT, EX>, grid, dim3(256), 0, stream,
                            x, static_cast<const uint8_t*>(weight.data),
                            static_cast<const uint8_t*>(weight.scale), y, M, N, K, accumulate);
                    }
                };
                if (M == 1) run_mxfp8_b(std::integral_constant<int, 1>{}, std::true_type{});
                else if (M == 2) run_mxfp8_b(std::integral_constant<int, 2>{}, std::true_type{});
                else if (M == 3) run_mxfp8_b(std::integral_constant<int, 3>{}, std::true_type{});
                else if (M == 4) run_mxfp8_b(std::integral_constant<int, 4>{}, std::true_type{});
                else if (M == 5) run_mxfp8_b(std::integral_constant<int, 5>{}, std::true_type{});
                else if (M == 6) run_mxfp8_b(std::integral_constant<int, 6>{}, std::true_type{});
                else run_mxfp8_b(std::integral_constant<int, 8>{}, std::false_type{});
            } else if (M > 8 && (K % 32 == 0)) {
                const auto* wd = static_cast<const uint8_t*>(weight.data);
                const auto* ws = static_cast<const uint8_t*>(weight.scale);
                if constexpr (std::is_same_v<OutT, float>) {
                    detail::launch_mxfp8_tc_gemm_f32(x, wd, ws, y, M, N, K, accumulate, stream);
                } else {
                    detail::launch_mxfp8_tc_gemm_bf16(x, wd, ws, y, M, N, K, accumulate, stream);
                }
            } else {
                for (int m0 = 0; m0 < M; m0 += 65535) {
                    int cm = std::min(M - m0, 65535);
                    const __nv_bfloat16* xc = x + static_cast<size_t>(m0) * K;
                    OutT* yc = y + static_cast<size_t>(m0) * N;
                    if (N >= 2048 && (N % 4 == 0)) {
                        dim3 grid((N + 15) / 16, cm);
                        launch_pdl(mxfp8_linear_kernel<OutT, 4>, grid, dim3(128), 0, stream,
                            xc, static_cast<const uint8_t*>(weight.data),
                            static_cast<const uint8_t*>(weight.scale), yc, cm, N, K, accumulate);
                    } else if (N >= 512 && (N % 2 == 0)) {
                        dim3 grid((N + 7) / 8, cm);
                        launch_pdl(mxfp8_linear_kernel<OutT, 2>, grid, dim3(128), 0, stream,
                            xc, static_cast<const uint8_t*>(weight.data),
                            static_cast<const uint8_t*>(weight.scale), yc, cm, N, K, accumulate);
                    } else {
                        dim3 grid((N + 3) / 4, cm);
                        launch_pdl(mxfp8_linear_kernel<OutT, 1>, grid, dim3(128), 0, stream,
                            xc, static_cast<const uint8_t*>(weight.data),
                            static_cast<const uint8_t*>(weight.scale), yc, cm, N, K, accumulate);
                    }
                }
            }
            break;
        }
        case TensorDType::MXFP4_UE8M0: {
            if ((K % 32) != 0) {
                throw std::invalid_argument("launch_linear(MXFP4_UE8M0): K must be a multiple of 32: " + weight.name);
            }
            if (M >= 4) {
                if constexpr (std::is_same_v<OutT, float>) {
                    detail::launch_tc_batched_gemm_f32(x, weight.data, static_cast<const uint8_t*>(weight.scale), y, M, N, K, 2, accumulate, stream);
                } else {
                    detail::launch_tc_batched_gemm_bf16(x, weight.data, static_cast<const uint8_t*>(weight.scale), y, M, N, K, 2, accumulate, stream);
                }
            } else {
                for (int m0 = 0; m0 < M; m0 += 65535) {
                    int cm = std::min(M - m0, 65535);
                    const __nv_bfloat16* xc = x + static_cast<size_t>(m0) * K;
                    OutT* yc = y + static_cast<size_t>(m0) * N;
                    if (N >= 2048 && (N % 4 == 0)) {
                        dim3 grid((N + 15) / 16, cm);
                        mxfp4_linear_kernel<OutT, 4><<<grid, 128, 0, stream>>>(
                            xc, static_cast<const uint8_t*>(weight.data),
                            static_cast<const uint8_t*>(weight.scale), yc, cm, N, K, accumulate);
                    } else {
                        dim3 grid((N + 3) / 4, cm);
                        mxfp4_linear_kernel<OutT, 1><<<grid, 128, 0, stream>>>(
                            xc, static_cast<const uint8_t*>(weight.data),
                            static_cast<const uint8_t*>(weight.scale), yc, cm, N, K, accumulate);
                    }
                    SPARK_KERNEL_CHECK();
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

void launch_shared_w13_swiglu(
    const __nv_bfloat16* x,
    const MappedTensor& w1,
    const MappedTensor& w3,
    __nv_bfloat16* tmp_g,
    __nv_bfloat16* tmp_u,
    __nv_bfloat16* out_act,
    int M,
    int inter_dim,
    int hidden_size,
    float swiglu_limit,
    cudaStream_t stream) {
    if (M <= 0 || inter_dim <= 0 || hidden_size <= 0) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) |
                             reinterpret_cast<uintptr_t>(w1.data) |
                             reinterpret_cast<uintptr_t>(w3.data)) & 15u) == 0u;
    if (aligned16 && M >= 1 && M <= 8 && (hidden_size % 16 == 0) &&
        w1.dtype == TensorDType::MXFP8_UE8M0 && w3.dtype == TensorDType::MXFP8_UE8M0) {
        auto run_sh = [&](auto m_tag, auto exact_tag) {
            constexpr int MT = decltype(m_tag)::value;
            constexpr bool EX = decltype(exact_tag)::value;
            dim3 grid((inter_dim + 7) / 8, (M + MT - 1) / MT);
            launch_pdl(mxfp8_fused_w13_swiglu_kernel<MT, EX>, grid, dim3(256), 0, stream,
                x, static_cast<const uint8_t*>(w1.data), static_cast<const uint8_t*>(w1.scale),
                static_cast<const uint8_t*>(w3.data), static_cast<const uint8_t*>(w3.scale),
                out_act, M, inter_dim, hidden_size, swiglu_limit);
        };
        if (M == 1) run_sh(std::integral_constant<int, 1>{}, std::true_type{});
        else if (M == 2) run_sh(std::integral_constant<int, 2>{}, std::true_type{});
        else if (M == 3) run_sh(std::integral_constant<int, 3>{}, std::true_type{});
        else if (M == 4) run_sh(std::integral_constant<int, 4>{}, std::true_type{});
        else if (M == 5) run_sh(std::integral_constant<int, 5>{}, std::true_type{});
        else if (M == 6) run_sh(std::integral_constant<int, 6>{}, std::true_type{});
        else run_sh(std::integral_constant<int, 8>{}, std::false_type{});
        return;
    }
    launch_linear(x, w1, tmp_g, M, inter_dim, hidden_size, false, stream);
    launch_linear(x, w3, tmp_u, M, inter_dim, hidden_size, false, stream);
    launch_swiglu_clamped(tmp_g, tmp_u, nullptr, out_act, M, inter_dim, swiglu_limit, stream);
}

}  // namespace kernels
}  // namespace spark
