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

namespace {

__device__ static const float kE2M1Decode[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    __nv_fp8_e4m3 v;
    v.__x = raw;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 x = __nv_fp8_e4m3(v);
    return x.__x;
}

// Quantize a single float in [-6, 6] to nearest E2M1 nibble (exact round-to-nearest-even matching FP4)
__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag = 0;
    // Exact round-to-nearest-even: ties to even magnitudes (0=0.0, 2=1.0, 4=2.0, 6=4.0) use <=;
    // ties to odd magnitudes (1=0.5, 3=1.5, 5=3.0, 7=6.0) use <.
    if      (a <= 0.25f) mag = 0;  // 0.0 (even)
    else if (a <  0.75f) mag = 1;  // 0.5 (odd)
    else if (a <= 1.25f) mag = 2;  // 1.0 (even)
    else if (a <  1.75f) mag = 3;  // 1.5 (odd)
    else if (a <= 2.50f) mag = 4;  // 2.0 (even)
    else if (a <  3.50f) mag = 5;  // 3.0 (odd)
    else if (a <= 5.00f) mag = 6;  // 4.0 (even)
    else                 mag = 7;  // 6.0 (odd)
    return sign | mag;
}

__device__ __forceinline__ float fast_pow2_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & ((1u << 23) - 1u)) exp += 1;
    exp = min(max(exp, 0), 254);
    if (exp == 0) return __uint_as_float(0x00400000u);
    uint32_t out_bits = static_cast<uint32_t>(exp) << 23;
    return __uint_as_float(out_bits);
}

// Vectorized 1-warp-per-block (32 elems) in-place FP8 E4M3 + UE8M0 block=32 quant-dequant:
// Coalesced BF16 reads/writes across the warp, zero per-thread 32-element stride or double-load!
// Uses 64-bit per-row indexing (row * dim + blk * 32) to support long contexts.
__global__ void act_quant_fp8_inplace_kernel(
    __nv_bfloat16* __restrict__ x, int rows, int dim, int blks_per_row) {
    const int64_t total_blks = static_cast<int64_t>(rows) * blks_per_row;
    const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t warp_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         warp_global < total_blks;
         warp_global += warp_stride) {
        int64_t row = warp_global / blks_per_row;
        int64_t blk = warp_global % blks_per_row;
        __nv_bfloat16* p = x + static_cast<size_t>(row) * static_cast<size_t>(dim)
                             + static_cast<size_t>(blk) * 32 + lane;
        float v = __bfloat162float(*p);
        float amax = fmaxf(fabsf(v), 1e-4f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        float sc = fast_pow2_ceil(amax / 448.0f);
        float q = fminf(fmaxf(v * (1.0f / sc), -448.0f), 448.0f);
        *p = __float2bfloat16(fp8_e4m3_to_f32(f32_to_fp8_e4m3(q)) * sc);
    }
}

// In-place FP4 E2M1 + E4M3 (block=16) or UE8M0 (block=32) quant-dequant
__global__ void act_quant_fp4_inplace_kernel(
    __nv_bfloat16* x, int rows, int dim, int block_size, bool use_e4m3_scale) {
    const int64_t n_blks_per_row = dim / block_size;
    const int64_t total_blks = static_cast<int64_t>(rows) * n_blks_per_row;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         blk < total_blks;
         blk += stride) {
        int64_t r = blk / n_blks_per_row;
        int64_t b = blk % n_blks_per_row;
        __nv_bfloat16* p = x + static_cast<size_t>(r) * static_cast<size_t>(dim)
                             + static_cast<size_t>(b) * static_cast<size_t>(block_size);

        float amax = use_e4m3_scale ? (6.0f * (1.0f / 512.0f)) : (6.0f * 1e-37f);
        for (int i = 0; i < block_size; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(p[i])));
        }
        float sc = use_e4m3_scale ? fp8_e4m3_to_f32(f32_to_fp8_e4m3(amax / 6.0f))
                                  : fast_pow2_ceil(amax / 6.0f);
        float inv = 1.0f / sc;
        for (int i = 0; i < block_size; ++i) {
            float q = fminf(fmaxf(__bfloat162float(p[i]) * inv, -6.0f), 6.0f);
            uint8_t nib = f32_to_e2m1_nibble(q);
            p[i] = __float2bfloat16(kE2M1Decode[nib] * sc);
        }
    }
}

// Pack BF16 latent [n_tokens, head_dim] into compact FP4 E2M1 + E4M3 (block=16) KV cache (~288 B/tok!)
__global__ void pack_fp4_kv_kernel(
    const __nv_bfloat16* __restrict__ kv_in,
    uint8_t* __restrict__ kv_fp4_out,
    uint8_t* __restrict__ kv_scale_out,
    int n_tokens,
    int head_dim) {
    const int64_t n_blks = head_dim / 16;
    const int64_t total_blks = static_cast<int64_t>(n_tokens) * n_blks;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         blk < total_blks;
         blk += stride) {
        int64_t t = blk / n_blks;
        int64_t b = blk % n_blks;
        const __nv_bfloat16* src = kv_in + static_cast<size_t>(t) * static_cast<size_t>(head_dim)
                                         + static_cast<size_t>(b) * 16;

        float amax = 6.0f * (1.0f / 512.0f);
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
        }
        uint8_t sc_raw = f32_to_fp8_e4m3(amax / 6.0f);
        float sc = fp8_e4m3_to_f32(sc_raw);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        kv_scale_out[static_cast<size_t>(t) * static_cast<size_t>(n_blks) + static_cast<size_t>(b)] = sc_raw;
        uint8_t* dst = kv_fp4_out + static_cast<size_t>(t) * static_cast<size_t>(head_dim / 2)
                                  + static_cast<size_t>(b) * 8;
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = f32_to_e2m1_nibble(fminf(fmaxf(__bfloat162float(src[2 * i]) * inv, -6.0f), 6.0f));
            uint8_t hi = f32_to_e2m1_nibble(fminf(fmaxf(__bfloat162float(src[2 * i + 1]) * inv, -6.0f), 6.0f));
            dst[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// High-Speed FlashDecoding Split-KV Shared-KV Tiled CSA2 Sparse Attention!
// Specialized for compile-time HEAD_DIM (e.g. 512 for DeepSeek-V4.1-Flash-1214) so q_reg[16] & o_acc[16]
// stay 100% in GPU registers (ZERO local memory spill!) and SPLIT_K=16 saturates all 48 GB10 SMs!
//
// Because num_key_value_heads == 1 (MLA/CSA2), ALL Q heads share the exact same KV vector:
//   - Each block handles 8 Q heads (8 warps = 256 threads) over a slice of KV tokens [t_beg, t_end).
//   - All 8 warps cooperatively load KV_TILE=8 KV rows into __shared__ memory ONCE (8x BW amortization!).
//   - Vectorized BF16 (uint32_t / __nv_bfloat162) & FP4 (1 scale block = 16 dims per lane, 64-bit load) decode!
//   - Zero shared-memory bank conflicts (`s_kv[r][lane + e*32]` maps lane -> bank lane).
template <int HEAD_DIM>
__device__ __forceinline__ void csa2_sparse_attn_splitk_body(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ idxs,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int s,
    int n_heads,
    int sw_len,
    int comp_len,
    int total_topk,
    int split_k,
    float softmax_scale) {
    constexpr int WARPS_PER_BLK = 8;
    constexpr int KV_TILE = 8;
    constexpr int E_ITERS = HEAD_DIM / 32;  // 16 for HEAD_DIM=512 -> compile-time register array!

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int h       = blockIdx.x * WARPS_PER_BLK + warp_id;
    int sk      = blockIdx.z;

    // Partition [0, total_topk) evenly across split_k blocks
    int chunk = (total_topk + split_k - 1) / split_k;
    int t_beg = sk * chunk;
    int t_end = min(t_beg + chunk, total_topk);

    __shared__ float s_kv[KV_TILE][HEAD_DIM];
    __shared__ int32_t s_valid[KV_TILE];

    float q_reg[E_ITERS];
    float o_acc[E_ITERS];
    if (h < n_heads) {
        const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(s) * n_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < E_ITERS; ++e) {
            q_reg[e] = __bfloat162float(q_ptr[lane + e * 32]);
            o_acc[e] = 0.0f;
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int t0 = t_beg; t0 < t_end; t0 += KV_TILE) {
        int tile_n = min(KV_TILE, t_end - t0);

        if (warp_id < tile_n) {
            int32_t kv_idx = idxs ? idxs[t0 + warp_id] : -1;
            if (lane == 0) s_valid[warp_id] = (kv_idx >= 0) ? 1 : 0;
            if (kv_idx >= 0) {
                if (kv_idx < sw_len) {
                    // Vectorized BF162 load (32 lanes * 8 pairs = 512 elems!)
                    const __nv_bfloat162* kv2 =
                        reinterpret_cast<const __nv_bfloat162*>(sw_kv + static_cast<size_t>(kv_idx) * HEAD_DIM);
                    #pragma unroll
                    for (int e = 0; e < E_ITERS / 2; ++e) {
                        int idx2 = lane + e * 32;
                        float2 f2 = __bfloat1622float2(kv2[idx2]);
                        s_kv[warp_id][idx2 * 2]     = f2.x;
                        s_kv[warp_id][idx2 * 2 + 1] = f2.y;
                    }
                } else if (comp_kv_fp4 && comp_kv_scale) {
                    int cidx = kv_idx - sw_len;
                    if (cidx >= 0 && cidx < comp_len) {
                        const uint8_t* fp4_row = comp_kv_fp4 + static_cast<size_t>(cidx) * (HEAD_DIM >> 1);
                        const uint8_t* sc_row  = comp_kv_scale + static_cast<size_t>(cidx) * (HEAD_DIM >> 4);
                        if constexpr (HEAD_DIM == 512) {
                            // Exact 1-to-1 match: 32 lanes == 32 FP4 scale blocks of 16 dims!
                            // ONE scale read + ONE 64-bit load per thread!
                            float sc = fp8_e4m3_to_f32(sc_row[lane]);
                            uint64_t pack8 = reinterpret_cast<const uint64_t*>(fp4_row)[lane];
                            float* dst = &s_kv[warp_id][lane * 16];
                            #pragma unroll
                            for (int b = 0; b < 8; ++b) {
                                uint32_t byte_v = static_cast<uint32_t>((pack8 >> (b * 8)) & 0xFFu);
                                dst[2 * b]     = kE2M1Decode[byte_v & 0x0Fu] * sc;
                                dst[2 * b + 1] = kE2M1Decode[(byte_v >> 4) & 0x0Fu] * sc;
                            }
                        } else {
                            for (int d = lane; d < HEAD_DIM; d += 32) {
                                uint8_t pk = fp4_row[d >> 1];
                                uint8_t nib = (d & 1) ? ((pk >> 4) & 0x0Fu) : (pk & 0x0Fu);
                                s_kv[warp_id][d] = kE2M1Decode[nib] * fp8_e4m3_to_f32(sc_row[d >> 4]);
                            }
                        }
                    } else if (lane == 0) {
                        s_valid[warp_id] = 0;
                    }
                } else if (lane == 0) {
                    s_valid[warp_id] = 0;
                }
            }
        }
        __syncthreads();

        if (h < n_heads) {
            for (int r = 0; r < tile_n; ++r) {
                if (!s_valid[r]) continue;
                const float* kvr = s_kv[r];
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < E_ITERS; ++e) {
                    dot = fmaf(q_reg[e], kvr[lane + e * 32], dot);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);

                float sc = dot * softmax_scale;
                float new_max = fmaxf(m_max, sc);
                float alpha = (l_sum > 0.0f) ? ((m_max == new_max) ? 1.0f : __expf(m_max - new_max)) : 0.0f;
                float p = (sc > -INFINITY) ? __expf(sc - new_max) : 0.0f;
                l_sum = l_sum * alpha + p;
                #pragma unroll
                for (int e = 0; e < E_ITERS; ++e) {
                    o_acc[e] = fmaf(p, kvr[lane + e * 32], o_acc[e] * alpha);
                }
                m_max = new_max;
            }
        }
        __syncthreads();
    }

    if (h >= n_heads) return;

    if (split_k == 1) {
        float sink_val = attn_sink ? attn_sink[h] : -INFINITY;
        float m_fin = (l_sum > 0.0f) ? fmaxf(m_max, sink_val) : sink_val;
        float alpha_s = (l_sum > 0.0f && m_fin > -INFINITY) ? expf(m_max - m_fin) : 0.0f;
        float sink_e = (attn_sink && sink_val > -INFINITY && m_fin > -INFINITY) ? expf(sink_val - m_fin) : 0.0f;
        float l_fin = l_sum * alpha_s + sink_e;
        float scale_o = (l_fin > 0.0f) ? (alpha_s / l_fin) : 0.0f;
        __nv_bfloat16* o_ptr = out + (static_cast<size_t>(s) * n_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < E_ITERS; ++e) {
            o_ptr[lane + e * 32] = __float2bfloat16(o_acc[e] * scale_o);
        }
    } else {
        size_t slot = (static_cast<size_t>(s) * n_heads + h) * split_k + sk;
        if (lane == 0) {
            partial_ml[slot * 2]     = m_max;
            partial_ml[slot * 2 + 1] = l_sum;
        }
        float* po = partial_o + slot * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < E_ITERS; ++e) {
            po[lane + e * 32] = o_acc[e];
        }
    }
}

// Grid: (ceil(n_heads / 8), seqlen, split_k), Block: 256 threads (8 warps)
template <int HEAD_DIM>
__global__ void csa2_sparse_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,    // [seqlen, n_heads, split_k, HEAD_DIM] (unused when split_k == 1)
    float* __restrict__ partial_ml,   // [seqlen, n_heads, split_k, 2]        (unused when split_k == 1)
    int seqlen,
    int n_heads,
    int sw_len,
    int comp_len,
    int total_topk,
    int split_k,
    float softmax_scale) {
    (void)seqlen;
    const int s = blockIdx.y;
    const int32_t* idxs = topk_idxs + static_cast<size_t>(s) * total_topk;
    csa2_sparse_attn_splitk_body<HEAD_DIM>(
        q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, idxs, out,
        partial_o, partial_ml, s, n_heads, sw_len, comp_len, total_topk, split_k, softmax_scale);
}

template <int HEAD_DIM>
__global__ void csa2_batched_sparse_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const BatchAttnTokenDesc* __restrict__ descs,
    const float* __restrict__ attn_sink,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int n_heads,
    int split_k,
    float softmax_scale) {
    const int s = blockIdx.y;
    const BatchAttnTokenDesc d = descs[s];
    const int total_topk = d.sw_topk + d.comp_topk;
    csa2_sparse_attn_splitk_body<HEAD_DIM>(
        q, d.sw_kv, d.comp_kv_fp4, d.comp_kv_scale, attn_sink, d.topk_idxs, out,
        partial_o, partial_ml, s, n_heads, d.sw_len, d.comp_len, total_topk, split_k, softmax_scale);
}

// Stage-2 Split-KV online softmax reduction kernel (< 5 us on GB10)
// Grid: (n_heads, seqlen), Block: 256 threads
template <int HEAD_DIM>
__global__ void csa2_splitk_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    const float* __restrict__ attn_sink,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int split_k) {
    int h = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;

    __shared__ float s_w[32];
    __shared__ float s_inv_l;

    const int eff_sk = min(split_k, 32);
    size_t base_slot = (static_cast<size_t>(s) * n_heads + h) * split_k;
    if (tid == 0) {
        float m_global = -INFINITY;
        bool any_valid = false;
        for (int k = 0; k < eff_sk; ++k) {
            float lk = partial_ml[(base_slot + k) * 2 + 1];
            if (lk > 0.0f) {
                m_global = fmaxf(m_global, partial_ml[(base_slot + k) * 2]);
                any_valid = true;
            }
        }
        float sink_val = attn_sink ? attn_sink[h] : -INFINITY;
        float m_fin = any_valid ? fmaxf(m_global, sink_val) : sink_val;
        float l_total = 0.0f;
        for (int k = 0; k < eff_sk; ++k) {
            float mk = partial_ml[(base_slot + k) * 2];
            float lk = partial_ml[(base_slot + k) * 2 + 1];
            float wk = (lk > 0.0f && m_fin > -INFINITY) ? expf(mk - m_fin) : 0.0f;
            s_w[k] = wk;
            l_total += lk * wk;
        }
        if (attn_sink && sink_val > -INFINITY && m_fin > -INFINITY) {
            l_total += expf(sink_val - m_fin);
        }
        s_inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    }
    __syncthreads();

    float inv_l = s_inv_l;
    __nv_bfloat16* o_ptr = out + (static_cast<size_t>(s) * n_heads + h) * HEAD_DIM;
    for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < eff_sk; ++k) {
            float wk = s_w[k];
            if (wk > 0.0f) {
                acc = fmaf(wk, partial_o[(base_slot + k) * HEAD_DIM + d], acc);
            }
        }
        o_ptr[d] = __float2bfloat16(acc * inv_l);
    }
}

// Generic fallback for non-512 head_dim (e.g. small unit tests with head_dim=32/64)
__device__ __forceinline__ void csa2_sparse_attn_generic_body(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ idxs,
    __nv_bfloat16* __restrict__ out,
    int s,
    int n_heads,
    int head_dim,
    int sw_len,
    int comp_len,
    int total_topk,
    float softmax_scale) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_dot[32];
    __shared__ float s_score;
    __shared__ float s_q[512];
    __shared__ float s_o[512];

    const __nv_bfloat16* q_ptr = q + (static_cast<size_t>(s) * n_heads + h) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = __bfloat162float(q_ptr[d]);
        s_o[d] = 0.0f;
    }
    __syncthreads();

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int t = 0; t < total_topk; ++t) {
        int32_t kv_idx = idxs ? idxs[t] : -1;
        if (kv_idx < 0) continue;
        float partial = 0.0f;
        if (kv_idx < sw_len) {
            const __nv_bfloat16* kvp = sw_kv + static_cast<size_t>(kv_idx) * head_dim;
            for (int d = tid; d < head_dim; d += blockDim.x) partial += s_q[d] * __bfloat162float(kvp[d]);
        } else if (comp_kv_fp4 && comp_kv_scale) {
            int cidx = kv_idx - sw_len;
            if (cidx < 0 || cidx >= comp_len) continue;
            const uint8_t* fp4_row = comp_kv_fp4 + static_cast<size_t>(cidx) * (head_dim / 2);
            const uint8_t* sc_row  = comp_kv_scale + static_cast<size_t>(cidx) * (head_dim / 16);
            for (int d = tid; d < head_dim; d += blockDim.x) {
                uint8_t pk = fp4_row[d >> 1];
                uint8_t nib = (d & 1) ? ((pk >> 4) & 0x0Fu) : (pk & 0x0Fu);
                partial += s_q[d] * kE2M1Decode[nib] * fp8_e4m3_to_f32(sc_row[d >> 4]);
            }
        } else {
            continue;
        }
        int lane = tid & 31, wid = tid >> 5;
        for (int off = 16; off > 0; off >>= 1) partial += __shfl_down_sync(0xffffffff, partial, off);
        if (lane == 0) s_dot[wid] = partial;
        __syncthreads();
        if (wid == 0) {
            int nw = blockDim.x >> 5;
            float tot = (lane < nw) ? s_dot[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffff, tot, off);
            if (lane == 0) s_score = tot * softmax_scale;
        }
        __syncthreads();
        float sc = s_score;
        float new_max = fmaxf(m_max, sc);
        float alpha = (l_sum > 0.0f) ? ((m_max == new_max) ? 1.0f : expf(m_max - new_max)) : 0.0f;
        float p = (sc > -INFINITY) ? expf(sc - new_max) : 0.0f;
        l_sum = l_sum * alpha + p;
        if (kv_idx < sw_len) {
            const __nv_bfloat16* kvp = sw_kv + static_cast<size_t>(kv_idx) * head_dim;
            for (int d = tid; d < head_dim; d += blockDim.x) s_o[d] = s_o[d] * alpha + p * __bfloat162float(kvp[d]);
        } else {
            int cidx = kv_idx - sw_len;
            const uint8_t* fp4_row = comp_kv_fp4 + static_cast<size_t>(cidx) * (head_dim / 2);
            const uint8_t* sc_row  = comp_kv_scale + static_cast<size_t>(cidx) * (head_dim / 16);
            for (int d = tid; d < head_dim; d += blockDim.x) {
                uint8_t pk = fp4_row[d >> 1];
                uint8_t nib = (d & 1) ? ((pk >> 4) & 0x0Fu) : (pk & 0x0Fu);
                s_o[d] = s_o[d] * alpha + p * kE2M1Decode[nib] * fp8_e4m3_to_f32(sc_row[d >> 4]);
            }
        }
        m_max = new_max;
        __syncthreads();
    }
    float sink_val = attn_sink ? attn_sink[h] : -INFINITY;
    float m_fin = (l_sum > 0.0f) ? fmaxf(m_max, sink_val) : sink_val;
    float alpha_s = (l_sum > 0.0f && m_fin > -INFINITY) ? expf(m_max - m_fin) : 0.0f;
    float sink_e = (attn_sink && sink_val > -INFINITY && m_fin > -INFINITY) ? expf(sink_val - m_fin) : 0.0f;
    float l_fin = l_sum * alpha_s + sink_e;
    float scale_o = (l_fin > 0.0f) ? (alpha_s / l_fin) : 0.0f;
    __nv_bfloat16* o_ptr = out + (static_cast<size_t>(s) * n_heads + h) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) o_ptr[d] = __float2bfloat16(s_o[d] * scale_o);
}

__global__ void csa2_sparse_attn_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    __nv_bfloat16* __restrict__ out,
    int seqlen,
    int n_heads,
    int head_dim,
    int sw_len,
    int comp_len,
    int total_topk,
    float softmax_scale) {
    (void)seqlen;
    const int s = blockIdx.y;
    const int32_t* idxs = topk_idxs + static_cast<size_t>(s) * total_topk;
    csa2_sparse_attn_generic_body(
        q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, idxs, out,
        s, n_heads, head_dim, sw_len, comp_len, total_topk, softmax_scale);
}

__global__ void csa2_batched_sparse_attn_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const BatchAttnTokenDesc* __restrict__ descs,
    const float* __restrict__ attn_sink,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    int head_dim,
    float softmax_scale) {
    const int s = blockIdx.y;
    const BatchAttnTokenDesc d = descs[s];
    const int total_topk = d.sw_topk + d.comp_topk;
    csa2_sparse_attn_generic_body(
        q, d.sw_kv, d.comp_kv_fp4, d.comp_kv_scale, attn_sink, d.topk_idxs, out,
        s, n_heads, head_dim, d.sw_len, d.comp_len, total_topk, softmax_scale);
}

// Per-stream, CUDA-Graph-safe scratch for Split-KV FlashDecoding.
// Base buffer (kBaseSlots = 4096) is allocated once per stream and never freed/resized.
struct SplitKScratch {
    static constexpr int kMaxSlots = 16;
    static constexpr size_t kBaseSlots = 4096;  // covers seq<=8, heads<=64, split_k<=16
    struct Slot {
        bool used = false;
        cudaStream_t stream = nullptr;
        float* base_o = nullptr;
        float* base_ml = nullptr;
        float* large_o = nullptr;
        float* large_ml = nullptr;
        size_t large_cap = 0;
    };
    Slot slots[kMaxSlots];
    std::mutex mu;

    bool acquire(size_t need_slots, int head_dim, cudaStream_t stream,
                 float*& out_o, float*& out_ml) {
        std::lock_guard<std::mutex> lk(mu);
        Slot* slot = nullptr;
        for (int i = 0; i < kMaxSlots; ++i) {
            if (slots[i].used && slots[i].stream == stream) {
                slot = &slots[i];
                break;
            }
        }
        if (!slot) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(stream, &cs);
            if (cs != cudaStreamCaptureStatusNone) return false;
            for (int i = 0; i < kMaxSlots; ++i) {
                if (!slots[i].used) {
                    float* bo = nullptr;
                    float* bml = nullptr;
                    SPARK_CUDA_CHECK(cudaMalloc(&bo, kBaseSlots * static_cast<size_t>(head_dim) * sizeof(float)));
                    cudaError_t err2 = cudaMalloc(&bml, kBaseSlots * 2 * sizeof(float));
                    if (err2 != cudaSuccess) {
                        cudaFree(bo);
                        SPARK_CUDA_CHECK(err2);
                    }
                    slots[i].stream = stream;
                    slots[i].base_o = bo;
                    slots[i].base_ml = bml;
                    slots[i].used = true;
                    slot = &slots[i];
                    break;
                }
            }
            if (!slot) return false;
        }
        if (need_slots <= kBaseSlots) {
            out_o = slot->base_o;
            out_ml = slot->base_ml;
            return true;
        }
        if (need_slots <= slot->large_cap && slot->large_o && slot->large_ml) {
            out_o = slot->large_o;
            out_ml = slot->large_ml;
            return true;
        }
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cs);
        if (cs != cudaStreamCaptureStatusNone) return false;
        if (slot->large_o || slot->large_ml) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (slot->large_o) { cudaFree(slot->large_o); slot->large_o = nullptr; }
            if (slot->large_ml) { cudaFree(slot->large_ml); slot->large_ml = nullptr; }
            slot->large_cap = 0;
        }
        float* lo = nullptr;
        float* lml = nullptr;
        SPARK_CUDA_CHECK(cudaMalloc(&lo, need_slots * static_cast<size_t>(head_dim) * sizeof(float)));
        cudaError_t err2 = cudaMalloc(&lml, need_slots * 2 * sizeof(float));
        if (err2 != cudaSuccess) {
            cudaFree(lo);
            SPARK_CUDA_CHECK(err2);
        }
        slot->large_o = lo;
        slot->large_ml = lml;
        slot->large_cap = need_slots;
        out_o = slot->large_o;
        out_ml = slot->large_ml;
        return true;
    }

    void release(cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < kMaxSlots; ++i) {
            if (slots[i].used && slots[i].stream == stream) {
                (void)cudaStreamSynchronize(stream);
                if (slots[i].base_o) { (void)cudaFree(slots[i].base_o); slots[i].base_o = nullptr; }
                if (slots[i].base_ml) { (void)cudaFree(slots[i].base_ml); slots[i].base_ml = nullptr; }
                if (slots[i].large_o) { (void)cudaFree(slots[i].large_o); slots[i].large_o = nullptr; }
                if (slots[i].large_ml) { (void)cudaFree(slots[i].large_ml); slots[i].large_ml = nullptr; }
                slots[i].large_cap = 0;
                slots[i].stream = nullptr;
                slots[i].used = false;
            }
        }
    }
};
static SplitKScratch g_splitk_scratch;

// CSA2 Hierarchical Sparse Indexer scoring kernel:
// Grid: (ceil(comp_len / 64), seqlen), Block: 64 threads (1 thread per compressed KV position t)
__global__ void csa2_indexer_scores_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    int index_head_dim,
    float head_weight_scale) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    if (t >= comp_len || s >= seqlen) return;

    const __nv_bfloat16* kp = k_idx + static_cast<size_t>(t) * index_head_dim;
    const __nv_bfloat16* wp = weights + static_cast<size_t>(s) * n_local_heads;
    float total = 0.0f;

    for (int h = 0; h < n_local_heads; ++h) {
        const __nv_bfloat16* qp = q_idx + (static_cast<size_t>(s) * n_local_heads + h) * index_head_dim;
        float dot = 0.0f;
        for (int d = 0; d < index_head_dim; ++d) {
            dot = fmaf(__bfloat162float(qp[d]), __bfloat162float(kp[d]), dot);
        }
        if (dot > 0.0f) {
            total = fmaf(dot, __bfloat162float(wp[h]) * head_weight_scale, total);
        }
    }
    scores_out[static_cast<size_t>(s) * comp_len + t] = total;
}

// Order-preserving float -> uint32 mapping for exact 32-step GPU threshold binary search
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ int block_sum_256(int val, int tid, int* s_warp) {
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();
    int tot = 0;
    if (wid == 0) {
        tot = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffff, tot, off);
        if (lane == 0) s_warp[0] = tot;
    }
    __syncthreads();
    return s_warp[0];
}

// 100% GPU Level-1 Candidate Block Selection (zero host sync!)
// Grid: seqlen, Block: 256 threads
__global__ void csa2_gpu_cand_blocks_kernel(
    const float* __restrict__ scores,
    uint8_t* __restrict__ cand_mask_out,
    int comp_len,
    int start_pos,
    int ratio,
    int block_size,
    int topk_blocks) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    int reach = (ratio > 0) ? min((start_pos + s + 1) / ratio, comp_len) : 0;
    int nblk = (comp_len + block_size - 1) / block_size;
    int keep_b = min(topk_blocks, nblk);
    int last_b = (reach > 0) ? ((reach - 1) / block_size) : -1;

    const float* sc_row = scores + static_cast<size_t>(s) * comp_len;
    uint8_t* mask_row = cand_mask_out + static_cast<size_t>(s) * comp_len;

    // Helper lambda computing block max score on the fly (zero extra global memory!)
    auto block_score = [&](int b) -> float {
        if (b == last_b) return INFINITY;  // pin newest partial block (matches model.py line 606!)
        int beg = b * block_size;
        if (beg >= reach) return -INFINITY;
        float mx = -INFINITY;
        int end = min(beg + block_size, reach);
        for (int t = beg; t < end; ++t) mx = fmaxf(mx, sc_row[t]);
        return mx;
    };

    __shared__ int s_warp[8];
    uint32_t lo = 0u, hi = 0xFFFFFFFFu;
    if (keep_b > 0 && reach > 0) {
        for (int bit = 31; bit >= 0; --bit) {
            uint32_t mid = lo + ((hi - lo) >> 1) + 1u;
            int cnt = 0;
            for (int b = tid; b < nblk; b += 256) {
                if (b * block_size < reach && float_to_ordered_u32(block_score(b)) >= mid) ++cnt;
            }
            int tot = block_sum_256(cnt, tid, s_warp);
            if (tot >= keep_b) lo = mid;
            else hi = mid - 1u;
        }
    }
    uint32_t thresh = lo;

    // Count strictly greater blocks so exact ties are broken deterministically by smallest block idx
    int gt_cnt = 0;
    if (keep_b > 0 && reach > 0) {
        for (int b = tid; b < nblk; b += 256) {
            if (b * block_size < reach && float_to_ordered_u32(block_score(b)) > thresh) ++gt_cnt;
        }
    }
    int n_gt = block_sum_256(gt_cnt, tid, s_warp);
    int rem_ties = (keep_b > 0 && reach > 0) ? max(0, keep_b - n_gt) : 0;

    // Emit candidate mask in ascending block order
    __shared__ int s_tie_used;
    __shared__ uint8_t s_flag[256];
    if (tid == 0) s_tie_used = 0;
    __syncthreads();

    for (int b0 = 0; b0 < nblk; b0 += 256) {
        int b = b0 + tid;
        uint8_t sel = 0;
        uint8_t is_tie = 0;
        if (b < nblk && keep_b > 0 && b * block_size < reach) {
            float bs = block_score(b);
            uint32_t u = float_to_ordered_u32(bs);
            if (u > thresh) sel = 1;
            else if (u == thresh) is_tie = 1;
        }
        s_flag[tid] = is_tie;
        __syncthreads();
        if (is_tie) {
            int rank = 0;
            for (int i = 0; i < tid; ++i) rank += s_flag[i];
            if (s_tie_used + rank < rem_ties) sel = 1;
        }
        __syncthreads();
        if (tid == 0) {
            int chunk_ties = 0;
            for (int i = 0; i < 256; ++i) chunk_ties += s_flag[i];
            s_tie_used += chunk_ties;
        }
        __syncthreads();
        if (b < nblk) {
            int beg = b * block_size;
            int end = min(beg + block_size, comp_len);
            for (int t = beg; t < end; ++t) mask_row[t] = sel;
        }
    }
}

__device__ __forceinline__ void csa2_topk_merge_body(
    const float* __restrict__ sc_row,
    const uint8_t* __restrict__ cm_row,
    int32_t* __restrict__ dst,
    int s,
    int start_pos,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode,
    int sw_hist_len) {
    int tid = threadIdx.x;

    // 1. Write exact sliding-window prefix indices [0 .. sw_topk - 1]
    int cur_pos = start_pos + s;
    if (sw_hist_len >= 0) {
        int q_lin = sw_hist_len + s;
        int base = max(0, q_lin - win + 1);
        for (int j = tid; j < sw_topk; j += 256) {
            int idx = base + j;
            dst[j] = (idx <= q_lin) ? idx : -1;
        }
    } else if (start_pos == 0) {
        int base = max(0, s - win + 1);
        for (int j = tid; j < sw_topk; j += 256) {
            int idx = base + j;
            dst[j] = (idx <= s) ? idx : -1;
        }
    } else {
        int valid = min(cur_pos + 1, win);
        int first_pos = cur_pos - valid + 1;
        int ring_cap = (sw_len > 0) ? sw_len : win;
        for (int j = tid; j < sw_topk; j += 256) {
            dst[j] = (j < valid) ? ((first_pos + j) % ring_cap) : -1;
        }
    }

    if (comp_topk <= 0 || mode == 1) return;

    int reach = (ratio > 0) ? min((cur_pos + 1) / ratio, comp_len) : 0;
    int32_t* cdst = dst + sw_topk;

    // Mode 2: fallback recent compressed positions (synthetic weights without indexer)
    if (mode == 2 || !sc_row) {
        int start_c = max(0, reach - comp_topk);
        for (int j = tid; j < comp_topk; j += 256) {
            int cidx = start_c + j;
            cdst[j] = (cidx < reach) ? (sw_len + cidx) : -1;
        }
        return;
    }

    // Mode 0: exact GPU top-comp_topk selection in ascending position order!
    __shared__ int s_warp[8];
    uint32_t lo = 0u, hi = 0xFFFFFFFFu;
    if (reach > 0) {
        for (int bit = 31; bit >= 0; --bit) {
            uint32_t mid = lo + ((hi - lo) >> 1) + 1u;
            int cnt = 0;
            for (int t = tid; t < comp_len; t += 256) {
                if (t < reach && (!cm_row || cm_row[t])) {
                    float sv = sc_row[t];
                    if (float_to_ordered_u32(isnan(sv) ? -INFINITY : sv) >= mid) ++cnt;
                }
            }
            int tot = block_sum_256(cnt, tid, s_warp);
            if (tot >= comp_topk) lo = mid;
            else hi = mid - 1u;
        }
    }
    uint32_t thresh = lo;

    int gt_cnt = 0;
    if (reach > 0) {
        for (int t = tid; t < comp_len; t += 256) {
            if (t < reach && (!cm_row || cm_row[t])) {
                float sv = sc_row[t];
                if (float_to_ordered_u32(isnan(sv) ? -INFINITY : sv) > thresh) ++gt_cnt;
            }
        }
    }
    int n_gt = block_sum_256(gt_cnt, tid, s_warp);
    int rem_ties = (reach > 0) ? max(0, comp_topk - n_gt) : 0;

    __shared__ int s_out_pos;
    __shared__ int s_tie_used;
    __shared__ uint8_t s_sel[256];
    __shared__ uint8_t s_tie[256];
    if (tid == 0) {
        s_out_pos = 0;
        s_tie_used = 0;
    }
    __syncthreads();

    // Single ascending pass emits exact top-comp_topk ALREADY sorted by position t!
    for (int t0 = 0; t0 < comp_len; t0 += 256) {
        int t = t0 + tid;
        uint8_t is_gt = 0, is_tie = 0;
        bool valid = (t < reach) && (!cm_row || cm_row[t]);
        if (valid) {
            float sv = sc_row[t];
            uint32_t u = float_to_ordered_u32(isnan(sv) ? -INFINITY : sv);
            if (u > thresh) is_gt = 1;
            else if (u == thresh) is_tie = 1;
        }
        s_tie[tid] = is_tie;
        __syncthreads();

        uint8_t sel = is_gt;
        if (is_tie) {
            int trank = 0;
            for (int i = 0; i < tid; ++i) trank += s_tie[i];
            if (s_tie_used + trank < rem_ties) sel = 1;
        }
        s_sel[tid] = sel;
        __syncthreads();

        if (sel) {
            int pos_off = 0;
            for (int i = 0; i < tid; ++i) pos_off += s_sel[i];
            int out_i = s_out_pos + pos_off;
            if (out_i < comp_topk) {
                cdst[out_i] = valid ? (sw_len + t) : -1;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int c_sel = 0, c_tie = 0;
            for (int i = 0; i < 256; ++i) { c_sel += s_sel[i]; c_tie += s_tie[i]; }
            s_out_pos += c_sel;
            s_tie_used += c_tie;
        }
        __syncthreads();
    }
    for (int j = s_out_pos + tid; j < comp_topk; j += 256) {
        cdst[j] = -1;
    }
}

// 100% GPU Sliding-Window + Level-2 Top-K Sparse Indexer Merge (ascending position order, zero host sync!)
// Grid: seqlen, Block: 256 threads
__global__ void csa2_gpu_topk_merge_kernel(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ cand_mask,
    int32_t* __restrict__ out_idxs,
    int start_pos,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode,
    int sw_hist_len) {
    const int s = blockIdx.x;
    const int total_topk = sw_topk + comp_topk;
    const float* sc_row = scores ? (scores + static_cast<size_t>(s) * comp_len) : nullptr;
    const uint8_t* cm_row = cand_mask ? (cand_mask + static_cast<size_t>(s) * comp_len) : nullptr;
    csa2_topk_merge_body(sc_row, cm_row, out_idxs + static_cast<size_t>(s) * total_topk,
                         s, start_pos, win, sw_len, sw_topk, comp_len, comp_topk, ratio, mode, sw_hist_len);
}

__global__ void csa2_batched_topk_merge_kernel(
    const BatchAttnTokenDesc* __restrict__ descs,
    int win,
    int ratio) {
    const BatchAttnTokenDesc d = descs[blockIdx.x];
    csa2_topk_merge_body(d.idx_scores, d.cand_mask, d.topk_idxs,
                         d.local_s, d.start_pos, win, d.sw_len, d.sw_topk,
                         d.comp_len, d.comp_topk, ratio, d.merge_mode, d.sw_hist_len);
}

// Engram gated residual injection (exact match with model.py Engram.forward lines 355-365)
// Grid: (hc_mult, seqlen), Block: 256 threads
__global__ void engram_gate_inject_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ kv,
    const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_w,
    const uint8_t* __restrict__ image_mask,
    int seqlen,
    int hc_mult,
    int dim,
    float eps) {
    int c = blockIdx.x;
    int s = blockIdx.y;
    if (image_mask && image_mask[s] != 0) return;
    int tid = threadIdx.x;
    __shared__ float smem_h[32], smem_k[32], smem_dot[32];
    __shared__ float s_gate;

    __nv_bfloat16* x_ptr = x + (static_cast<size_t>(s) * hc_mult + c) * dim;
    const __nv_bfloat16* key_ptr = kv + (static_cast<size_t>(s) * (hc_mult + 1) + c) * dim;
    const __nv_bfloat16* val_ptr = kv + (static_cast<size_t>(s) * (hc_mult + 1) + hc_mult) * dim;
    const __nv_bfloat16* qw_ptr  = q_w + static_cast<size_t>(c) * dim;
    const __nv_bfloat16* kw_ptr  = k_w + static_cast<size_t>(c) * dim;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        float hv = __bfloat162float(x_ptr[d]);
        float kv_v = __bfloat162float(key_ptr[d]);
        float w = __bfloat162float(qw_ptr[d]) * __bfloat162float(kw_ptr[d]);
        h_sq += hv * hv;
        k_sq += kv_v * kv_v;
        dot  += hv * w * kv_v;
    }

    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        h_sq += __shfl_down_sync(0xffffffff, h_sq, off);
        k_sq += __shfl_down_sync(0xffffffff, k_sq, off);
        dot  += __shfl_down_sync(0xffffffff, dot, off);
    }
    if (lane == 0) {
        smem_h[wid] = h_sq;
        smem_k[wid] = k_sq;
        smem_dot[wid] = dot;
    }
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        float hs = (lane < nw) ? smem_h[lane] : 0.0f;
        float ks = (lane < nw) ? smem_k[lane] : 0.0f;
        float ds = (lane < nw) ? smem_dot[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            hs += __shfl_down_sync(0xffffffff, hs, off);
            ks += __shfl_down_sync(0xffffffff, ks, off);
            ds += __shfl_down_sync(0xffffffff, ds, off);
        }
        if (lane == 0) {
            float rstd = rsqrtf(hs / dim + eps) * rsqrtf(ks / dim + eps);
            float ndot = ds * rstd * rsqrtf(static_cast<float>(dim));
            float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            s_gate = 1.0f / (1.0f + expf(-signed_sqrt));
        }
    }
    __syncthreads();

    float g = s_gate;
    for (int d = tid; d < dim; d += blockDim.x) {
        float hv = __bfloat162float(x_ptr[d]);
        float vv = __bfloat162float(val_ptr[d]);
        x_ptr[d] = __float2bfloat16(hv + g * vv);
    }
}

}  // namespace

namespace detail {
void release_csa2_splitk_scratch(cudaStream_t stream) {
    g_splitk_scratch.release(stream);
}
}  // namespace detail

void launch_act_quant_fp8_inplace(__nv_bfloat16* x, int rows, int dim, cudaStream_t stream) {
    if (rows <= 0) return;
    if (dim <= 0 || (dim % 32) != 0) {
        throw std::invalid_argument("launch_act_quant_fp8_inplace: dim must be positive and a multiple of 32");
    }
    int blks_per_row = dim / 32;
    int64_t total_blks = static_cast<int64_t>(rows) * blks_per_row;
    constexpr int kWarpsPerBlk = 8;  // 256 threads = 8 blocks of 32 elems (512B coalesced!)
    int64_t blocks = std::min<int64_t>((total_blks + kWarpsPerBlk - 1) / kWarpsPerBlk, 1048576);
    act_quant_fp8_inplace_kernel<<<static_cast<unsigned int>(blocks), kWarpsPerBlk * 32, 0, stream>>>(
        x, rows, dim, blks_per_row);
    SPARK_KERNEL_CHECK();
}

void launch_act_quant_fp4_inplace(
    __nv_bfloat16* x, int rows, int dim, int block_size, bool use_e4m3_scale, cudaStream_t stream) {
    if (rows <= 0 || block_size <= 0 || dim < block_size) return;
    int64_t total = static_cast<int64_t>(rows) * (dim / block_size);
    if (total <= 0) return;
    int threads = 256;
    int64_t blocks = std::min<int64_t>((total + threads - 1) / threads, 1048576);
    act_quant_fp4_inplace_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        x, rows, dim, block_size, use_e4m3_scale);
    SPARK_KERNEL_CHECK();
}

void launch_pack_fp4_kv(
    const __nv_bfloat16* kv_in,
    uint8_t* kv_fp4_out,
    uint8_t* kv_scale_out,
    int n_tokens,
    int head_dim,
    cudaStream_t stream) {
    if (n_tokens <= 0 || head_dim < 16) return;
    int64_t total = static_cast<int64_t>(n_tokens) * (head_dim / 16);
    if (total <= 0) return;
    int threads = 256;
    int64_t blocks = std::min<int64_t>((total + threads - 1) / threads, 1048576);
    pack_fp4_kv_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        kv_in, kv_fp4_out, kv_scale_out, n_tokens, head_dim);
    SPARK_KERNEL_CHECK();
}

__device__ __forceinline__ void csa2_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void csa2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void csa2_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void csa2_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

// High-throughput BF16 Tensor Core MQA CSA2 sparse prefill attention (HEAD_DIM=512, BH=32, BKV=32).
// Dynamic SMEM = 75 KB <= 99 KB (GB10), 512 threads (16 warps). Exploits full TP=2 MQA reuse (all 32 Q heads
// share 1 KV load/dequant!) + ldmatrix.m8n8.x4/x2/x2.trans with +8 BF16 padding (zero LDS bank conflicts!).
// Grid: ((n_heads + 31) / 32, seqlen), Block: 512 threads (16 warps).
constexpr size_t kCsa2PrefillDynSmemBytes = (32 * 520 * 2) + (32 * 520 * 2) + (2 * 32 * 32 * 4) + (32 * 32 * 2);

__global__ void csa2_sparse_attn_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    __nv_bfloat16* __restrict__ out,
    int seqlen,
    int n_heads,
    int sw_len,
    int comp_len,
    int total_topk,
    float softmax_scale) {
    constexpr int D = 512;
    constexpr int D_STR = 520;  // +8 BF16 (16B) padding -> +4 banks/row -> bank-conflict-free ldmatrix!
    constexpr int BH = 32;
    constexpr int BKV = 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int h_base = blockIdx.x * BH;
    const int s = blockIdx.y;
    if (s >= seqlen || h_base >= n_heads) return;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __nv_bfloat16* s_q = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __nv_bfloat16* s_kv = s_q + BH * D_STR;
    float* s_s = reinterpret_cast<float*>(s_kv + BKV * D_STR);
    __nv_bfloat16* s_p = reinterpret_cast<__nv_bfloat16*>(s_s + 2 * BH * BKV);

    __shared__ int32_t s_valid[BKV];
    __shared__ float s_m[BH];
    __shared__ float s_l[BH];
    __shared__ float s_alpha[BH];

    // Load Q[s, h_base..h_base+31, 0..511] once into SMEM (32 * 64 = 2048 uint4 -> 4 per thread)
    for (int i = tid; i < 2048; i += 512) {
        const int lh = i >> 6;        // 0..31 (64 uint4 per 512-BF16 row)
        const int d8 = (i & 63) * 8;
        const int gh = h_base + lh;
        uint4 v = (gh < n_heads)
            ? __ldg(reinterpret_cast<const uint4*>(q + (static_cast<size_t>(s) * n_heads + gh) * D + d8))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(s_q + lh * D_STR + d8) = v;
    }
    if (tid < BH) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    // Per-warp output accumulator for P @ V: 16 warps = (2 head-halves x 8 D-tiles of 64 cols)
    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;

    const int32_t* idxs = topk_idxs + static_cast<size_t>(s) * total_topk;
    const int wm_q = (wid >> 3) & 1;   // 0..1 -> m_off_q = 0 or 16
    const int wk_q = (wid >> 2) & 1;   // 0..1 -> k_beg_q = 0 or 256
    const int wn_q = wid & 3;          // 0..3 -> n_off_q = 0, 8, 16, 24
    const int m_off_q = wm_q * 16;
    const int k_beg_q = wk_q * 256;
    const int n_off_q = wn_q * 8;

    const int wm_o = wid >> 3;         // 0..1 -> m_off_o = 0 or 16
    const int wn_o = wid & 7;          // 0..7 -> d_base = wid%8 * 64
    const int m_off_o = wm_o * 16;
    const int d_base = wn_o * 64;

    for (int t0 = 0; t0 < total_topk; t0 += BKV) {
        const int tile_n = min(BKV, total_topk - t0);
        // 16 warps cooperatively load/dequant 32 KV rows (2 rows per warp)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 16 + wid;
            const int32_t kv_idx = (r < tile_n) ? idxs[t0 + r] : -1;
            if (lane == 0) s_valid[r] = (kv_idx >= 0) ? 1 : 0;
            __nv_bfloat16* dst_row = s_kv + r * D_STR;
            if (kv_idx >= 0 && kv_idx < sw_len) {
                const uint4* src = reinterpret_cast<const uint4*>(sw_kv + static_cast<size_t>(kv_idx) * D);
                uint4* dst = reinterpret_cast<uint4*>(dst_row);
                dst[lane] = __ldg(src + lane);
                dst[lane + 32] = __ldg(src + lane + 32);
            } else if (kv_idx >= sw_len && comp_kv_fp4 && comp_kv_scale && (kv_idx - sw_len) < comp_len) {
                const int cidx = kv_idx - sw_len;
                const uint8_t* fp4_row = comp_kv_fp4 + static_cast<size_t>(cidx) * (D >> 1);
                const uint8_t* sc_row = comp_kv_scale + static_cast<size_t>(cidx) * (D >> 4);
                const float sc = fp8_e4m3_to_f32(sc_row[lane]);
                const uint64_t pack8 = reinterpret_cast<const uint64_t*>(fp4_row)[lane];
                __nv_bfloat16* dst = dst_row + lane * 16;
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint32_t bv = static_cast<uint32_t>((pack8 >> (b * 8)) & 0xFFu);
                    dst[2 * b]     = __float2bfloat16(kE2M1Decode[bv & 0x0Fu] * sc);
                    dst[2 * b + 1] = __float2bfloat16(kE2M1Decode[(bv >> 4) & 0x0Fu] * sc);
                }
            } else {
                if (lane == 0) s_valid[r] = 0;
                uint4* dst = reinterpret_cast<uint4*>(dst_row);
                dst[lane] = make_uint4(0, 0, 0, 0);
                dst[lane + 32] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 1. Q @ K^T: [32, 512] x [32, 512]^T -> [32, 32] via 2 M-warps x 4 N-warps x 2 K-warps (256 dims each)
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        const __nv_bfloat16* q_ld_base = s_q + (m_off_q + (lane & 15)) * D_STR + ((lane >> 4) * 8);
        const __nv_bfloat16* k_ld_base = s_kv + (n_off_q + (lane & 7)) * D_STR + (((lane >> 3) & 1) * 8);
        #pragma unroll
        for (int k0 = k_beg_q; k0 < k_beg_q + 256; k0 += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            csa2_ldmatrix_x4(a0, a1, a2, a3, q_ld_base + k0);
            csa2_ldmatrix_x2(b0, b1, k_ld_base + k0);
            csa2_mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
        }
        float* ss_base = s_s + (wk_q * BH + m_off_q) * BKV + n_off_q;
        ss_base[grp * BKV + t4 * 2]           = sd0;
        ss_base[grp * BKV + t4 * 2 + 1]       = sd1;
        ss_base[(grp + 8) * BKV + t4 * 2]     = sd2;
        ss_base[(grp + 8) * BKV + t4 * 2 + 1] = sd3;
        __syncthreads();

        // 2. Online softmax over 32 KV positions (16 warps x 2 heads/warp, full 32-lane warp reduction!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lh = wid * 2 + p;
            const int r = lane;
            float dot = s_s[lh * BKV + r] + s_s[(BH + lh) * BKV + r];
            float val = s_valid[r] ? (dot * softmax_scale) : -INFINITY;
            float rmax = val;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, off));
            float old_m = s_m[lh];
            float old_l = s_l[lh];
            float new_m = fmaxf(old_m, rmax);
            float alpha = (old_l > 0.0f) ? ((old_m == new_m) ? 1.0f : __expf(old_m - new_m)) : 0.0f;
            float pv = (s_valid[r] && val > -INFINITY && new_m > -INFINITY) ? __expf(val - new_m) : 0.0f;
            s_p[lh * BKV + r] = __float2bfloat16(pv);
            float psum = pv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffff, psum, off);
            if (r == 0) {
                s_l[lh] = old_l * alpha + psum;
                s_m[lh] = new_m;
                s_alpha[lh] = alpha;
            }
        }
        __syncthreads();

        // 3. Rescale O once per BKV=32 tile & accumulate P @ V via ldmatrix.m8n8.x2.trans
        const float al0 = s_alpha[m_off_o + grp];
        const float al1 = s_alpha[m_off_o + grp + 8];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_acc[ni][0] *= al0; o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al1; o_acc[ni][3] *= al1;
        }
        #pragma unroll
        for (int kv_k = 0; kv_k < BKV; kv_k += 16) {
            uint32_t pa0, pa1, pa2, pa3;
            csa2_ldmatrix_x4(pa0, pa1, pa2, pa3, s_p + (m_off_o + (lane & 15)) * BKV + kv_k + ((lane >> 4) * 8));
            const __nv_bfloat16* v_ld_base = s_kv + (kv_k + (lane & 15)) * D_STR + d_base;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                uint32_t v0, v1;
                csa2_ldmatrix_x2_trans(v0, v1, v_ld_base + ni * 8);
                csa2_mma_m16n8k16_bf16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                       pa0, pa1, pa2, pa3, v0, v1);
            }
        }
        __syncthreads();
    }

    const int gh0 = h_base + m_off_o + grp;
    const int gh1 = gh0 + 8;
    if (gh0 < n_heads) {
        const float m0 = s_m[m_off_o + grp];
        const float l0_raw = s_l[m_off_o + grp];
        const float sink0 = attn_sink ? attn_sink[gh0] : -INFINITY;
        const float m_fin0 = (l0_raw > 0.0f) ? fmaxf(m0, sink0) : sink0;
        const float alpha0 = (l0_raw > 0.0f && m_fin0 > -INFINITY) ? expf(m0 - m_fin0) : 0.0f;
        const float sink_e0 = (attn_sink && sink0 > -INFINITY && m_fin0 > -INFINITY) ? expf(sink0 - m_fin0) : 0.0f;
        const float l0 = l0_raw * alpha0 + sink_e0;
        const float sc0 = (l0 > 0.0f) ? (alpha0 / l0) : 0.0f;
        __nv_bfloat16* op0 = out + (static_cast<size_t>(s) * n_heads + gh0) * D;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int d0 = d_base + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(op0 + d0) =
                __float22bfloat162_rn(make_float2(o_acc[ni][0] * sc0, o_acc[ni][1] * sc0));
        }
    }
    if (gh1 < n_heads) {
        const float m1 = s_m[m_off_o + grp + 8];
        const float l1_raw = s_l[m_off_o + grp + 8];
        const float sink1 = attn_sink ? attn_sink[gh1] : -INFINITY;
        const float m_fin1 = (l1_raw > 0.0f) ? fmaxf(m1, sink1) : sink1;
        const float alpha1 = (l1_raw > 0.0f && m_fin1 > -INFINITY) ? expf(m1 - m_fin1) : 0.0f;
        const float sink_e1 = (attn_sink && sink1 > -INFINITY && m_fin1 > -INFINITY) ? expf(sink1 - m_fin1) : 0.0f;
        const float l1 = l1_raw * alpha1 + sink_e1;
        const float sc1 = (l1 > 0.0f) ? (alpha1 / l1) : 0.0f;
        __nv_bfloat16* op1 = out + (static_cast<size_t>(s) * n_heads + gh1) * D;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int d0 = d_base + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(op1 + d0) =
                __float22bfloat162_rn(make_float2(o_acc[ni][2] * sc1, o_acc[ni][3] * sc1));
        }
    }
}

// Flattened-Head BF16 Tensor Core CSA2 Indexer score kernel for Decode / DSpark Verify (seqlen < 8, D = 128).
// Flips the MMA M-dimension from seqlen (1..7) to n_local_heads (tiles of 16 heads) and preloads BN=32
// compressed KV vectors coalesced once into b_reg[8][2] registers, eliminating the 32x uncoalesced 256B-strided
// scalar k_idx reload bottleneck across all contexts comp_len >= 1!
// Grid: ((comp_len + 31) / 32, 1), Block: 128 threads (4 warps x 8 KV cols = BN=32).
__global__ void csa2_indexer_scores_decode_tc_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    float head_weight_scale) {
    constexpr int BN = 32, BH = 16, D = 128, D_STR = 136;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int grp = lane >> 2;  // 0..7
    const int t4 = lane & 3;    // 0..3
    const int tb = blockIdx.x * BN;

    __shared__ __align__(16) __nv_bfloat16 s_k[BN][D_STR];
    __shared__ __align__(16) __nv_bfloat16 s_q[BH][D_STR];
    __shared__ float s_w[BH];

    // 1. Coalesced 128-bit load of K[tb..tb+31, 0..127] once per CTA (32 * 16 = 512 uint4 -> 4 per thread)
    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
        const int lt = i >> 4;
        const int d8 = (i & 15) * 8;
        const int gt = tb + lt;
        *reinterpret_cast<uint4*>(&s_k[lt][d8]) = (gt < comp_len)
            ? __ldg(reinterpret_cast<const uint4*>(k_idx + static_cast<size_t>(gt) * D + d8))
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    // Preload this warp's 8 KV rows x 128 BF16 dims directly into registers for reuse across all s & h0!
    uint32_t b_reg[8][2];
    const int nr = wid * 8 + grp;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16;
        b_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&s_k[nr][k0 + t4 * 2]);
        b_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&s_k[nr][k0 + t4 * 2 + 8]);
    }

    // 2. Sweep s in [0, seqlen) and head tiles h0 in [0, n_local_heads) step 16
    for (int s = 0; s < seqlen; ++s) {
        float s_tot0 = 0.0f;
        float s_tot1 = 0.0f;
        for (int h0 = 0; h0 < n_local_heads; h0 += BH) {
            // Load Q[s, h0..h0+15, 0..127] (16 * 16 = 256 uint4 -> 2 per thread) + 16 head weights
            #pragma unroll
            for (int i = tid; i < 256; i += 128) {
                const int lh = i >> 4;
                const int d8 = (i & 15) * 8;
                const int gh = h0 + lh;
                *reinterpret_cast<uint4*>(&s_q[lh][d8]) = (gh < n_local_heads)
                    ? __ldg(reinterpret_cast<const uint4*>(q_idx + (static_cast<size_t>(s) * n_local_heads + gh) * D + d8))
                    : make_uint4(0, 0, 0, 0);
            }
            if (tid < BH) {
                const int gh = h0 + tid;
                s_w[tid] = (gh < n_local_heads)
                    ? (__bfloat162float(__ldg(weights + static_cast<size_t>(s) * n_local_heads + gh)) * head_weight_scale)
                    : 0.0f;
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp][k0 + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][k0 + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp][k0 + t4 * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][k0 + t4 * 2 + 8]);
                csa2_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_reg[ks][0], b_reg[ks][1]);
            }

            const float w0 = s_w[grp];
            const float w1 = s_w[grp + 8];
            if (d0 > 0.0f) s_tot0 = fmaf(d0, w0, s_tot0);
            if (d2 > 0.0f) s_tot0 = fmaf(d2, w1, s_tot0);
            if (d1 > 0.0f) s_tot1 = fmaf(d1, w0, s_tot1);
            if (d3 > 0.0f) s_tot1 = fmaf(d3, w1, s_tot1);
            __syncthreads();
        }

        // Reduce across grp = 0..7 (lanes with identical t4 hold the same 2 KV columns gt0, gt0+1)
        s_tot0 += __shfl_xor_sync(0xffffffff, s_tot0, 4);
        s_tot1 += __shfl_xor_sync(0xffffffff, s_tot1, 4);
        s_tot0 += __shfl_xor_sync(0xffffffff, s_tot0, 8);
        s_tot1 += __shfl_xor_sync(0xffffffff, s_tot1, 8);
        s_tot0 += __shfl_xor_sync(0xffffffff, s_tot0, 16);
        s_tot1 += __shfl_xor_sync(0xffffffff, s_tot1, 16);

        if (grp == 0) {
            const int gt0 = tb + wid * 8 + t4 * 2;
            if (gt0 < comp_len)     scores_out[static_cast<size_t>(s) * comp_len + gt0]     = s_tot0;
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(s) * comp_len + gt0 + 1] = s_tot1;
        }
    }
}

// High-throughput BF16 Tensor Core CSA2 Indexer score kernel (BM=32, BN=64, index_head_dim=128).
// Loads s_k[64][128] (16 KB) once and shares it across all n_local_heads (20x+ faster than scalar kernel!).
// Grid: ((comp_len + 63) / 64, (seqlen + 31) / 32), Block: 256 threads (WM=2, WN=4 -> 16x16 per warp).
__global__ void csa2_indexer_scores_tc_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    float head_weight_scale) {
    constexpr int BM = 32, BN = 64, D = 128, D_STR = 136;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm = (wid >> 2) * 16;  // 0 or 16
    const int wn = (wid & 3) * 16;   // 0, 16, 32, 48
    const int tb = blockIdx.x * BN;
    const int sb = blockIdx.y * BM;

    __shared__ __align__(16) __nv_bfloat16 s_k[BN][D_STR];
    __shared__ __align__(16) __nv_bfloat16 s_q[BM][D_STR];

    // Load K[tb..tb+63, 0..127] once (64 * 128 = 8192 BF16 = 1024 uint4 -> 4 per thread)
    for (int i = tid; i < 1024; i += 256) {
        int lt = i >> 4;        // 0..63 (16 uint4 per 128-BF16 row)
        int d8 = (i & 15) * 8;
        int gt = tb + lt;
        *reinterpret_cast<uint4*>(&s_k[lt][d8]) = (gt < comp_len)
            ? __ldg(reinterpret_cast<const uint4*>(k_idx + static_cast<size_t>(gt) * D + d8))
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    float tot[2][4] = {{0,0,0,0}, {0,0,0,0}};
    const int gs0 = sb + wm + grp;
    const int gs1 = gs0 + 8;

    for (int h = 0; h < n_local_heads; ++h) {
        // Load Q[sb..sb+31, h, 0..127] (32 * 128 = 4096 BF16 = 512 uint4 -> 2 per thread)
        for (int i = tid; i < 512; i += 256) {
            int ls = i >> 4;
            int d8 = (i & 15) * 8;
            int gs = sb + ls;
            *reinterpret_cast<uint4*>(&s_q[ls][d8]) = (gs < seqlen)
                ? __ldg(reinterpret_cast<const uint4*>(q_idx + (static_cast<size_t>(gs) * n_local_heads + h) * D + d8))
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        float dot[2][4] = {{0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (int k0 = 0; k0 < D; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[wm + grp][k0 + t4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[wm + grp + 8][k0 + t4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[wm + grp][k0 + t4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[wm + grp + 8][k0 + t4 * 2 + 8]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int nr = wn + ni * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[nr][k0 + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[nr][k0 + t4 * 2 + 8]);
                csa2_mma_m16n8k16_bf16(dot[ni][0], dot[ni][1], dot[ni][2], dot[ni][3],
                                       a0, a1, a2, a3, b0, b1);
            }
        }
        float w0 = (gs0 < seqlen) ? (__bfloat162float(__ldg(weights + static_cast<size_t>(gs0) * n_local_heads + h)) * head_weight_scale) : 0.0f;
        float w1 = (gs1 < seqlen) ? (__bfloat162float(__ldg(weights + static_cast<size_t>(gs1) * n_local_heads + h)) * head_weight_scale) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            if (dot[ni][0] > 0.0f) tot[ni][0] = fmaf(dot[ni][0], w0, tot[ni][0]);
            if (dot[ni][1] > 0.0f) tot[ni][1] = fmaf(dot[ni][1], w0, tot[ni][1]);
            if (dot[ni][2] > 0.0f) tot[ni][2] = fmaf(dot[ni][2], w1, tot[ni][2]);
            if (dot[ni][3] > 0.0f) tot[ni][3] = fmaf(dot[ni][3], w1, tot[ni][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int gt0 = tb + wn + ni * 8 + t4 * 2;
        if (gs0 < seqlen) {
            if (gt0 < comp_len) scores_out[static_cast<size_t>(gs0) * comp_len + gt0] = tot[ni][0];
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(gs0) * comp_len + gt0 + 1] = tot[ni][1];
        }
        if (gs1 < seqlen) {
            if (gt0 < comp_len) scores_out[static_cast<size_t>(gs1) * comp_len + gt0] = tot[ni][2];
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(gs1) * comp_len + gt0 + 1] = tot[ni][3];
        }
    }
}

void launch_csa2_sparse_attn(
    const __nv_bfloat16* q,
    const __nv_bfloat16* sw_kv,
    const uint8_t* comp_kv_fp4,
    const uint8_t* comp_kv_scale,
    const float* attn_sink,
    const int32_t* topk_idxs,
    __nv_bfloat16* out,
    int seqlen,
    int n_heads,
    int head_dim,
    int sw_len,
    int comp_len,
    int total_topk,
    float softmax_scale,
    cudaStream_t stream) {
    if (seqlen <= 0 || n_heads <= 0) return;
    if (head_dim <= 0 || head_dim > 512) {
        throw std::invalid_argument("launch_csa2_sparse_attn: unsupported head_dim=" + std::to_string(head_dim) + " (must be in [1, 512])");
    }
    if (head_dim == 512) {
        const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u) &&
                                 (!sw_kv || ((reinterpret_cast<uintptr_t>(sw_kv) & 15u) == 0u));
        if (q_aligned16 && seqlen >= 16 && total_topk >= 16) {
            static bool smem_ok = []() {
                cudaError_t err = cudaFuncSetAttribute(
                    csa2_sparse_attn_prefill_tc_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    static_cast<int>(kCsa2PrefillDynSmemBytes));
                if (err != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
                return true;
            }();
            if (smem_ok) {
                for (int s0 = 0; s0 < seqlen; s0 += 65535) {
                    int cs = std::min(seqlen - s0, 65535);
                    dim3 grid((n_heads + 31) / 32, cs);
                    csa2_sparse_attn_prefill_tc_kernel<<<grid, 512, kCsa2PrefillDynSmemBytes, stream>>>(
                        q + static_cast<size_t>(s0) * n_heads * 512,
                        sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink,
                        topk_idxs ? (topk_idxs + static_cast<size_t>(s0) * total_topk) : nullptr,
                        out + static_cast<size_t>(s0) * n_heads * 512,
                        cs, n_heads, sw_len, comp_len, total_topk, softmax_scale);
                    SPARK_KERNEL_CHECK();
                }
                return;
            }
        }
        int split_k = (total_topk >= 128)
                          ? ((seqlen <= 2) ? 16 : (seqlen <= 4) ? 8 : (seqlen <= 15) ? 4 : 1)
                          : 1;
        split_k = std::min(std::max(split_k, 1), 32);
        for (int s0 = 0; s0 < seqlen; s0 += 65535) {
            int cs = std::min(seqlen - s0, 65535);
            int cur_sk = split_k;
            float* partial_o = nullptr;
            float* partial_ml = nullptr;
            if (cur_sk > 1) {
                if (!g_splitk_scratch.acquire(static_cast<size_t>(cs) * n_heads * cur_sk, 512,
                                              stream, partial_o, partial_ml)) {
                    cur_sk = 1;
                }
            }
            const __nv_bfloat16* qc = q + static_cast<size_t>(s0) * n_heads * 512;
            const int32_t* idxs_c = topk_idxs ? (topk_idxs + static_cast<size_t>(s0) * total_topk) : nullptr;
            __nv_bfloat16* oc = out + static_cast<size_t>(s0) * n_heads * 512;
            dim3 grid((n_heads + 7) / 8, cs, cur_sk);
            csa2_sparse_attn_splitk_kernel<512><<<grid, 256, 0, stream>>>(
                qc, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, idxs_c, oc,
                partial_o, partial_ml,
                cs, n_heads, sw_len, comp_len, total_topk, cur_sk, softmax_scale);
            SPARK_KERNEL_CHECK();
            if (cur_sk > 1) {
                dim3 rgrid(n_heads, cs);
                csa2_splitk_reduce_kernel<512><<<rgrid, 256, 0, stream>>>(
                    partial_o, partial_ml,
                    attn_sink, oc, n_heads, cur_sk);
                SPARK_KERNEL_CHECK();
            }
        }
        return;
    }
    for (int s0 = 0; s0 < seqlen; s0 += 65535) {
        int cs = std::min(seqlen - s0, 65535);
        dim3 grid(n_heads, cs);
        csa2_sparse_attn_generic_kernel<<<grid, 256, 0, stream>>>(
            q + static_cast<size_t>(s0) * n_heads * head_dim,
            sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink,
            topk_idxs ? (topk_idxs + static_cast<size_t>(s0) * total_topk) : nullptr,
            out + static_cast<size_t>(s0) * n_heads * head_dim,
            cs, n_heads, head_dim, sw_len, comp_len, total_topk, softmax_scale);
        SPARK_KERNEL_CHECK();
    }
}

void launch_csa2_indexer_scores(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* k_idx,
    const __nv_bfloat16* weights,
    float* scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    int index_head_dim,
    float head_weight_scale,
    cudaStream_t stream) {
    if (seqlen <= 0 || comp_len <= 0) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(k_idx) & 15u) == 0u);
    if (index_head_dim == 128 && aligned16) {
        if (seqlen < 8) {
            dim3 grid((comp_len + 31) / 32, 1);
            csa2_indexer_scores_decode_tc_kernel<<<grid, 128, 0, stream>>>(
                q_idx, k_idx, weights, scores_out, seqlen, comp_len, n_local_heads, head_weight_scale);
            SPARK_KERNEL_CHECK();
            return;
        }
        if (comp_len >= 16) {
            constexpr int kMaxChunkS = 65535 * 32;
            for (int s0 = 0; s0 < seqlen; s0 += kMaxChunkS) {
                int cs = std::min(seqlen - s0, kMaxChunkS);
                dim3 grid((comp_len + 63) / 64, (cs + 31) / 32);
                csa2_indexer_scores_tc_kernel<<<grid, 256, 0, stream>>>(
                    q_idx + static_cast<size_t>(s0) * n_local_heads * 128,
                    k_idx,
                    weights + static_cast<size_t>(s0) * n_local_heads,
                    scores_out + static_cast<size_t>(s0) * comp_len,
                    cs, comp_len, n_local_heads, head_weight_scale);
                SPARK_KERNEL_CHECK();
            }
            return;
        }
    }
    for (int s0 = 0; s0 < seqlen; s0 += 65535) {
        int cs = std::min(seqlen - s0, 65535);
        dim3 grid((comp_len + 63) / 64, cs);
        csa2_indexer_scores_kernel<<<grid, 64, 0, stream>>>(
            q_idx + static_cast<size_t>(s0) * n_local_heads * index_head_dim,
            k_idx,
            weights + static_cast<size_t>(s0) * n_local_heads,
            scores_out + static_cast<size_t>(s0) * comp_len,
            cs, comp_len, n_local_heads, index_head_dim, head_weight_scale);
        SPARK_KERNEL_CHECK();
    }
}

void launch_csa2_gpu_cand_blocks(
    const float* scores,
    uint8_t* cand_mask_out,
    int seqlen,
    int comp_len,
    int start_pos,
    int ratio,
    int block_size,
    int topk_blocks,
    cudaStream_t stream) {
    if (block_size <= 0) {
        throw std::invalid_argument("launch_csa2_gpu_cand_blocks: block_size must be > 0");
    }
    if (seqlen <= 0 || comp_len <= 0) return;
    csa2_gpu_cand_blocks_kernel<<<seqlen, 256, 0, stream>>>(
        scores, cand_mask_out, comp_len, start_pos, ratio, block_size, topk_blocks);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_gpu_topk_merge(
    const float* scores,
    const uint8_t* cand_mask,
    int32_t* out_idxs,
    int seqlen,
    int start_pos,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode,
    cudaStream_t stream,
    int sw_hist_len) {
    if (seqlen <= 0) return;
    csa2_gpu_topk_merge_kernel<<<seqlen, 256, 0, stream>>>(
        scores, cand_mask, out_idxs, start_pos, win, sw_len, sw_topk, comp_len, comp_topk, ratio, mode, sw_hist_len);
    SPARK_KERNEL_CHECK();
}

__global__ void compressor_pool_r2_kernel(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_sc,
    float* __restrict__ ring_kv,
    float* __restrict__ ring_sc,
    __nv_bfloat16* __restrict__ pooled_out,
    int seqlen,
    int start_pos,
    int head_dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    int out_g = 0;
    for (int s = 0; s < seqlen; ++s) {
        int gpos = start_pos + s;
        int cur_slot = gpos & 31;
        float kv_v = raw_kv[static_cast<size_t>(s) * head_dim + d];
        float sc_v = raw_sc[static_cast<size_t>(s) * head_dim + d];
        ring_kv[cur_slot * head_dim + d] = kv_v;
        ring_sc[cur_slot * head_dim + d] = sc_v;
        if ((gpos & 1) == 1) {
            int prev_slot = (gpos - 1) & 31;
            float kv0 = ring_kv[prev_slot * head_dim + d];
            float sc0 = ring_sc[prev_slot * head_dim + d];
            float mx = fmaxf(sc0, sc_v);
            float e0 = expf(sc0 - mx);
            float e1 = expf(sc_v - mx);
            float denom = fmaxf(e0 + e1, 1e-30f);
            pooled_out[static_cast<size_t>(out_g) * head_dim + d] =
                __float2bfloat16((e0 * kv0 + e1 * kv_v) / denom);
            ++out_g;
        }
    }
}

__global__ void compressor_pool_r2_prefill_kernel(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_sc,
    const float* __restrict__ ring_kv,
    const float* __restrict__ ring_sc,
    __nv_bfloat16* __restrict__ pooled_out,
    int seqlen,
    int start_pos,
    int head_dim,
    int new_groups) {
    (void)seqlen;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    for (int g = blockIdx.y; g < new_groups; g += gridDim.y) {
        int s1 = ((start_pos & 1) == 1) ? (2 * g) : (2 * g + 1);
        float kv1 = raw_kv[static_cast<size_t>(s1) * head_dim + d];
        float sc1 = raw_sc[static_cast<size_t>(s1) * head_dim + d];
        float kv0, sc0;
        if (s1 > 0) {
            kv0 = raw_kv[static_cast<size_t>(s1 - 1) * head_dim + d];
            sc0 = raw_sc[static_cast<size_t>(s1 - 1) * head_dim + d];
        } else {
            int prev_slot = (start_pos - 1) & 31;
            kv0 = ring_kv[prev_slot * head_dim + d];
            sc0 = ring_sc[prev_slot * head_dim + d];
        }
        float mx = fmaxf(sc0, sc1);
        float e0 = expf(sc0 - mx);
        float e1 = expf(sc1 - mx);
        float denom = fmaxf(e0 + e1, 1e-30f);
        pooled_out[static_cast<size_t>(g) * head_dim + d] =
            __float2bfloat16((e0 * kv0 + e1 * kv1) / denom);
    }
}

__global__ void compressor_pool_r2_ring_tail_kernel(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_sc,
    float* __restrict__ ring_kv,
    float* __restrict__ ring_sc,
    int seqlen,
    int start_pos,
    int head_dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    int s_start = (seqlen > 32) ? (seqlen - 32) : 0;
    for (int s = s_start; s < seqlen; ++s) {
        int slot = (start_pos + s) & 31;
        ring_kv[slot * head_dim + d] = raw_kv[static_cast<size_t>(s) * head_dim + d];
        ring_sc[slot * head_dim + d] = raw_sc[static_cast<size_t>(s) * head_dim + d];
    }
}

void launch_compressor_pool_r2(
    const float* raw_kv,
    const float* raw_sc,
    float* ring_kv,
    float* ring_sc,
    __nv_bfloat16* pooled_out,
    int seqlen,
    int start_pos,
    int head_dim,
    cudaStream_t stream) {
    if (seqlen <= 0 || head_dim <= 0) return;
    int threads = 256;
    int blocks_x = (head_dim + threads - 1) / threads;
    int new_groups = ((start_pos + seqlen) / 2) - (start_pos / 2);
    if (seqlen > 31 && new_groups > 0) {
        dim3 grid(blocks_x, std::min(new_groups, 65535));
        compressor_pool_r2_prefill_kernel<<<grid, threads, 0, stream>>>(
            raw_kv, raw_sc, ring_kv, ring_sc, pooled_out, seqlen, start_pos, head_dim, new_groups);
        SPARK_KERNEL_CHECK();
        compressor_pool_r2_ring_tail_kernel<<<blocks_x, threads, 0, stream>>>(
            raw_kv, raw_sc, ring_kv, ring_sc, seqlen, start_pos, head_dim);
        SPARK_KERNEL_CHECK();
        return;
    }
    compressor_pool_r2_kernel<<<blocks_x, threads, 0, stream>>>(
        raw_kv, raw_sc, ring_kv, ring_sc, pooled_out, seqlen, start_pos, head_dim);
    SPARK_KERNEL_CHECK();
}

void launch_engram_gate_inject(
    __nv_bfloat16* x,
    const __nv_bfloat16* kv,
    const __nv_bfloat16* q_w,
    const __nv_bfloat16* k_w,
    int seqlen,
    int hc_mult,
    int dim,
    float eps,
    cudaStream_t stream,
    const uint8_t* image_mask) {
    if (seqlen <= 0 || hc_mult <= 0 || dim <= 0) return;
    for (int s0 = 0; s0 < seqlen; s0 += 65535) {
        int cs = std::min(seqlen - s0, 65535);
        dim3 grid(hc_mult, cs);
        engram_gate_inject_kernel<<<grid, 256, 0, stream>>>(
            x + static_cast<size_t>(s0) * hc_mult * dim,
            kv + static_cast<size_t>(s0) * (hc_mult + 1) * dim,
            q_w, k_w,
            image_mask ? (image_mask + s0) : nullptr,
            cs, hc_mult, dim, eps);
        SPARK_KERNEL_CHECK();
    }
}

// ============================================================================
// Multi-Slot Batched CSA2 KV Update, Compressor, Top-K Merge & Sparse Attention
// ============================================================================

__global__ void csa2_batched_sw_kv_kernel(
    const __nv_bfloat16* __restrict__ kv_norm,
    const BatchSwSliceDesc* __restrict__ descs,
    int head_dim,
    int win,
    int win_cap) {
    const int si = blockIdx.x;
    const int tid = threadIdx.x;
    const BatchSwSliceDesc d = descs[si];
    if (d.seqlen <= 0 || !d.window_kv) return;

    const __nv_bfloat16* src_kv = kv_norm + static_cast<size_t>(d.tok_off) * head_dim;

    if (d.start_pos == 0) {
        if (d.seqlen <= win_cap) {
            const size_t n = static_cast<size_t>(d.seqlen) * head_dim;
            for (size_t i = tid; i < n; i += blockDim.x) d.window_kv[i] = src_kv[i];
        } else {
            const int write_start = d.seqlen - win;
            for (int r = 0; r < win; ++r) {
                const int dst_slot = (write_start + r) % win_cap;
                const __nv_bfloat16* sr = src_kv + static_cast<size_t>(write_start + r) * head_dim;
                __nv_bfloat16* dr = d.window_kv + static_cast<size_t>(dst_slot) * head_dim;
                for (int c = tid; c < head_dim; c += blockDim.x) dr[c] = sr[c];
            }
        }
        return;
    }

    if (d.seqlen == 1) {
        const int slot = d.start_pos % win_cap;
        __nv_bfloat16* dst = d.window_kv + static_cast<size_t>(slot) * head_dim;
        if ((head_dim & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(src_kv) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u)) {
            const int n_u4 = head_dim >> 3;
            const uint4* su4 = reinterpret_cast<const uint4*>(src_kv);
            uint4* du4 = reinterpret_cast<uint4*>(dst);
            for (int i = tid; i < n_u4; i += blockDim.x) du4[i] = su4[i];
        } else {
            for (int c = tid; c < head_dim; c += blockDim.x) dst[c] = src_kv[c];
        }
        return;
    }

    if (d.sw_lin) {
        for (int r = 0; r < d.hist_len; ++r) {
            const int src_slot = (d.start_pos - d.hist_len + r) % win_cap;
            const __nv_bfloat16* sr = d.window_kv + static_cast<size_t>(src_slot) * head_dim;
            __nv_bfloat16* dr = d.sw_lin + static_cast<size_t>(r) * head_dim;
            for (int c = tid; c < head_dim; c += blockDim.x) dr[c] = sr[c];
        }
        for (int r = 0; r < d.seqlen; ++r) {
            const __nv_bfloat16* sr = src_kv + static_cast<size_t>(r) * head_dim;
            __nv_bfloat16* dr = d.sw_lin + static_cast<size_t>(d.hist_len + r) * head_dim;
            for (int c = tid; c < head_dim; c += blockDim.x) dr[c] = sr[c];
        }
    }
    __syncthreads();

    const int write_start = max(0, d.seqlen - win);
    const int write_n = d.seqlen - write_start;
    for (int r = 0; r < write_n; ++r) {
        const int dst_slot = (d.start_pos + write_start + r) % win_cap;
        const __nv_bfloat16* sr = src_kv + static_cast<size_t>(write_start + r) * head_dim;
        __nv_bfloat16* dr = d.window_kv + static_cast<size_t>(dst_slot) * head_dim;
        for (int c = tid; c < head_dim; c += blockDim.x) dr[c] = sr[c];
    }
}

__global__ void csa2_batched_compressor_pool_r2_kernel(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_sc,
    const BatchCompPoolR2Desc* __restrict__ descs,
    __nv_bfloat16* __restrict__ pooled_out,
    int num_slices,
    int head_dim) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    for (int si = blockIdx.y; si < num_slices; si += gridDim.y) {
        const BatchCompPoolR2Desc desc = descs[si];
        if (!desc.ring_kv || !desc.ring_sc || desc.seqlen <= 0) continue;

        int out_g = desc.group_off;
        for (int s = 0; s < desc.seqlen; ++s) {
            const int gpos = desc.start_pos + s;
            const int cur_slot = gpos & 31;
            const float kv_v = raw_kv[static_cast<size_t>(desc.tok_off + s) * head_dim + d];
            const float sc_v = raw_sc[static_cast<size_t>(desc.tok_off + s) * head_dim + d];
            desc.ring_kv[cur_slot * head_dim + d] = kv_v;
            desc.ring_sc[cur_slot * head_dim + d] = sc_v;
            if ((gpos & 1) == 1) {
                const int prev_slot = (gpos - 1) & 31;
                const float kv0 = desc.ring_kv[prev_slot * head_dim + d];
                const float sc0 = desc.ring_sc[prev_slot * head_dim + d];
                const float mx = fmaxf(sc0, sc_v);
                const float e0 = expf(sc0 - mx);
                const float e1 = expf(sc_v - mx);
                const float denom = fmaxf(e0 + e1, 1e-30f);
                pooled_out[static_cast<size_t>(out_g) * head_dim + d] =
                    __float2bfloat16((e0 * kv0 + e1 * kv_v) / denom);
                ++out_g;
            }
        }
    }
}

__global__ void csa2_batched_pack_scatter_kv_kernel(
    const __nv_bfloat16* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    const BatchCompGroupScatterDesc* __restrict__ descs,
    int head_dim,
    int index_head_dim) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const BatchCompGroupScatterDesc desc = descs[g];
    const int n_blks = head_dim >> 4;
    const __nv_bfloat16* row_in = kv_in + static_cast<size_t>(g) * head_dim;

    for (int b = tid; b < n_blks; b += blockDim.x) {
        const __nv_bfloat16* src = row_in + b * 16;
        float amax = 6.0f * (1.0f / 512.0f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
        }
        const uint8_t sc_raw = f32_to_fp8_e4m3(amax / 6.0f);
        const float sc = fp8_e4m3_to_f32(sc_raw);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        desc.dst_scale[b] = sc_raw;
        uint8_t* dst = desc.dst_fp4 + b * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t lo = f32_to_e2m1_nibble(fminf(fmaxf(__bfloat162float(src[2 * i]) * inv, -6.0f), 6.0f));
            const uint8_t hi = f32_to_e2m1_nibble(fminf(fmaxf(__bfloat162float(src[2 * i + 1]) * inv, -6.0f), 6.0f));
            dst[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    if (idx_k_in && desc.dst_idx_k) {
        const __nv_bfloat16* ik_src = idx_k_in + static_cast<size_t>(g) * index_head_dim;
        for (int d = tid; d < index_head_dim; d += blockDim.x) {
            desc.dst_idx_k[d] = ik_src[d];
        }
    }
}

void launch_csa2_batched_sw_kv(
    const __nv_bfloat16* kv_norm,
    const BatchSwSliceDesc* descs,
    int num_slices,
    int head_dim,
    int win,
    int win_cap,
    cudaStream_t stream) {
    if (num_slices <= 0 || head_dim <= 0) return;
    csa2_batched_sw_kv_kernel<<<num_slices, 256, 0, stream>>>(
        kv_norm, descs, head_dim, win, win_cap);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_batched_compressor_pool_r2(
    const float* raw_kv,
    const float* raw_sc,
    const BatchCompPoolR2Desc* descs,
    __nv_bfloat16* pooled_out,
    int num_slices,
    int head_dim,
    cudaStream_t stream) {
    if (num_slices <= 0 || head_dim <= 0) return;
    dim3 grid((head_dim + 255) / 256, std::min(num_slices, 65535));
    csa2_batched_compressor_pool_r2_kernel<<<grid, 256, 0, stream>>>(
        raw_kv, raw_sc, descs, pooled_out, num_slices, head_dim);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_batched_pack_scatter_kv(
    const __nv_bfloat16* kv_in,
    const __nv_bfloat16* idx_k_in,
    const BatchCompGroupScatterDesc* descs,
    int total_new_groups,
    int head_dim,
    int index_head_dim,
    cudaStream_t stream) {
    if (total_new_groups <= 0 || head_dim < 16) return;
    csa2_batched_pack_scatter_kv_kernel<<<total_new_groups, 256, 0, stream>>>(
        kv_in, idx_k_in, descs, head_dim, index_head_dim);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_batched_topk_merge(
    const BatchAttnTokenDesc* descs,
    int total_tokens,
    int win,
    int ratio,
    cudaStream_t stream) {
    if (total_tokens <= 0) return;
    csa2_batched_topk_merge_kernel<<<total_tokens, 256, 0, stream>>>(descs, win, ratio);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_batched_sparse_attn(
    const __nv_bfloat16* q,
    const BatchAttnTokenDesc* descs,
    const float* attn_sink,
    __nv_bfloat16* out,
    int total_tokens,
    int n_heads,
    int head_dim,
    int max_total_topk,
    float softmax_scale,
    cudaStream_t stream) {
    if (total_tokens <= 0 || n_heads <= 0) return;
    if (head_dim == 512) {
        int split_k = (max_total_topk >= 128)
                          ? ((total_tokens <= 2) ? 16 : (total_tokens <= 4) ? 8 : (total_tokens <= 16) ? 4 : 2)
                          : 1;
        split_k = std::min(std::max(split_k, 1), 32);
        for (int s0 = 0; s0 < total_tokens; s0 += 65535) {
            int cs = std::min(total_tokens - s0, 65535);
            int cur_sk = split_k;
            float* partial_o = nullptr;
            float* partial_ml = nullptr;
            if (cur_sk > 1) {
                if (!g_splitk_scratch.acquire(static_cast<size_t>(cs) * n_heads * cur_sk, 512,
                                              stream, partial_o, partial_ml)) {
                    cur_sk = 1;
                }
            }
            const __nv_bfloat16* qc = q + static_cast<size_t>(s0) * n_heads * 512;
            __nv_bfloat16* oc = out + static_cast<size_t>(s0) * n_heads * 512;
            dim3 grid((n_heads + 7) / 8, cs, cur_sk);
            csa2_batched_sparse_attn_splitk_kernel<512><<<grid, 256, 0, stream>>>(
                qc, descs + s0, attn_sink, oc, partial_o, partial_ml,
                n_heads, cur_sk, softmax_scale);
            SPARK_KERNEL_CHECK();
            if (cur_sk > 1) {
                dim3 rgrid(n_heads, cs);
                csa2_splitk_reduce_kernel<512><<<rgrid, 256, 0, stream>>>(
                    partial_o, partial_ml, attn_sink, oc, n_heads, cur_sk);
                SPARK_KERNEL_CHECK();
            }
        }
        return;
    }
    if (head_dim <= 0 || head_dim > 512) {
        throw std::invalid_argument("launch_csa2_batched_sparse_attn: unsupported head_dim=" + std::to_string(head_dim));
    }
    for (int s0 = 0; s0 < total_tokens; s0 += 65535) {
        int cs = std::min(total_tokens - s0, 65535);
        dim3 grid(n_heads, cs);
        csa2_batched_sparse_attn_generic_kernel<<<grid, 256, 0, stream>>>(
            q + static_cast<size_t>(s0) * n_heads * head_dim,
            descs + s0, attn_sink,
            out + static_cast<size_t>(s0) * n_heads * head_dim,
            n_heads, head_dim, softmax_scale);
        SPARK_KERNEL_CHECK();
    }
}

}  // namespace kernels
}  // namespace spark
