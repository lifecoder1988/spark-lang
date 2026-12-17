#include "spark/kernels.cuh"
#include "spark/memory.hpp"

#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace spark {
namespace kernels {

namespace {


__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) v = warp_reduce_sum(v);
    __syncthreads();
    return v;
}


__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ out,
    int dim,
    float eps) {
    __shared__ float smem[32];
    __shared__ float s_rstd;

    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16* yr = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(xr) |
                              reinterpret_cast<uintptr_t>(yr) |
                              reinterpret_cast<uintptr_t>(w_bf16)) & 15u) == 0u);
    if ((dim & 7) == 0 && w_f32 == nullptr && w_bf16 != nullptr && aligned16) {
        int d8 = dim >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(xr);
        const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16);
        uint4* y8 = reinterpret_cast<uint4*>(yr);
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 xv = x8[i];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2[j]);
                sum_sq = fmaf(xf.x, xf.x, sum_sq);
                sum_sq = fmaf(xf.y, xf.y, sum_sq);
            }
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
        __syncthreads();
        float rstd = s_rstd;
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 xv = x8[i];
            uint4 wv = __ldg(w8 + i);
            uint4 yv;
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(x2[j]);
                float2 wf = __bfloat1622float2(w2[j]);
                y2[j] = __floats2bfloat162_rn((xf.x * rstd) * wf.x, (xf.y * rstd) * wf.y);
            }
            y8[i] = yv;
        }
        return;
    }

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    if (threadIdx.x == 0) {
        s_rstd = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float rstd = s_rstd;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * rstd;
        float w = w_f32 ? w_f32[i] : __bfloat162float(w_bf16[i]);
        yr[i] = __float2bfloat16(v * w);
    }
}

__global__ void precompute_rope_kernel(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int max_seq_len,
    int rope_dim,
    int original_seq_len,
    float base_theta,
    float factor,
    float beta_fast,
    float beta_slow) {
    int half = rope_dim / 2;
    int pos = blockIdx.x;
    int idx = threadIdx.x;
    if (pos >= max_seq_len || idx >= half) return;

    double d_theta = static_cast<double>(base_theta);
    double freq = 1.0 / pow(d_theta, static_cast<double>(2 * idx) / static_cast<double>(rope_dim));
    if (original_seq_len > 0) {
        double log_base = log(d_theta);
        auto corr_dim = [&](double rot) {
            return static_cast<double>(rope_dim) *
                   log(static_cast<double>(original_seq_len) / (rot * 2.0 * 3.14159265358979323846)) /
                   (2.0 * log_base);
        };
        double low = fmax(floor(corr_dim(static_cast<double>(beta_fast))), 0.0);
        double high = fmin(ceil(corr_dim(static_cast<double>(beta_slow))), static_cast<double>(rope_dim - 1));
        double ramp = (static_cast<double>(idx) - low) / fmax(high - low, 1e-3);
        ramp = fmin(fmax(ramp, 0.0), 1.0);
        double smooth = 1.0 - ramp;
        freq = (freq / static_cast<double>(factor)) * (1.0 - smooth) + freq * smooth;
    }
    double angle = static_cast<double>(pos) * freq;
    cos_out[static_cast<size_t>(pos) * half + idx] = static_cast<float>(cos(angle));
    sin_out[static_cast<size_t>(pos) * half + idx] = static_cast<float>(sin(angle));
}

// Interleaved complex pair rotation on the last `rope_dim` elements of each head!
// Matches torch.view_as_complex(x.unflatten(-1, (-1, 2))) * freqs_cis (or .conj() if inverse).
__global__ void apply_rope_tail_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ positions,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse) {
    int half = rope_dim / 2;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_tokens) * n_heads * half;
    if (tid >= total) return;

    int pair_idx = static_cast<int>(tid % static_cast<size_t>(half));
    size_t tmp = tid / static_cast<size_t>(half);
    int h = static_cast<int>(tmp % static_cast<size_t>(n_heads));
    size_t t = tmp / static_cast<size_t>(n_heads);

    int pos = positions[t];
    float c = cos_table[static_cast<size_t>(pos) * half + pair_idx];
    float s = sin_table[static_cast<size_t>(pos) * half + pair_idx];
    if (inverse) s = -s;

    size_t base_offset = (t * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(head_dim)
                         + static_cast<size_t>(head_dim - rope_dim + pair_idx * 2);
    float x0 = __bfloat162float(x[base_offset]);
    float x1 = __bfloat162float(x[base_offset + 1]);
    x[base_offset]     = __float2bfloat16(x0 * c - x1 * s);
    x[base_offset + 1] = __float2bfloat16(x0 * s + x1 * c);
}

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

__global__ void parallel_embedding_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int n_tokens,
    int dim,
    int vocab_start,
    int vocab_count) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(dim);
    if (tid >= total) return;
    size_t t = tid / static_cast<size_t>(dim);
    size_t d = tid % static_cast<size_t>(dim);
    int tok = token_ids[t];
    if (tok >= vocab_start && tok < vocab_start + vocab_count) {
        out[tid] = weight[static_cast<size_t>(tok - vocab_start) * dim + d];
    } else {
        out[tid] = __float2bfloat16(0.0f);
    }
}

}  // namespace

void launch_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const float* weight_f32,
    __nv_bfloat16* out,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;
    int threads = 256;
    rmsnorm_kernel<<<rows, threads, 0, stream>>>(x, weight, weight_f32, out, dim, eps);
}

void launch_precompute_rope(
    float* cos_out,
    float* sin_out,
    int max_seq_len,
    int rope_dim,
    int original_seq_len,
    float base_theta,
    float factor,
    float beta_fast,
    float beta_slow,
    cudaStream_t stream) {
    if (max_seq_len <= 0 || rope_dim <= 0) return;
    int half = rope_dim / 2;
    precompute_rope_kernel<<<max_seq_len, half, 0, stream>>>(
        cos_out, sin_out, max_seq_len, rope_dim, original_seq_len, base_theta, factor, beta_fast, beta_slow);
}

void launch_apply_rope_tail(
    __nv_bfloat16* x,
    const float* cos_table,
    const float* sin_table,
    const int32_t* positions,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse,
    cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0 || rope_dim <= 0) return;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_heads) * static_cast<size_t>(rope_dim / 2);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    apply_rope_tail_kernel<<<blocks, threads, 0, stream>>>(
        x, cos_table, sin_table, positions, n_tokens, n_heads, head_dim, rope_dim, inverse);
}

__global__ void copy_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_idxs,
    int local_vocab,
    int vocab_start) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    int row = blockIdx.x;
    const float* row_p = logits + static_cast<size_t>(row) * local_vocab;

    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        float v = row_p[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_down_sync(0xffffffff, best_v, off);
        int32_t pi = __shfl_down_sync(0xffffffff, best_i, off);
        if (pv > best_v || (pv == best_v && pi < best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? s_val[lane] : -1e38f;
        best_i = (lane < nw) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down_sync(0xffffffff, best_v, off);
            int32_t pi = __shfl_down_sync(0xffffffff, best_i, off);
            if (pv > best_v || (pv == best_v && pi < best_i)) {
                best_v = pv;
                best_i = pi;
            }
        }
        if (lane == 0) {
            out_vals[row] = best_v;
            out_idxs[row] = vocab_start + best_i;
        }
    }
}

void launch_copy_f32_to_bf16(__nv_bfloat16* dst, const float* src, size_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    copy_f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
}

void launch_argmax_f32(
    const float* logits,
    float* out_vals,
    int32_t* out_idxs,
    int rows,
    int local_vocab,
    int vocab_start,
    cudaStream_t stream) {
    if (rows <= 0 || local_vocab <= 0) return;
    argmax_f32_kernel<<<rows, 512, 0, stream>>>(logits, out_vals, out_idxs, local_vocab, vocab_start);
}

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
    } else {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        add_bf16_inplace_scalar_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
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
    } else {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        add_f32_inplace_scalar_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
    }
}

void launch_parallel_embedding(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* out,
    int n_tokens,
    int dim,
    int vocab_start,
    int vocab_count,
    cudaStream_t stream) {
    if (n_tokens <= 0 || dim <= 0) return;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    parallel_embedding_kernel<<<blocks, threads, 0, stream>>>(
        token_ids, embed_weight, out, n_tokens, dim, vocab_start, vocab_count);
}

}  // namespace kernels
}  // namespace spark
