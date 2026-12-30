#include "device_primitives.cuh"
#include "spark/kernels.cuh"
#include "spark/memory.hpp"
#include "spark/pdl.cuh"

#include <cuda_fp8.h>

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

    pdl_wait_producer();
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16* yr = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    const uintptr_t w_ptr = w_f32 ? reinterpret_cast<uintptr_t>(w_f32) : reinterpret_cast<uintptr_t>(w_bf16);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(xr) |
                              reinterpret_cast<uintptr_t>(yr) | w_ptr) & 15u) == 0u);
    if ((dim & 7) == 0 && aligned16) {
        const int d8 = dim >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(xr);
        uint4* y8 = reinterpret_cast<uint4*>(yr);
        const bool reg_cache = (d8 <= 2 * static_cast<int>(blockDim.x));
        uint4 x_reg[2];
        if (reg_cache) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int i = threadIdx.x + step * blockDim.x;
                if (i < d8) {
                    const uint4 xv = x8[i];
                    x_reg[step] = xv;
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(x2[j]);
                        sum_sq = fmaf(xf.x, xf.x, sum_sq);
                        sum_sq = fmaf(xf.y, xf.y, sum_sq);
                    }
                }
            }
        } else {
            for (int i = threadIdx.x; i < d8; i += blockDim.x) {
                const uint4 xv = x8[i];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    sum_sq = fmaf(xf.x, xf.x, sum_sq);
                    sum_sq = fmaf(xf.y, xf.y, sum_sq);
                }
            }
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
        __syncthreads();
        const float rstd = s_rstd;
        auto write_vec8 = [&](int i, const uint4& xv) {
            uint4 yv;
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
            if (w_f32 == nullptr) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_bf16) + i);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    const float2 wf = __bfloat1622float2(w2[j]);
                    y2[j] = __floats2bfloat162_rn((xf.x * rstd) * wf.x, (xf.y * rstd) * wf.y);
                }
            } else {
                const float4* wf4 = reinterpret_cast<const float4*>(w_f32);
                const float4 wa = __ldg(wf4 + i * 2);
                const float4 wb = __ldg(wf4 + i * 2 + 1);
                const float2 x0 = __bfloat1622float2(x2[0]); y2[0] = __floats2bfloat162_rn((x0.x * rstd) * wa.x, (x0.y * rstd) * wa.y);
                const float2 x1 = __bfloat1622float2(x2[1]); y2[1] = __floats2bfloat162_rn((x1.x * rstd) * wa.z, (x1.y * rstd) * wa.w);
                const float2 x2f = __bfloat1622float2(x2[2]); y2[2] = __floats2bfloat162_rn((x2f.x * rstd) * wb.x, (x2f.y * rstd) * wb.y);
                const float2 x3 = __bfloat1622float2(x2[3]); y2[3] = __floats2bfloat162_rn((x3.x * rstd) * wb.z, (x3.y * rstd) * wb.w);
            }
            y8[i] = yv;
        };
        if (reg_cache) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int i = threadIdx.x + step * blockDim.x;
                if (i < d8) write_vec8(i, x_reg[step]);
            }
        } else {
            for (int i = threadIdx.x; i < d8; i += blockDim.x) write_vec8(i, x8[i]);
        }
        pdl_trigger_next();
        return;
    }

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    __syncthreads();
    const float rstd = s_rstd;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]) * rstd;
        const float w = w_f32 ? w_f32[i] : __bfloat162float(w_bf16[i]);
        yr[i] = __float2bfloat16(v * w);
    }
    pdl_trigger_next();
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
// 2D-grid (zero div/mod) + vectorized __nv_bfloat162 load/store + PDL.
__global__ void apply_rope_tail_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ positions,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool inverse,
    int max_rope_pos) {
    pdl_wait_producer();
    const int half = rope_dim >> 1;
    const int h = blockIdx.x;
    const int tail_off = head_dim - rope_dim;
    const bool vec2_ok = (((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) && ((head_dim & 1) == 0) && ((tail_off & 1) == 0));
    for (int t = blockIdx.y; t < n_tokens; t += gridDim.y) {
        const int pos = positions[t];
        if (pos < 0 || pos >= max_rope_pos) continue;
        const size_t pos_off = static_cast<size_t>(pos) * static_cast<size_t>(half);
        __nv_bfloat16* row = x + (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h))
                                   * static_cast<size_t>(head_dim) + static_cast<size_t>(tail_off);
        for (int pair_idx = threadIdx.x; pair_idx < half; pair_idx += blockDim.x) {
            const float c = __ldg(cos_table + pos_off + pair_idx);
            float s = __ldg(sin_table + pos_off + pair_idx);
            if (inverse) s = -s;
            if (vec2_ok) {
                __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(row) + pair_idx;
                const float2 xf = __bfloat1622float2(*p2);
                *p2 = __floats2bfloat162_rn(xf.x * c - xf.y * s, xf.x * s + xf.y * c);
            } else {
                const float x0 = __bfloat162float(row[pair_idx * 2]);
                const float x1 = __bfloat162float(row[pair_idx * 2 + 1]);
                row[pair_idx * 2]     = __float2bfloat16(x0 * c - x1 * s);
                row[pair_idx * 2 + 1] = __float2bfloat16(x0 * s + x1 * c);
            }
        }
    }
    pdl_trigger_next();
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

__global__ void parallel_embedding_scalar_kernel(
    int32_t tok,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int dim,
    int vocab_start,
    int vocab_count) {
    const bool in_range = (tok >= vocab_start && tok < vocab_start + vocab_count);
    const __nv_bfloat16* src = in_range ? (weight + static_cast<size_t>(tok - vocab_start) * dim) : nullptr;
    if ((dim & 7) == 0 && ((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(weight)) & 15u) == 0u) {
        const int d8 = dim >> 3;
        uint4* o8 = reinterpret_cast<uint4*>(out);
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < d8; i += blockDim.x * gridDim.x) {
            o8[i] = in_range ? __ldg(s8 + i) : make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    for (int d = threadIdx.x + blockIdx.x * blockDim.x; d < dim; d += blockDim.x * gridDim.x) {
        out[d] = in_range ? src[d] : __float2bfloat16(0.0f);
    }
}

__global__ void dspark_broadcast_hc_init_kernel(
    const __nv_bfloat16* __restrict__ emb0,
    const __nv_bfloat16* __restrict__ noise_emb,
    __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ pre_mix_out,
    int block_size,
    int dim,
    int hc_mult) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pre_mix_out && tid < static_cast<size_t>(block_size) * static_cast<size_t>(hc_mult)) {
        pre_mix_out[tid] = ((tid % static_cast<size_t>(hc_mult)) == 0) ? 1.0f : 0.0f;
    }
    size_t total = static_cast<size_t>(block_size) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    if (tid >= total) return;
    size_t d = tid % static_cast<size_t>(dim);
    size_t s = tid / (static_cast<size_t>(hc_mult) * static_cast<size_t>(dim));
    h_out[tid] = (s == 0) ? emb0[d] : noise_emb[d];
}

__global__ void concat_bf16_rows_vec_kernel(
    const uint4* __restrict__ a8,
    int a_u4,
    const uint4* __restrict__ b8,
    int b_u4,
    uint4* __restrict__ out8) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < a_u4) {
        out8[idx] = a8[idx];
    } else if (idx < a_u4 + b_u4) {
        out8[idx] = b8[idx - a_u4];
    }
}

__global__ void concat_bf16_rows_scalar_kernel(
    const __nv_bfloat16* __restrict__ a,
    int a_elems,
    const __nv_bfloat16* __restrict__ b,
    int b_elems,
    __nv_bfloat16* __restrict__ out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < a_elems) {
        out[idx] = a[idx];
    } else if (idx < a_elems + b_elems) {
        out[idx] = b[idx - a_elems];
    }
}

__device__ __forceinline__ void update_top2_f32(
    float v, int32_t idx, float& b_v, int32_t& b_i, float& s_v, int32_t& s_i) {
    if (v > b_v || (v == b_v && idx < b_i)) {
        if (idx != b_i) {
            s_v = b_v;
            s_i = b_i;
        }
        b_v = v;
        b_i = idx;
    } else if (idx != b_i && (v > s_v || (v == s_v && idx < s_i))) {
        s_v = v;
        s_i = idx;
    }
}

__device__ __forceinline__ void scan_row_top2_f32(
    const float* __restrict__ row_p,
    int local_vocab,
    float& best_v,
    int32_t& best_i,
    float& sec_v,
    int32_t& sec_i) {
    best_v = -INFINITY;
    best_i = 0;
    sec_v = -INFINITY;
    sec_i = -1;
    for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        update_top2_f32(row_p[i], i, best_v, best_i, sec_v, sec_i);
    }
}
__device__ __forceinline__ void scan_row_argmax_f32(
    const float* __restrict__ row_p,
    int local_vocab,
    float& best_v,
    int32_t& best_i) {
    best_v = -INFINITY;
    best_i = 0;
    if (((reinterpret_cast<uintptr_t>(row_p) & 15u) == 0u) && local_vocab >= 16) {
        const int n4 = local_vocab >> 2;
        const float4* p4 = reinterpret_cast<const float4*>(row_p);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v4 = p4[i];
            const int base = i << 2;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v || (v4.y == best_v && base + 1 < best_i)) { best_v = v4.y; best_i = base + 1; }
            if (v4.z > best_v || (v4.z == best_v && base + 2 < best_i)) { best_v = v4.z; best_i = base + 2; }
            if (v4.w > best_v || (v4.w == best_v && base + 3 < best_i)) { best_v = v4.w; best_i = base + 3; }
        }
        for (int i = (n4 << 2) + threadIdx.x; i < local_vocab; i += blockDim.x) {
            const float v = row_p[i];
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = threadIdx.x; i < local_vocab; i += blockDim.x) {
            const float v = row_p[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
}

__device__ __forceinline__ void release_u64_sys(uint64_t* ptr, uint64_t seq) {
    const unsigned long long seq_ull = static_cast<unsigned long long>(seq);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;\n" :: "l"(ptr), "l"(seq_ull) : "memory");
#else
    __threadfence_system();
    atomicExch_system(reinterpret_cast<unsigned long long*>(ptr), seq_ull);
#endif
}

__global__ void dspark_conf_argmax_f32_kernel(
    const float* __restrict__ logits_row,
    int local_vocab,
    int vocab_start,
    const __nv_bfloat16* __restrict__ x_col_row,
    const __nv_bfloat16* __restrict__ mk_e,
    int dim,
    int markov_rank,
    const void* __restrict__ conf_w,
    const uint8_t* __restrict__ conf_scale,
    uint32_t conf_dtype,
    DSparkStepOut* __restrict__ out_dev,
    uint64_t target_seq) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    __shared__ float s_val2[32];
    __shared__ int32_t s_idx2[32];

    float best_v, sec_v;
    int32_t best_i, sec_i;
    scan_row_top2_f32(logits_row, local_vocab, best_v, best_i, sec_v, sec_i);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float pv1 = __shfl_down_sync(0xffffffff, best_v, off);
        const int32_t pi1 = __shfl_down_sync(0xffffffff, best_i, off);
        const float pv2 = __shfl_down_sync(0xffffffff, sec_v, off);
        const int32_t pi2 = __shfl_down_sync(0xffffffff, sec_i, off);
        if (pi1 >= 0) update_top2_f32(pv1, pi1, best_v, best_i, sec_v, sec_i);
        if (pi2 >= 0) update_top2_f32(pv2, pi2, best_v, best_i, sec_v, sec_i);
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
        s_val2[wid] = sec_v;
        s_idx2[wid] = sec_i;
    }

    // Warp 1 computes exact 32-lane confidence projection dot([x_col_row, mk_e], conf_w) with zero cat_dev copy!
    if (wid == 1) {
        float c_acc = 0.0f;
        const int K = dim + markov_rank;
        if (conf_w != nullptr) {
            auto read_x = [&](int k) -> float {
                return __bfloat162float((k < dim) ? x_col_row[k] : mk_e[k - dim]);
            };
            if (conf_dtype == static_cast<uint32_t>(TensorDType::FP16)) {
                const auto* w16 = static_cast<const __half*>(conf_w);
                for (int k = lane; k < K; k += 32) {
                    c_acc = fmaf(read_x(k), __half2float(w16[k]), c_acc);
                }
            } else if (conf_dtype == static_cast<uint32_t>(TensorDType::BF16)) {
                const auto* wb = static_cast<const __nv_bfloat16*>(conf_w);
                for (int k = lane; k < K; k += 32) {
                    c_acc = fmaf(read_x(k), __bfloat162float(wb[k]), c_acc);
                }
            } else if (conf_dtype == static_cast<uint32_t>(TensorDType::FP32)) {
                const auto* wf = static_cast<const float*>(conf_w);
                for (int k = lane; k < K; k += 32) {
                    c_acc = fmaf(read_x(k), wf[k], c_acc);
                }
            } else if (conf_dtype == static_cast<uint32_t>(TensorDType::MXFP8_UE8M0) && conf_scale != nullptr) {
                const auto* w8 = static_cast<const uint8_t*>(conf_w);
                for (int k = lane; k < K; k += 32) {
                    float sc = detail::ue8m0_decode(conf_scale[k >> 5]);
                    __nv_fp8_e4m3 fp8_v;
                    fp8_v.__x = w8[k];
                    c_acc = fmaf(read_x(k), static_cast<float>(fp8_v) * sc, c_acc);
                }
            }
        }
        float c_sum = warp_reduce_sum(c_acc);
        if (lane == 0) {
            out_dev->clogit = c_sum;
        }
    }

    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? s_val[lane] : -INFINITY;
        best_i = (lane < nw) ? s_idx[lane] : -1;
        sec_v  = (lane < nw) ? s_val2[lane] : -INFINITY;
        sec_i  = (lane < nw) ? s_idx2[lane] : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float pv1 = __shfl_down_sync(0xffffffff, best_v, off);
            const int32_t pi1 = __shfl_down_sync(0xffffffff, best_i, off);
            const float pv2 = __shfl_down_sync(0xffffffff, sec_v, off);
            const int32_t pi2 = __shfl_down_sync(0xffffffff, sec_i, off);
            if (pi1 >= 0) update_top2_f32(pv1, pi1, best_v, best_i, sec_v, sec_i);
            if (pi2 >= 0) update_top2_f32(pv2, pi2, best_v, best_i, sec_v, sec_i);
        }
        if (lane == 0) {
            out_dev->best_val = best_v;
            out_dev->best_idx = (best_i >= 0) ? (vocab_start + best_i) : vocab_start;
            out_dev->second_val = sec_v;
            out_dev->second_idx = (sec_i >= 0) ? (vocab_start + sec_i) : -1;
            if (target_seq != 0) {
                release_u64_sys(&out_dev->seq, target_seq);
            }
        }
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
    if (!weight && !weight_f32) {
        throw std::invalid_argument("launch_rmsnorm: both weight and weight_f32 are null");
    }
    const int threads = (dim >= 2048) ? 512 : 256;
    launch_pdl(rmsnorm_kernel, dim3(rows), dim3(threads), 0, stream, x, weight, weight_f32, out, dim, eps);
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
    if ((rope_dim % 2) != 0 || half <= 0 || half > 1024) {
        throw std::invalid_argument("launch_precompute_rope: rope_dim must be even and in [2, 2048]");
    }
    precompute_rope_kernel<<<max_seq_len, half, 0, stream>>>(
        cos_out, sin_out, max_seq_len, rope_dim, original_seq_len, base_theta, factor, beta_fast, beta_slow);
    SPARK_KERNEL_CHECK();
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
    cudaStream_t stream,
    int max_rope_pos) {
    if (n_tokens <= 0 || n_heads <= 0 || rope_dim <= 0) return;
    if ((rope_dim % 2) != 0 || rope_dim > head_dim) {
        throw std::invalid_argument("launch_apply_rope_tail: rope_dim must be even and <= head_dim");
    }
    const int half = rope_dim >> 1;
    const int threads = std::min(256, std::max(32, ((half + 31) / 32) * 32));
    const dim3 grid(static_cast<unsigned int>(n_heads), static_cast<unsigned int>(std::min(n_tokens, 65535)));
    launch_pdl(apply_rope_tail_kernel, grid, dim3(threads), 0, stream,
        x, cos_table, sin_table, positions, n_tokens, n_heads, head_dim, rope_dim, inverse, max_rope_pos);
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

    float best_v;
    int32_t best_i;
    scan_row_argmax_f32(row_p, local_vocab, best_v, best_i);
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
        best_v = (lane < nw) ? s_val[lane] : -INFINITY;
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

__global__ void argmax_f32_doorbell_kernel(
    const float* __restrict__ logits,
    ArgmaxDoorbellOut* __restrict__ out_dev,
    int rows,
    int local_vocab,
    int vocab_start,
    uint64_t target_seq) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    const int row = blockIdx.x;
    const float* row_p = logits + static_cast<size_t>(row) * local_vocab;

    float best_v;
    int32_t best_i;
    scan_row_argmax_f32(row_p, local_vocab, best_v, best_i);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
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
        const int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? s_val[lane] : -INFINITY;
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
            out_dev->vals[row] = best_v;
            out_dev->idxs[row] = vocab_start + best_i;
            if (rows == 1) {
                if (target_seq != 0) release_u64_sys(&out_dev->seq, target_seq);
            } else {
                __threadfence_system();
                uint32_t prev = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                             : "=r"(prev) : "l"(&out_dev->done_cnt) : "memory");
#else
                prev = atomicAdd(&out_dev->done_cnt, 1u);
#endif
                if (prev + 1u == static_cast<uint32_t>(rows)) {
                    out_dev->done_cnt = 0u;
                    if (target_seq != 0) release_u64_sys(&out_dev->seq, target_seq);
                }
            }
        }
    }
}

constexpr int kTopKChunkElems = 4096;

__device__ __forceinline__ bool topk_pair_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void topk_block_reduce_256(
    float& best_v, int32_t& best_i, float* s_wval, int32_t* s_widx) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_down_sync(0xffffffff, best_v, off);
        int32_t pi = __shfl_down_sync(0xffffffff, best_i, off);
        if (topk_pair_better(pv, pi, best_v, best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }
    if (lane == 0) {
        s_wval[wid] = best_v;
        s_widx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? s_wval[lane] : -INFINITY;
        best_i = (lane < 8) ? s_widx[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_down_sync(0xffffffff, best_v, off);
            int32_t pi = __shfl_down_sync(0xffffffff, best_i, off);
            if (topk_pair_better(pv, pi, best_v, best_i)) {
                best_v = pv;
                best_i = pi;
            }
        }
    }
}

__global__ void topk_stage1_f32_kernel(
    const float* __restrict__ logits,
    TopKPair* __restrict__ stage1_out,
    int local_vocab,
    int vocab_start,
    int k,
    int num_chunks) {
    __shared__ float s_chunk[kTopKChunkElems];
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ float s_ceil_v;
    __shared__ int32_t s_ceil_i;

    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int base = chunk * kTopKChunkElems;
    const int chunk_len = min(kTopKChunkElems, max(0, local_vocab - base));
    const float* row_p = logits + static_cast<size_t>(row) * local_vocab + base;
    TopKPair* dst = stage1_out + (static_cast<size_t>(row) * num_chunks + chunk) * k;

    for (int i = threadIdx.x; i < chunk_len; i += 256) {
        float v = row_p[i];
        s_chunk[i] = isnan(v) ? -INFINITY : v;
    }
    __syncthreads();

    const int eff_k = min(k, chunk_len);
    for (int t = 0; t < eff_k; ++t) {
        const float ceil_v = (t > 0) ? s_ceil_v : INFINITY;
        const int32_t ceil_i = (t > 0) ? s_ceil_i : -1;
        float best_v = -INFINITY;
        int32_t best_i = -1;
        for (int i = threadIdx.x; i < chunk_len; i += 256) {
            const float v = s_chunk[i];
            const int32_t gid = vocab_start + base + i;
            if (t > 0 && !topk_pair_better(ceil_v, ceil_i, v, gid)) continue;
            if (topk_pair_better(v, gid, best_v, best_i)) {
                best_v = v;
                best_i = gid;
            }
        }
        topk_block_reduce_256(best_v, best_i, s_wval, s_widx);
        if (threadIdx.x == 0) {
            dst[t] = TopKPair{best_v, best_i};
            s_ceil_v = best_v;
            s_ceil_i = best_i;
        }
        __syncthreads();
    }
    for (int t = eff_k + threadIdx.x; t < k; t += 256) {
        dst[t] = TopKPair{-INFINITY, -1};
    }
}

__global__ void topk_stage2_f32_kernel(
    const TopKPair* __restrict__ stage1_in,
    TopKPair* __restrict__ out_pairs,
    int total_cands,
    int k) {
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ float s_ceil_v;
    __shared__ int32_t s_ceil_i;

    const int row = blockIdx.x;
    const TopKPair* cands = stage1_in + static_cast<size_t>(row) * total_cands;
    TopKPair* dst = out_pairs + static_cast<size_t>(row) * k;

    for (int t = 0; t < k; ++t) {
        const float ceil_v = (t > 0) ? s_ceil_v : INFINITY;
        const int32_t ceil_i = (t > 0) ? s_ceil_i : -1;
        float best_v = -INFINITY;
        int32_t best_i = -1;
        if (t == 0 || ceil_i >= 0) {
            for (int i = threadIdx.x; i < total_cands; i += 256) {
                const TopKPair c = cands[i];
                if (c.idx < 0) continue;
                if (t > 0 && !topk_pair_better(ceil_v, ceil_i, c.val, c.idx)) continue;
                if (topk_pair_better(c.val, c.idx, best_v, best_i)) {
                    best_v = c.val;
                    best_i = c.idx;
                }
            }
        }
        topk_block_reduce_256(best_v, best_i, s_wval, s_widx);
        if (threadIdx.x == 0) {
            dst[t] = TopKPair{best_v, best_i};
            s_ceil_v = best_v;
            s_ceil_i = best_i;
        }
        __syncthreads();
    }
}

void launch_copy_f32_to_bf16(__nv_bfloat16* dst, const float* src, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    copy_f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
    SPARK_KERNEL_CHECK();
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
    argmax_f32_kernel<<<rows, 1024, 0, stream>>>(logits, out_vals, out_idxs, local_vocab, vocab_start);
    SPARK_KERNEL_CHECK();
}

void launch_argmax_f32_doorbell(
    const float* logits,
    ArgmaxDoorbellOut* out_dev,
    int rows,
    int local_vocab,
    int vocab_start,
    uint64_t target_seq,
    cudaStream_t stream) {
    if (rows <= 0 || rows > ArgmaxDoorbellOut::kMaxRows || local_vocab <= 0 || !out_dev) return;
    argmax_f32_doorbell_kernel<<<rows, 1024, 0, stream>>>(
        logits, out_dev, rows, local_vocab, vocab_start, target_seq);
    SPARK_KERNEL_CHECK();
}

namespace detail {
void launch_topk_stage1_radix_f32(
    const float* logits, TopKPair* stage1_out, int rows, int local_vocab,
    int vocab_start, int k, int num_chunks, cudaStream_t stream);
}  // namespace detail

void launch_topk_f32(
    const float* logits, TopKPair* out_pairs, TopKPair* stage1_scratch,
    int rows, int local_vocab, int vocab_start, int k, cudaStream_t stream) {
    if (rows <= 0 || local_vocab <= 0 || k <= 0) return;
    const int num_chunks = (local_vocab + kTopKChunkElems - 1) / kTopKChunkElems;
    const bool use_radix = (k > 4 && k <= 256);
    TopKPair* s1_dst = (num_chunks == 1) ? out_pairs : stage1_scratch;
    if (use_radix) {
        detail::launch_topk_stage1_radix_f32(logits, s1_dst, rows, local_vocab, vocab_start, k, num_chunks, stream);
    } else {
        topk_stage1_f32_kernel<<<dim3(num_chunks, rows), 256, 0, stream>>>(
            logits, s1_dst, local_vocab, vocab_start, k, num_chunks);
        SPARK_KERNEL_CHECK();
    }
    if (num_chunks > 1) {
        topk_stage2_f32_kernel<<<rows, 256, 0, stream>>>(stage1_scratch, out_pairs, num_chunks * k, k);
        SPARK_KERNEL_CHECK();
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
    SPARK_KERNEL_CHECK();
}

void launch_parallel_embedding_scalar(
    int32_t token_id,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* out,
    int dim,
    int vocab_start,
    int vocab_count,
    cudaStream_t stream) {
    if (dim <= 0) return;
    int threads = 256;
    int work = ((dim & 7) == 0) ? (dim >> 3) : dim;
    int blocks = std::max(1, (work + threads - 1) / threads);
    parallel_embedding_scalar_kernel<<<blocks, threads, 0, stream>>>(
        token_id, embed_weight, out, dim, vocab_start, vocab_count);
    SPARK_KERNEL_CHECK();
}

void launch_dspark_broadcast_hc_init(
    const __nv_bfloat16* emb0,
    const __nv_bfloat16* noise_emb,
    __nv_bfloat16* h_out,
    float* pre_mix_out,
    int block_size,
    int dim,
    int hc_mult,
    cudaStream_t stream) {
    if (block_size <= 0 || dim <= 0 || hc_mult <= 0) return;
    size_t total = static_cast<size_t>(block_size) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    dspark_broadcast_hc_init_kernel<<<blocks, threads, 0, stream>>>(
        emb0, noise_emb, h_out, pre_mix_out, block_size, dim, hc_mult);
    SPARK_KERNEL_CHECK();
}

void launch_concat_bf16_rows(
    const __nv_bfloat16* a,
    int a_elems,
    const __nv_bfloat16* b,
    int b_elems,
    __nv_bfloat16* out,
    cudaStream_t stream) {
    if (a_elems < 0 || b_elems < 0 || (a_elems + b_elems) <= 0) return;
    const bool vec_ok = ((a_elems & 7) == 0) && ((b_elems & 7) == 0) &&
                        (((reinterpret_cast<uintptr_t>(a) |
                           reinterpret_cast<uintptr_t>(b) |
                           reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    int threads = 256;
    if (vec_ok) {
        int a_u4 = a_elems >> 3;
        int b_u4 = b_elems >> 3;
        int blocks = (a_u4 + b_u4 + threads - 1) / threads;
        concat_bf16_rows_vec_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(a), a_u4, reinterpret_cast<const uint4*>(b), b_u4,
            reinterpret_cast<uint4*>(out));
    } else {
        int blocks = (a_elems + b_elems + threads - 1) / threads;
        concat_bf16_rows_scalar_kernel<<<blocks, threads, 0, stream>>>(a, a_elems, b, b_elems, out);
    }
    SPARK_KERNEL_CHECK();
}

void launch_dspark_conf_argmax_f32(
    const float* logits_row,
    int local_vocab,
    int vocab_start,
    const __nv_bfloat16* x_col_row,
    const __nv_bfloat16* mk_e,
    int dim,
    int markov_rank,
    const MappedTensor* conf_proj,
    DSparkStepOut* out_dev,
    cudaStream_t stream,
    uint64_t target_seq) {
    if (local_vocab <= 0 || !out_dev) return;
    const void* cw = conf_proj ? conf_proj->data : nullptr;
    const uint8_t* cs = (conf_proj && conf_proj->scale) ? static_cast<const uint8_t*>(conf_proj->scale) : nullptr;
    uint32_t cd = conf_proj ? static_cast<uint32_t>(conf_proj->dtype) : 0u;
    dspark_conf_argmax_f32_kernel<<<1, 1024, 0, stream>>>(
        logits_row, local_vocab, vocab_start, x_col_row, mk_e, dim, markov_rank, cw, cs, cd, out_dev, target_seq);
    SPARK_KERNEL_CHECK();
}

}  // namespace kernels
}  // namespace spark
