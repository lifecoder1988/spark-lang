#include "device_primitives.cuh"
#include "spark/kernels.cuh"
#include "spark/memory.hpp"
#include "spark/pdl.cuh"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace spark {
namespace kernels {

namespace {

static __device__ __forceinline__ float nr_fast_pow2_ceil(float x) {
    const uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & ((1u << 23) - 1u)) exp += 1;
    exp = min(max(exp, 0), 254);
    if (exp == 0) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(exp) << 23);
}

static __device__ __forceinline__ float nr_block_reduce_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    }
    __syncthreads();
    return v;
}

static __device__ __forceinline__ float nr_warp_fp8_quant_dequant(float v) {
    float amax = fmaxf(fabsf(v), 1e-4f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    const float sc = nr_fast_pow2_ceil(amax / 448.0f);
    const float q = fminf(fmaxf(v * (1.0f / sc), -448.0f), 448.0f);
    const __nv_fp8_e4m3 qe = __nv_fp8_e4m3(q);
    return static_cast<float>(qe) * sc;
}

// Single-launch bit-exact fused RMSNorm + forward tail RoPE + optional in-place FP8 E4M3/UE8M0 block=32 quant.
// Requires: dim % 32 == 0, dim <= 1024, (dim - rope_dim) % 2 == 0 (blockDim.x == dim -> 1 element/thread, 1 warp/FP8 block!).
__global__ void rmsnorm_rope_fp8_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ out,
    int dim,
    int rope_dim,
    float eps,
    bool quant_fp8,
    int max_rope_pos) {
    __shared__ float smem[32];
    __shared__ float s_rstd;

    pdl_wait_producer();
    const int row = blockIdx.x;
    const int d = threadIdx.x;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(dim);
    float v = __bfloat162float(x[row_off + d]);

    const float sum_sq = nr_block_reduce_sum(v * v, smem);
    if (d == 0) s_rstd = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    __syncthreads();

    const float w = w_f32 ? __ldg(w_f32 + d) : __bfloat162float(__ldg(w_bf16 + d));
    // Preserve exact BF16 intermediate rounding between RMSNorm and RoPE.
    v = __bfloat162float(__float2bfloat16((v * s_rstd) * w));

    const int tail_start = dim - rope_dim;
    const int pos = positions[row];
    const float peer = __shfl_xor_sync(0xffffffff, v, 1);
    if (d >= tail_start && pos >= 0 && pos < max_rope_pos) {
        const int half = rope_dim >> 1;
        const int pair_idx = (d - tail_start) >> 1;
        const size_t tbl_idx = static_cast<size_t>(pos) * static_cast<size_t>(half) + static_cast<size_t>(pair_idx);
        const float c = __ldg(cos_table + tbl_idx);
        const float s = __ldg(sin_table + tbl_idx);
        const bool is_odd = ((d & 1) != 0);
        const float x0 = is_odd ? peer : v;
        const float x1 = is_odd ? v : peer;
        const float rot = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
        v = __bfloat162float(__float2bfloat16(rot));
    }

    if (quant_fp8) {
        v = nr_warp_fp8_quant_dequant(v);
    }
    out[row_off + d] = __float2bfloat16(v);
    pdl_trigger_next();
}

// Single-launch bit-exact fused inverse tail RoPE + in-place FP8 E4M3/UE8M0 block=32 quant (attn_o decode!).
// Requires: head_dim % 32 == 0, head_dim <= 1024, (head_dim - rope_dim) % 2 == 0 (blockDim.x == head_dim).
__global__ void rope_inv_fp8_fused_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ positions,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    int max_rope_pos) {
    pdl_wait_producer();
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int tail_start = head_dim - rope_dim;
    const int half = rope_dim >> 1;
    const int pair_idx = (d - tail_start) >> 1;
    const bool is_tail = (d >= tail_start);
    const bool is_odd = ((d & 1) != 0);

    for (int t = blockIdx.y; t < n_tokens; t += gridDim.y) {
        __nv_bfloat16* row = x + (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h))
                                   * static_cast<size_t>(head_dim);
        float v = __bfloat162float(row[d]);
        const int pos = positions[t];
        const float peer = __shfl_xor_sync(0xffffffff, v, 1);
        if (is_tail && pos >= 0 && pos < max_rope_pos) {
            const size_t tbl_idx = static_cast<size_t>(pos) * static_cast<size_t>(half) + static_cast<size_t>(pair_idx);
            const float c = __ldg(cos_table + tbl_idx);
            const float s = -__ldg(sin_table + tbl_idx);
            const float x0 = is_odd ? peer : v;
            const float x1 = is_odd ? v : peer;
            const float rot = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
            v = __bfloat162float(__float2bfloat16(rot));
        }
        v = nr_warp_fp8_quant_dequant(v);
        row[d] = __float2bfloat16(v);
    }
    pdl_trigger_next();
}

__global__ void write_sw_kv_ring_kernel(
    const __nv_bfloat16* __restrict__ kv_norm,
    __nv_bfloat16* __restrict__ window_kv,
    const int32_t* __restrict__ pos_dev,
    int win_cap,
    int head_dim) {
    pdl_wait_producer();
    const int s = blockIdx.x;
    const int slot = (pos_dev[0] + s) % win_cap;
    const __nv_bfloat16* src = kv_norm + static_cast<size_t>(s) * static_cast<size_t>(head_dim);
    __nv_bfloat16* dst = window_kv + static_cast<size_t>(slot) * static_cast<size_t>(head_dim);
    if ((head_dim & 7) == 0 && (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u)) {
        const int d8 = head_dim >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4* o8 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < d8; i += blockDim.x) o8[i] = s8[i];
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = src[i];
    }
    pdl_trigger_next();
}

__global__ void csa2_gpu_topk_merge_posdev_kernel(
    const int32_t* __restrict__ pos_dev,
    int32_t* __restrict__ out_idxs,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode) {
    pdl_wait_producer();
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int cur_pos = pos_dev[0] + s;
    int32_t* dst = out_idxs + static_cast<size_t>(s) * static_cast<size_t>(sw_topk + comp_topk);
    const int valid = min(cur_pos + 1, win);
    const int first_pos = cur_pos - valid + 1;
    const int ring_cap = (sw_len > 0) ? sw_len : win;
    for (int j = tid; j < sw_topk; j += blockDim.x) {
        dst[j] = (j < valid) ? ((first_pos + j) % ring_cap) : -1;
    }
    if (comp_topk > 0 && mode == 2) {
        const int reach = (ratio > 0) ? min((cur_pos + 1) / ratio, comp_len) : 0;
        const int start_c = max(0, reach - comp_topk);
        int32_t* cdst = dst + sw_topk;
        for (int j = tid; j < comp_topk; j += blockDim.x) {
            const int cidx = start_c + j;
            cdst[j] = (cidx < reach) ? (sw_len + cidx) : -1;
        }
    }
    pdl_trigger_next();
}

__global__ void dspark_conf_scalar_f32_kernel(
    const __nv_bfloat16* __restrict__ x_col_row,
    const __nv_bfloat16* __restrict__ mk_e,
    int dim,
    int markov_rank,
    const void* __restrict__ conf_w,
    const uint8_t* __restrict__ conf_scale,
    uint32_t conf_dtype,
    DSparkStepOut* __restrict__ out_dev) {
    __shared__ float s_sum[8];
    float c_acc = 0.0f;
    const int K = dim + markov_rank;
    if (conf_w != nullptr) {
        auto read_x = [&](int k) -> float {
            return __bfloat162float((k < dim) ? x_col_row[k] : mk_e[k - dim]);
        };
        if (conf_dtype == static_cast<uint32_t>(TensorDType::FP16)) {
            const auto* w16 = static_cast<const __half*>(conf_w);
            for (int k = threadIdx.x; k < K; k += blockDim.x) c_acc = fmaf(read_x(k), __half2float(w16[k]), c_acc);
        } else if (conf_dtype == static_cast<uint32_t>(TensorDType::BF16)) {
            const auto* wb = static_cast<const __nv_bfloat16*>(conf_w);
            for (int k = threadIdx.x; k < K; k += blockDim.x) c_acc = fmaf(read_x(k), __bfloat162float(wb[k]), c_acc);
        } else if (conf_dtype == static_cast<uint32_t>(TensorDType::FP32)) {
            const auto* wf = static_cast<const float*>(conf_w);
            for (int k = threadIdx.x; k < K; k += blockDim.x) c_acc = fmaf(read_x(k), wf[k], c_acc);
        } else if (conf_dtype == static_cast<uint32_t>(TensorDType::MXFP8_UE8M0) && conf_scale != nullptr) {
            const auto* w8 = static_cast<const uint8_t*>(conf_w);
            for (int k = threadIdx.x; k < K; k += blockDim.x) {
                const float sc = detail::ue8m0_decode(conf_scale[k >> 5]);
                __nv_fp8_e4m3 fp8_v;
                fp8_v.__x = w8[k];
                c_acc = fmaf(read_x(k), static_cast<float>(fp8_v) * sc, c_acc);
            }
        }
    }
    const float tot = nr_block_reduce_sum(c_acc, s_sum);
    if (threadIdx.x == 0) {
        out_dev->clogit = tot;
        __threadfence_system();
    }
}

}  // namespace

void launch_rmsnorm_rope_fp8_inplace(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_bf16,
    const float* w_f32,
    const float* cos_table,
    const float* sin_table,
    const int32_t* positions,
    __nv_bfloat16* out,
    int rows,
    int dim,
    int rope_dim,
    float eps,
    bool quant_fp8,
    cudaStream_t stream,
    int max_rope_pos) {
    if (rows <= 0 || dim <= 0) return;
    if (!w_bf16 && !w_f32) {
        throw std::invalid_argument("launch_rmsnorm_rope_fp8_inplace: both w_bf16 and w_f32 are null");
    }
    if ((dim % 32) == 0 && dim <= 1024 && rope_dim >= 0 && rope_dim <= dim &&
        ((rope_dim & 1) == 0) && (((dim - rope_dim) & 1) == 0)) {
        launch_pdl(rmsnorm_rope_fp8_fused_kernel, dim3(rows), dim3(dim), 0, stream,
            x, w_bf16, w_f32, cos_table, sin_table, positions, out, dim, rope_dim, eps, quant_fp8, max_rope_pos);
        return;
    }
    launch_rmsnorm(x, w_bf16, w_f32, out, rows, dim, eps, stream);
    if (rope_dim > 0) {
        launch_apply_rope_tail(out, cos_table, sin_table, positions, rows, 1, dim, rope_dim, false, stream, max_rope_pos);
    }
    if (quant_fp8) {
        launch_act_quant_fp8_inplace(out, rows, dim, stream);
    }
}

void launch_rope_inv_fp8_inplace(
    __nv_bfloat16* x,
    const float* cos_table,
    const float* sin_table,
    const int32_t* positions,
    int n_tokens,
    int n_heads,
    int head_dim,
    int rope_dim,
    bool quant_fp8,
    cudaStream_t stream,
    int max_rope_pos) {
    if (n_tokens <= 0 || n_heads <= 0 || head_dim <= 0) return;
    if (!quant_fp8) {
        if (rope_dim > 0) {
            launch_apply_rope_tail(x, cos_table, sin_table, positions, n_tokens, n_heads,
                                   head_dim, rope_dim, true, stream, max_rope_pos);
        }
        return;
    }
    if ((head_dim % 32) == 0 && head_dim <= 1024 && rope_dim >= 0 && rope_dim <= head_dim &&
        ((rope_dim & 1) == 0) && (((head_dim - rope_dim) & 1) == 0)) {
        const dim3 grid(static_cast<unsigned int>(n_heads), static_cast<unsigned int>(std::min(n_tokens, 65535)));
        launch_pdl(rope_inv_fp8_fused_kernel, grid, dim3(head_dim), 0, stream,
            x, cos_table, sin_table, positions, n_tokens, n_heads, head_dim, rope_dim, max_rope_pos);
        return;
    }
    if (rope_dim > 0) {
        launch_apply_rope_tail(x, cos_table, sin_table, positions, n_tokens, n_heads,
                               head_dim, rope_dim, true, stream, max_rope_pos);
    }
    launch_act_quant_fp8_inplace(x, n_tokens * n_heads, head_dim, stream);
}

void launch_write_sw_kv_ring(
    const __nv_bfloat16* kv_norm,
    __nv_bfloat16* window_kv,
    const int32_t* pos_dev,
    int seqlen,
    int win_cap,
    int head_dim,
    cudaStream_t stream) {
    if (seqlen <= 0 || win_cap <= 0 || head_dim <= 0) return;
    const int threads = ((head_dim & 7) == 0 && (head_dim >> 3) <= 256)
                            ? std::max(32, (((head_dim >> 3) + 31) / 32) * 32)
                            : 256;
    launch_pdl(write_sw_kv_ring_kernel, dim3(seqlen), dim3(threads), 0, stream,
               kv_norm, window_kv, pos_dev, win_cap, head_dim);
}

void launch_csa2_gpu_topk_merge_posdev(
    const int32_t* pos_dev,
    int32_t* out_idxs,
    int seqlen,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode,
    cudaStream_t stream) {
    if (seqlen <= 0) return;
    launch_pdl(csa2_gpu_topk_merge_posdev_kernel, dim3(seqlen), dim3(256), 0, stream,
               pos_dev, out_idxs, win, sw_len, sw_topk, comp_len, comp_topk, ratio, mode);
}

void launch_dspark_conf_scalar_f32(
    const __nv_bfloat16* x_col_row,
    const __nv_bfloat16* mk_e,
    int dim,
    int markov_rank,
    const MappedTensor* conf_proj,
    DSparkStepOut* out_dev,
    cudaStream_t stream) {
    if (!out_dev || dim <= 0) return;
    const void* cw = conf_proj ? conf_proj->data : nullptr;
    const uint8_t* cs = (conf_proj && conf_proj->scale) ? static_cast<const uint8_t*>(conf_proj->scale) : nullptr;
    const uint32_t cd = conf_proj ? static_cast<uint32_t>(conf_proj->dtype) : 0u;
    dspark_conf_scalar_f32_kernel<<<1, 256, 0, stream>>>(
        x_col_row, mk_e, dim, markov_rank, cw, cs, cd, out_dev);
    SPARK_KERNEL_CHECK();
}

}  // namespace kernels
}  // namespace spark
