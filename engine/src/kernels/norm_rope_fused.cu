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

// Bit-exact O(N) 4-pass 8-bit warp-aggregated Radix Select + zero-atomic compaction + SMEM Bitonic Sort
// for top-K sampling (replaces O(k * 4096) 64-pass SMEM scan when 4 < k <= 256).
static __device__ __forceinline__ bool nr_topk_pair_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    return (va > vb) || (va == vb && ia < ib);
}

static __device__ __forceinline__ uint32_t nr_float_to_ordered_u32(float v) {
    if (isnan(v)) v = -INFINITY;
    if (v == 0.0f) v = 0.0f;  // Canonicalize -0.0f -> +0.0f to match IEEE equality in nr_topk_pair_better
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __device__ __forceinline__ float nr_ordered_u32_to_float(uint32_t key) {
    const uint32_t u = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
    return __uint_as_float(u);
}

static __device__ __forceinline__ uint32_t nr_block_radix_select_kth_256(
    const uint32_t* __restrict__ s_keys,
    int n_elems,
    int eff_k,
    uint32_t* __restrict__ s_hist,
    uint32_t* __restrict__ s_wsum,
    uint32_t& s_prefix,
    int& s_rem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (tid == 0) { s_prefix = 0u; s_rem = eff_k; }
    __syncthreads();

    uint32_t mask = 0u;
    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t pref = s_prefix;
        const int rem = s_rem;
        s_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_elems; i += 256) {
            const uint32_t kv = s_keys[i];
            if ((kv & mask) == pref) {
                atomicAdd(&s_hist[(kv >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        const uint32_t c = s_hist[255 - tid];
        uint32_t w_inc = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_wsum[wid] = w_inc;
        __syncthreads();
        if (wid == 0) {
            uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) ws += n;
            }
            if (lane < 8) s_wsum[lane] = ws;
        }
        __syncthreads();
        const uint32_t inc = ((wid > 0) ? s_wsum[wid - 1] : 0u) + w_inc;
        const uint32_t exc = inc - c;
        if (exc < static_cast<uint32_t>(rem) && inc >= static_cast<uint32_t>(rem)) {
            s_prefix = pref | (static_cast<uint32_t>(255 - tid) << shift);
            s_rem = rem - static_cast<int>(exc);
        }
        mask |= (0xFFu << shift);
        __syncthreads();
    }
    return s_prefix;
}

static __device__ __forceinline__ void nr_block_bitonic_sort_256(TopKPair* __restrict__ s_cand, int eff_k) {
    const int tid = threadIdx.x;
    int p2 = 1;
    while (p2 < eff_k) p2 <<= 1;
    if (tid >= eff_k && tid < p2) s_cand[tid] = TopKPair{-INFINITY, -1};
    __syncthreads();
    for (int size = 2; size <= p2; size <<= 1) {
        const bool asc_dir = ((tid & size) != 0);
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (tid < p2) {
                const int ixj = tid ^ stride;
                if (ixj > tid) {
                    const TopKPair a = s_cand[tid];
                    const TopKPair b = s_cand[ixj];
                    const bool swap = asc_dir ? nr_topk_pair_better(a.val, a.idx, b.val, b.idx)
                                              : nr_topk_pair_better(b.val, b.idx, a.val, a.idx);
                    if (swap) {
                        s_cand[tid] = b;
                        s_cand[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void dspark_batch_broadcast_hc_init_kernel(
    const __nv_bfloat16* __restrict__ c_emb,
    const __nv_bfloat16* __restrict__ noise_emb,
    __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ pre_mix_out,
    int C,
    int B,
    int dim,
    int hc_mult) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t M = static_cast<size_t>(C) * static_cast<size_t>(B);
    if (pre_mix_out && tid < M * static_cast<size_t>(hc_mult)) {
        pre_mix_out[tid] = ((tid % static_cast<size_t>(hc_mult)) == 0) ? 1.0f : 0.0f;
    }
    const size_t total = M * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    if (tid >= total) return;
    const size_t d = tid % static_cast<size_t>(dim);
    const size_t tok = tid / (static_cast<size_t>(hc_mult) * static_cast<size_t>(dim));
    const size_t si = tok / static_cast<size_t>(B);
    const size_t s = tok % static_cast<size_t>(B);
    h_out[tid] = (s == 0) ? c_emb[si * static_cast<size_t>(dim) + d] : noise_emb[d];
}

__global__ void transpose_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int C,
    int src_stride_b,
    int max_b,
    int dim) {
    const int row = blockIdx.x;
    if (row >= C * max_b) return;
    const int i = row / C;
    const int si = row - i * C;
    const __nv_bfloat16* sp = src + static_cast<size_t>(si * src_stride_b + i) * dim;
    __nv_bfloat16* dp = dst + static_cast<size_t>(row) * dim;
    if ((dim & 7) == 0 && (((reinterpret_cast<uintptr_t>(sp) | reinterpret_cast<uintptr_t>(dp)) & 15u) == 0u)) {
        const int d8 = dim >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(sp);
        uint4* d4 = reinterpret_cast<uint4*>(dp);
        for (int k = threadIdx.x; k < d8; k += blockDim.x) d4[k] = __ldg(s4 + k);
    } else {
        for (int k = threadIdx.x; k < dim; k += blockDim.x) dp[k] = sp[k];
    }
}

__global__ void gather_bf16_f32_rows_kernel(
    const __nv_bfloat16* __restrict__ h_src,
    const float* __restrict__ pm_src,
    const int32_t* __restrict__ row_idxs,
    __nv_bfloat16* __restrict__ h_dst,
    float* __restrict__ pm_dst,
    int n_out,
    int hc_dim,
    int hc) {
    const int i = blockIdx.x;
    if (i >= n_out) return;
    const int src_r = row_idxs[i];
    if (pm_src && pm_dst && threadIdx.x < hc) {
        pm_dst[static_cast<size_t>(i) * hc + threadIdx.x] = pm_src[static_cast<size_t>(src_r) * hc + threadIdx.x];
    }
    const __nv_bfloat16* sp = h_src + static_cast<size_t>(src_r) * hc_dim;
    __nv_bfloat16* dp = h_dst + static_cast<size_t>(i) * hc_dim;
    if ((hc_dim & 7) == 0 && (((reinterpret_cast<uintptr_t>(sp) | reinterpret_cast<uintptr_t>(dp)) & 15u) == 0u)) {
        const int d8 = hc_dim >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(sp);
        uint4* d4 = reinterpret_cast<uint4*>(dp);
        for (int k = threadIdx.x; k < d8; k += blockDim.x) d4[k] = __ldg(s4 + k);
    } else {
        for (int k = threadIdx.x; k < hc_dim; k += blockDim.x) dp[k] = sp[k];
    }
}

static __device__ __forceinline__ void nr_release_u64_sys(uint64_t* ptr, uint64_t seq) {
    const unsigned long long seq_ull = static_cast<unsigned long long>(seq);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;\n" :: "l"(ptr), "l"(seq_ull) : "memory");
#else
    __threadfence_system();
    atomicExch_system(reinterpret_cast<unsigned long long*>(ptr), seq_ull);
#endif
}

__global__ void dspark_batch_conf_argmax_f32_kernel(
    const float* __restrict__ logits_step,
    int C,
    int local_vocab,
    int vocab_start,
    const __nv_bfloat16* __restrict__ x_col_base,
    int B,
    int step_i,
    const __nv_bfloat16* __restrict__ mk_e,
    int dim,
    int markov_rank,
    const void* __restrict__ conf_w,
    const uint8_t* __restrict__ conf_scale,
    uint32_t conf_dtype,
    DSparkBatchStepOut* __restrict__ out_dev,
    uint64_t target_seq) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    const int si = blockIdx.x;
    if (si >= C) return;

    const float* row_p = logits_step + static_cast<size_t>(si) * local_vocab;
    float best_v = -INFINITY;
    int32_t best_i = 0;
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
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
        }
    }

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float pv = __shfl_down_sync(0xffffffff, best_v, off);
        const int32_t pi = __shfl_down_sync(0xffffffff, best_i, off);
        if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }

    if (wid == 1) {
        float c_acc = 0.0f;
        if (conf_w != nullptr && x_col_base != nullptr && mk_e != nullptr) {
            const __nv_bfloat16* x_row = x_col_base + static_cast<size_t>(si * B + step_i) * dim;
            const __nv_bfloat16* mk_row = mk_e + static_cast<size_t>(si) * markov_rank;
            const int K = dim + markov_rank;
            auto read_x = [&](int k) -> float {
                return __bfloat162float((k < dim) ? x_row[k] : mk_row[k - dim]);
            };
            if (conf_dtype == static_cast<uint32_t>(TensorDType::FP16)) {
                const auto* w16 = static_cast<const __half*>(conf_w);
                for (int k = lane; k < K; k += 32) c_acc = fmaf(read_x(k), __half2float(w16[k]), c_acc);
            } else if (conf_dtype == static_cast<uint32_t>(TensorDType::BF16)) {
                const auto* wb = static_cast<const __nv_bfloat16*>(conf_w);
                for (int k = lane; k < K; k += 32) c_acc = fmaf(read_x(k), __bfloat162float(wb[k]), c_acc);
            } else if (conf_dtype == static_cast<uint32_t>(TensorDType::FP32)) {
                const auto* wf = static_cast<const float*>(conf_w);
                for (int k = lane; k < K; k += 32) c_acc = fmaf(read_x(k), wf[k], c_acc);
            } else if (conf_dtype == static_cast<uint32_t>(TensorDType::MXFP8_UE8M0) && conf_scale != nullptr) {
                const auto* w8 = static_cast<const uint8_t*>(conf_w);
                for (int k = lane; k < K; k += 32) {
                    const float sc = detail::ue8m0_decode(conf_scale[k >> 5]);
                    __nv_fp8_e4m3 fp8_v; fp8_v.__x = w8[k];
                    c_acc = fmaf(read_x(k), static_cast<float>(fp8_v) * sc, c_acc);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c_acc += __shfl_down_sync(0xffffffff, c_acc, off);
        if (lane == 0) out_dev->clogits[si] = c_acc;
    }
    __syncthreads();

    if (wid == 0) {
        const int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? s_val[lane] : -INFINITY;
        best_i = (lane < nw) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float pv = __shfl_down_sync(0xffffffff, best_v, off);
            const int32_t pi = __shfl_down_sync(0xffffffff, best_i, off);
            if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
        }
        if (lane == 0) {
            out_dev->best_vals[si] = best_v;
            out_dev->best_idxs[si] = vocab_start + best_i;
            __threadfence_system();
            uint32_t prev = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], 1;\n"
                         : "=r"(prev) : "l"(&out_dev->done_cnt) : "memory");
#else
            prev = atomicAdd(&out_dev->done_cnt, 1u);
#endif
            if (prev + 1u == static_cast<uint32_t>(C)) {
                out_dev->done_cnt = 0u;
                if (target_seq != 0) nr_release_u64_sys(&out_dev->seq, target_seq);
            }
        }
    }
}

__global__ void parallel_embedding_scalar_dev_kernel(
    const int32_t* __restrict__ token_id_dev,
    const __nv_bfloat16* __restrict__ embed_weight,
    __nv_bfloat16* __restrict__ out,
    int dim,
    int vocab_start,
    int vocab_count) {
    pdl_wait_producer();
    const int32_t tok = token_id_dev[0];
    const int32_t local_id = tok - vocab_start;
    const bool valid = (local_id >= 0 && local_id < vocab_count);
    const bool vec_ok = ((dim & 7) == 0) &&
                        (((reinterpret_cast<uintptr_t>(embed_weight) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    if (vec_ok) {
        const int d8 = dim >> 3;
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < d8) {
            uint4* o4 = reinterpret_cast<uint4*>(out);
            if (valid) {
                const uint4* w4 = reinterpret_cast<const uint4*>(
                    embed_weight + static_cast<size_t>(local_id) * static_cast<size_t>(dim));
                o4[i] = __ldg(w4 + i);
            } else {
                o4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        const int d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d < dim) {
            out[d] = valid ? embed_weight[static_cast<size_t>(local_id) * static_cast<size_t>(dim) + d]
                           : __float2bfloat16(0.0f);
        }
    }
    pdl_trigger_next();
}

__global__ void topk_stage1_radix_f32_kernel(
    const float* __restrict__ logits,
    TopKPair* __restrict__ stage1_out,
    int local_vocab,
    int vocab_start,
    int k,
    int num_chunks) {
    constexpr int kChunkElems = 4096;
    __shared__ uint32_t s_keys[kChunkElems];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ TopKPair s_cand[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem;
    __shared__ uint32_t s_total_gt;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int base = chunk * kChunkElems;
    const int chunk_len = min(kChunkElems, max(0, local_vocab - base));
    const float* row_p = logits + static_cast<size_t>(row) * local_vocab + base;
    TopKPair* dst = stage1_out + (static_cast<size_t>(row) * num_chunks + chunk) * k;

    for (int i = tid; i < chunk_len; i += 256) {
        s_keys[i] = nr_float_to_ordered_u32(row_p[i]);
    }
    __syncthreads();

    const int eff_k = min(k, chunk_len);
    if (eff_k > 0) {
        const uint32_t thresh = nr_block_radix_select_kth_256(
            s_keys, chunk_len, eff_k, s_hist, s_wsum, s_prefix, s_rem);
        const int base_i = tid * 16;
        const int end_i = min(chunk_len, base_i + 16);
        uint32_t n_gt = 0u, n_eq = 0u;
        for (int i = base_i; i < end_i; ++i) {
            const uint32_t kv = s_keys[i];
            if (kv > thresh) ++n_gt;
            else if (kv == thresh) ++n_eq;
        }
        const uint32_t self_pack = (n_gt << 16) | n_eq;
        uint32_t w_inc = self_pack;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= off) w_inc += n;
        }
        if (lane == 31) s_wsum[wid] = w_inc;
        __syncthreads();
        if (wid == 0) {
            uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) ws += n;
            }
            if (lane < 8) s_wsum[lane] = ws;
            if (lane == 7) s_total_gt = ws >> 16;
        }
        __syncthreads();
        const uint32_t exc_pack = ((wid > 0) ? s_wsum[wid - 1] : 0u) + (w_inc - self_pack);
        uint32_t off_gt = exc_pack >> 16;
        uint32_t off_eq = exc_pack & 0xFFFFu;
        const uint32_t total_gt = s_total_gt;
        const uint32_t need_eq = static_cast<uint32_t>(eff_k) - total_gt;
        for (int i = base_i; i < end_i; ++i) {
            const uint32_t kv = s_keys[i];
            if (kv > thresh) {
                s_cand[off_gt++] = TopKPair{nr_ordered_u32_to_float(kv), vocab_start + base + i};
            } else if (kv == thresh && off_eq < need_eq) {
                s_cand[total_gt + off_eq++] = TopKPair{nr_ordered_u32_to_float(kv), vocab_start + base + i};
            }
        }
        __syncthreads();
        nr_block_bitonic_sort_256(s_cand, eff_k);
        if (tid < eff_k) dst[tid] = s_cand[tid];
    }
    for (int t = eff_k + tid; t < k; t += 256) {
        dst[t] = TopKPair{-INFINITY, -1};
    }
}

}  // namespace

namespace detail {
void launch_topk_stage1_radix_f32(
    const float* logits,
    TopKPair* stage1_out,
    int rows,
    int local_vocab,
    int vocab_start,
    int k,
    int num_chunks,
    cudaStream_t stream) {
    topk_stage1_radix_f32_kernel<<<dim3(num_chunks, rows), 256, 0, stream>>>(
        logits, stage1_out, local_vocab, vocab_start, k, num_chunks);
    SPARK_KERNEL_CHECK();
}
}  // namespace detail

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

void launch_dspark_batch_broadcast_hc_init(
    const __nv_bfloat16* c_emb, const __nv_bfloat16* noise_emb,
    __nv_bfloat16* h_out, float* pre_mix_out, int C, int block_size,
    int dim, int hc_mult, cudaStream_t stream) {
    if (C <= 0 || block_size <= 0 || dim <= 0 || hc_mult <= 0) return;
    const size_t total = static_cast<size_t>(C) * static_cast<size_t>(block_size) *
                         static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    dspark_batch_broadcast_hc_init_kernel<<<blocks, threads, 0, stream>>>(
        c_emb, noise_emb, h_out, pre_mix_out, C, block_size, dim, hc_mult);
    SPARK_KERNEL_CHECK();
}

void launch_transpose_bf16_rows(
    const __nv_bfloat16* src, __nv_bfloat16* dst, int C, int src_stride_b,
    int max_b, int dim, cudaStream_t stream) {
    if (C <= 0 || max_b <= 0 || dim <= 0) return;
    transpose_bf16_rows_kernel<<<C * max_b, 256, 0, stream>>>(src, dst, C, src_stride_b, max_b, dim);
    SPARK_KERNEL_CHECK();
}

void launch_gather_bf16_f32_rows(
    const __nv_bfloat16* h_src, const float* pm_src, const int32_t* row_idxs,
    __nv_bfloat16* h_dst, float* pm_dst, int n_out, int hc_dim, int hc, cudaStream_t stream) {
    if (n_out <= 0 || hc_dim <= 0) return;
    gather_bf16_f32_rows_kernel<<<n_out, 256, 0, stream>>>(h_src, pm_src, row_idxs, h_dst, pm_dst, n_out, hc_dim, hc);
    SPARK_KERNEL_CHECK();
}

void launch_dspark_batch_conf_argmax_f32(
    const float* logits_step, int C, int local_vocab, int vocab_start,
    const __nv_bfloat16* x_col_base, int B, int step_i, const __nv_bfloat16* mk_e,
    int dim, int markov_rank, const MappedTensor* conf_proj,
    DSparkBatchStepOut* out_dev, uint64_t target_seq, cudaStream_t stream) {
    if (C <= 0 || C > DSparkBatchStepOut::kMaxBatch || local_vocab <= 0 || !out_dev) return;
    const void* cw = conf_proj ? conf_proj->data : nullptr;
    const uint8_t* cs = (conf_proj && conf_proj->scale) ? static_cast<const uint8_t*>(conf_proj->scale) : nullptr;
    const uint32_t cd = conf_proj ? static_cast<uint32_t>(conf_proj->dtype) : 0u;
    dspark_batch_conf_argmax_f32_kernel<<<C, 1024, 0, stream>>>(
        logits_step, C, local_vocab, vocab_start, x_col_base, B, step_i, mk_e,
        dim, markov_rank, cw, cs, cd, out_dev, target_seq);
    SPARK_KERNEL_CHECK();
}

void launch_parallel_embedding_scalar_dev(
    const int32_t* token_id_dev,
    const __nv_bfloat16* embed_weight,
    __nv_bfloat16* out,
    int dim,
    int vocab_start,
    int vocab_count,
    cudaStream_t stream) {
    if (!token_id_dev || dim <= 0) return;
    const int threads = 256;
    const int work = ((dim & 7) == 0) ? (dim >> 3) : dim;
    const int blocks = std::max(1, (work + threads - 1) / threads);
    launch_pdl(parallel_embedding_scalar_dev_kernel, dim3(blocks), dim3(threads), 0, stream,
               token_id_dev, embed_weight, out, dim, vocab_start, vocab_count);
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
