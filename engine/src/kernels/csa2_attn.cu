#include "csa2_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

// High-Speed FlashDecoding Split-KV Shared-KV Tiled CSA2 Sparse Attention!
template <int HEAD_DIM>
static __device__ __forceinline__ void csa2_sparse_attn_splitk_body(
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
    constexpr int E_ITERS = HEAD_DIM / 32;

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int h       = blockIdx.x * WARPS_PER_BLK + warp_id;
    int sk      = blockIdx.z;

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

    auto swz = [](int c) -> int { return c ^ ((c >> 4) & 31); };

    for (int t0 = t_beg; t0 < t_end; t0 += KV_TILE) {
        int tile_n = min(KV_TILE, t_end - t0);

        if (warp_id < tile_n) {
            int32_t kv_idx = idxs ? __ldg(idxs + t0 + warp_id) : -1;
            if (lane == 0) s_valid[warp_id] = (kv_idx >= 0) ? 1 : 0;
            if (kv_idx >= 0) {
                if (kv_idx < sw_len) {
                    const __nv_bfloat162* kv2 =
                        reinterpret_cast<const __nv_bfloat162*>(sw_kv + static_cast<size_t>(kv_idx) * HEAD_DIM);
                    #pragma unroll
                    for (int e = 0; e < E_ITERS / 2; ++e) {
                        int idx2 = lane + e * 32;
                        float2 f2 = __bfloat1622float2(__ldg(kv2 + idx2));
                        s_kv[warp_id][swz(idx2 * 2)]     = f2.x;
                        s_kv[warp_id][swz(idx2 * 2 + 1)] = f2.y;
                    }
                } else if (comp_kv_fp4 && comp_kv_scale) {
                    int cidx = kv_idx - sw_len;
                    if (cidx >= 0 && cidx < comp_len) {
                        const uint8_t* fp4_row = comp_kv_fp4 + static_cast<size_t>(cidx) * (HEAD_DIM >> 1);
                        const uint8_t* sc_row  = comp_kv_scale + static_cast<size_t>(cidx) * (HEAD_DIM >> 4);
                        if constexpr (HEAD_DIM == 512) {
                            float sc = fp8_e4m3_to_f32(__ldg(sc_row + lane));
                            uint64_t pack8 = __ldg(reinterpret_cast<const uint64_t*>(fp4_row) + lane);
                            const int base_c = lane * 16;
                            #pragma unroll
                            for (int b = 0; b < 8; ++b) {
                                uint8_t byte_v = static_cast<uint8_t>((pack8 >> (b * 8)) & 0xFFu);
                                float2 wf = hw_e2m1x2_to_f32x2(byte_v);
                                s_kv[warp_id][swz(base_c + 2 * b)]     = wf.x * sc;
                                s_kv[warp_id][swz(base_c + 2 * b + 1)] = wf.y * sc;
                            }
                        } else {
                            for (int d = lane; d < HEAD_DIM; d += 32) {
                                uint8_t pk = __ldg(fp4_row + (d >> 1));
                                uint8_t nib = (d & 1) ? ((pk >> 4) & 0x0Fu) : (pk & 0x0Fu);
                                s_kv[warp_id][swz(d)] = e2m1_nibble_to_f32(nib) * fp8_e4m3_to_f32(__ldg(sc_row + (d >> 4)));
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
            float sc_tile[KV_TILE];
            float tile_max = -INFINITY;
            bool any_v = false;
            #pragma unroll
            for (int r = 0; r < KV_TILE; ++r) {
                sc_tile[r] = -INFINITY;
                if (r < tile_n && s_valid[r]) {
                    const float* kvr = s_kv[r];
                    float dot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < E_ITERS; ++e) {
                        dot = fmaf(q_reg[e], kvr[swz(lane + e * 32)], dot);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
                    const float sc = dot * softmax_scale;
                    sc_tile[r] = sc;
                    tile_max = fmaxf(tile_max, sc);
                    any_v = true;
                }
            }
            if (any_v) {
                const float new_max = fmaxf(m_max, tile_max);
                const float alpha = (l_sum > 0.0f) ? ((m_max == new_max) ? 1.0f : __expf(m_max - new_max)) : 0.0f;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int e = 0; e < E_ITERS; ++e) o_acc[e] *= alpha;
                }
                l_sum *= alpha;
                m_max = new_max;
                #pragma unroll
                for (int r = 0; r < KV_TILE; ++r) {
                    if (r < tile_n && sc_tile[r] > -INFINITY) {
                        const float p = __expf(sc_tile[r] - new_max);
                        l_sum += p;
                        const float* kvr = s_kv[r];
                        #pragma unroll
                        for (int e = 0; e < E_ITERS; ++e) {
                            o_acc[e] = fmaf(p, kvr[swz(lane + e * 32)], o_acc[e]);
                        }
                    }
                }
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

template <int HEAD_DIM>
__global__ void csa2_sparse_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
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
static __device__ __forceinline__ void csa2_sparse_attn_generic_body(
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
                partial += s_q[d] * e2m1_nibble_to_f32(nib) * fp8_e4m3_to_f32(sc_row[d >> 4]);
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
                s_o[d] = s_o[d] * alpha + p * e2m1_nibble_to_f32(nib) * fp8_e4m3_to_f32(sc_row[d >> 4]);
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
struct SplitKScratch {
    static constexpr int kMaxSlots = 16;
    static constexpr size_t kBaseSlots = 4096;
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

// Engram gated residual injection (exact match with model.py Engram.forward lines 355-365)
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
    (void)seqlen;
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

    const int keep_cap = (d.seqlen <= 24) ? max(win, win_cap - d.hist_len) : win;
    const int write_start = max(0, d.seqlen - keep_cap);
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
    const void* __restrict__ idx_k_in,
    const BatchCompGroupScatterDesc* __restrict__ descs,
    int head_dim,
    int index_head_dim,
    bool idx_is_packed_mxf4) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const BatchCompGroupScatterDesc desc = descs[g];
    const int n_blks = head_dim >> 4;
    const __nv_bfloat16* row_in = kv_in + static_cast<size_t>(g) * head_dim;

    for (int b = tid; b < n_blks; b += blockDim.x) {
        csa2_pack_fp4_block16(row_in + b * 16, desc.dst_fp4 + b * 8, desc.dst_scale[b]);
    }

    if (idx_k_in && desc.dst_idx_k) {
        if (idx_is_packed_mxf4) {
            if (tid < 5) {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    static_cast<const uint8_t*>(idx_k_in) + static_cast<size_t>(g) * kIndexMxf4RowBytes);
                uint4* dst4 = reinterpret_cast<uint4*>(desc.dst_idx_k);
                dst4[tid] = src4[tid];
            }
        } else {
            const __nv_bfloat16* ik_src = static_cast<const __nv_bfloat16*>(idx_k_in) + static_cast<size_t>(g) * index_head_dim;
            __nv_bfloat16* ik_dst = static_cast<__nv_bfloat16*>(desc.dst_idx_k);
            for (int d = tid; d < index_head_dim; d += blockDim.x) {
                ik_dst[d] = ik_src[d];
            }
        }
    }
}

}  // namespace

namespace detail {
void release_csa2_splitk_scratch(cudaStream_t stream) {
    g_splitk_scratch.release(stream);
}
}  // namespace detail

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
        if (detail::try_launch_csa2_sparse_attn_tc(
                q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, topk_idxs, out, nullptr, nullptr,
                seqlen, n_heads, sw_len, comp_len, total_topk, 1, softmax_scale, stream)) {
            return;
        }
        if (seqlen < 16 && total_topk >= 128 && n_heads >= 16 && topk_idxs != nullptr) {
            const int total_tiles = (total_topk + 31) / 32;
            int tc_sk = (seqlen == 1) ? 20 : (seqlen == 2) ? 16 : (seqlen <= 4) ? 10 : (seqlen <= 8) ? 8 : 4;
            tc_sk = std::min({tc_sk, total_tiles, 32});
            float* partial_o = nullptr;
            float* partial_ml = nullptr;
            if (tc_sk > 1 &&
                g_splitk_scratch.acquire(static_cast<size_t>(seqlen) * n_heads * tc_sk, 512,
                                         stream, partial_o, partial_ml) &&
                detail::try_launch_csa2_sparse_attn_tc(
                    q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, topk_idxs, out,
                    partial_o, partial_ml, seqlen, n_heads, sw_len, comp_len, total_topk,
                    tc_sk, softmax_scale, stream)) {
                dim3 rgrid(n_heads, seqlen);
                csa2_splitk_reduce_kernel<512><<<rgrid, 256, 0, stream>>>(
                    partial_o, partial_ml, attn_sink, out, n_heads, tc_sk);
                SPARK_KERNEL_CHECK();
                return;
            }
        }
        int split_k = (total_topk >= 128)
                          ? ((seqlen <= 2) ? 16 : (seqlen <= 8) ? 8 : (seqlen <= 15) ? 4 : 1)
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
                    partial_o, partial_ml, attn_sink, oc, n_heads, cur_sk);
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
    const void* idx_k_in,
    const BatchCompGroupScatterDesc* descs,
    int total_new_groups,
    int head_dim,
    int index_head_dim,
    cudaStream_t stream,
    bool idx_is_packed_mxf4) {
    if (total_new_groups <= 0 || head_dim < 16) return;
    csa2_batched_pack_scatter_kv_kernel<<<total_new_groups, 256, 0, stream>>>(
        kv_in, idx_k_in, descs, head_dim, index_head_dim, idx_is_packed_mxf4);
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
                          ? ((total_tokens <= 2) ? 16 : (total_tokens <= 8) ? 8 : (total_tokens <= 16) ? 4 : 2)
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
