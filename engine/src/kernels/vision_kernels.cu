#include "spark/kernels.cuh"
#include "spark/pdl.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace spark {
namespace kernels {

namespace {

__device__ __forceinline__ void vis_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void vis_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void vis_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void vis_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf162(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &v, 4);
    return out;
}

template <int D_STR>
static __device__ __forceinline__ void vision_sdpa_fa2_kv_tile(
    const uint32_t q_reg[4][4],
    const __nv_bfloat16* __restrict__ s_k,
    const __nv_bfloat16* __restrict__ s_v,
    int k_base,
    int n_tokens,
    float scale,
    int lane,
    int t4,
    float (&o_acc)[8][4],
    float& m0,
    float& m1,
    float& l0,
    float& l1) {
    // 2a. Q @ K^T -> s_reg[8][4] directly in registers
    float s_reg[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int k_row_off = ni * 8 + (lane & 7);
        const int k_sub_d = ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t b0, b1;
            vis_ldmatrix_x2(b0, b1, s_k + k_row_off * D_STR + ks * 16 + k_sub_d);
            vis_mma_m16n8k16_bf16(d0, d1, d2, d3,
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                                  b0, b1);
        }
        const int c0 = k_base + ni * 8 + t4 * 2;
        const int c1 = c0 + 1;
        s_reg[ni][0] = (c0 < n_tokens) ? (d0 * scale) : -1e30f;
        s_reg[ni][1] = (c1 < n_tokens) ? (d1 * scale) : -1e30f;
        s_reg[ni][2] = (c0 < n_tokens) ? (d2 * scale) : -1e30f;
        s_reg[ni][3] = (c1 < n_tokens) ? (d3 * scale) : -1e30f;
    }

    // 2b. Exact register-only online softmax across 64 K columns (4-lane xor-shuffle!)
    float tm0 = -1e30f, tm1 = -1e30f;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        tm0 = fmaxf(tm0, fmaxf(s_reg[ni][0], s_reg[ni][1]));
        tm1 = fmaxf(tm1, fmaxf(s_reg[ni][2], s_reg[ni][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));

    const float new_m0 = fmaxf(m0, tm0);
    const float new_m1 = fmaxf(m1, tm1);
    const float alpha0 = (m0 > -1e29f) ? __expf(m0 - new_m0) : 0.0f;
    const float alpha1 = (m1 > -1e29f) ? __expf(m1 - new_m1) : 0.0f;

    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0;
        o_acc[dn][2] *= alpha1; o_acc[dn][3] *= alpha1;
    }

    float tl0 = 0.0f, tl1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c0 = k_base + ni * 8 + t4 * 2;
        const int c1 = c0 + 1;
        const float p0 = (c0 < n_tokens) ? __expf(s_reg[ni][0] - new_m0) : 0.0f;
        const float p1 = (c1 < n_tokens) ? __expf(s_reg[ni][1] - new_m0) : 0.0f;
        const float p2 = (c0 < n_tokens) ? __expf(s_reg[ni][2] - new_m1) : 0.0f;
        const float p3 = (c1 < n_tokens) ? __expf(s_reg[ni][3] - new_m1) : 0.0f;
        s_reg[ni][0] = p0; s_reg[ni][1] = p1;
        s_reg[ni][2] = p2; s_reg[ni][3] = p3;
        tl0 += p0 + p1;
        tl1 += p2 + p3;
    }
    tl0 += __shfl_xor_sync(0xffffffff, tl0, 1);
    tl0 += __shfl_xor_sync(0xffffffff, tl0, 2);
    tl1 += __shfl_xor_sync(0xffffffff, tl1, 1);
    tl1 += __shfl_xor_sync(0xffffffff, tl1, 2);
    l0 = l0 * alpha0 + tl0;
    l1 = l1 * alpha1 + tl1;
    m0 = new_m0;
    m1 = new_m1;

    // 2c. P @ V -> o_acc[8][4] directly from P registers via mma.m16n8k16 + ldmatrix.x2.trans!
    #pragma unroll
    for (int kv_s = 0; kv_s < 4; ++kv_s) {
        const uint32_t pa0 = pack_f32x2_to_bf162(s_reg[kv_s * 2][0],     s_reg[kv_s * 2][1]);
        const uint32_t pa1 = pack_f32x2_to_bf162(s_reg[kv_s * 2][2],     s_reg[kv_s * 2][3]);
        const uint32_t pa2 = pack_f32x2_to_bf162(s_reg[kv_s * 2 + 1][0], s_reg[kv_s * 2 + 1][1]);
        const uint32_t pa3 = pack_f32x2_to_bf162(s_reg[kv_s * 2 + 1][2], s_reg[kv_s * 2 + 1][3]);
        const __nv_bfloat16* v_base = s_v + (kv_s * 16 + (lane & 15)) * D_STR;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            uint32_t v0, v1;
            vis_ldmatrix_x2_trans(v0, v1, v_base + dn * 8);
            vis_mma_m16n8k16_bf16(o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                                  pa0, pa1, pa2, pa3, v0, v1);
        }
    }
}

// FlashAttention-2 BF16 Tensor Core bidirectional SDPA for Vision Encoder (HEAD_DIM=64, BQ=64, BKV=64).
// 4 warps (128 threads), 18 KiB SMEM/block (Q stays in registers; S & P stay 100% in registers!).
// Zero SMEM round-trips for S/P, zero bank conflicts (+8 BF16 padding), 64x less K/V DRAM traffic.
// Grid: ((n_tokens + 63) / 64, n_heads), Block: 128 threads.
__global__ void vision_sdpa_fa2_tc64_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int n_tokens,
    int n_heads,
    float scale) {
    constexpr int D = 64;
    constexpr int D_STR = 72;  // +8 BF16 (16B) padding -> bank-conflict-free ldmatrix!
    constexpr int BQ = 64;
    constexpr int BKV = 64;

    const int q_block_base = blockIdx.x * BQ;
    const int h = blockIdx.y;
    if (q_block_base >= n_tokens || h >= n_heads) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const size_t stride_t = static_cast<size_t>(n_heads) * D;
    const size_t h_off = static_cast<size_t>(h) * D;

    __shared__ __align__(16) __nv_bfloat16 s_k[BKV * D_STR];
    __shared__ __align__(16) __nv_bfloat16 s_v[BKV * D_STR];

    // 1. Load Q[q_block_base..+63, h, 0..63] via s_k (reused!) into per-warp register fragments q_reg[4][4]
    for (int i = tid; i < BQ * (D / 8); i += 128) {
        const int lr = i >> 3;
        const int d8 = (i & 7) * 8;
        const int gr = q_block_base + lr;
        uint4 qv = (gr < n_tokens)
            ? __ldg(reinterpret_cast<const uint4*>(q + static_cast<size_t>(gr) * stride_t + h_off + d8))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(s_k + lr * D_STR + d8) = qv;
    }
    __syncthreads();

    uint32_t q_reg[4][4];
    const int q_warp_lr = wid * 16;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const __nv_bfloat16* qp = s_k + (q_warp_lr + (lane & 15)) * D_STR + ks * 16 + ((lane >> 4) * 8);
        vis_ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], qp);
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f;
        o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    // 2. Stream K/V in 64-token tiles across all n_tokens (full bidirectional attention)
    for (int k_base = 0; k_base < n_tokens; k_base += BKV) {
        for (int i = tid; i < BKV * (D / 8); i += 128) {
            const int lr = i >> 3;
            const int d8 = (i & 7) * 8;
            const int gr = k_base + lr;
            uint4 kv = (gr < n_tokens)
                ? __ldg(reinterpret_cast<const uint4*>(k + static_cast<size_t>(gr) * stride_t + h_off + d8))
                : make_uint4(0, 0, 0, 0);
            uint4 vv = (gr < n_tokens)
                ? __ldg(reinterpret_cast<const uint4*>(v + static_cast<size_t>(gr) * stride_t + h_off + d8))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(s_k + lr * D_STR + d8) = kv;
            *reinterpret_cast<uint4*>(s_v + lr * D_STR + d8) = vv;
        }
        __syncthreads();

        vision_sdpa_fa2_kv_tile<D_STR>(q_reg, s_k, s_v, k_base, n_tokens, scale, lane, t4, o_acc, m0, m1, l0, l1);
        __syncthreads();
    }

    // 3. Final normalization & BF16 store
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int row0 = q_block_base + q_warp_lr + grp;
    const int row1 = row0 + 8;

    if (row0 < n_tokens) {
        __nv_bfloat16* dst0 = out + static_cast<size_t>(row0) * stride_t + h_off;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            int col = dn * 8 + t4 * 2;
            dst0[col]     = __float2bfloat16(o_acc[dn][0] * inv_l0);
            dst0[col + 1] = __float2bfloat16(o_acc[dn][1] * inv_l0);
        }
    }
    if (row1 < n_tokens) {
        __nv_bfloat16* dst1 = out + static_cast<size_t>(row1) * stride_t + h_off;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            int col = dn * 8 + t4 * 2;
            dst1[col]     = __float2bfloat16(o_acc[dn][2] * inv_l1);
            dst1[col + 1] = __float2bfloat16(o_acc[dn][3] * inv_l1);
        }
    }
}

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias_bf16,
    const float* __restrict__ bias_f32,
    int rows,
    int dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    if (idx >= total) return;
    int col = static_cast<int>(idx % static_cast<size_t>(dim));
    float b = bias_f32 ? bias_f32[col] : __bfloat162float(bias_bf16[col]);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + b);
}

// Precompute 2D RoPE cos/sin tables [n_h * n_w, head_dim / 2] matching official vision.py:
//   rope_dim = head_dim / 2 (first half = h freqs, second half = w freqs)
//   inv_freq[i] = 1 / theta^(2*i / rope_dim) for i in 0 .. rope_dim/2 - 1
__global__ void vision_precompute_2d_rope_kernel(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int n_h,
    int n_w,
    int head_dim,
    float theta) {
    int half_d = head_dim / 2;
    int quarter_d = half_d / 2;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_h) * static_cast<size_t>(n_w) * static_cast<size_t>(half_d);
    if (idx >= total) return;

    int d = static_cast<int>(idx % static_cast<size_t>(half_d));
    int patch = static_cast<int>(idx / static_cast<size_t>(half_d));
    int py = patch / n_w;
    int px = patch % n_w;

    int freq_i = (d < quarter_d) ? d : (d - quarter_d);
    float pos = (d < quarter_d) ? static_cast<float>(py) : static_cast<float>(px);
    float inv_freq = 1.0f / powf(theta, (2.0f * static_cast<float>(freq_i)) / static_cast<float>(half_d));
    float angle = pos * inv_freq;
    cos_out[idx] = cosf(angle);
    sin_out[idx] = sinf(angle);
}

// Split qkv [N, 3 * H * D] into q, k, v [N, H, D] and apply split-half 2D RoPE to q and k.
__global__ void vision_qkv_split_2d_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int n_tokens,
    int n_heads,
    int head_dim) {
    int half_d = head_dim / 2;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_heads) * static_cast<size_t>(half_d);
    if (idx >= total) return;

    int d = static_cast<int>(idx % static_cast<size_t>(half_d));
    size_t th = idx / static_cast<size_t>(half_d);
    int h = static_cast<int>(th % static_cast<size_t>(n_heads));
    int n = static_cast<int>(th / static_cast<size_t>(n_heads));

    int hd_total = n_heads * head_dim;
    const __nv_bfloat16* row = qkv + static_cast<size_t>(n) * 3 * hd_total;
    int off0 = h * head_dim + d;
    int off1 = off0 + half_d;

    float c = cos_tbl[static_cast<size_t>(n) * half_d + d];
    float s = sin_tbl[static_cast<size_t>(n) * half_d + d];

    // Q (split-half rotate_half: [-x2, x1])
    float q1 = __bfloat162float(row[off0]);
    float q2 = __bfloat162float(row[off1]);
    size_t out_base = static_cast<size_t>(n) * hd_total;
    q_out[out_base + off0] = __float2bfloat16(q1 * c - q2 * s);
    q_out[out_base + off1] = __float2bfloat16(q2 * c + q1 * s);

    // K (split-half rotate_half)
    const __nv_bfloat16* k_row = row + hd_total;
    float k1 = __bfloat162float(k_row[off0]);
    float k2 = __bfloat162float(k_row[off1]);
    k_out[out_base + off0] = __float2bfloat16(k1 * c - k2 * s);
    k_out[out_base + off1] = __float2bfloat16(k2 * c + k1 * s);

    // V (direct copy)
    const __nv_bfloat16* v_row = row + 2 * hd_total;
    v_out[out_base + off0] = v_row[off0];
    v_out[out_base + off1] = v_row[off1];
}

// Exact full bidirectional Scaled Dot-Product Attention (online softmax, FP32 accumulation).
// Grid: (n_heads, n_tokens), Block: 64 threads (covers head_dim=64 in 1 register/thread; strided for larger).
__global__ void vision_sdpa_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int n_tokens,
    int n_heads,
    int head_dim,
    float scale) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (h >= n_heads) return;

    __shared__ float s_warp[2];
    __shared__ float s_dot_bcast;
    int lane = tid & 31;
    int wid = tid >> 5;
    int stride_t = n_heads * head_dim;

    for (int qi = blockIdx.y; qi < n_tokens; qi += gridDim.y) {
        const __nv_bfloat16* q_ptr = q + static_cast<size_t>(qi) * stride_t + h * head_dim;

        // Support head_dim up to 256 (max 4 elements/thread with blockDim=64)
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int n_elems = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            q_reg[n_elems++] = __bfloat162float(q_ptr[d]);
        }

        float m_val = -INFINITY;
        float l_val = 0.0f;

        for (int ki = 0; ki < n_tokens; ++ki) {
            const __nv_bfloat16* k_ptr = k + static_cast<size_t>(ki) * stride_t + h * head_dim;
            float part = 0.0f;
            int idx_e = 0;
            for (int d = tid; d < head_dim; d += blockDim.x) {
                part = fmaf(q_reg[idx_e++], __bfloat162float(k_ptr[d]), part);
            }
            // 64-thread block reduction
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                part += __shfl_down_sync(0xffffffff, part, off);
            }
            if (lane == 0) s_warp[wid] = part;
            __syncthreads();
            if (tid == 0) {
                s_dot_bcast = (s_warp[0] + s_warp[1]) * scale;
            }
            __syncthreads();

            float score = s_dot_bcast;
            float new_m = fmaxf(m_val, score);
            float alpha = (l_val > 0.0f && m_val > -INFINITY) ? expf(m_val - new_m) : 0.0f;
            float p = (score > -INFINITY) ? expf(score - new_m) : 0.0f;
            l_val = l_val * alpha + p;
            m_val = new_m;

            const __nv_bfloat16* v_ptr = v + static_cast<size_t>(ki) * stride_t + h * head_dim;
            idx_e = 0;
            for (int d = tid; d < head_dim; d += blockDim.x) {
                acc[idx_e] = fmaf(p, __bfloat162float(v_ptr[d]), acc[idx_e] * alpha);
                ++idx_e;
            }
        }

        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        __nv_bfloat16* o_ptr = out + static_cast<size_t>(qi) * stride_t + h * head_dim;
        int idx_e = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            o_ptr[d] = __float2bfloat16(acc[idx_e++] * inv_l);
        }
    }
}

// Vision SwiGLU: w1_out [N, 2 * inter] -> silu(gate) * up [N, inter] (NO clamping, matching vision.py!)
__global__ void vision_swiglu_chunk_kernel(
    const __nv_bfloat16* __restrict__ w1_out,
    __nv_bfloat16* __restrict__ out,
    int n_tokens,
    int inter_dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(inter_dim);
    if (idx >= total) return;
    size_t row = idx / static_cast<size_t>(inter_dim);
    size_t col = idx % static_cast<size_t>(inter_dim);
    const __nv_bfloat16* src = w1_out + row * static_cast<size_t>(2 * inter_dim);
    float g = __bfloat162float(src[col]);
    float u = __bfloat162float(src[inter_dim + col]);
    float silu_g = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(silu_g * u);
}

// Aligner spatial 3x3 unfold matching vision.py Aligner.forward:
//   x [n_h, n_w, C] -> right/bottom zero-pad to multiples of r -> channel-major unfold [n_llm_h * n_llm_w, C * r * r]
__global__ void vision_aligner_unfold_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int n_h,
    int n_w,
    int dim,
    int r) {
    int n_llm_h = (n_h + r - 1) / r;
    int n_llm_w = (n_w + r - 1) / r;
    int out_cols = dim * r * r;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_llm_h * n_llm_w) * static_cast<size_t>(out_cols);
    if (idx >= total) return;

    int o = static_cast<int>(idx / static_cast<size_t>(out_cols));
    int col = static_cast<int>(idx % static_cast<size_t>(out_cols));
    int lh = o / n_llm_w;
    int lw = o % n_llm_w;

    int rr = r * r;
    int c = col / rr;
    int rem = col % rr;
    int dy = rem / r;
    int dx = rem % r;

    int ih = lh * r + dy;
    int iw = lw * r + dx;
    if (ih < n_h && iw < n_w) {
        out[idx] = x[(static_cast<size_t>(ih) * n_w + iw) * dim + c];
    } else {
        out[idx] = __float2bfloat16(0.0f);
    }
}

// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))) matching PyTorch F.gelu default!
__global__ void gelu_exact_bf16_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    x[idx] = __float2bfloat16(g);
}

// Splice encoded image tokens + learned image_start/image_newline/image_end into emb_dev span.
__global__ void splice_image_embeddings_kernel(
    __nv_bfloat16* __restrict__ emb_span,
    const int8_t* __restrict__ types,
    const int32_t* __restrict__ aligner_idx,
    const __nv_bfloat16* __restrict__ aligner_out,
    const __nv_bfloat16* __restrict__ image_start,
    const __nv_bfloat16* __restrict__ image_newline,
    const __nv_bfloat16* __restrict__ image_end,
    int span_len,
    int dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(span_len) * static_cast<size_t>(dim);
    if (idx >= total) return;
    int s = static_cast<int>(idx / static_cast<size_t>(dim));
    int d = static_cast<int>(idx % static_cast<size_t>(dim));
    int8_t t = types[s];
    if (t == 0 && image_start) {
        emb_span[idx] = image_start[d];
    } else if (t == 1 && aligner_out) {
        int aidx = aligner_idx[s];
        if (aidx >= 0) emb_span[idx] = aligner_out[static_cast<size_t>(aidx) * dim + d];
    } else if (t == 2 && image_newline) {
        emb_span[idx] = image_newline[d];
    } else if (t == 3 && image_end) {
        emb_span[idx] = image_end[d];
    }
}

}  // namespace

void launch_add_bias_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias_bf16,
    const float* bias_f32,
    int rows,
    int dim,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || (!bias_bf16 && !bias_f32)) return;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    add_bias_bf16_kernel<<<blocks, threads, 0, stream>>>(x, bias_bf16, bias_f32, rows, dim);
    SPARK_KERNEL_CHECK();
}

void launch_vision_precompute_2d_rope(
    float* cos_out,
    float* sin_out,
    int n_h,
    int n_w,
    int head_dim,
    float theta,
    cudaStream_t stream) {
    if (n_h <= 0 || n_w <= 0 || head_dim < 2) return;
    size_t total = static_cast<size_t>(n_h) * static_cast<size_t>(n_w) * static_cast<size_t>(head_dim / 2);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vision_precompute_2d_rope_kernel<<<blocks, threads, 0, stream>>>(
        cos_out, sin_out, n_h, n_w, head_dim, theta);
    SPARK_KERNEL_CHECK();
}

void launch_vision_qkv_split_2d_rope(
    const __nv_bfloat16* qkv,
    const float* cos_tbl,
    const float* sin_tbl,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int n_tokens,
    int n_heads,
    int head_dim,
    cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0 || head_dim < 2) return;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim / 2);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vision_qkv_split_2d_rope_kernel<<<blocks, threads, 0, stream>>>(
        qkv, cos_tbl, sin_tbl, q_out, k_out, v_out, n_tokens, n_heads, head_dim);
    SPARK_KERNEL_CHECK();
}

void launch_vision_sdpa(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int n_tokens,
    int n_heads,
    int head_dim,
    float scale,
    cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0 || head_dim <= 0) return;
    if (head_dim == 64 && n_heads <= 65535 &&
        (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0)) {
        dim3 grid((n_tokens + 63) / 64, n_heads);
        vision_sdpa_fa2_tc64_kernel<<<grid, 128, 0, stream>>>(q, k, v, out, n_tokens, n_heads, scale);
        SPARK_KERNEL_CHECK();
        return;
    }
    if (head_dim > 256) {
        throw std::invalid_argument("launch_vision_sdpa: head_dim > 256 not supported");
    }
    dim3 grid(n_heads, std::min(n_tokens, 65535));
    vision_sdpa_kernel<<<grid, 64, 0, stream>>>(q, k, v, out, n_tokens, n_heads, head_dim, scale);
    SPARK_KERNEL_CHECK();
}

void launch_vision_swiglu_chunk(
    const __nv_bfloat16* w1_out,
    __nv_bfloat16* out,
    int n_tokens,
    int inter_dim,
    cudaStream_t stream) {
    if (n_tokens <= 0 || inter_dim <= 0) return;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(inter_dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vision_swiglu_chunk_kernel<<<blocks, threads, 0, stream>>>(w1_out, out, n_tokens, inter_dim);
    SPARK_KERNEL_CHECK();
}

void launch_vision_aligner_unfold(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int n_h,
    int n_w,
    int dim,
    int r,
    cudaStream_t stream) {
    if (n_h <= 0 || n_w <= 0 || dim <= 0 || r <= 0) return;
    int n_llm_h = (n_h + r - 1) / r;
    int n_llm_w = (n_w + r - 1) / r;
    size_t total = static_cast<size_t>(n_llm_h) * static_cast<size_t>(n_llm_w) *
                   static_cast<size_t>(dim) * static_cast<size_t>(r) * static_cast<size_t>(r);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vision_aligner_unfold_kernel<<<blocks, threads, 0, stream>>>(x, out, n_h, n_w, dim, r);
    SPARK_KERNEL_CHECK();
}

void launch_gelu_exact_bf16(__nv_bfloat16* x, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    gelu_exact_bf16_kernel<<<blocks, threads, 0, stream>>>(x, n);
    SPARK_KERNEL_CHECK();
}

void launch_splice_image_embeddings(
    __nv_bfloat16* emb_span,
    const int8_t* types,
    const int32_t* aligner_idx,
    const __nv_bfloat16* aligner_out,
    const __nv_bfloat16* image_start,
    const __nv_bfloat16* image_newline,
    const __nv_bfloat16* image_end,
    int span_len,
    int dim,
    cudaStream_t stream) {
    if (span_len <= 0 || dim <= 0) return;
    size_t total = static_cast<size_t>(span_len) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    splice_image_embeddings_kernel<<<blocks, threads, 0, stream>>>(
        emb_span, types, aligner_idx, aligner_out, image_start, image_newline, image_end, span_len, dim);
    SPARK_KERNEL_CHECK();
}

}  // namespace kernels
}  // namespace spark
