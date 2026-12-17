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

__device__ __forceinline__ float4 hc_ld_cs_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 hc_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void hc_mma_m16n8k16_bf16(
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

constexpr int kHcSplitK = 8;

// -> ZERO cudaMemsetAsync, ZERO atomicAdd, 100% bit-exact deterministic!
__global__ void hc_mixes_proj_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    float* __restrict__ raw_mix_out,  // [n_tokens, 65, kHcSplitK]
    int dim,
    int hc_mult,
    int mix_hc) {
    __shared__ float smem[32];

    const int m = blockIdx.x % mix_hc;
    const int ksplit = blockIdx.x / mix_hc;  // 0 .. kHcSplitK-1
    const int tok = blockIdx.y;
    const int hc_dim = hc_mult * dim;
    const __nv_bfloat16* xt = x + static_cast<size_t>(tok) * hc_dim;
    const float* fn_row = hc_fn + static_cast<size_t>(m) * hc_dim;

    float acc = 0.0f;
    float sq = 0.0f;
    const bool vec_ok = (((reinterpret_cast<uintptr_t>(xt) | reinterpret_cast<uintptr_t>(fn_row)) & 15u) == 0u);
    if (vec_ok) {
        const int n8 = hc_dim >> 3;
        const int chunk = (n8 + kHcSplitK - 1) / kHcSplitK;
        const int i_beg = ksplit * chunk;
        const int i_end = min(n8, i_beg + chunk);
        const uint4* x8 = reinterpret_cast<const uint4*>(xt);
        const float4* f4 = reinterpret_cast<const float4*>(fn_row);

        for (int i = i_beg + threadIdx.x; i < i_end; i += blockDim.x) {
            uint4 xv = __ldg(x8 + i);
            float4 fv0 = hc_ld_cs_f4(f4 + i * 2);
            float4 fv1 = hc_ld_cs_f4(f4 + i * 2 + 1);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 a0 = __bfloat1622float2(x2[0]);
            float2 a1 = __bfloat1622float2(x2[1]);
            float2 a2 = __bfloat1622float2(x2[2]);
            float2 a3 = __bfloat1622float2(x2[3]);

            acc = fmaf(a0.x, fv0.x, acc);
            acc = fmaf(a0.y, fv0.y, acc);
            acc = fmaf(a1.x, fv0.z, acc);
            acc = fmaf(a1.y, fv0.w, acc);
            acc = fmaf(a2.x, fv1.x, acc);
            acc = fmaf(a2.y, fv1.y, acc);
            acc = fmaf(a3.x, fv1.z, acc);
            acc = fmaf(a3.y, fv1.w, acc);

            if (m == 0) {
                sq = fmaf(a0.x, a0.x, sq);
                sq = fmaf(a0.y, a0.y, sq);
                sq = fmaf(a1.x, a1.x, sq);
                sq = fmaf(a1.y, a1.y, sq);
                sq = fmaf(a2.x, a2.x, sq);
                sq = fmaf(a2.y, a2.y, sq);
                sq = fmaf(a3.x, a3.x, sq);
                sq = fmaf(a3.y, a3.y, sq);
            }
        }
        if (ksplit == kHcSplitK - 1) {
            for (int i = (n8 << 3) + threadIdx.x; i < hc_dim; i += blockDim.x) {
                float v = __bfloat162float(xt[i]);
                acc = fmaf(v, fn_row[i], acc);
                if (m == 0) sq = fmaf(v, v, sq);
            }
        }
    } else {
        const int chunk = (hc_dim + kHcSplitK - 1) / kHcSplitK;
        const int i_beg = ksplit * chunk;
        const int i_end = min(hc_dim, i_beg + chunk);
        for (int i = i_beg + threadIdx.x; i < i_end; i += blockDim.x) {
            float v = __bfloat162float(xt[i]);
            acc = fmaf(v, __ldg(fn_row + i), acc);
            if (m == 0) sq = fmaf(v, v, sq);
        }
    }

    acc = block_reduce_sum(acc, smem);
    if (m == 0) {
        sq = block_reduce_sum(sq, smem);
    }
    if (threadIdx.x == 0) {
        raw_mix_out[(static_cast<size_t>(tok) * 65 + m) * kHcSplitK + ksplit] = acc;
        if (m == 0) {
            raw_mix_out[(static_cast<size_t>(tok) * 65 + 64) * kHcSplitK + ksplit] = sq;
        }
    }
}

// Multi-token Deterministic Split-K batched mHC projection (tiled along blockIdx.y for arbitrary n_tokens!):
// Reads hc_fn[m, :] ONCE per tile of MAX_T tokens (8x-16x less DRAM traffic on batch/prefill, 100% deterministic!)
template <int MAX_T>
__global__ void hc_mixes_proj_batched_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    float* __restrict__ raw_mix_out,
    int n_tokens,
    int dim,
    int hc_mult,
    int mix_hc) {
    __shared__ float smem[32];
    const int m = blockIdx.x % mix_hc;
    const int ksplit = blockIdx.x / mix_hc;  // 0 .. kHcSplitK-1
    const int t_base = blockIdx.y * MAX_T;
    const int hc_dim = hc_mult * dim;
    const float* fn_row = hc_fn + static_cast<size_t>(m) * hc_dim;

    float acc[MAX_T];
    float sq[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) { acc[t] = 0.0f; sq[t] = 0.0f; }

    const bool vec_ok = (((hc_dim & 7) == 0) &&
                         (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(fn_row)) & 15u) == 0u));
    if (vec_ok) {
        const int n8 = hc_dim >> 3;
        const int chunk = (n8 + kHcSplitK - 1) / kHcSplitK;
        const int i_beg = ksplit * chunk;
        const int i_end = min(n8, i_beg + chunk);
        const float4* f4 = reinterpret_cast<const float4*>(fn_row);

        for (int i = i_beg + threadIdx.x; i < i_end; i += blockDim.x) {
            float4 fv0 = hc_ld_cs_f4(f4 + i * 2);
            float4 fv1 = hc_ld_cs_f4(f4 + i * 2 + 1);
            #pragma unroll
            for (int lt = 0; lt < MAX_T; ++lt) {
                const int t = t_base + lt;
                if (t < n_tokens) {
                    const uint4* x8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * hc_dim);
                    uint4 xv = __ldg(x8 + i);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 a0 = __bfloat1622float2(x2[0]);
                    float2 a1 = __bfloat1622float2(x2[1]);
                    float2 a2 = __bfloat1622float2(x2[2]);
                    float2 a3 = __bfloat1622float2(x2[3]);
                    float at = acc[lt];
                    at = fmaf(a0.x, fv0.x, at); at = fmaf(a0.y, fv0.y, at);
                    at = fmaf(a1.x, fv0.z, at); at = fmaf(a1.y, fv0.w, at);
                    at = fmaf(a2.x, fv1.x, at); at = fmaf(a2.y, fv1.y, at);
                    at = fmaf(a3.x, fv1.z, at); at = fmaf(a3.y, fv1.w, at);
                    acc[lt] = at;
                    if (m == 0) {
                        float st = sq[lt];
                        st = fmaf(a0.x, a0.x, st); st = fmaf(a0.y, a0.y, st);
                        st = fmaf(a1.x, a1.x, st); st = fmaf(a1.y, a1.y, st);
                        st = fmaf(a2.x, a2.x, st); st = fmaf(a2.y, a2.y, st);
                        st = fmaf(a3.x, a3.x, st); st = fmaf(a3.y, a3.y, st);
                        sq[lt] = st;
                    }
                }
            }
        }
    } else {
        const int chunk = (hc_dim + kHcSplitK - 1) / kHcSplitK;
        const int i_beg = ksplit * chunk;
        const int i_end = min(hc_dim, i_beg + chunk);
        for (int i = i_beg + threadIdx.x; i < i_end; i += blockDim.x) {
            float fv = __ldg(fn_row + i);
            #pragma unroll
            for (int lt = 0; lt < MAX_T; ++lt) {
                const int t = t_base + lt;
                if (t < n_tokens) {
                    float v = __bfloat162float(x[static_cast<size_t>(t) * hc_dim + i]);
                    acc[lt] = fmaf(v, fv, acc[lt]);
                    if (m == 0) sq[lt] = fmaf(v, v, sq[lt]);
                }
            }
        }
    }

    #pragma unroll
    for (int lt = 0; lt < MAX_T; ++lt) {
        const int t = t_base + lt;
        if (t < n_tokens) {
            float s = block_reduce_sum(acc[lt], smem);
            if (threadIdx.x == 0) raw_mix_out[(static_cast<size_t>(t) * 65 + m) * kHcSplitK + ksplit] = s;
            if (m == 0) {
                float q = block_reduce_sum(sq[lt], smem);
                if (threadIdx.x == 0) raw_mix_out[(static_cast<size_t>(t) * 65 + 64) * kHcSplitK + ksplit] = q;
            }
        }
    }
}

// High-throughput BF16 Tensor Core mHC projection for large n_tokens (> 32, hc_mult == 4, (dim & 15) == 0).
// Grid: ((n_tokens + 63) / 64, kHcSplitK), Block: 128 threads (4 warps).
// Streams X once with ld.global.cs, keeps 1.97 MiB hc_fn hot in L2 via __ldg, casts FP32 hc_fn -> BF16 in SMEM,
// and computes per-token squared-norm partials in-flight (zero extra DRAM reads!).
__global__ void hc_mixes_proj_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    float* __restrict__ raw_mix_out,
    int n_tokens,
    int hc_dim) {
    constexpr int BM = 64;
    constexpr int BN = 24;
    constexpr int BK = 64;
    constexpr int STRIDE = BK + 8;  // +8 BF16 (16B) padding to avoid SMEM bank conflicts

    alignas(16) __shared__ __nv_bfloat16 s_x[BM][STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_w[BN][STRIDE];

    const int t_base = blockIdx.x * BM;
    const int ksplit = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 2;  // 0..7
    const int t4 = lane & 3;    // 0..3

    const int n_k64 = hc_dim >> 6;
    const int chunk = (n_k64 + kHcSplitK - 1) / kHcSplitK;
    const int kb_beg = ksplit * chunk;
    const int kb_end = min(n_k64, kb_beg + chunk);

    float acc[3][4];
    #pragma unroll
    for (int ni = 0; ni < 3; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }
    float sq[2] = {0.0f, 0.0f};

    auto accum_sq_u4 = [](uint4 v) -> float {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            s = fmaf(f.x, f.x, s);
            s = fmaf(f.y, f.y, s);
        }
        return s;
    };

    const int r0 = wid * 16 + grp;
    const int r1 = r0 + 8;
    const int gt0 = t_base + r0;
    const int gt1 = t_base + r1;

    for (int kb = kb_beg; kb < kb_end; ++kb) {
        const int k_off = kb << 6;

        // Each warp loads its 16 rows x 64 BF16 (4 lanes/row x 2 uint4/lane = 64 BF16/row)
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int rl = (ri == 0) ? r0 : r1;
            const int gt = (ri == 0) ? gt0 : gt1;
            uint4* dst8 = reinterpret_cast<uint4*>(&s_x[rl][t4 * 8]);
            if (gt < n_tokens) {
                const uint4* src8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(gt) * hc_dim + k_off);
                uint4 v0 = hc_ld_cs_u4(src8 + t4);
                uint4 v1 = hc_ld_cs_u4(src8 + t4 + 4);
                dst8[0] = v0;
                dst8[4] = v1;
                sq[ri] += accum_sq_u4(v0) + accum_sq_u4(v1);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                dst8[0] = z;
                dst8[4] = z;
            }
        }

        // 128 threads load 24 rows x 64 FP32 = 384 float4 -> 3 float4/thread, convert FP32 -> BF16
        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int idx = step * 128 + threadIdx.x;
            const int wn = idx >> 4;        // 0..23
            const int wk4 = (idx & 15) << 2; // 0, 4, ..., 60
            float4 fv = __ldg(reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(wn) * hc_dim + k_off + wk4));
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(fv.x, fv.y));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(fv.z, fv.w));
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&b0);
            packed.y = *reinterpret_cast<const uint32_t*>(&b1);
            *reinterpret_cast<uint2*>(&s_w[wn][wk4]) = packed;
        }
        __syncthreads();

        // 4 m16n8k16 steps along BK=64 across 3 N-tiles (24 output rows)
        #pragma unroll
        for (int ki = 0; ki < 64; ki += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[r0][ki + t4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[r1][ki + t4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[r0][ki + t4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[r1][ki + t4 * 2 + 8]);
            #pragma unroll
            for (int ni = 0; ni < 3; ++ni) {
                const int wn = ni * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[wn][ki + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[wn][ki + t4 * 2 + 8]);
                hc_mma_m16n8k16_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                     a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Reduce squared norm across the 4 lanes of each row unconditionally
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        sq[ri] += __shfl_xor_sync(0xffffffff, sq[ri], 1);
        sq[ri] += __shfl_xor_sync(0xffffffff, sq[ri], 2);
    }
    if (t4 == 0) {
        if (gt0 < n_tokens) raw_mix_out[(static_cast<size_t>(gt0) * 65 + 64) * kHcSplitK + ksplit] = sq[0];
        if (gt1 < n_tokens) raw_mix_out[(static_cast<size_t>(gt1) * 65 + 64) * kHcSplitK + ksplit] = sq[1];
    }

    // Write 24 mix partials per token
    if (gt0 < n_tokens) {
        float* dst = raw_mix_out + static_cast<size_t>(gt0) * 65 * kHcSplitK + ksplit;
        #pragma unroll
        for (int ni = 0; ni < 3; ++ni) {
            dst[(ni * 8 + t4 * 2 + 0) * kHcSplitK] = acc[ni][0];
            dst[(ni * 8 + t4 * 2 + 1) * kHcSplitK] = acc[ni][1];
        }
    }
    if (gt1 < n_tokens) {
        float* dst = raw_mix_out + static_cast<size_t>(gt1) * 65 * kHcSplitK + ksplit;
        #pragma unroll
        for (int ni = 0; ni < 3; ++ni) {
            dst[(ni * 8 + t4 * 2 + 0) * kHcSplitK] = acc[ni][2];
            dst[(ni * 8 + t4 * 2 + 1) * kHcSplitK] = acc[ni][3];
        }
    }
}

// Stage 2: Exact 20-iter Sinkhorn-Knopp doubly stochastic projection (Grid = n_tokens, Block = 32)
__global__ void hc_sinkhorn_finalize_kernel(
    const float* __restrict__ raw_mix,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps) {
    const int tok = blockIdx.x;
    const float* rm = raw_mix + static_cast<size_t>(tok) * 65 * kHcSplitK;
    auto sum_k = [&](int idx) -> float {
        const float* p = rm + idx * kHcSplitK;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < kHcSplitK; ++k) s += p[k];
        return s;
    };

    // Ultra-fast 16-lane warp-shuffle Sinkhorn-Knopp for hc_mult == 4 (~0.3 us vs ~35 us single-thread!)
    if (hc_mult == 4) {
        int lane = threadIdx.x;
        float rstd = (lane == 0) ? rsqrtf(sum_k(64) / static_cast<float>(4 * dim) + norm_eps) : 0.0f;
        rstd = __shfl_sync(0xffffffff, rstd, 0);
        float sc0 = hc_scale[0];
        float sc1 = hc_scale[1];
        float sc2 = hc_scale[2];
        if (lane < 4) {
            float v_pre = (sum_k(lane) * rstd) * sc0 + hc_base[lane];
            pre_out[tok * 4 + lane] = 1.0f / (1.0f + expf(-v_pre)) + hc_eps;
            float v_post = (sum_k(4 + lane) * rstd) * sc1 + hc_base[4 + lane];
            post_out[tok * 4 + lane] = 2.0f / (1.0f + expf(-v_post));
        }
        if (lane < 16) {
            float v = (sum_k(8 + lane) * rstd) * sc2 + hc_base[8 + lane];
            float rmax = fmaxf(v, __shfl_xor_sync(0xFFFFu, v, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 2));
            v = expf(v - rmax);
            float rsum = v + __shfl_xor_sync(0xFFFFu, v, 1);
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 2);
            v = v / rsum + hc_eps;
            float csum = v + __shfl_xor_sync(0xFFFFu, v, 4);
            csum += __shfl_xor_sync(0xFFFFu, csum, 8);
            v *= (1.0f / (csum + hc_eps));
            for (int it = 0; it < sinkhorn_iters - 1; ++it) {
                float rs = v + __shfl_xor_sync(0xFFFFu, v, 1);
                rs += __shfl_xor_sync(0xFFFFu, rs, 2);
                v *= (1.0f / (rs + hc_eps));
                float cs = v + __shfl_xor_sync(0xFFFFu, v, 4);
                cs += __shfl_xor_sync(0xFFFFu, cs, 8);
                v *= (1.0f / (cs + hc_eps));
            }
            comb_out[static_cast<size_t>(tok) * 16 + lane] = v;
        }
        return;
    }

    if (threadIdx.x != 0) return;
    const float rstd = rsqrtf(sum_k(64) / static_cast<float>(hc_mult * dim) + norm_eps);

    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];

    for (int j = 0; j < hc_mult; ++j) {
        float v_pre = (sum_k(j) * rstd) * sc0 + hc_base[j];
        pre_out[tok * hc_mult + j] = 1.0f / (1.0f + expf(-v_pre)) + hc_eps;

        float v_post = (sum_k(hc_mult + j) * rstd) * sc1 + hc_base[hc_mult + j];
        post_out[tok * hc_mult + j] = 2.0f / (1.0f + expf(-v_post));
    }

    float comb[8][8];
    for (int r = 0; r < hc_mult; ++r) {
        float rmax = -1e30f;
        for (int c = 0; c < hc_mult; ++c) {
            float v = (sum_k(2 * hc_mult + r * hc_mult + c) * rstd) * sc2 + hc_base[2 * hc_mult + r * hc_mult + c];
            comb[r][c] = v;
            if (v > rmax) rmax = v;
        }
        float rsum = 0.0f;
        for (int c = 0; c < hc_mult; ++c) {
            comb[r][c] = expf(comb[r][c] - rmax);
            rsum += comb[r][c];
        }
        for (int c = 0; c < hc_mult; ++c) {
            comb[r][c] = comb[r][c] / rsum + hc_eps;
        }
    }

    for (int c = 0; c < hc_mult; ++c) {
        float csum = 0.0f;
        for (int r = 0; r < hc_mult; ++r) csum += comb[r][c];
        float inv = 1.0f / (csum + hc_eps);
        for (int r = 0; r < hc_mult; ++r) comb[r][c] *= inv;
    }

    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        for (int r = 0; r < hc_mult; ++r) {
            float rsum = 0.0f;
            for (int c = 0; c < hc_mult; ++c) rsum += comb[r][c];
            float inv = 1.0f / (rsum + hc_eps);
            for (int c = 0; c < hc_mult; ++c) comb[r][c] *= inv;
        }
        for (int c = 0; c < hc_mult; ++c) {
            float csum = 0.0f;
            for (int r = 0; r < hc_mult; ++r) csum += comb[r][c];
            float inv = 1.0f / (csum + hc_eps);
            for (int r = 0; r < hc_mult; ++r) comb[r][c] *= inv;
        }
    }

    float* c_dst = comb_out + static_cast<size_t>(tok) * hc_mult * hc_mult;
    for (int r = 0; r < hc_mult; ++r) {
        for (int c = 0; c < hc_mult; ++c) {
            c_dst[r * hc_mult + c] = comb[r][c];
        }
    }
}

// Per-stream, CUDA-Graph-safe scratch for mHC Split-K projection.
// Small buffer (<= kSmallTokens) is allocated ONCE per stream and NEVER freed/resized so
// captured decode/verify CUDA Graphs never observe dangling pointers.
struct HcScratch {
    static constexpr int kMaxSlots = 16;
    static constexpr int kSmallTokens = 64;
    struct Slot {
        std::atomic<bool> used{false};
        cudaStream_t stream = nullptr;
        float* small_buf = nullptr;
        float* large_buf = nullptr;
        int large_cap = 0;
    };
    Slot slots[kMaxSlots];
    std::mutex mu;

    float* ensure(int n_tokens, cudaStream_t stream) {
        Slot* slot = nullptr;
        for (int i = 0; i < kMaxSlots; ++i) {
            if (slots[i].used.load(std::memory_order_acquire) && slots[i].stream == stream) {
                slot = &slots[i];
                break;
            }
        }
        if (!slot) {
            std::lock_guard<std::mutex> lk(mu);
            for (int i = 0; i < kMaxSlots; ++i) {
                if (slots[i].used.load(std::memory_order_relaxed) && slots[i].stream == stream) {
                    slot = &slots[i];
                    break;
                }
            }
            if (!slot) {
                for (int i = 0; i < kMaxSlots; ++i) {
                    if (!slots[i].used.load(std::memory_order_relaxed)) {
                        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                        cudaStreamIsCapturing(stream, &cs);
                        if (cs != cudaStreamCaptureStatusNone) {
                            throw std::runtime_error("HcScratch: cannot allocate new stream slot during CUDA Graph capture");
                        }
                        float* sb = nullptr;
                        SPARK_CUDA_CHECK(cudaMalloc(&sb, static_cast<size_t>(kSmallTokens) * 65 * kHcSplitK * sizeof(float)));
                        slots[i].stream = stream;
                        slots[i].small_buf = sb;
                        slots[i].used.store(true, std::memory_order_release);
                        slot = &slots[i];
                        break;
                    }
                }
            }
            if (!slot) {
                throw std::runtime_error("HcScratch: exceeded maximum concurrent CUDA streams (" + std::to_string(kMaxSlots) + ")");
            }
        }
        if (n_tokens <= kSmallTokens) {
            return slot->small_buf;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (n_tokens <= slot->large_cap && slot->large_buf) {
            return slot->large_buf;
        }
        if (n_tokens > slot->large_cap || !slot->large_buf) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(stream, &cs);
            if (cs != cudaStreamCaptureStatusNone) {
                throw std::runtime_error("HcScratch: cannot grow large_buf during CUDA Graph capture");
            }
            if (slot->large_buf) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(slot->stream));
                cudaFree(slot->large_buf);
                slot->large_buf = nullptr;
                slot->large_cap = 0;
            }
            int new_cap = (n_tokens < 2048) ? 2048 : n_tokens;
            float* nb = nullptr;
            SPARK_CUDA_CHECK(cudaMalloc(&nb, static_cast<size_t>(new_cap) * 65 * kHcSplitK * sizeof(float)));
            slot->large_buf = nb;
            slot->large_cap = new_cap;
        }
        return slot->large_buf;
    }
    // Intentionally omit cudaFree in static destructor to avoid cudaErrorCudartUnloading UB at process exit.
};
static HcScratch g_hc_scratch;

__global__ void hc_pre_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ pre,
    __nv_bfloat16* __restrict__ out,
    int n_tokens,
    int dim,
    int hc_mult) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_tokens) * dim;
    if (tid >= total) return;
    size_t t = tid / static_cast<size_t>(dim);
    size_t d = tid % static_cast<size_t>(dim);

    float acc = 0.0f;
    for (int c = 0; c < hc_mult; ++c) {
        acc += pre[t * static_cast<size_t>(hc_mult) + c] *
               __bfloat162float(x[(t * static_cast<size_t>(hc_mult) + c) * static_cast<size_t>(dim) + d]);
    }
    out[tid] = __float2bfloat16(acc);
}

// Vectorized uint4 hc_post for hc_mult == 4 && (dim & 7) == 0 (16-byte aligned pointers).
// Reads sub[8] and res[0..3][8] ONCE per thread, zero integer division, optional pre_mix copy, safe if out == res.
__global__ void hc_post_vec4_kernel(
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ pre_mix_dst,
    const float* __restrict__ pre_mix_src,
    int n_tokens,
    int dim8) {
    const int t = blockIdx.y;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    if (pre_mix_dst && pre_mix_src && blockIdx.x == 0 && threadIdx.x < 4) {
        pre_mix_dst[t * 4 + threadIdx.x] = pre_mix_src[t * 4 + threadIdx.x];
    }
    if (d8 >= dim8) return;

    const size_t stride = static_cast<size_t>(dim8);
    const uint4* sub8 = reinterpret_cast<const uint4*>(sub) + static_cast<size_t>(t) * stride;
    const uint4* res8 = reinterpret_cast<const uint4*>(res) + static_cast<size_t>(t) * 4u * stride;
    uint4* out8 = reinterpret_cast<uint4*>(out) + static_cast<size_t>(t) * 4u * stride;

    uint4 sv_u = __ldg(sub8 + d8);
    uint4 rv0_u = __ldg(res8 + 0u * stride + d8);
    uint4 rv1_u = __ldg(res8 + 1u * stride + d8);
    uint4 rv2_u = __ldg(res8 + 2u * stride + d8);
    uint4 rv3_u = __ldg(res8 + 3u * stride + d8);

    const float* pt = post + t * 4;
    const float* ct = comb + t * 16;
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    const float c00 = ct[0],  c01 = ct[1],  c02 = ct[2],  c03 = ct[3];
    const float c10 = ct[4],  c11 = ct[5],  c12 = ct[6],  c13 = ct[7];
    const float c20 = ct[8],  c21 = ct[9],  c22 = ct[10], c23 = ct[11];
    const float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];

    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv_u);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&rv0_u);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&rv1_u);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&rv2_u);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&rv3_u);

    uint4 o0_u, o1_u, o2_u, o3_u;
    __nv_bfloat162* o02 = reinterpret_cast<__nv_bfloat162*>(&o0_u);
    __nv_bfloat162* o12 = reinterpret_cast<__nv_bfloat162*>(&o1_u);
    __nv_bfloat162* o22 = reinterpret_cast<__nv_bfloat162*>(&o2_u);
    __nv_bfloat162* o32 = reinterpret_cast<__nv_bfloat162*>(&o3_u);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 sf = __bfloat1622float2(s2[j]);
        float2 f0 = __bfloat1622float2(r02[j]);
        float2 f1 = __bfloat1622float2(r12[j]);
        float2 f2 = __bfloat1622float2(r22[j]);
        float2 f3 = __bfloat1622float2(r32[j]);
        o02[j] = __float22bfloat162_rn(make_float2(
            fmaf(c30, f3.x, fmaf(c20, f2.x, fmaf(c10, f1.x, fmaf(c00, f0.x, p0 * sf.x)))),
            fmaf(c30, f3.y, fmaf(c20, f2.y, fmaf(c10, f1.y, fmaf(c00, f0.y, p0 * sf.y))))));
        o12[j] = __float22bfloat162_rn(make_float2(
            fmaf(c31, f3.x, fmaf(c21, f2.x, fmaf(c11, f1.x, fmaf(c01, f0.x, p1 * sf.x)))),
            fmaf(c31, f3.y, fmaf(c21, f2.y, fmaf(c11, f1.y, fmaf(c01, f0.y, p1 * sf.y))))));
        o22[j] = __float22bfloat162_rn(make_float2(
            fmaf(c32, f3.x, fmaf(c22, f2.x, fmaf(c12, f1.x, fmaf(c02, f0.x, p2 * sf.x)))),
            fmaf(c32, f3.y, fmaf(c22, f2.y, fmaf(c12, f1.y, fmaf(c02, f0.y, p2 * sf.y))))));
        o32[j] = __float22bfloat162_rn(make_float2(
            fmaf(c33, f3.x, fmaf(c23, f2.x, fmaf(c13, f1.x, fmaf(c03, f0.x, p3 * sf.x)))),
            fmaf(c33, f3.y, fmaf(c23, f2.y, fmaf(c13, f1.y, fmaf(c03, f0.y, p3 * sf.y))))));
    }

    out8[0u * stride + d8] = o0_u;
    out8[1u * stride + d8] = o1_u;
    out8[2u * stride + d8] = o2_u;
    out8[3u * stride + d8] = o3_u;
}


__global__ void hc_post_kernel(
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ out,
    int n_tokens,
    int dim,
    int hc_mult) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    if (tid >= total) return;

    size_t d = tid % static_cast<size_t>(dim);
    size_t tmp = tid / static_cast<size_t>(dim);
    size_t c = tmp % static_cast<size_t>(hc_mult);
    size_t t = tmp / static_cast<size_t>(hc_mult);

    // Matches: y[t, c, d] = post[t, c] * sub[t, d] + sum_k comb[t, k, c] * res[t, k, d]
    float acc = post[t * static_cast<size_t>(hc_mult) + c] * __bfloat162float(sub[t * static_cast<size_t>(dim) + d]);
    const float* ct = comb + t * static_cast<size_t>(hc_mult) * static_cast<size_t>(hc_mult);
    for (int k = 0; k < hc_mult; ++k) {
        acc += ct[static_cast<size_t>(k) * hc_mult + c] *
               __bfloat162float(res[(t * static_cast<size_t>(hc_mult) + k) * static_cast<size_t>(dim) + d]);
    }
    out[tid] = __float2bfloat16(acc);
}

}  // namespace

void launch_hc_mixes_sinkhorn(
    const __nv_bfloat16* x,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* pre_out,
    float* post_out,
    float* comb_out,
    int n_tokens,
    int dim,
    int hc_mult,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    cudaStream_t stream) {
    if (n_tokens <= 0 || dim <= 0 || hc_mult <= 0) return;
    int mix_hc = (2 + hc_mult) * hc_mult;
    if (mix_hc > 64) {
        throw std::invalid_argument("launch_hc_mixes_sinkhorn: hc_mult=" + std::to_string(hc_mult) + " exceeds max supported mix_hc=64");
    }
    float* raw_mix = g_hc_scratch.ensure(n_tokens, stream);
    if (n_tokens > 32 && hc_mult == 4 && (dim & 15) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(hc_fn)) & 15u) == 0u) {
        dim3 pgrid((n_tokens + 63) / 64, kHcSplitK);
        hc_mixes_proj_tc_kernel<<<pgrid, 128, 0, stream>>>(
            x, hc_fn, raw_mix, n_tokens, hc_mult * dim);
    } else if (n_tokens >= 2 && n_tokens <= 6) {
        hc_mixes_proj_batched_kernel<6><<<mix_hc * kHcSplitK, 128, 0, stream>>>(
            x, hc_fn, raw_mix, n_tokens, dim, hc_mult, mix_hc);
    } else if (n_tokens >= 7 && n_tokens <= 8) {
        hc_mixes_proj_batched_kernel<8><<<mix_hc * kHcSplitK, 128, 0, stream>>>(
            x, hc_fn, raw_mix, n_tokens, dim, hc_mult, mix_hc);
    } else if (n_tokens > 8) {
        dim3 pgrid(mix_hc * kHcSplitK, (n_tokens + 15) / 16);
        hc_mixes_proj_batched_kernel<16><<<pgrid, 128, 0, stream>>>(
            x, hc_fn, raw_mix, n_tokens, dim, hc_mult, mix_hc);
    } else {
        dim3 pgrid(mix_hc * kHcSplitK, n_tokens);
        hc_mixes_proj_kernel<<<pgrid, 128, 0, stream>>>(
            x, hc_fn, raw_mix, dim, hc_mult, mix_hc);
    }
    hc_sinkhorn_finalize_kernel<<<n_tokens, 32, 0, stream>>>(
        raw_mix, hc_scale, hc_base, pre_out, post_out, comb_out,
        dim, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
}

__global__ void hc_mean_capture_kernel(
    const __nv_bfloat16* __restrict__ h,
    __nv_bfloat16* __restrict__ out,
    int seqlen,
    int dim,
    int hc_mult,
    int n_targets,
    int target_idx) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seqlen * dim;
    if (tid >= total) return;
    int s = tid / dim;
    int d = tid % dim;
    float acc = 0.0f;
    for (int c = 0; c < hc_mult; ++c) {
        acc += __bfloat162float(h[(static_cast<size_t>(s) * hc_mult + c) * dim + d]);
    }
    out[(static_cast<size_t>(s) * n_targets + target_idx) * dim + d] = __float2bfloat16(acc / static_cast<float>(hc_mult));
}

void launch_hc_mean_capture(
    const __nv_bfloat16* h,
    __nv_bfloat16* out,
    int seqlen,
    int dim,
    int hc_mult,
    int n_targets,
    int target_idx,
    cudaStream_t stream) {
    int total = seqlen * dim;
    if (total <= 0) return;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    hc_mean_capture_kernel<<<blocks, threads, 0, stream>>>(h, out, seqlen, dim, hc_mult, n_targets, target_idx);
}

void launch_hc_pre(
    const __nv_bfloat16* x,
    const float* pre,
    __nv_bfloat16* out,
    int n_tokens,
    int dim,
    int hc_mult,
    cudaStream_t stream) {
    if (n_tokens <= 0 || dim <= 0 || hc_mult <= 0) return;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hc_pre_kernel<<<blocks, threads, 0, stream>>>(x, pre, out, n_tokens, dim, hc_mult);
}

void launch_hc_post(
    const __nv_bfloat16* sub,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    int n_tokens,
    int dim,
    int hc_mult,
    cudaStream_t stream) {
    if (n_tokens <= 0 || dim <= 0 || hc_mult <= 0) return;
    if (hc_mult == 4 && n_tokens <= 65535 && (dim & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(sub) | reinterpret_cast<uintptr_t>(res) |
          reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) {
        int dim8 = dim >> 3;
        dim3 grid((dim8 + 255) / 256, n_tokens);
        hc_post_vec4_kernel<<<grid, 256, 0, stream>>>(
            sub, res, post, comb, out, nullptr, nullptr, n_tokens, dim8);
        return;
    }
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hc_post_kernel<<<blocks, threads, 0, stream>>>(sub, res, post, comb, out, n_tokens, dim, hc_mult);
}

__global__ void hc_pre_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ out,
    int dim,
    int hc_mult,
    float eps) {
    __shared__ float smem[32];
    __shared__ float s_rstd;
    int t = blockIdx.x;
    const float* pt = pre + t * hc_mult;
    __nv_bfloat16* yr = out + static_cast<size_t>(t) * dim;

    float sum_sq = 0.0f;
    const uintptr_t w_ptr = w_f32 ? reinterpret_cast<uintptr_t>(w_f32) : reinterpret_cast<uintptr_t>(w_bf16);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(x) |
                              reinterpret_cast<uintptr_t>(yr) | w_ptr) & 15u) == 0u);
    if ((dim & 7) == 0 && hc_mult == 4 && aligned16) {
        int d8 = dim >> 3;
        float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
        const uint4* c0 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t * 4 + 0) * dim);
        const uint4* c1 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t * 4 + 1) * dim);
        const uint4* c2 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t * 4 + 2) * dim);
        const uint4* c3 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t * 4 + 3) * dim);
        uint4* y8 = reinterpret_cast<uint4*>(yr);
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            uint4 u0 = c0[i], u1 = c1[i], u2 = c2[i], u3 = c3[i];
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u2);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&u3);
            uint4 tmp;
            __nv_bfloat162* bt = reinterpret_cast<__nv_bfloat162*>(&tmp);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]);
                float2 f1 = __bfloat1622float2(b1[j]);
                float2 f2 = __bfloat1622float2(b2[j]);
                float2 f3 = __bfloat1622float2(b3[j]);
                float vx = p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x;
                float vy = p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y;
                // Match exact hc_pre BF16 rounding before RMSNorm
                __nv_bfloat162 q = __floats2bfloat162_rn(vx, vy);
                bt[j] = q;
                float2 qf = __bfloat1622float2(q);
                sum_sq = fmaf(qf.x, qf.x, sum_sq);
                sum_sq = fmaf(qf.y, qf.y, sum_sq);
            }
            y8[i] = tmp;
        }
        sum_sq = block_reduce_sum(sum_sq, smem);
        if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
        __syncthreads();
        float rstd = s_rstd;
        if (w_f32 == nullptr && w_bf16 != nullptr) {
            const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16);
            for (int i = threadIdx.x; i < d8; i += blockDim.x) {
                uint4 qv = y8[i];
                uint4 wv = __ldg(w8 + i);
                uint4 ov;
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 qf = __bfloat1622float2(q2[j]);
                    float2 wf = __bfloat1622float2(w2[j]);
                    o2[j] = __floats2bfloat162_rn((qf.x * rstd) * wf.x, (qf.y * rstd) * wf.y);
                }
                y8[i] = ov;
            }
        } else {
            const float4* wf4 = reinterpret_cast<const float4*>(w_f32);
            for (int i = threadIdx.x; i < d8; i += blockDim.x) {
                uint4 qv = y8[i];
                float4 wa = __ldg(wf4 + i * 2);
                float4 wb = __ldg(wf4 + i * 2 + 1);
                uint4 ov;
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                float2 q0 = __bfloat1622float2(q2[0]); o2[0] = __floats2bfloat162_rn((q0.x * rstd) * wa.x, (q0.y * rstd) * wa.y);
                float2 q1 = __bfloat1622float2(q2[1]); o2[1] = __floats2bfloat162_rn((q1.x * rstd) * wa.z, (q1.y * rstd) * wa.w);
                float2 q2f = __bfloat1622float2(q2[2]); o2[2] = __floats2bfloat162_rn((q2f.x * rstd) * wb.x, (q2f.y * rstd) * wb.y);
                float2 q3 = __bfloat1622float2(q2[3]); o2[3] = __floats2bfloat162_rn((q3.x * rstd) * wb.z, (q3.y * rstd) * wb.w);
                y8[i] = ov;
            }
        }
        return;
    }

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc_mult; ++c) acc += pt[c] * __bfloat162float(x[(static_cast<size_t>(t) * hc_mult + c) * dim + d]);
        __nv_bfloat16 q = __float2bfloat16(acc);
        yr[d] = q;
        float qf = __bfloat162float(q);
        sum_sq += qf * qf;
    }
    sum_sq = block_reduce_sum(sum_sq, smem);
    if (threadIdx.x == 0) s_rstd = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float w = w_f32 ? w_f32[d] : __bfloat162float(w_bf16[d]);
        yr[d] = __float2bfloat16((__bfloat162float(yr[d]) * rstd) * w);
    }
}

void launch_hc_pre_rmsnorm(
    const __nv_bfloat16* x,
    const float* pre,
    const __nv_bfloat16* weight_bf16,
    const float* weight_f32,
    __nv_bfloat16* out,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    cudaStream_t stream) {
    if (n_tokens <= 0) return;
    hc_pre_rmsnorm_kernel<<<n_tokens, 256, 0, stream>>>(x, pre, weight_bf16, weight_f32, out, dim, hc_mult, eps);
}

__global__ void hc_post_f32_update_kernel(
    const float* __restrict__ sub_f32,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ pre_mix_dst,
    const float* __restrict__ pre_mix_src,
    int n_tokens,
    int dim,
    int hc_mult) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pre_mix_dst && pre_mix_src && tid < static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult)) {
        pre_mix_dst[tid] = pre_mix_src[tid];
    }
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    if (tid >= total) return;

    size_t d = tid % static_cast<size_t>(dim);
    size_t tmp = tid / static_cast<size_t>(dim);
    size_t c = tmp % static_cast<size_t>(hc_mult);
    size_t t = tmp / static_cast<size_t>(hc_mult);

    // Match BF16 rounding of sub_f32 before mixing (bit-exact with copy_f32_to_bf16 + hc_post!)
    float sv = __bfloat162float(__float2bfloat16(sub_f32[t * static_cast<size_t>(dim) + d]));
    float acc = post[t * static_cast<size_t>(hc_mult) + c] * sv;
    const float* ct = comb + t * static_cast<size_t>(hc_mult) * static_cast<size_t>(hc_mult);
    for (int k = 0; k < hc_mult; ++k) {
        acc += ct[static_cast<size_t>(k) * hc_mult + c] *
               __bfloat162float(res[(t * static_cast<size_t>(hc_mult) + k) * static_cast<size_t>(dim) + d]);
    }
    out[tid] = __float2bfloat16(acc);
}

__global__ void broadcast_hc_init_kernel(
    const __nv_bfloat16* __restrict__ emb,
    __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ pre_mix_out,
    int seqlen,
    int dim,
    int hc_mult) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pre_mix_out && tid < static_cast<size_t>(seqlen) * static_cast<size_t>(hc_mult)) {
        pre_mix_out[tid] = ((tid % static_cast<size_t>(hc_mult)) == 0) ? 1.0f : 0.0f;
    }
    size_t total = static_cast<size_t>(seqlen) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    if (tid >= total) return;
    size_t d = tid % static_cast<size_t>(dim);
    size_t s = tid / (static_cast<size_t>(hc_mult) * static_cast<size_t>(dim));
    h_out[tid] = emb[s * static_cast<size_t>(dim) + d];
}

void launch_broadcast_hc_init(
    const __nv_bfloat16* emb,
    __nv_bfloat16* h_out,
    float* pre_mix_out,
    int seqlen,
    int dim,
    int hc_mult,
    cudaStream_t stream) {
    if (seqlen <= 0 || dim <= 0 || hc_mult <= 0) return;
    size_t total = static_cast<size_t>(seqlen) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    broadcast_hc_init_kernel<<<blocks, threads, 0, stream>>>(emb, h_out, pre_mix_out, seqlen, dim, hc_mult);
}

__global__ void hc_post_bf16_update_kernel(
    const __nv_bfloat16* __restrict__ sub_bf16,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ pre_mix_dst,
    const float* __restrict__ pre_mix_src,
    int n_tokens,
    int dim,
    int hc_mult) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pre_mix_dst && pre_mix_src && tid < static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult)) {
        pre_mix_dst[tid] = pre_mix_src[tid];
    }
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    if (tid >= total) return;

    size_t d = tid % static_cast<size_t>(dim);
    size_t tmp = tid / static_cast<size_t>(dim);
    size_t c = tmp % static_cast<size_t>(hc_mult);
    size_t t = tmp / static_cast<size_t>(hc_mult);

    float sv = __bfloat162float(sub_bf16[t * static_cast<size_t>(dim) + d]);
    float acc = post[t * static_cast<size_t>(hc_mult) + c] * sv;
    const float* ct = comb + t * static_cast<size_t>(hc_mult) * static_cast<size_t>(hc_mult);
    for (int k = 0; k < hc_mult; ++k) {
        acc += ct[static_cast<size_t>(k) * hc_mult + c] *
               __bfloat162float(res[(t * static_cast<size_t>(hc_mult) + k) * static_cast<size_t>(dim) + d]);
    }
    out[tid] = __float2bfloat16(acc);
}

void launch_hc_post_bf16_update(
    const __nv_bfloat16* sub_bf16,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,
    const float* pre_mix_src,
    int n_tokens,
    int dim,
    int hc_mult,
    cudaStream_t stream) {
    if (n_tokens <= 0 || dim <= 0 || hc_mult <= 0) return;
    if (hc_mult == 4 && n_tokens <= 65535 && (dim & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(sub_bf16) | reinterpret_cast<uintptr_t>(res) |
          reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) {
        int dim8 = dim >> 3;
        dim3 grid((dim8 + 255) / 256, n_tokens);
        hc_post_vec4_kernel<<<grid, 256, 0, stream>>>(
            sub_bf16, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim8);
        return;
    }
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hc_post_bf16_update_kernel<<<blocks, threads, 0, stream>>>(
        sub_bf16, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim, hc_mult);
}

void launch_hc_post_f32_update(
    const float* sub_f32,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,
    const float* pre_mix_src,
    int n_tokens,
    int dim,
    int hc_mult,
    cudaStream_t stream) {
    if (n_tokens <= 0 || dim <= 0 || hc_mult <= 0) return;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hc_post_f32_update_kernel<<<blocks, threads, 0, stream>>>(
        sub_f32, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim, hc_mult);
}

}  // namespace kernels
}  // namespace spark
