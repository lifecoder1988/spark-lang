#include "mhc_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

// Multi-token Deterministic Split-K batched mHC projection (tiled along blockIdx.y for arbitrary n_tokens!).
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
    const int ksplit = blockIdx.x / mix_hc;
    const int hc_dim = hc_mult * dim;
    const float* fn_row = hc_fn + static_cast<size_t>(m) * hc_dim;

    for (int by = blockIdx.y; by * MAX_T < n_tokens; by += gridDim.y) {
        const int t_base = by * MAX_T;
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
                float s = hc_block_reduce_sum(acc[lt], smem);
                if (threadIdx.x == 0) raw_mix_out[(static_cast<size_t>(t) * 65 + m) * kHcSplitK + ksplit] = s;
                if (m == 0) {
                    float q = hc_block_reduce_sum(sq[lt], smem);
                    if (threadIdx.x == 0) raw_mix_out[(static_cast<size_t>(t) * 65 + 64) * kHcSplitK + ksplit] = q;
                }
            }
        }
    }
}

// High-throughput 2-BF16 residual-split Tensor Core mHC projection (adaptive SPLIT_K eliminates 8x raw_mix traffic at large M!).
template <int SPLIT_K>
__global__ void hc_mixes_proj_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    float* __restrict__ raw_mix_out,
    int n_tokens,
    int hc_dim) {
    constexpr int BM = 64;
    constexpr int BN = 24;
    constexpr int BK = 64;
    constexpr int STRIDE = BK + 8;

    alignas(16) __shared__ __nv_bfloat16 s_x[BM][STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_w_hi[BN][STRIDE];
    alignas(16) __shared__ __nv_bfloat16 s_w_lo[BN][STRIDE];

    const int t_base = blockIdx.x * BM;
    const int ksplit = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    const int n_k64 = hc_dim >> 6;
    const int chunk = (n_k64 + SPLIT_K - 1) / SPLIT_K;
    const int kb_beg = ksplit * chunk;
    const int kb_end = min(n_k64, kb_beg + chunk);

    float acc_hi[3][4];
    float acc_lo[3][4];
    #pragma unroll
    for (int ni = 0; ni < 3; ++ni) {
        acc_hi[ni][0] = 0.0f; acc_hi[ni][1] = 0.0f; acc_hi[ni][2] = 0.0f; acc_hi[ni][3] = 0.0f;
        acc_lo[ni][0] = 0.0f; acc_lo[ni][1] = 0.0f; acc_lo[ni][2] = 0.0f; acc_lo[ni][3] = 0.0f;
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

    pdl_wait_producer();
    for (int kb = kb_beg; kb < kb_end; ++kb) {
        const int k_off = kb << 6;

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

        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int idx = step * 128 + threadIdx.x;
            const int wn = idx >> 4;
            const int wk4 = (idx & 15) << 2;
            float4 fv = __ldg(reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(wn) * hc_dim + k_off + wk4));
            __nv_bfloat162 hi0 = __floats2bfloat162_rn(fv.x, fv.y);
            __nv_bfloat162 hi1 = __floats2bfloat162_rn(fv.z, fv.w);
            float2 hi0_f = __bfloat1622float2(hi0);
            float2 hi1_f = __bfloat1622float2(hi1);
            __nv_bfloat162 lo0 = __floats2bfloat162_rn(fv.x - hi0_f.x, fv.y - hi0_f.y);
            __nv_bfloat162 lo1 = __floats2bfloat162_rn(fv.z - hi1_f.x, fv.w - hi1_f.y);
            uint2 packed_hi, packed_lo;
            packed_hi.x = *reinterpret_cast<const uint32_t*>(&hi0);
            packed_hi.y = *reinterpret_cast<const uint32_t*>(&hi1);
            packed_lo.x = *reinterpret_cast<const uint32_t*>(&lo0);
            packed_lo.y = *reinterpret_cast<const uint32_t*>(&lo1);
            *reinterpret_cast<uint2*>(&s_w_hi[wn][wk4]) = packed_hi;
            *reinterpret_cast<uint2*>(&s_w_lo[wn][wk4]) = packed_lo;
        }
        __syncthreads();

        #pragma unroll
        for (int ki = 0; ki < 64; ki += 16) {
            uint32_t a0, a1, a2, a3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint32_t addr_a = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x[wid * 16 + (lane & 15)][ki + ((lane >> 4) * 8)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_a));
#else
            a0 = *reinterpret_cast<const uint32_t*>(&s_x[r0][ki + t4 * 2]);
            a1 = *reinterpret_cast<const uint32_t*>(&s_x[r1][ki + t4 * 2]);
            a2 = *reinterpret_cast<const uint32_t*>(&s_x[r0][ki + t4 * 2 + 8]);
            a3 = *reinterpret_cast<const uint32_t*>(&s_x[r1][ki + t4 * 2 + 8]);
#endif
            #pragma unroll
            for (int ni = 0; ni < 3; ++ni) {
                uint32_t bhi0, bhi1, blo0, blo1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const int w_ld_r = ni * 8 + (lane & 7);
                const int w_ld_c = ki + (((lane >> 3) & 1) * 8);
                uint32_t addr_hi = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_hi[w_ld_r][w_ld_c]));
                uint32_t addr_lo = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_lo[w_ld_r][w_ld_c]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(bhi0), "=r"(bhi1) : "r"(addr_hi));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(blo0), "=r"(blo1) : "r"(addr_lo));
#else
                const int wn = ni * 8 + grp;
                bhi0 = *reinterpret_cast<const uint32_t*>(&s_w_hi[wn][ki + t4 * 2]);
                bhi1 = *reinterpret_cast<const uint32_t*>(&s_w_hi[wn][ki + t4 * 2 + 8]);
                blo0 = *reinterpret_cast<const uint32_t*>(&s_w_lo[wn][ki + t4 * 2]);
                blo1 = *reinterpret_cast<const uint32_t*>(&s_w_lo[wn][ki + t4 * 2 + 8]);
#endif
                hc_mma_m16n8k16_bf16(acc_hi[ni][0], acc_hi[ni][1], acc_hi[ni][2], acc_hi[ni][3],
                                     a0, a1, a2, a3, bhi0, bhi1);
                hc_mma_m16n8k16_bf16(acc_lo[ni][0], acc_lo[ni][1], acc_lo[ni][2], acc_lo[ni][3],
                                     a0, a1, a2, a3, blo0, blo1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        sq[ri] += __shfl_xor_sync(0xffffffff, sq[ri], 1);
        sq[ri] += __shfl_xor_sync(0xffffffff, sq[ri], 2);
    }
    if (t4 == 0) {
        if (gt0 < n_tokens) raw_mix_out[(static_cast<size_t>(gt0) * 65 + 64) * SPLIT_K + ksplit] = sq[0];
        if (gt1 < n_tokens) raw_mix_out[(static_cast<size_t>(gt1) * 65 + 64) * SPLIT_K + ksplit] = sq[1];
    }

    if (gt0 < n_tokens) {
        float* dst = raw_mix_out + static_cast<size_t>(gt0) * 65 * SPLIT_K + ksplit;
        #pragma unroll
        for (int ni = 0; ni < 3; ++ni) {
            dst[(ni * 8 + t4 * 2 + 0) * SPLIT_K] = acc_hi[ni][0] + acc_lo[ni][0];
            dst[(ni * 8 + t4 * 2 + 1) * SPLIT_K] = acc_hi[ni][1] + acc_lo[ni][1];
        }
    }
    if (gt1 < n_tokens) {
        float* dst = raw_mix_out + static_cast<size_t>(gt1) * 65 * SPLIT_K + ksplit;
        #pragma unroll
        for (int ni = 0; ni < 3; ++ni) {
            dst[(ni * 8 + t4 * 2 + 0) * SPLIT_K] = acc_hi[ni][2] + acc_lo[ni][2];
            dst[(ni * 8 + t4 * 2 + 1) * SPLIT_K] = acc_hi[ni][3] + acc_lo[ni][3];
        }
    }
    pdl_trigger_next();
}

// Fused hc_post (BF16 or FP32 sublayer) + optional pre_mix copy + register-direct hc_pre + RMSNorm!
template <bool SUB_IS_F32>
__global__ void hc_post_fused_pre_rmsnorm_vec4_kernel(
    const void* __restrict__ sub_ptr,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ pre_mix_dst,
    const float* __restrict__ pre_mix_src,
    const float* __restrict__ norm_pre,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    __nv_bfloat16* __restrict__ x_norm_out,
    int dim,
    float eps) {
    __shared__ float smem[32];
    __shared__ float s_rstd;

    pdl_wait_producer();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int d8 = dim >> 3;
    const size_t stride = static_cast<size_t>(d8);

    const float* np = norm_pre + static_cast<size_t>(t) * 4;
    const float np0 = np[0], np1 = np[1], np2 = np[2], np3 = np[3];
    if (pre_mix_dst && pre_mix_src && tid < 4) {
        pre_mix_dst[static_cast<size_t>(t) * 4 + tid] = pre_mix_src[static_cast<size_t>(t) * 4 + tid];
    }

    const float* pt = post + static_cast<size_t>(t) * 4;
    const float* ct = comb + static_cast<size_t>(t) * 16;
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    const float c00 = ct[0],  c01 = ct[1],  c02 = ct[2],  c03 = ct[3];
    const float c10 = ct[4],  c11 = ct[5],  c12 = ct[6],  c13 = ct[7];
    const float c20 = ct[8],  c21 = ct[9],  c22 = ct[10], c23 = ct[11];
    const float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];

    const uint4* res8 = reinterpret_cast<const uint4*>(res) + static_cast<size_t>(t) * 4u * stride;
    uint4* out8 = reinterpret_cast<uint4*>(out) + static_cast<size_t>(t) * 4u * stride;
    uint4* yn8 = reinterpret_cast<uint4*>(x_norm_out) + static_cast<size_t>(t) * stride;

    uint4 q_reg[2];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int i = tid + step * 512;
        if (i < d8) {
            uint4 sv_u;
            if constexpr (SUB_IS_F32) {
                const float4* sf4 = reinterpret_cast<const float4*>(
                    static_cast<const float*>(sub_ptr) + static_cast<size_t>(t) * dim);
                float4 fa = __ldg(sf4 + i * 2);
                float4 fb = __ldg(sf4 + i * 2 + 1);
                __nv_bfloat162* sb2 = reinterpret_cast<__nv_bfloat162*>(&sv_u);
                sb2[0] = __floats2bfloat162_rn(fa.x, fa.y);
                sb2[1] = __floats2bfloat162_rn(fa.z, fa.w);
                sb2[2] = __floats2bfloat162_rn(fb.x, fb.y);
                sb2[3] = __floats2bfloat162_rn(fb.z, fb.w);
            } else {
                const uint4* sub8 = reinterpret_cast<const uint4*>(sub_ptr) + static_cast<size_t>(t) * stride;
                sv_u = __ldg(sub8 + i);
            }

            uint4 rv0_u = __ldg(res8 + 0u * stride + i);
            uint4 rv1_u = __ldg(res8 + 1u * stride + i);
            uint4 rv2_u = __ldg(res8 + 2u * stride + i);
            uint4 rv3_u = __ldg(res8 + 3u * stride + i);

            const __nv_bfloat162* s2  = reinterpret_cast<const __nv_bfloat162*>(&sv_u);
            const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&rv0_u);
            const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&rv1_u);
            const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&rv2_u);
            const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&rv3_u);

            uint4 o0_u, o1_u, o2_u, o3_u, q_u;
            __nv_bfloat162* o02 = reinterpret_cast<__nv_bfloat162*>(&o0_u);
            __nv_bfloat162* o12 = reinterpret_cast<__nv_bfloat162*>(&o1_u);
            __nv_bfloat162* o22 = reinterpret_cast<__nv_bfloat162*>(&o2_u);
            __nv_bfloat162* o32 = reinterpret_cast<__nv_bfloat162*>(&o3_u);
            __nv_bfloat162* qb2 = reinterpret_cast<__nv_bfloat162*>(&q_u);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sf = __bfloat1622float2(s2[j]);
                float2 f0 = __bfloat1622float2(r02[j]);
                float2 f1 = __bfloat1622float2(r12[j]);
                float2 f2 = __bfloat1622float2(r22[j]);
                float2 f3 = __bfloat1622float2(r32[j]);
                __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(
                    fmaf(c30, f3.x, fmaf(c20, f2.x, fmaf(c10, f1.x, fmaf(c00, f0.x, p0 * sf.x)))),
                    fmaf(c30, f3.y, fmaf(c20, f2.y, fmaf(c10, f1.y, fmaf(c00, f0.y, p0 * sf.y))))));
                __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(
                    fmaf(c31, f3.x, fmaf(c21, f2.x, fmaf(c11, f1.x, fmaf(c01, f0.x, p1 * sf.x)))),
                    fmaf(c31, f3.y, fmaf(c21, f2.y, fmaf(c11, f1.y, fmaf(c01, f0.y, p1 * sf.y))))));
                __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(
                    fmaf(c32, f3.x, fmaf(c22, f2.x, fmaf(c12, f1.x, fmaf(c02, f0.x, p2 * sf.x)))),
                    fmaf(c32, f3.y, fmaf(c22, f2.y, fmaf(c12, f1.y, fmaf(c02, f0.y, p2 * sf.y))))));
                __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(
                    fmaf(c33, f3.x, fmaf(c23, f2.x, fmaf(c13, f1.x, fmaf(c03, f0.x, p3 * sf.x)))),
                    fmaf(c33, f3.y, fmaf(c23, f2.y, fmaf(c13, f1.y, fmaf(c03, f0.y, p3 * sf.y))))));
                o02[j] = b0; o12[j] = b1; o22[j] = b2; o32[j] = b3;

                float2 of0 = __bfloat1622float2(b0);
                float2 of1 = __bfloat1622float2(b1);
                float2 of2 = __bfloat1622float2(b2);
                float2 of3 = __bfloat1622float2(b3);
                float vx = np0 * of0.x + np1 * of1.x + np2 * of2.x + np3 * of3.x;
                float vy = np0 * of0.y + np1 * of1.y + np2 * of2.y + np3 * of3.y;
                __nv_bfloat162 q = __floats2bfloat162_rn(vx, vy);
                qb2[j] = q;
                float2 qf = __bfloat1622float2(q);
                sum_sq = fmaf(qf.x, qf.x, sum_sq);
                sum_sq = fmaf(qf.y, qf.y, sum_sq);
            }

            out8[0u * stride + i] = o0_u;
            out8[1u * stride + i] = o1_u;
            out8[2u * stride + i] = o2_u;
            out8[3u * stride + i] = o3_u;
            q_reg[step] = q_u;
        }
    }

    sum_sq = hc_block_reduce_sum(sum_sq, smem);
    if (tid == 0) s_rstd = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    __syncthreads();
    hc_rmsnorm_apply_reg_vec8<2, 512>(q_reg, w_bf16, w_f32, yn8, tid, d8, s_rstd);
    pdl_trigger_next();
}

__global__ void hc_post_f32_vec4_kernel(
    const float* __restrict__ sub_f32,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ pre_mix_dst,
    const float* __restrict__ pre_mix_src,
    int n_tokens,
    int dim4,
    int hc_mult) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride4 = static_cast<size_t>(dim4);

    for (int t = blockIdx.y; t < n_tokens; t += gridDim.y) {
        if (pre_mix_dst && pre_mix_src && blockIdx.x == 0) {
            for (int c = threadIdx.x; c < hc_mult; c += blockDim.x) {
                pre_mix_dst[static_cast<size_t>(t) * hc_mult + c] =
                    pre_mix_src[static_cast<size_t>(t) * hc_mult + c];
            }
        }
        if (d4 >= dim4) continue;

        float4 sf4 = __ldg(reinterpret_cast<const float4*>(sub_f32) + static_cast<size_t>(t) * stride4 + d4);
        float2 s0 = __bfloat1622float2(__floats2bfloat162_rn(sf4.x, sf4.y));
        float2 s1 = __bfloat1622float2(__floats2bfloat162_rn(sf4.z, sf4.w));

        const uint2* res4 = reinterpret_cast<const uint2*>(res) + static_cast<size_t>(t) * hc_mult * stride4;
        uint2* out4 = reinterpret_cast<uint2*>(out) + static_cast<size_t>(t) * hc_mult * stride4;
        const float* pt = post + static_cast<size_t>(t) * hc_mult;
        const float* ct = comb + static_cast<size_t>(t) * hc_mult * hc_mult;

        if (hc_mult == 4) {
            uint2 rv0 = __ldg(res4 + 0u * stride4 + d4);
            uint2 rv1 = __ldg(res4 + 1u * stride4 + d4);
            uint2 rv2 = __ldg(res4 + 2u * stride4 + d4);
            uint2 rv3 = __ldg(res4 + 3u * stride4 + d4);
            const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
            const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv2);
            const __nv_bfloat162* r3 = reinterpret_cast<const __nv_bfloat162*>(&rv3);
            float2 f0a = __bfloat1622float2(r0[0]), f0b = __bfloat1622float2(r0[1]);
            float2 f1a = __bfloat1622float2(r1[0]), f1b = __bfloat1622float2(r1[1]);
            float2 f2a = __bfloat1622float2(r2[0]), f2b = __bfloat1622float2(r2[1]);
            float2 f3a = __bfloat1622float2(r3[0]), f3b = __bfloat1622float2(r3[1]);

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float pc = pt[c];
                float c0 = ct[0 * 4 + c], c1 = ct[1 * 4 + c], c2 = ct[2 * 4 + c], c3 = ct[3 * 4 + c];
                uint2 ov;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                o2[0] = __floats2bfloat162_rn(
                    fmaf(c3, f3a.x, fmaf(c2, f2a.x, fmaf(c1, f1a.x, fmaf(c0, f0a.x, pc * s0.x)))),
                    fmaf(c3, f3a.y, fmaf(c2, f2a.y, fmaf(c1, f1a.y, fmaf(c0, f0a.y, pc * s0.y)))));
                o2[1] = __floats2bfloat162_rn(
                    fmaf(c3, f3b.x, fmaf(c2, f2b.x, fmaf(c1, f1b.x, fmaf(c0, f0b.x, pc * s1.x)))),
                    fmaf(c3, f3b.y, fmaf(c2, f2b.y, fmaf(c1, f1b.y, fmaf(c0, f0b.y, pc * s1.y)))));
                out4[static_cast<size_t>(c) * stride4 + d4] = ov;
            }
        } else {
            float2 ra[8], rb[8];
            if (hc_mult <= 8) {
                for (int k = 0; k < hc_mult; ++k) {
                    uint2 rv = __ldg(res4 + static_cast<size_t>(k) * stride4 + d4);
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
                    ra[k] = __bfloat1622float2(r2[0]);
                    rb[k] = __bfloat1622float2(r2[1]);
                }
                for (int c = 0; c < hc_mult; ++c) {
                    float pc = pt[c];
                    float a0 = pc * s0.x, a1 = pc * s0.y, a2 = pc * s1.x, a3 = pc * s1.y;
                    for (int k = 0; k < hc_mult; ++k) {
                        float ck = ct[k * hc_mult + c];
                        a0 = fmaf(ck, ra[k].x, a0); a1 = fmaf(ck, ra[k].y, a1);
                        a2 = fmaf(ck, rb[k].x, a2); a3 = fmaf(ck, rb[k].y, a3);
                    }
                    uint2 ov;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                    o2[0] = __floats2bfloat162_rn(a0, a1);
                    o2[1] = __floats2bfloat162_rn(a2, a3);
                    out4[static_cast<size_t>(c) * stride4 + d4] = ov;
                }
            } else {
                for (int c = 0; c < hc_mult; ++c) {
                    float pc = pt[c];
                    float a0 = pc * s0.x, a1 = pc * s0.y, a2 = pc * s1.x, a3 = pc * s1.y;
                    for (int k = 0; k < hc_mult; ++k) {
                        uint2 rv = __ldg(res4 + static_cast<size_t>(k) * stride4 + d4);
                        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
                        float2 fa = __bfloat1622float2(r2[0]);
                        float2 fb = __bfloat1622float2(r2[1]);
                        float ck = ct[k * hc_mult + c];
                        a0 = fmaf(ck, fa.x, a0); a1 = fmaf(ck, fa.y, a1);
                        a2 = fmaf(ck, fb.x, a2); a3 = fmaf(ck, fb.y, a3);
                    }
                    uint2 ov;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                    o2[0] = __floats2bfloat162_rn(a0, a1);
                    o2[1] = __floats2bfloat162_rn(a2, a3);
                    out4[static_cast<size_t>(c) * stride4 + d4] = ov;
                }
            }
        }
    }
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

    float sv = __bfloat162float(__float2bfloat16(sub_f32[t * static_cast<size_t>(dim) + d]));
    float acc = post[t * static_cast<size_t>(hc_mult) + c] * sv;
    const float* ct = comb + t * static_cast<size_t>(hc_mult) * static_cast<size_t>(hc_mult);
    for (int k = 0; k < hc_mult; ++k) {
        acc += ct[static_cast<size_t>(k) * hc_mult + c] *
               __bfloat162float(res[(t * static_cast<size_t>(hc_mult) + k) * static_cast<size_t>(dim) + d]);
    }
    out[tid] = __float2bfloat16(acc);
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

}  // namespace

namespace detail {

int launch_hc_mixes_proj_multi(
    const __nv_bfloat16* x,
    const float* hc_fn,
    float* raw_mix,
    int n_tokens,
    int dim,
    int hc_mult,
    int mix_hc,
    bool aligned16,
    cudaStream_t stream) {
    if (n_tokens > 32 && hc_mult == 4 && (dim & 15) == 0 && aligned16) {
        const int gx = (n_tokens + 63) / 64;
        if (n_tokens >= 3072) {
            launch_pdl(hc_mixes_proj_tc_kernel<1>, dim3(gx, 1), dim3(128), 0, stream,
                x, hc_fn, raw_mix, n_tokens, hc_mult * dim);
            return 1;
        }
        if (n_tokens >= 1024) {
            launch_pdl(hc_mixes_proj_tc_kernel<2>, dim3(gx, 2), dim3(128), 0, stream,
                x, hc_fn, raw_mix, n_tokens, hc_mult * dim);
            return 2;
        }
        launch_pdl(hc_mixes_proj_tc_kernel<kHcSplitK>, dim3(gx, kHcSplitK), dim3(128), 0, stream,
            x, hc_fn, raw_mix, n_tokens, hc_mult * dim);
        return kHcSplitK;
    }
    if (n_tokens <= 6) {
        hc_mixes_proj_batched_kernel<6><<<mix_hc * kHcSplitK, 128, 0, stream>>>(
            x, hc_fn, raw_mix, n_tokens, dim, hc_mult, mix_hc);
    } else if (n_tokens <= 8) {
        hc_mixes_proj_batched_kernel<8><<<mix_hc * kHcSplitK, 128, 0, stream>>>(
            x, hc_fn, raw_mix, n_tokens, dim, hc_mult, mix_hc);
    } else {
        dim3 pgrid(mix_hc * kHcSplitK, std::min((n_tokens + 15) / 16, 65535));
        hc_mixes_proj_batched_kernel<16><<<pgrid, 128, 0, stream>>>(
            x, hc_fn, raw_mix, n_tokens, dim, hc_mult, mix_hc);
    }
    SPARK_KERNEL_CHECK();
    return kHcSplitK;
}

}  // namespace detail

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
    if (hc_mult == 4 && (dim & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(sub_bf16) | reinterpret_cast<uintptr_t>(res) |
          reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) {
        detail::launch_hc_post_vec4_impl(sub_bf16, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim >> 3, stream);
        return;
    }
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hc_post_bf16_update_kernel<<<blocks, threads, 0, stream>>>(
        sub_bf16, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim, hc_mult);
    SPARK_KERNEL_CHECK();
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
    if ((dim & 3) == 0 && hc_mult <= 8 &&
        ((reinterpret_cast<uintptr_t>(sub_f32) & 15u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(out)) & 7u) == 0u)) {
        int dim4 = dim >> 2;
        dim3 grid((dim4 + 255) / 256, std::min(n_tokens, 65535));
        hc_post_f32_vec4_kernel<<<grid, 256, 0, stream>>>(
            sub_f32, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim4, hc_mult);
        SPARK_KERNEL_CHECK();
        return;
    }
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(hc_mult) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    hc_post_f32_update_kernel<<<blocks, threads, 0, stream>>>(
        sub_f32, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim, hc_mult);
    SPARK_KERNEL_CHECK();
}

void launch_hc_post_bf16_pre_rmsnorm(
    const __nv_bfloat16* sub_bf16,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,
    const float* pre_mix_src,
    const float* norm_pre,
    const __nv_bfloat16* norm_w_bf16,
    const float* norm_w_f32,
    __nv_bfloat16* x_norm_out,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    cudaStream_t stream) {
    if (n_tokens <= 0 || dim <= 0 || hc_mult <= 0) return;
    if (!norm_w_bf16 && !norm_w_f32) {
        throw std::invalid_argument("launch_hc_post_bf16_pre_rmsnorm: both norm_w_bf16 and norm_w_f32 are null");
    }
    const uintptr_t w_ptr = norm_w_f32 ? reinterpret_cast<uintptr_t>(norm_w_f32) : reinterpret_cast<uintptr_t>(norm_w_bf16);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(sub_bf16) |
                              reinterpret_cast<uintptr_t>(res) |
                              reinterpret_cast<uintptr_t>(out) |
                              reinterpret_cast<uintptr_t>(x_norm_out) | w_ptr) & 15u) == 0u);
    if (hc_mult == 4 && (dim & 7) == 0 && dim <= 8192 && aligned16) {
        launch_pdl(hc_post_fused_pre_rmsnorm_vec4_kernel<false>, dim3(n_tokens), dim3(512), 0, stream,
            static_cast<const void*>(sub_bf16), res, post, comb, out, pre_mix_dst, pre_mix_src,
            norm_pre, norm_w_bf16, norm_w_f32, x_norm_out, dim, eps);
        return;
    }
    launch_hc_post_bf16_update(sub_bf16, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim, hc_mult, stream);
    launch_hc_pre_rmsnorm(out, norm_pre, norm_w_bf16, norm_w_f32, x_norm_out, n_tokens, dim, hc_mult, eps, stream);
}

void launch_hc_post_f32_pre_rmsnorm(
    const float* sub_f32,
    const __nv_bfloat16* res,
    const float* post,
    const float* comb,
    __nv_bfloat16* out,
    float* pre_mix_dst,
    const float* pre_mix_src,
    const float* norm_pre,
    const __nv_bfloat16* norm_w_bf16,
    const float* norm_w_f32,
    __nv_bfloat16* x_norm_out,
    int n_tokens,
    int dim,
    int hc_mult,
    float eps,
    cudaStream_t stream) {
    if (n_tokens <= 0 || dim <= 0 || hc_mult <= 0) return;
    if (!norm_w_bf16 && !norm_w_f32) {
        throw std::invalid_argument("launch_hc_post_f32_pre_rmsnorm: both norm_w_bf16 and norm_w_f32 are null");
    }
    const uintptr_t w_ptr = norm_w_f32 ? reinterpret_cast<uintptr_t>(norm_w_f32) : reinterpret_cast<uintptr_t>(norm_w_bf16);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(sub_f32) |
                              reinterpret_cast<uintptr_t>(res) |
                              reinterpret_cast<uintptr_t>(out) |
                              reinterpret_cast<uintptr_t>(x_norm_out) | w_ptr) & 15u) == 0u);
    if (hc_mult == 4 && (dim & 7) == 0 && dim <= 8192 && aligned16) {
        launch_pdl(hc_post_fused_pre_rmsnorm_vec4_kernel<true>, dim3(n_tokens), dim3(512), 0, stream,
            static_cast<const void*>(sub_f32), res, post, comb, out, pre_mix_dst, pre_mix_src,
            norm_pre, norm_w_bf16, norm_w_f32, x_norm_out, dim, eps);
        return;
    }
    launch_hc_post_f32_update(sub_f32, res, post, comb, out, pre_mix_dst, pre_mix_src, n_tokens, dim, hc_mult, stream);
    launch_hc_pre_rmsnorm(out, norm_pre, norm_w_bf16, norm_w_f32, x_norm_out, n_tokens, dim, hc_mult, eps, stream);
}

}  // namespace kernels
}  // namespace spark
