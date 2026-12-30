#include "gemm_internal.cuh"
#include "moe_internal.cuh"

#include <algorithm>
#include <climits>

namespace spark {
namespace kernels {

namespace {

using namespace detail;

// Coalesced 1-pass BF16 -> MXFP8 (E4M3 + per-32 UE8M0) row quantization shared by Shared Experts & Routed MoE.
__global__ void shared_quant_bf16_to_mxfp8_row32_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    int M,
    int K) {
    const int64_t k_blocks = K >> 5;
    const int64_t total_blks = static_cast<int64_t>(M) * k_blocks;
    const int tid = threadIdx.x;
    const int64_t b_idx = static_cast<int64_t>(blockIdx.x) * 64 + (tid >> 2);
    const int c8 = tid & 3;
    if (b_idx >= total_blks) return;
    const int64_t m = b_idx / k_blocks;
    const int64_t kb = b_idx % k_blocks;
    const __nv_bfloat16* xrow = x + static_cast<size_t>(m) * K + (kb << 5);
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow) + c8);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f[4];
    float amax = 1e-12f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j] = __bfloat1622float2(x2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
    }
    const uint32_t mask4 = 0xFu << (tid & 28);
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
    const uint8_t su8 = moe_ue8m0_ceil(amax / 448.0f);
    const float sc_f = moe_ue8m0_decode(su8);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    const uint16_t q0 = moe_f32x2_to_e4m3x2(f[0].x * inv, f[0].y * inv);
    const uint16_t q1 = moe_f32x2_to_e4m3x2(f[1].x * inv, f[1].y * inv);
    const uint16_t q2 = moe_f32x2_to_e4m3x2(f[2].x * inv, f[2].y * inv);
    const uint16_t q3 = moe_f32x2_to_e4m3x2(f[3].x * inv, f[3].y * inv);
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * K + (kb << 5) + c8 * 8) =
        make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                   static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
    if (c8 == 0) out_sc[static_cast<size_t>(m) * k_blocks + kb] = su8;
}

static __device__ __forceinline__ float eval_clamped_swiglu_f32(
    float g_raw, float u_raw, float limit) {
    // Preserve intermediate BF16 rounding semantics of separated w1/w3 GEMM + clamped SwiGLU.
    float g = __bfloat162float(__float2bfloat16(g_raw));
    float u = __bfloat162float(__float2bfloat16(u_raw));
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    const float silu_g = g / (1.0f + expf(-g));
    return __bfloat162float(__float2bfloat16(silu_g * u));
}

static __device__ __forceinline__ __nv_bfloat16 eval_clamped_swiglu_bf16(
    float g_raw, float u_raw, float limit) {
    return __float2bfloat16(eval_clamped_swiglu_f32(g_raw, u_raw, limit));
}

// Native Blackwell sm_121a 3-stage cp.async fused Shared-Expert (w1 + w3 + ClampedSwiGLU) Tensor Core kernel
// operating on pre-quantized MXFP8 (x_fp8, x_sc): BM=64, BN=64, BK=64, 0 DRAM writes of sh_g/sh_u, 0 spills.
// When MXFP8_OUT=true, quantizes SwiGLU directly into MXFP8 (out_fp8, out_sc) via reused SMEM (skips BF16 roundtrip!).
template <bool MXFP8_OUT = false>
__global__ void __launch_bounds__(256, 2) mxfp8_hw_tc_fused_w13_swiglu_64x64x64_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3,
    const uint8_t* __restrict__ w3_scale,
    __nv_bfloat16* __restrict__ out_act,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    int M,
    int N,
    int K,
    float swiglu_limit) {
    constexpr int BM = 64, BN = 64, BK = 64, ST = 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm = (wid >> 2) * 32;  // 0 or 32
    const int wn = (wid & 3) * 16;   // 0, 16, 32, 48

    const int mb = static_cast<int>(blockIdx.y) * BM;
    const int nb = static_cast<int>(blockIdx.x) * BN;
    const int k_blocks = K >> 5;
    const int num_k = K >> 6;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;

    union __align__(16) SharedW13Smem {
        struct {
            __align__(16) uint8_t sA[ST][BM][BK];
            __align__(16) uint8_t sB1[ST][BN][BK];
            __align__(16) uint8_t sB3[ST][BN][BK];
            uint8_t sSA[ST][BM][2];
            uint8_t sSB1[ST][2][2];
            uint8_t sSB3[ST][2][2];
        } main;
        float s_out[BM][BN + 4];
    };
    __shared__ SharedW13Smem smem;
    auto& sA = smem.main.sA;
    auto& sB1 = smem.main.sB1;
    auto& sB3 = smem.main.sB3;
    auto& sSA = smem.main.sSA;
    auto& sSB1 = smem.main.sSB1;
    auto& sSB3 = smem.main.sSB3;

    float acc1[2][2][4];
    float acc3[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc1[mi][ni][0] = acc1[mi][ni][1] = acc1[mi][ni][2] = acc1[mi][ni][3] = 0.0f;
            acc3[mi][ni][0] = acc3[mi][ni][1] = acc3[mi][ni][2] = acc3[mi][ni][3] = 0.0f;
        }
    }

    const int ar = tid >> 2;      // 0..63
    const int ac = (tid & 3) * 16;
    const int ac_swz = ac ^ (((ar >> 1) & 3) << 4);
    const bool valid_a = (mb + ar < M);
    const bool valid_b = (nb + ar < N);

    auto load_stage = [&](int k_iter, int st) __attribute__((always_inline)) {
        const int k0 = k_iter << 6;
        const int kb0 = k_iter << 1;
        void* dst_a = &sA[st][ar][ac_swz];
        void* dst_b1 = &sB1[st][ar][ac_swz];
        void* dst_b3 = &sB3[st][ar][ac_swz];
        if (valid_a) {
            qg_cp_async16(dst_a, x_fp8 + static_cast<size_t>(mb + ar) * K + k0 + ac);
        } else {
            *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (valid_b) {
            qg_cp_async16(dst_b1, w1 + static_cast<size_t>(nb + ar) * K + k0 + ac);
            qg_cp_async16(dst_b3, w3 + static_cast<size_t>(nb + ar) * K + k0 + ac);
        } else {
            *reinterpret_cast<uint4*>(dst_b1) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_b3) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128) {
            const int r = tid >> 1, ks = tid & 1;
            sSA[st][r][ks] = (mb + r < M)
                ? __ldg(x_sc + static_cast<size_t>(mb + r) * k_blocks + kb0 + ks)
                : 127u;
        }
        if (tid < 4) {
            const int sb_idx = tid >> 1, ks = tid & 1;
            const int sb_r = (nb >> 5) + sb_idx;
            const bool sb_ok = (sb_r * 32 < N);
            sSB1[st][sb_idx][ks] = sb_ok ? __ldg(w1_scale + static_cast<size_t>(sb_r) * k_blocks + kb0 + ks) : 255u;
            sSB3[st][sb_idx][ks] = sb_ok ? __ldg(w3_scale + static_cast<size_t>(sb_r) * k_blocks + kb0 + ks) : 255u;
        }
        qg_cp_async_commit();
    };

    pdl_wait_producer();
    if (num_k > 0) load_stage(0, 0);

    int cur = 0;
    for (int ki = 0; ki < num_k; ++ki) {
        const int nxt_load = (cur + 1 == ST) ? 0 : (cur + 1);
        if (ki + 1 < num_k) { load_stage(ki + 1, nxt_load); qg_cp_async_wait<1>(); }
        else qg_cp_async_wait<0>();
        __syncthreads();

        const int sb_slot = (wn >> 5);  // 0 for wn in {0,16}, 1 for wn in {32,48}
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 32;
            const uint32_t raw_sfb1 = static_cast<uint32_t>(sSB1[cur][sb_slot][ks]);
            const uint32_t raw_sfb3 = static_cast<uint32_t>(sSB3[cur][sb_slot][ks]);
            const bool zero_b1 = (raw_sfb1 == 255u);
            const bool zero_b3 = (raw_sfb3 == 255u);
            const uint32_t sfb1 = zero_b1 ? 127u : raw_sfb1;
            const uint32_t sfb3 = zero_b3 ? 127u : raw_sfb3;

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a0, a1, a2, a3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const int r_a = wm + mi * 16 + (lane & 15);
                const int c_a = (ko + (lane >> 4) * 16) ^ (((r_a >> 1) & 3) << 4);
                moe_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][r_a][c_a]);
#else
                const int r0 = wm + mi * 16 + grp;
                const int r1 = r0 + 8;
                const int swz0 = ((r0 >> 1) & 3) << 4;
                const int swz1 = ((r1 >> 1) & 3) << 4;
                const int c0 = ko + t4 * 4;
                a0 = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][c0 ^ swz0]);
                a1 = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][c0 ^ swz1]);
                a2 = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][(c0 + 16) ^ swz0]);
                a3 = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][(c0 + 16) ^ swz1]);
#endif
                const uint32_t sfa = static_cast<uint32_t>(sSA[cur][wm + mi * 16 + sf_row_off][ks]);

                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    uint32_t b1_0 = 0u, b1_1 = 0u, b3_0 = 0u, b3_1 = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    const int r_b = wn + ni * 8 + (lane & 7);
                    const int c_b = (ko + ((lane >> 3) & 1) * 16) ^ (((r_b >> 1) & 3) << 4);
                    if (!zero_b1) moe_ldmatrix_x2(b1_0, b1_1, &sB1[cur][r_b][c_b]);
                    if (!zero_b3) moe_ldmatrix_x2(b3_0, b3_1, &sB3[cur][r_b][c_b]);
#else
                    const int n0 = wn + ni * 8 + grp;
                    const int swzb = ((n0 >> 1) & 3) << 4;
                    const int c0 = ko + t4 * 4;
                    if (!zero_b1) {
                        b1_0 = *reinterpret_cast<const uint32_t*>(&sB1[cur][n0][c0 ^ swzb]);
                        b1_1 = *reinterpret_cast<const uint32_t*>(&sB1[cur][n0][(c0 + 16) ^ swzb]);
                    }
                    if (!zero_b3) {
                        b3_0 = *reinterpret_cast<const uint32_t*>(&sB3[cur][n0][c0 ^ swzb]);
                        b3_1 = *reinterpret_cast<const uint32_t*>(&sB3[cur][n0][(c0 + 16) ^ swzb]);
                    }
#endif
                    moe_mma_mxf8_m16n8k32(acc1[mi][ni][0], acc1[mi][ni][1], acc1[mi][ni][2], acc1[mi][ni][3],
                                          a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1);
                    moe_mma_mxf8_m16n8k32(acc3[mi][ni][0], acc3[mi][ni][1], acc3[mi][ni][2], acc3[mi][ni][3],
                                          a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3);
                }
            }
        }
        cur = (cur + 1 == ST) ? 0 : (cur + 1);
    }

    if constexpr (!MXFP8_OUT) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int gm0 = mb + wm + mi * 16 + grp;
            const int gm1 = gm0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int gn0 = nb + wn + ni * 8 + t4 * 2;
                if (gm0 < M && gn0 < N) {
                    out_act[static_cast<size_t>(gm0) * N + gn0] =
                        eval_clamped_swiglu_bf16(acc1[mi][ni][0], acc3[mi][ni][0], swiglu_limit);
                }
                if (gm0 < M && gn0 + 1 < N) {
                    out_act[static_cast<size_t>(gm0) * N + gn0 + 1] =
                        eval_clamped_swiglu_bf16(acc1[mi][ni][1], acc3[mi][ni][1], swiglu_limit);
                }
                if (gm1 < M && gn0 < N) {
                    out_act[static_cast<size_t>(gm1) * N + gn0] =
                        eval_clamped_swiglu_bf16(acc1[mi][ni][2], acc3[mi][ni][2], swiglu_limit);
                }
                if (gm1 < M && gn0 + 1 < N) {
                    out_act[static_cast<size_t>(gm1) * N + gn0 + 1] =
                        eval_clamped_swiglu_bf16(acc1[mi][ni][3], acc3[mi][ni][3], swiglu_limit);
                }
            }
        }
    } else {
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lm0 = wm + mi * 16 + grp;
            const int lm1 = lm0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int ln0 = wn + ni * 8 + t4 * 2;
                smem.s_out[lm0][ln0]     = eval_clamped_swiglu_f32(acc1[mi][ni][0], acc3[mi][ni][0], swiglu_limit);
                smem.s_out[lm0][ln0 + 1] = eval_clamped_swiglu_f32(acc1[mi][ni][1], acc3[mi][ni][1], swiglu_limit);
                smem.s_out[lm1][ln0]     = eval_clamped_swiglu_f32(acc1[mi][ni][2], acc3[mi][ni][2], swiglu_limit);
                smem.s_out[lm1][ln0 + 1] = eval_clamped_swiglu_f32(acc1[mi][ni][3], acc3[mi][ni][3], swiglu_limit);
            }
        }
        __syncthreads();
        const int n_blocks = N >> 5;
        const int q_r = tid >> 3;         // 0..31
        const int q_blk = (tid >> 2) & 1; // 0..1
        const int q_c8 = (tid & 3) * 8;   // 0,8,16,24
        const uint32_t mask4 = 0xFu << (tid & 28);
        #pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
            const int lr = rp * 32 + q_r;
            const int gm = mb + lr;
            const int gn_blk0 = nb + q_blk * 32;
            if (gm < M && gn_blk0 < N) {
                const float* sp = &smem.s_out[lr][q_blk * 32 + q_c8];
                float amax = 1e-12f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(sp[j]));
                amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
                const uint8_t su8 = moe_ue8m0_ceil(amax / 448.0f);
                const float sc_f = moe_ue8m0_decode(su8);
                const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                const uint16_t q0 = moe_f32x2_to_e4m3x2(sp[0] * inv, sp[1] * inv);
                const uint16_t q1 = moe_f32x2_to_e4m3x2(sp[2] * inv, sp[3] * inv);
                const uint16_t q2 = moe_f32x2_to_e4m3x2(sp[4] * inv, sp[5] * inv);
                const uint16_t q3 = moe_f32x2_to_e4m3x2(sp[6] * inv, sp[7] * inv);
                *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(gm) * N + gn_blk0 + q_c8) =
                    make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                               static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
                if (q_c8 == 0) out_sc[static_cast<size_t>(gm) * n_blocks + (gn_blk0 >> 5)] = su8;
            }
        }
    }
    pdl_trigger_next();
}

}  // namespace

void launch_quant_bf16_to_mxfp8_row32(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    if ((K % 32) != 0 || ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u)) {
        throw std::invalid_argument("launch_quant_bf16_to_mxfp8_row32 requires 16B-aligned x and K % 32 == 0");
    }
    const int64_t qblks64 = ((static_cast<int64_t>(M) * (K >> 5)) + 63) / 64;
    if (qblks64 <= 0 || qblks64 > INT_MAX) {
        throw std::out_of_range("launch_quant_bf16_to_mxfp8_row32 grid size overflow");
    }
    shared_quant_bf16_to_mxfp8_row32_kernel<<<static_cast<int>(qblks64), 256, 0, stream>>>(
        x, out_fp8, out_sc, M, K);
    SPARK_KERNEL_CHECK();
}

bool launch_shared_w13_swiglu_mxfp8_prequant_tc(
    const uint8_t* x_fp8,
    const uint8_t* x_sc,
    const MappedTensor& w1,
    const MappedTensor& w3,
    __nv_bfloat16* out_act,
    int M,
    int inter_dim,
    int hidden_size,
    float swiglu_limit,
    cudaStream_t stream) {
    if (M <= 0 || inter_dim <= 0 || hidden_size <= 0) return false;
    if (!x_fp8 || !x_sc || !out_act ||
        w1.dtype != TensorDType::MXFP8_UE8M0 || w3.dtype != TensorDType::MXFP8_UE8M0 ||
        (hidden_size % 64) != 0 || ((M + 63) / 64 > 65535)) {
        return false;
    }
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_fp8) |
                             reinterpret_cast<uintptr_t>(w1.data) |
                             reinterpret_cast<uintptr_t>(w3.data)) & 15u) == 0u;
    if (!aligned16) return false;

    dim3 grid((inter_dim + 63) / 64, (M + 63) / 64);
    launch_pdl(mxfp8_hw_tc_fused_w13_swiglu_64x64x64_kernel<false>, grid, dim3(256), 0, stream,
               x_fp8, x_sc,
               static_cast<const uint8_t*>(w1.data), static_cast<const uint8_t*>(w1.scale),
               static_cast<const uint8_t*>(w3.data), static_cast<const uint8_t*>(w3.scale),
               out_act, nullptr, nullptr, M, inter_dim, hidden_size, swiglu_limit);
    return true;
}

bool launch_shared_w13_swiglu_mxfp8_out_tc(
    const uint8_t* x_fp8,
    const uint8_t* x_sc,
    const MappedTensor& w1,
    const MappedTensor& w3,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    int M,
    int inter_dim,
    int hidden_size,
    float swiglu_limit,
    cudaStream_t stream) {
    if (!x_fp8 || !x_sc || !out_fp8 || !out_sc) return false;
    if (M < 16 || inter_dim < 64 || (inter_dim % 32) != 0 || (hidden_size % 64) != 0 || ((M + 63) / 64 > 65535)) {
        return false;
    }
    if (w1.dtype != TensorDType::MXFP8_UE8M0 || w3.dtype != TensorDType::MXFP8_UE8M0) return false;
    if (((reinterpret_cast<uintptr_t>(x_fp8) | reinterpret_cast<uintptr_t>(out_fp8) |
          reinterpret_cast<uintptr_t>(w1.data) | reinterpret_cast<uintptr_t>(w3.data)) & 15u) != 0u) {
        return false;
    }
    dim3 grid((inter_dim + 63) / 64, (M + 63) / 64);
    launch_pdl(mxfp8_hw_tc_fused_w13_swiglu_64x64x64_kernel<true>, grid, dim3(256), 0, stream,
               x_fp8, x_sc,
               static_cast<const uint8_t*>(w1.data), static_cast<const uint8_t*>(w1.scale),
               static_cast<const uint8_t*>(w3.data), static_cast<const uint8_t*>(w3.scale),
               nullptr, out_fp8, out_sc, M, inter_dim, hidden_size, swiglu_limit);
    return true;
}

namespace {

template <typename OutT, bool GROUPED = false>
__global__ void __launch_bounds__(256, 1) mxfp8_hw_tc_gemm_128x128x64_ldm_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    int G, int R,
    bool accumulate) {
    constexpr int BM = 128, BN = 128, ST = 3, STR = 80;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int wm = (wid >> 1) * 32;  // 0, 32, 64, 96
    const int wn = (wid & 1) * 64;   // 0, 64
    constexpr int GROUP_M = 8;
    const int num_pid_m = gridDim.y, num_pid_n = gridDim.x;
    const int pid = blockIdx.y * num_pid_n + blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;
    const int mb = pid_m * BM, nb = pid_n * BN;
    const int g_idx = GROUPED ? (nb / R) : 0;
    const int k_blocks = K >> 5, num_k = K >> 6;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;
    const size_t x_row_stride = GROUPED ? (static_cast<size_t>(G) * K) : static_cast<size_t>(K);
    const size_t x_g_off = GROUPED ? (static_cast<size_t>(g_idx) * K) : 0u;
    const size_t xsc_row_stride = GROUPED ? (static_cast<size_t>(G) * k_blocks) : static_cast<size_t>(k_blocks);
    const size_t xsc_g_off = GROUPED ? (static_cast<size_t>(g_idx) * k_blocks) : 0u;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    auto sA = reinterpret_cast<uint8_t (*)[BM][STR]>(dyn_smem);
    auto sB = reinterpret_cast<uint8_t (*)[BN][STR]>(dyn_smem + ST * BM * STR);
    auto sSA = reinterpret_cast<uint8_t (*)[BM][2]>(dyn_smem + ST * (BM + BN) * STR);
    auto sSB = reinterpret_cast<uint8_t (*)[4][2]>(dyn_smem + ST * (BM + BN) * STR + ST * BM * 2);

    float acc[2][8][4] = {};
    const int ar0 = tid >> 2, ac = (tid & 3) * 16;

    auto load_stage = [&](int k_iter, int st) __attribute__((always_inline)) {
        const int k0 = k_iter << 6, kb0 = k_iter << 1;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 64 + ar0;
            if (mb + r < M) qg_cp_async16(&sA[st][r][ac], x_fp8 + static_cast<size_t>(mb + r) * x_row_stride + x_g_off + k0 + ac);
            else *reinterpret_cast<uint4*>(&sA[st][r][ac]) = make_uint4(0u, 0u, 0u, 0u);
            if (nb + r < N) qg_cp_async16(&sB[st][r][ac], w + static_cast<size_t>(nb + r) * K + k0 + ac);
            else *reinterpret_cast<uint4*>(&sB[st][r][ac]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = tid >> 1, ks = tid & 1;
            sSA[st][r][ks] = (mb + r < M)
                ? __ldg(x_sc + static_cast<size_t>(mb + r) * xsc_row_stride + xsc_g_off + kb0 + ks)
                : 127u;
        }
        if (tid < 8) {
            const int sb_r = (nb >> 5) + (tid >> 1), ks = tid & 1;
            sSB[st][tid >> 1][ks] = (sb_r * 32 < N)
                ? __ldg(w_scale + static_cast<size_t>(sb_r) * k_blocks + kb0 + ks)
                : 255u;
        }
        qg_cp_async_commit();
    };

    pdl_wait_producer();
    if (num_k > 0) load_stage(0, 0);

    for (int ki = 0; ki < num_k; ++ki) {
        const int cur = ki % ST;
        if (ki + 1 < num_k) { load_stage(ki + 1, (ki + 1) % ST); qg_cp_async_wait<1>(); }
        else qg_cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 32;
            uint32_t a_frag[2][4], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                moe_ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                &sA[cur][wm + mi * 16 + (lane & 15)][ko + (lane >> 4) * 16]);
                sfa[mi] = sSA[cur][wm + mi * 16 + sf_row_off][ks];
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int n_tile = wn + ni * 8;
                const uint32_t raw_sfb = sSB[cur][n_tile >> 5][ks];
                const bool zero_b = (raw_sfb == 255u);
                const uint32_t sfb = zero_b ? 127u : raw_sfb;
                uint32_t b0 = 0u, b1 = 0u;
                if (!zero_b) {
                    moe_ldmatrix_x2(b0, b1, &sB[cur][n_tile + (lane & 7)][ko + ((lane >> 3) & 1) * 16]);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_mxf8_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                      a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1, sfa[mi], sfb);
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = mb + wm + mi * 16 + grp, gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int gn0 = nb + wn + ni * 8 + t4 * 2;
            tc_store_out_elem(y, gm0, gn0,     M, N, acc[mi][ni][0], accumulate);
            tc_store_out_elem(y, gm0, gn0 + 1, M, N, acc[mi][ni][1], accumulate);
            tc_store_out_elem(y, gm1, gn0,     M, N, acc[mi][ni][2], accumulate);
            tc_store_out_elem(y, gm1, gn0 + 1, M, N, acc[mi][ni][3], accumulate);
        }
    }
    pdl_trigger_next();
}

template <typename OutT, bool GROUPED>
static bool try_launch_mxfp8_128x128x64_impl(
    const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd, const uint8_t* ws,
    OutT* y, int M, int N, int K, int G, int R, bool accumulate, cudaStream_t stream) {
    if (M < 256 || N < 256 || (K % 64) != 0 || ((M + 127) / 128 > 65535)) return false;
    constexpr int kSmem128 = 3 * (128 + 128) * 80 + 3 * 128 * 2 + 3 * 4 * 2;
    static bool smem_ok = []() {
        cudaError_t err = cudaFuncSetAttribute(
            mxfp8_hw_tc_gemm_128x128x64_ldm_kernel<OutT, GROUPED>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem128);
        if (err != cudaSuccess) { cudaGetLastError(); return false; }
        return true;
    }();
    if (!smem_ok) return false;
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    launch_pdl(mxfp8_hw_tc_gemm_128x128x64_ldm_kernel<OutT, GROUPED>, grid, dim3(256), kSmem128, stream,
               act_fp8, act_sc, wd, ws, y, M, N, K, G, R, accumulate);
    return true;
}

}  // namespace

namespace detail {

bool try_launch_mxfp8_128x128x64_ldm_bf16(
    const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd, const uint8_t* ws,
    __nv_bfloat16* y, int M, int N, int K, int G, int R, bool grouped, bool accumulate, cudaStream_t stream) {
    if (grouped) {
        return try_launch_mxfp8_128x128x64_impl<__nv_bfloat16, true>(
            act_fp8, act_sc, wd, ws, y, M, N, K, G, R, accumulate, stream);
    }
    return try_launch_mxfp8_128x128x64_impl<__nv_bfloat16, false>(
        act_fp8, act_sc, wd, ws, y, M, N, K, G, R, accumulate, stream);
}

bool try_launch_mxfp8_128x128x64_ldm_f32(
    const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd, const uint8_t* ws,
    float* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    return try_launch_mxfp8_128x128x64_impl<float, false>(
        act_fp8, act_sc, wd, ws, y, M, N, K, 1, N, accumulate, stream);
}

}  // namespace detail

}  // namespace kernels
}  // namespace spark
