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

static __device__ __forceinline__ __nv_bfloat16 eval_clamped_swiglu_bf16(
    float g_raw, float u_raw, float limit) {
    // Preserve intermediate BF16 rounding semantics of separated w1/w3 GEMM + clamped SwiGLU.
    float g = __bfloat162float(__float2bfloat16(g_raw));
    float u = __bfloat162float(__float2bfloat16(u_raw));
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    const float silu_g = g / (1.0f + expf(-g));
    return __float2bfloat16(silu_g * u);
}

// Native Blackwell sm_121a 3-stage cp.async fused Shared-Expert (w1 + w3 + ClampedSwiGLU) Tensor Core kernel
// operating on pre-quantized MXFP8 (x_fp8, x_sc): BM=64, BN=64, BK=64, 0 DRAM writes of sh_g/sh_u, 0 spills.
__global__ void __launch_bounds__(256, 2) mxfp8_hw_tc_fused_w13_swiglu_64x64x64_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3,
    const uint8_t* __restrict__ w3_scale,
    __nv_bfloat16* __restrict__ out_act,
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

    __shared__ __align__(16) uint8_t sA[ST][BM][BK];
    __shared__ __align__(16) uint8_t sB1[ST][BN][BK];
    __shared__ __align__(16) uint8_t sB3[ST][BN][BK];
    __shared__ uint8_t sSA[ST][BM][2];
    __shared__ uint8_t sSB1[ST][2][2];
    __shared__ uint8_t sSB3[ST][2][2];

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
    const int ac_swz = ac ^ ((ar & 3) << 4);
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
    if (num_k > 1) load_stage(1, 1);

    int cur = 0;
    for (int ki = 0; ki < num_k; ++ki) {
        const int nxt_load = (cur + 2 >= ST) ? (cur + 2 - ST) : (cur + 2);
        if (ki + 2 < num_k) load_stage(ki + 2, nxt_load);
        if (ki + 2 < num_k) qg_cp_async_wait<2>();
        else if (ki + 1 < num_k) qg_cp_async_wait<1>();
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
                const int r0 = wm + mi * 16 + grp;
                const int r1 = r0 + 8;
                const int swz0 = (r0 & 3) << 4;
                const int c0 = ko + t4 * 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][c0 ^ swz0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][c0 ^ swz0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][(c0 + 16) ^ swz0]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][(c0 + 16) ^ swz0]);
                const uint32_t sfa = static_cast<uint32_t>(sSA[cur][wm + mi * 16 + sf_row_off][ks]);

                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int n0 = wn + ni * 8 + grp;
                    const int swzb = (n0 & 3) << 4;
                    const uint32_t b1_0 = zero_b1 ? 0u : *reinterpret_cast<const uint32_t*>(&sB1[cur][n0][c0 ^ swzb]);
                    const uint32_t b1_1 = zero_b1 ? 0u : *reinterpret_cast<const uint32_t*>(&sB1[cur][n0][(c0 + 16) ^ swzb]);
                    const uint32_t b3_0 = zero_b3 ? 0u : *reinterpret_cast<const uint32_t*>(&sB3[cur][n0][c0 ^ swzb]);
                    const uint32_t b3_1 = zero_b3 ? 0u : *reinterpret_cast<const uint32_t*>(&sB3[cur][n0][(c0 + 16) ^ swzb]);
                    moe_mma_mxf8_m16n8k32(acc1[mi][ni][0], acc1[mi][ni][1], acc1[mi][ni][2], acc1[mi][ni][3],
                                          a0, a1, a2, a3, b1_0, b1_1, sfa, sfb1);
                    moe_mma_mxf8_m16n8k32(acc3[mi][ni][0], acc3[mi][ni][1], acc3[mi][ni][2], acc3[mi][ni][3],
                                          a0, a1, a2, a3, b3_0, b3_1, sfa, sfb3);
                }
            }
        }
        cur = (cur + 1 == ST) ? 0 : (cur + 1);
    }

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
    launch_pdl(mxfp8_hw_tc_fused_w13_swiglu_64x64x64_kernel, grid, dim3(256), 0, stream,
               x_fp8, x_sc,
               static_cast<const uint8_t*>(w1.data), static_cast<const uint8_t*>(w1.scale),
               static_cast<const uint8_t*>(w3.data), static_cast<const uint8_t*>(w3.scale),
               out_act, M, inter_dim, hidden_size, swiglu_limit);
    return true;
}

}  // namespace kernels
}  // namespace spark
