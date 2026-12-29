#include "gemm_internal.cuh"

#include <algorithm>

namespace spark {
namespace kernels {
namespace detail {

namespace {

// Mode: 0 = BF16, 1 = MXFP8_UE8M0, 2 = MXFP4_UE8M0
template <typename OutT, int W_MODE>
__global__ void tc_batched_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    int warp_id = threadIdx.x >> 5;  // 0..3
    int lane    = threadIdx.x & 31;  // 0..31
    int group   = lane >> 2;         // 0..7
    int tid4    = lane & 3;          // 0..3

    int m_base = blockIdx.y * 16;
    int n_base = blockIdx.x * 32 + warp_id * 8;

    __shared__ uint16_t s_a[16][32];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int k_blocks = K >> 5;
    const int w_row = n_base + group;
    const bool valid_n = (w_row < N);

    pdl_wait_producer();
    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int idx = threadIdx.x + e * 128;
            int rm = idx >> 5;
            int ck = idx & 31;
            int gm = m_base + rm;
            uint16_t v = 0;
            if (gm < M) {
                __nv_bfloat16 bf = x[static_cast<size_t>(gm) * K + (k0 + ck)];
                v = *reinterpret_cast<const uint16_t*>(&bf);
            }
            s_a[rm][ck] = v;
        }
        __syncthreads();

        float sc = 1.0f;
        if (valid_n) {
            if constexpr (W_MODE == 1) {
                sc = ue8m0_decode(__ldg(w_scale + static_cast<size_t>(w_row >> 5) * k_blocks + (k0 >> 5)));
            } else if constexpr (W_MODE == 2) {
                sc = ue8m0_decode(__ldg(w_scale + static_cast<size_t>(w_row) * k_blocks + (k0 >> 5)));
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ko = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[group][ko + tid4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[group + 8][ko + tid4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[group][ko + tid4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[group + 8][ko + tid4 * 2 + 8]);

            uint32_t b0 = 0, b1 = 0;
            if (valid_n) {
                int c0 = k0 + ko + tid4 * 2;
                int c1 = c0 + 8;
                if constexpr (W_MODE == 0) {
                    const uint16_t* wr16 = reinterpret_cast<const uint16_t*>(
                        static_cast<const __nv_bfloat16*>(w_data) + static_cast<size_t>(w_row) * K);
                    uint32_t b0_lo = __ldg(wr16 + c0);
                    uint32_t b0_hi = __ldg(wr16 + c0 + 1);
                    uint32_t b1_lo = __ldg(wr16 + c1);
                    uint32_t b1_hi = __ldg(wr16 + c1 + 1);
                    b0 = b0_lo | (b0_hi << 16);
                    b1 = b1_lo | (b1_hi << 16);
                } else if constexpr (W_MODE == 1) {
                    const uint8_t* wr = static_cast<const uint8_t*>(w_data) + static_cast<size_t>(w_row) * K;
                    auto ld_u16 = [](const uint8_t* p) -> uint16_t {
                        if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
                            return __ldg(reinterpret_cast<const uint16_t*>(p));
                        }
                        return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
                    };
                    float2 f0 = hw_e4m3x2_to_f32x2(ld_u16(wr + c0));
                    float2 f1 = hw_e4m3x2_to_f32x2(ld_u16(wr + c1));
                    b0 = pack_f32x2_to_bf16x2(f0.x * sc, f0.y * sc);
                    b1 = pack_f32x2_to_bf16x2(f1.x * sc, f1.y * sc);
                } else {
                    const uint8_t* wr = static_cast<const uint8_t*>(w_data) + static_cast<size_t>(w_row) * (K >> 1);
                    uint8_t pk0 = __ldg(wr + (c0 >> 1));
                    uint8_t pk1 = __ldg(wr + (c1 >> 1));
                    float2 w0 = hw_e2m1x2_to_f32x2(pk0);
                    float2 w1 = hw_e2m1x2_to_f32x2(pk1);
                    b0 = pack_f32x2_to_bf16x2(w0.x * sc, w0.y * sc);
                    b1 = pack_f32x2_to_bf16x2(w1.x * sc, w1.y * sc);
                }
            }
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    tc_store_out_elem(y, m_base + group,     n_base + tid4 * 2,     M, N, d0, accumulate);
    tc_store_out_elem(y, m_base + group,     n_base + tid4 * 2 + 1, M, N, d1, accumulate);
    tc_store_out_elem(y, m_base + group + 8, n_base + tid4 * 2,     M, N, d2, accumulate);
    tc_store_out_elem(y, m_base + group + 8, n_base + tid4 * 2 + 1, M, N, d3, accumulate);
    pdl_trigger_next();
}

// High-throughput double-buffered BF16 Tensor Core GEMM for M=9..16 batched decode / verify (BM=16, BN=64, BK=32).
template <typename OutT>
__global__ void bf16_tc_gemm_16x64x32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    constexpr int BM = 16, BN = 64, BK = 32;
    constexpr int STR = 40;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wn = wid * 8;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    __shared__ __align__(16) __nv_bfloat16 s_a[2][BM * STR];
    __shared__ __align__(16) __nv_bfloat16 s_b[2][BN * STR];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    auto issue_stage = [&](int stage, int k_off) {
        if (tid < 64) {
            int lr = tid >> 2;
            int k8 = (tid & 3) * 8;
            int gm = m0 + lr;
            __nv_bfloat16* dst = &s_a[stage][lr * STR + k8];
            if (gm < M) {
                qg_cp_async16(dst, x + static_cast<size_t>(gm) * K + k_off + k8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        {
            int lr = tid >> 2;
            int k8 = (tid & 3) * 8;
            int gn = n0 + lr;
            __nv_bfloat16* dst = &s_b[stage][lr * STR + k8];
            if (gn < N) {
                qg_cp_async16(dst, w + static_cast<size_t>(gn) * K + k_off + k8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        qg_cp_async_commit();
    };

    const int n_tiles = K / BK;
    if (n_tiles <= 0) return;
    pdl_wait_producer();
    issue_stage(0, 0);

    for (int kt = 0; kt < n_tiles; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < n_tiles) {
            issue_stage(cur ^ 1, (kt + 1) * BK);
            qg_cp_async_wait<1>();
        } else {
            qg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_sub = kk * 16;
            uint32_t a0, a1, a2, a3;
            const __nv_bfloat16* ap = &s_a[cur][(lane & 15) * STR + k_sub + ((lane >> 4) * 8)];
            uint32_t addr_a = static_cast<uint32_t>(__cvta_generic_to_shared(ap));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(addr_a));

            uint32_t b0, b1;
            const __nv_bfloat16* bp = &s_b[cur][(wn + (lane & 7)) * STR + k_sub + (((lane >> 3) & 1) * 8)];
            uint32_t addr_b = static_cast<uint32_t>(__cvta_generic_to_shared(bp));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(addr_b));

            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int r0 = m0 + grp;
    const int c0 = n0 + wn + t4 * 2;
    tc_store_out_elem(y, r0,     c0,     M, N, d0, accumulate);
    tc_store_out_elem(y, r0,     c0 + 1, M, N, d1, accumulate);
    tc_store_out_elem(y, r0 + 8, c0,     M, N, d2, accumulate);
    tc_store_out_elem(y, r0 + 8, c0 + 1, M, N, d3, accumulate);
    pdl_trigger_next();
}

// High-throughput double-buffered BF16 Tensor Core GEMM (BM=64, BN in {32, 64, 128}, BK=32, 256 threads = 8 warps).
template <typename OutT, int BN = 128>
__global__ void bf16_tc_gemm_64xNx32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    static_assert(BN == 32 || BN == 64 || BN == 128, "BN must be 32, 64, or 128");
    constexpr int BM = 64, BK = 32;
    constexpr int STR = 40;
    constexpr int RM = (BN == 128) ? 2 : 1;
    constexpr int RN = (BN == 32) ? 2 : 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm = (BN == 128) ? ((wid >> 2) * 32) : ((wid >> 1) * 16);
    const int wn = (BN == 128) ? ((wid & 3) * 32) : ((wid & 1) * (RN * 8));
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    __shared__ __align__(16) __nv_bfloat16 s_a[2][BM * STR];
    __shared__ __align__(16) __nv_bfloat16 s_b[2][BN * STR];

    float acc[RM][RN][4];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi)
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto issue_stage = [&](int stage, int k_off) {
        {
            int lr = tid >> 2;
            int k8 = (tid & 3) * 8;
            int gm = m0 + lr;
            __nv_bfloat16* dst = &s_a[stage][lr * STR + k8];
            if (gm < M) {
                qg_cp_async16(dst, x + static_cast<size_t>(gm) * K + k_off + k8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        for (int idx = tid; idx < BN * 4; idx += 256) {
            int lr = idx >> 2;
            int k8 = (idx & 3) * 8;
            int gn = n0 + lr;
            __nv_bfloat16* dst = &s_b[stage][lr * STR + k8];
            if (gn < N) {
                qg_cp_async16(dst, w + static_cast<size_t>(gn) * K + k_off + k8);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        qg_cp_async_commit();
    };

    const int n_tiles = K / BK;
    if (n_tiles <= 0) return;
    pdl_wait_producer();
    issue_stage(0, 0);

    for (int kt = 0; kt < n_tiles; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < n_tiles) {
            issue_stage(cur ^ 1, (kt + 1) * BK);
            qg_cp_async_wait<1>();
        } else {
            qg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k_sub = kk * 16;
            uint32_t a_frag[RM][4];
            #pragma unroll
            for (int mi = 0; mi < RM; ++mi) {
                const __nv_bfloat16* ap = &s_a[cur][(wm + mi * 16 + (lane & 15)) * STR + k_sub + ((lane >> 4) * 8)];
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ap));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frag[mi][0]), "=r"(a_frag[mi][1]), "=r"(a_frag[mi][2]), "=r"(a_frag[mi][3])
                             : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < RN; ++ni) {
                uint32_t b0, b1;
                const __nv_bfloat16* bp = &s_b[cur][(wn + ni * 8 + (lane & 7)) * STR + k_sub + (((lane >> 3) & 1) * 8)];
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bp));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr));
                #pragma unroll
                for (int mi = 0; mi < RM; ++mi) {
                    mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                      a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        int r0 = m0 + wm + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni) {
            int c0 = n0 + wn + ni * 8 + t4 * 2;
            tc_store_out_elem(y, r0, c0,     M, N, acc[mi][ni][0], accumulate);
            tc_store_out_elem(y, r0, c0 + 1, M, N, acc[mi][ni][1], accumulate);
            tc_store_out_elem(y, r1, c0,     M, N, acc[mi][ni][2], accumulate);
            tc_store_out_elem(y, r1, c0 + 1, M, N, acc[mi][ni][3], accumulate);
        }
    }
    pdl_trigger_next();
}

// Vectorized 128-bit MXFP4 (E2M1 packed [N, K/2] + UE8M0 scale [N, K/32]) GEMV for M < 4
template <typename OutT, int ROWS_PER_WARP>
__global__ void mxfp4_linear_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    int warp_id  = threadIdx.x >> 5;
    int lane     = threadIdx.x & 31;
    int row_base = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    int row_m    = blockIdx.y;
    if (row_base >= N || row_m >= M) return;

    const __nv_bfloat16* xm = x + static_cast<size_t>(row_m) * K;
    const int k_blocks = K >> 5;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_packed) & 15u) == 0u);

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    if (vec_aligned) {
        const uint4* xm8 = reinterpret_cast<const uint4*>(xm);
        for (int kb = lane; kb < k_blocks; kb += 32) {
            uint4 xv[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) xv[g] = xm8[kb * 4 + g];

            uint4 pk[ROWS_PER_WARP];
            float sc[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int rn = row_base + r;
                if (rn < N) {
                    pk[r] = __ldg(reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(rn) * (K >> 1)) + kb);
                    sc[r] = ue8m0_decode(__ldg(w_scale + static_cast<size_t>(rn) * k_blocks + kb));
                }
            }

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                if (row_base + r < N) {
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk[r]);
                    float blk_acc = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv[g]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint8_t byte_v = pb[g * 4 + j];
                            float2 xf = __bfloat1622float2(x2[j]);
                            float2 wf = hw_e2m1x2_to_f32x2(byte_v);
                            blk_acc = fmaf(xf.x, wf.x, blk_acc);
                            blk_acc = fmaf(xf.y, wf.y, blk_acc);
                        }
                    }
                    acc[r] = fmaf(blk_acc, sc[r], acc[r]);
                }
            }
        }
    } else {
        for (int kb = lane; kb < k_blocks; kb += 32) {
            const __nv_bfloat16* xb = xm + (kb << 5);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int rn = row_base + r;
                if (rn < N) {
                    const uint8_t* wb = w_packed + static_cast<size_t>(rn) * (K >> 1) + (kb << 4);
                    float sc = ue8m0_decode(__ldg(w_scale + static_cast<size_t>(rn) * k_blocks + kb));
                    float blk_acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        float2 wf = hw_e2m1x2_to_f32x2(__ldg(wb + i));
                        blk_acc = fmaf(__bfloat162float(xb[2 * i]), wf.x, blk_acc);
                        blk_acc = fmaf(__bfloat162float(xb[2 * i + 1]), wf.y, blk_acc);
                    }
                    acc[r] = fmaf(blk_acc, sc, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int rn = row_base + r;
        if (rn < N) {
            float v = warp_sum(acc[r]);
            if (lane == 0) {
                gemm_store_idx(y, static_cast<size_t>(row_m) * N + rn, v, accumulate);
            }
        }
    }
}

template <typename OutT>
void launch_tc_batched_gemm_impl(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                 OutT* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (mode == 0 && (K % 32 == 0) &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0)) {
        if (M >= 32 || (M > 16 && N >= 4096)) {
            constexpr int kMaxChunkM = 65535 * 64;
            for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
                int cm = std::min(M - m0, kMaxChunkM);
                const auto* xc = x + static_cast<size_t>(m0) * K;
                const auto* wc = static_cast<const __nv_bfloat16*>(w);
                auto* yc = y + static_cast<size_t>(m0) * N;
                if (N <= 32) {
                    launch_pdl(bf16_tc_gemm_64xNx32_kernel<OutT, 32>, dim3((N + 31) / 32, (cm + 63) / 64),
                               dim3(256), 0, stream, xc, wc, yc, cm, N, K, accumulate);
                } else if (N <= 64) {
                    launch_pdl(bf16_tc_gemm_64xNx32_kernel<OutT, 64>, dim3((N + 63) / 64, (cm + 63) / 64),
                               dim3(256), 0, stream, xc, wc, yc, cm, N, K, accumulate);
                } else {
                    launch_pdl(bf16_tc_gemm_64xNx32_kernel<OutT, 128>, dim3((N + 127) / 128, (cm + 63) / 64),
                               dim3(256), 0, stream, xc, wc, yc, cm, N, K, accumulate);
                }
            }
            return;
        }
        if (M >= 9) {
            dim3 grid((N + 63) / 64, (M + 15) / 16);
            launch_pdl(bf16_tc_gemm_16x64x32_kernel<OutT>, grid, dim3(256), 0, stream,
                       x, static_cast<const __nv_bfloat16*>(w), y, M, N, K, accumulate);
            return;
        }
    }
    constexpr int kMaxChunkM = 65535 * 16;
    for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
        int cm = std::min(M - m0, kMaxChunkM);
        dim3 grid((N + 31) / 32, (cm + 15) / 16);
        const __nv_bfloat16* x_chunk = x + static_cast<size_t>(m0) * K;
        OutT* y_chunk = y + static_cast<size_t>(m0) * N;
        if (mode == 0) {
            launch_pdl(tc_batched_gemm_kernel<OutT, 0>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        } else if (mode == 1) {
            launch_pdl(tc_batched_gemm_kernel<OutT, 1>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        } else {
            launch_pdl(tc_batched_gemm_kernel<OutT, 2>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        }
    }
}

// High-bandwidth 128-bit batched MXFP4 GEMV for M=2..8 decode/verify (reads packed weight ONCE across M tokens!).
template <typename OutT, int M_TILE, bool EXACT_M = false>
__global__ void __launch_bounds__(256, 2) mxfp4_batched_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 8 + warp_id;
    const int m_base  = blockIdx.y * M_TILE;
    if (row_n >= N || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);
    const int k_blocks = K >> 5;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_packed + static_cast<size_t>(row_n) * (K >> 1));
    const uint8_t* srow = w_scale + static_cast<size_t>(row_n) * k_blocks;
    const uint4* x_base = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base) * K);
    const size_t x_m_stride = static_cast<size_t>(K) >> 3;

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    pdl_wait_producer();
    if (lane < k_blocks) {
        uint4 pk = qg_ld_cs_u4(w_ptr + lane);
        uint8_t sc_b = __ldg(srow + lane);
        for (int kb = lane; kb < k_blocks; kb += 32) {
            const int nkb = kb + 32;
            uint4 pk_n = make_uint4(0u, 0u, 0u, 0u);
            uint8_t sc_n = 255u;
            if (nkb < k_blocks) {
                pk_n = qg_ld_cs_u4(w_ptr + nkb);
                sc_n = __ldg(srow + nkb);
            }
            const float sc = ue8m0_decode(sc_b);
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
            float b_acc[M_TILE];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) b_acc[m] = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float2 wf0 = hw_e2m1x2_to_f32x2(pb[g * 4 + 0]);
                const float2 wf1 = hw_e2m1x2_to_f32x2(pb[g * 4 + 1]);
                const float2 wf2 = hw_e2m1x2_to_f32x2(pb[g * 4 + 2]);
                const float2 wf3 = hw_e2m1x2_to_f32x2(pb[g * 4 + 3]);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (EXACT_M || m < m_cnt) {
                        const uint4 xv = __ldg(x_base + static_cast<size_t>(m) * x_m_stride + kb * 4 + g);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        const float2 xf0 = __bfloat1622float2(x2[0]);
                        const float2 xf1 = __bfloat1622float2(x2[1]);
                        const float2 xf2 = __bfloat1622float2(x2[2]);
                        const float2 xf3 = __bfloat1622float2(x2[3]);
                        float s = b_acc[m];
                        s = fmaf(xf0.x, wf0.x, s); s = fmaf(xf0.y, wf0.y, s);
                        s = fmaf(xf1.x, wf1.x, s); s = fmaf(xf1.y, wf1.y, s);
                        s = fmaf(xf2.x, wf2.x, s); s = fmaf(xf2.y, wf2.y, s);
                        s = fmaf(xf3.x, wf3.x, s); s = fmaf(xf3.y, wf3.y, s);
                        b_acc[m] = s;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) acc[m] = fmaf(b_acc[m], sc, acc[m]);
            pk = pk_n;
            sc_b = sc_n;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (EXACT_M || m < m_cnt) {
            const float v = warp_sum(acc[m]);
            if (lane == 0) gemm_store_idx(y, static_cast<size_t>(m_base + m) * N + row_n, v, accumulate);
        }
    }
    pdl_trigger_next();
}

template <typename OutT>
void launch_mxfp4_gemv_impl(const __nv_bfloat16* x, const uint8_t* w_packed, const uint8_t* w_scale,
                            OutT* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w_packed) & 15u) == 0u);
    if (aligned16 && M >= 2 && M <= 8 && (K % 32 == 0)) {
        auto run_b = [&](auto m_tag) {
            constexpr int MT = decltype(m_tag)::value;
            dim3 grid((N + 7) / 8, 1);
            launch_pdl(mxfp4_batched_gemv_kernel<OutT, MT, true>, grid, dim3(256), 0, stream,
                       x, w_packed, w_scale, y, M, N, K, accumulate);
        };
        if (M == 2) run_b(std::integral_constant<int, 2>{});
        else if (M == 3) run_b(std::integral_constant<int, 3>{});
        else if (M == 4) run_b(std::integral_constant<int, 4>{});
        else if (M == 5) run_b(std::integral_constant<int, 5>{});
        else if (M == 6) run_b(std::integral_constant<int, 6>{});
        else if (M == 7) run_b(std::integral_constant<int, 7>{});
        else run_b(std::integral_constant<int, 8>{});
        return;
    }
    for (int m0 = 0; m0 < M; m0 += 65535) {
        int cm = std::min(M - m0, 65535);
        const __nv_bfloat16* xc = x + static_cast<size_t>(m0) * K;
        OutT* yc = y + static_cast<size_t>(m0) * N;
        if (N >= 2048 && (N % 4 == 0)) {
            dim3 grid((N + 15) / 16, cm);
            mxfp4_linear_kernel<OutT, 4><<<grid, 128, 0, stream>>>(
                xc, w_packed, w_scale, yc, cm, N, K, accumulate);
        } else {
            dim3 grid((N + 3) / 4, cm);
            mxfp4_linear_kernel<OutT, 1><<<grid, 128, 0, stream>>>(
                xc, w_packed, w_scale, yc, cm, N, K, accumulate);
        }
        SPARK_KERNEL_CHECK();
    }
}

}  // namespace

void launch_tc_batched_gemm_bf16(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                 __nv_bfloat16* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream) {
    launch_tc_batched_gemm_impl<__nv_bfloat16>(x, w, ws, y, M, N, K, mode, accumulate, stream);
}

void launch_tc_batched_gemm_f32(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                float* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream) {
    launch_tc_batched_gemm_impl<float>(x, w, ws, y, M, N, K, mode, accumulate, stream);
}

void launch_mxfp4_gemv_bf16(const __nv_bfloat16* x, const uint8_t* w_packed, const uint8_t* w_scale,
                            __nv_bfloat16* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    launch_mxfp4_gemv_impl<__nv_bfloat16>(x, w_packed, w_scale, y, M, N, K, accumulate, stream);
}

void launch_mxfp4_gemv_f32(const __nv_bfloat16* x, const uint8_t* w_packed, const uint8_t* w_scale,
                           float* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    launch_mxfp4_gemv_impl<float>(x, w_packed, w_scale, y, M, N, K, accumulate, stream);
}

}  // namespace detail
}  // namespace kernels
}  // namespace spark
