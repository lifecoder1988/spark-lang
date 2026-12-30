#include "gemm_internal.cuh"
#include "moe_internal.cuh"

#include <algorithm>

namespace spark {
namespace kernels {
namespace detail {

namespace {

// Per-stream, CUDA-Graph-safe scratch for pre-quantized MXFP8 activations during large-M prefill.
struct Mxfp8ActScratch {
    static constexpr int kMaxStreams = 16;
    struct Slot {
        std::atomic<bool> used{false};
        cudaStream_t stream = nullptr;
        uint8_t* d_fp8 = nullptr;
        uint8_t* d_sc = nullptr;
        size_t cap_elems = 0;
    };
    Slot slots[kMaxStreams];
    std::mutex mu;

    bool acquire(size_t elems, cudaStream_t stream, uint8_t*& out_fp8, uint8_t*& out_sc) {
        std::lock_guard<std::mutex> lk(mu);
        Slot* slot = nullptr;
        for (int i = 0; i < kMaxStreams; ++i) {
            if (slots[i].used.load(std::memory_order_relaxed) && slots[i].stream == stream) {
                slot = &slots[i];
                break;
            }
        }
        if (slot && elems <= slot->cap_elems && slot->d_fp8) {
            out_fp8 = slot->d_fp8;
            out_sc = slot->d_sc;
            return true;
        }
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            return false;
        }
        if (!slot) {
            for (int i = 0; i < kMaxStreams; ++i) {
                if (!slots[i].used.load(std::memory_order_relaxed)) {
                    size_t alloc_elems = std::max<size_t>(elems, static_cast<size_t>(2048) * 5120u);
                    uint8_t* fp8 = nullptr;
                    uint8_t* sc = nullptr;
                    SPARK_CUDA_CHECK(cudaMalloc(&fp8, alloc_elems));
                    cudaError_t err2 = cudaMalloc(&sc, (alloc_elems + 31) / 32);
                    if (err2 != cudaSuccess) {
                        cudaFree(fp8);
                        SPARK_CUDA_CHECK(err2);
                    }
                    slots[i].stream = stream;
                    slots[i].d_fp8 = fp8;
                    slots[i].d_sc = sc;
                    slots[i].cap_elems = alloc_elems;
                    slots[i].used.store(true, std::memory_order_release);
                    out_fp8 = fp8;
                    out_sc = sc;
                    return true;
                }
            }
            return false;
        }
        if (elems > slot->cap_elems || !slot->d_fp8) {
            if (slot->d_fp8 || slot->d_sc) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (slot->d_fp8) { cudaFree(slot->d_fp8); slot->d_fp8 = nullptr; }
                if (slot->d_sc) { cudaFree(slot->d_sc); slot->d_sc = nullptr; }
                slot->cap_elems = 0;
            }
            size_t alloc_elems = std::max<size_t>(elems, static_cast<size_t>(2048) * 5120u);
            uint8_t* fp8 = nullptr;
            uint8_t* sc = nullptr;
            SPARK_CUDA_CHECK(cudaMalloc(&fp8, alloc_elems));
            cudaError_t err2 = cudaMalloc(&sc, (alloc_elems + 31) / 32);
            if (err2 != cudaSuccess) {
                cudaFree(fp8);
                SPARK_CUDA_CHECK(err2);
            }
            slot->d_fp8 = fp8;
            slot->d_sc = sc;
            slot->cap_elems = alloc_elems;
        }
        out_fp8 = slot->d_fp8;
        out_sc = slot->d_sc;
        return true;
    }

    void release(cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < kMaxStreams; ++i) {
            if (slots[i].used.load(std::memory_order_relaxed) && slots[i].stream == stream) {
                (void)cudaStreamSynchronize(stream);
                if (slots[i].d_fp8) { (void)cudaFree(slots[i].d_fp8); slots[i].d_fp8 = nullptr; }
                if (slots[i].d_sc) { (void)cudaFree(slots[i].d_sc); slots[i].d_sc = nullptr; }
                slots[i].cap_elems = 0;
                slots[i].stream = nullptr;
                slots[i].used.store(false, std::memory_order_release);
            }
        }
    }
};
static Mxfp8ActScratch g_mxfp8_act_scratch;

// 1-pass coalesced BF16 -> MXFP8 (E4M3 + per-32 UE8M0) quantization (4 threads per 32-elem block)
__global__ void quant_bf16_to_mxfp8_row32_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    int M, int K) {
    const int k_blocks = K >> 5;
    const int total_blks = M * k_blocks;
    const int tid = threadIdx.x;
    const int b_idx = blockIdx.x * 64 + (tid >> 2);
    const int c8 = tid & 3;
    if (b_idx >= total_blks) return;
    const int m = b_idx / k_blocks;
    const int kb = b_idx % k_blocks;
    const __nv_bfloat16* xrow = x + static_cast<size_t>(m) * K + (kb << 5);
    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow) + c8);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f[4];
    float amax = 1e-4f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j] = __bfloat1622float2(x2[j]);
        amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
    }
    const uint32_t mask4 = 0xFu << (tid & 28);
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
    uint8_t su8 = qg_ue8m0_ceil(amax / 448.0f);
    float inv = 1.0f / ue8m0_decode(su8);
    uint16_t q0 = f32x2_to_e4m3x2(f[0].x * inv, f[0].y * inv);
    uint16_t q1 = f32x2_to_e4m3x2(f[1].x * inv, f[1].y * inv);
    uint16_t q2 = f32x2_to_e4m3x2(f[2].x * inv, f[2].y * inv);
    uint16_t q3 = f32x2_to_e4m3x2(f[3].x * inv, f[3].y * inv);
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * K + (kb << 5) + c8 * 8) =
        make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                   static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
    if (c8 == 0) out_sc[static_cast<size_t>(m) * k_blocks + kb] = su8;
}

// Native Blackwell sm_121a hardware MXFP8 block-scaled Tensor Core GEMM (BM=64, BN=128, BK=64)
// 2-stage cp.async.cg.shared.global double buffering + 16-byte XOR SMEM swizzle + optional GROUPED wo_a.
template <typename OutT, bool GROUPED = false>
__global__ void mxfp8_hw_tc_gemm_64x128x64_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    int G, int R,
    bool accumulate) {
    constexpr int BM = 64, BN = 128, BK = 64;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm = (wid >> 2) * 32;  // 0 or 32
    const int wn = (wid & 3) * 32;   // 0, 32, 64, 96
    constexpr int GROUP_M = 8;
    const int num_pid_m = gridDim.y;
    const int num_pid_n = gridDim.x;
    const int pid = blockIdx.y * num_pid_n + blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;
    const int mb = pid_m * BM;
    const int nb = pid_n * BN;
    const int g_idx = GROUPED ? (nb / R) : 0;
    const int k_blocks = K >> 5;
    const int num_k = K >> 6;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;
    const size_t x_row_stride = GROUPED ? (static_cast<size_t>(G) * K) : static_cast<size_t>(K);
    const size_t x_g_off = GROUPED ? (static_cast<size_t>(g_idx) * K) : 0u;
    const size_t xsc_row_stride = GROUPED ? (static_cast<size_t>(G) * k_blocks) : static_cast<size_t>(k_blocks);
    const size_t xsc_g_off = GROUPED ? (static_cast<size_t>(g_idx) * k_blocks) : 0u;

    __shared__ __align__(16) uint8_t sA[2][BM][BK];
    __shared__ __align__(16) uint8_t sB[2][BN][BK];
    __shared__ uint8_t sSA[2][BM][2];
    __shared__ uint8_t sSB[2][4][2];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int ar = tid >> 2;      // 0..63
    const int ac = (tid & 3) * 16;
    const int ac_swz_a = ac ^ ((ar & 3) << 4);
    const bool valid_a = (mb + ar < M);

    auto load_stage = [&](int k_iter, int st) __attribute__((always_inline)) {
        const int k0 = k_iter << 6;
        const int kb0 = k_iter << 1;
        void* dst_a = &sA[st][ar][ac_swz_a];
        if (valid_a) {
            qg_cp_async16(dst_a, x_fp8 + static_cast<size_t>(mb + ar) * x_row_stride + x_g_off + k0 + ac);
        } else {
            *reinterpret_cast<uint4*>(dst_a) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int br = p * 64 + ar;
            void* dst_b = &sB[st][br][ac ^ ((br & 3) << 4)];
            if (nb + br < N) {
                qg_cp_async16(dst_b, w + static_cast<size_t>(nb + br) * K + k0 + ac);
            } else {
                *reinterpret_cast<uint4*>(dst_b) = make_uint4(0, 0, 0, 0);
            }
        }
        qg_cp_async_commit();
        if (tid < 128) {
            const int r = tid >> 1, ks = tid & 1;
            sSA[st][r][ks] = (mb + r < M)
                ? __ldg(x_sc + static_cast<size_t>(mb + r) * xsc_row_stride + xsc_g_off + kb0 + ks)
                : 127u;
        }
        if (tid < 8) {
            const int sb_r = (nb >> 5) + (tid >> 1), ks = tid & 1;
            sSB[st][tid >> 1][ks] = (sb_r * 32 < N)
                ? __ldg(w_scale + static_cast<size_t>(sb_r) * k_blocks + kb0 + ks)
                : 0u;
        }
    };

    pdl_wait_producer();
    if (num_k > 0) load_stage(0, 0);
    for (int ki = 0; ki < num_k; ++ki) {
        const int cur = ki & 1;
        const int nxt = cur ^ 1;
        if (ki + 1 < num_k) {
            load_stage(ki + 1, nxt);
            qg_cp_async_wait<1>();
        } else {
            qg_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 32;
            const uint32_t raw_sfb = static_cast<uint32_t>(sSB[cur][wid & 3][ks]);
            const bool zero_b = (raw_sfb == 255u);
            const uint32_t sfb = zero_b ? 127u : raw_sfb;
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
                for (int ni = 0; ni < 4; ++ni) {
                    const int n0 = wn + ni * 8 + grp;
                    const int swzb = (n0 & 3) << 4;
                    const uint32_t b0 = zero_b ? 0u : *reinterpret_cast<const uint32_t*>(&sB[cur][n0][c0 ^ swzb]);
                    const uint32_t b1 = zero_b ? 0u : *reinterpret_cast<const uint32_t*>(&sB[cur][n0][(c0 + 16) ^ swzb]);
                    mma_mxf8_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                      a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }
        if (ki + 2 < num_k) __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = mb + wm + mi * 16 + grp;
        int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gn0 = nb + wn + ni * 8 + t4 * 2;
            tc_store_out_elem(y, gm0, gn0,     M, N, acc[mi][ni][0], accumulate);
            tc_store_out_elem(y, gm0, gn0 + 1, M, N, acc[mi][ni][1], accumulate);
            tc_store_out_elem(y, gm1, gn0,     M, N, acc[mi][ni][2], accumulate);
            tc_store_out_elem(y, gm1, gn0 + 1, M, N, acc[mi][ni][3], accumulate);
        }
    }
    pdl_trigger_next();
}

static __device__ __forceinline__ uint32_t mxfp8_shfl_u4_elem(uint4 v, int src_lane, int tid4) {
    uint32_t c0 = __shfl_sync(0xffffffff, v.x, src_lane);
    uint32_t c1 = __shfl_sync(0xffffffff, v.y, src_lane);
    uint32_t c2 = __shfl_sync(0xffffffff, v.z, src_lane);
    uint32_t c3 = __shfl_sync(0xffffffff, v.w, src_lane);
    uint32_t lo = (tid4 & 1) ? c1 : c0;
    uint32_t hi = (tid4 & 1) ? c3 : c2;
    return (tid4 & 2) ? hi : lo;
}

// Native Blackwell sm_121a hardware MXFP8 block-scaled Tensor Core GEMM for M <= 16 (BM=16, BN=64, BK=64).
template <typename OutT, bool GROUPED = false>
__global__ void mxfp8_hw_tc_gemm_16x64x64_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    int G, int R,
    bool accumulate) {
    constexpr int BM = 16, BN = 64;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int group = lane >> 2;   // 0..7
    const int tid4 = lane & 3;     // 0..3
    const int wn = warp_id * 8;

    const int n_blk = blockIdx.x * BN;
    const int m_base = blockIdx.y * BM;
    const int g_idx = GROUPED ? (n_blk / R) : 0;
    const int k_blocks = K >> 5;
    const int k_u4 = K >> 4;
    const bool use_cs = (M <= BM);
    const int sf_row_off = (tid4 & 1) ? (group + 8) : group;

    __shared__ __align__(16) uint8_t s_a[2][BM][32];
    __shared__ uint8_t s_asc_u8[2][BM];

    const int w_gn = n_blk + wn + group;
    const bool w_valid = (w_gn < N);
    const uint4* w_row_u4 = w_valid
        ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(w_gn) * K)
        : nullptr;
    const uint8_t* w_sc_row = w_valid
        ? (w_scale + static_cast<size_t>(w_gn >> 5) * k_blocks)
        : nullptr;

    pdl_wait_producer();

    uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
    uint8_t pf_sc = 127u;
    if (k_blocks > 0 && w_valid) {
        if (tid4 < k_u4) {
            pf_w = use_cs ? qg_ld_cs_u4(w_row_u4 + tid4) : __ldg(w_row_u4 + tid4);
        }
        if (tid4 < 2 && tid4 < k_blocks) {
            pf_sc = __ldg(w_sc_row + tid4);
        }
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int x_ks = tid >> 6;          // 0..1 for tid < 128
    const int x_lr = (tid >> 2) & 15;   // 0..15
    const int x_c8 = tid & 3;           // 0..3

    for (int ki2 = 0; ki2 < k_blocks; ki2 += 2) {
        const uint4 cur_w = pf_w;
        const uint8_t cur_sc = pf_sc;

        const int nki2 = ki2 + 2;
        if (w_valid && nki2 < k_blocks) {
            const int u4_idx = nki2 * 2 + tid4;
            pf_w = (u4_idx < k_u4)
                ? (use_cs ? qg_ld_cs_u4(w_row_u4 + u4_idx) : __ldg(w_row_u4 + u4_idx))
                : make_uint4(0u, 0u, 0u, 0u);
            pf_sc = (tid4 < 2 && (nki2 + tid4) < k_blocks)
                ? __ldg(w_sc_row + nki2 + tid4)
                : 127u;
        } else {
            pf_w = make_uint4(0u, 0u, 0u, 0u);
            pf_sc = 127u;
        }

        if (tid < 128) {
            const int kb = ki2 + x_ks;
            const int gm = m_base + x_lr;
            float amax = 1e-4f;
            float2 f[4];
            if (gm < M && kb < k_blocks) {
                const __nv_bfloat16* xrow = GROUPED
                    ? (x + (static_cast<size_t>(gm) * G + g_idx) * K + (kb << 5))
                    : (x + static_cast<size_t>(gm) * K + (kb << 5));
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow) + x_c8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    f[j] = __bfloat1622float2(x2[j]);
                    amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) f[j] = make_float2(0.0f, 0.0f);
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            uint8_t su8 = qg_ue8m0_ceil(amax / 448.0f);
            float inv = 1.0f / ue8m0_decode(su8);
            uint16_t q0 = f32x2_to_e4m3x2(f[0].x * inv, f[0].y * inv);
            uint16_t q1 = f32x2_to_e4m3x2(f[1].x * inv, f[1].y * inv);
            uint16_t q2 = f32x2_to_e4m3x2(f[2].x * inv, f[2].y * inv);
            uint16_t q3 = f32x2_to_e4m3x2(f[3].x * inv, f[3].y * inv);
            *reinterpret_cast<uint2*>(&s_a[x_ks][x_lr][x_c8 * 8]) =
                make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                           static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
            if (x_c8 == 0) s_asc_u8[x_ks][x_lr] = su8;
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (ki2 + s >= k_blocks) break;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[s][group][tid4 * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[s][group + 8][tid4 * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[s][group][tid4 * 4 + 16]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[s][group + 8][tid4 * 4 + 16]);
            const uint32_t sfa = static_cast<uint32_t>(s_asc_u8[s][sf_row_off]);

            const int src_lo = (group << 2) | (s << 1);
            uint32_t b0 = mxfp8_shfl_u4_elem(cur_w, src_lo, tid4);
            uint32_t b1 = mxfp8_shfl_u4_elem(cur_w, src_lo + 1, tid4);
            uint32_t sfb = __shfl_sync(0xffffffff, static_cast<uint32_t>(cur_sc), (group << 2) | s);
            if (sfb == 255u) {
                b0 = 0u;
                b1 = 0u;
                sfb = 127u;
            }
            mma_mxf8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        if (nki2 < k_blocks) __syncthreads();
    }

    const int gm0 = m_base + group;
    const int gn0 = n_blk + wn + tid4 * 2;
    tc_store_out_elem(y, gm0,     gn0,     M, N, d0, accumulate);
    tc_store_out_elem(y, gm0,     gn0 + 1, M, N, d1, accumulate);
    tc_store_out_elem(y, gm0 + 8, gn0,     M, N, d2, accumulate);
    tc_store_out_elem(y, gm0 + 8, gn0 + 1, M, N, d3, accumulate);
    pdl_trigger_next();
}

// High-throughput Blackwell sm_121a FP8 Tensor Core GEMM for MXFP8 Prefill (M > 16) & C=4 Batched Verify!
template <typename OutT, int BM, int BN, int WM, int WN, bool GROUPED>
__global__ void mxfp8_fp8_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    int G, int R,
    bool accumulate) {
    static_assert(WM * WN == 8, "Requires 8 warps (256 threads)");
    static_assert(BN % 32 == 0, "BN must align to 32x32 MXFP8 scale blocks");
    constexpr int RM = BM / (WM * 16);
    constexpr int RN = BN / (WN * 8);

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int warp_m  = warp_id / WN;
    const int warp_n  = warp_id % WN;
    const int wm      = warp_m * (RM * 16);
    const int wn      = warp_n * (RN * 8);

    const int n_blk   = blockIdx.x * BN;
    const int m_base  = blockIdx.y * BM;
    const int g_idx   = GROUPED ? (n_blk / R) : 0;
    const int k_blocks = K >> 5;
    const bool use_cs = (M <= BM);

    __shared__ __align__(16) uint8_t s_a[BM][32];
    __shared__ uint8_t s_asc_u8[BM];
    __shared__ __align__(16) uint8_t s_b[BN][32];
    __shared__ uint8_t s_bsc_u8[BN >> 5];

    float acc[RM][RN][4];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi)
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int r_in = tid >> 2;
    const int c8   = tid & 3;

    pdl_wait_producer();
    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int r0 = 0; r0 < BM; r0 += 64) {
            int lr = r0 + r_in;
            if (lr < BM) {
                int gm = m_base + lr;
                float amax = 1e-4f;
                float2 f[4];
                if (gm < M) {
                    const __nv_bfloat16* xrow = GROUPED
                        ? (x + (static_cast<size_t>(gm) * G + g_idx) * K + k0)
                        : (x + static_cast<size_t>(gm) * K + k0);
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow) + c8);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        f[j] = __bfloat1622float2(x2[j]);
                        amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) f[j] = make_float2(0.0f, 0.0f);
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
                uint8_t su8 = qg_ue8m0_ceil(amax / 448.0f);
                float inv = 1.0f / ue8m0_decode(su8);
                uint16_t q0 = f32x2_to_e4m3x2(f[0].x * inv, f[0].y * inv);
                uint16_t q1 = f32x2_to_e4m3x2(f[1].x * inv, f[1].y * inv);
                uint16_t q2 = f32x2_to_e4m3x2(f[2].x * inv, f[2].y * inv);
                uint16_t q3 = f32x2_to_e4m3x2(f[3].x * inv, f[3].y * inv);
                uint2 q64 = make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                                       static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
                *reinterpret_cast<uint2*>(&s_a[lr][c8 * 8]) = q64;
                if (c8 == 0) s_asc_u8[lr] = su8;
            }
        }

        if (tid < BN * 2) {
            int lr = tid >> 1;
            int c16 = tid & 1;
            int gn = n_blk + lr;
            uint4 wv = make_uint4(0, 0, 0, 0);
            if (gn < N) {
                const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<size_t>(gn) * K + k0);
                wv = use_cs ? qg_ld_cs_u4(wp + c16) : __ldg(wp + c16);
            }
            *reinterpret_cast<uint4*>(&s_b[lr][c16 * 16]) = wv;
        }
        if (tid < (BN >> 5)) {
            int sb_row = (n_blk >> 5) + tid;
            s_bsc_u8[tid] = (sb_row * 32 < N)
                ? __ldg(w_scale + static_cast<size_t>(sb_row) * k_blocks + (k0 >> 5))
                : 0u;
        }
        __syncthreads();

        const int sf_row_off = (tid4 & 1) ? (group + 8) : group;
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
            int rm0 = wm + mi * 16 + group;
            int rm1 = rm0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[rm0][tid4 * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[rm1][tid4 * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[rm0][tid4 * 4 + 16]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[rm1][tid4 * 4 + 16]);
            uint32_t sfa = static_cast<uint32_t>(s_asc_u8[wm + mi * 16 + sf_row_off]);
            #pragma unroll
            for (int ni = 0; ni < RN; ++ni) {
                int rn0 = wn + ni * 8 + group;
                uint32_t raw_sfb = static_cast<uint32_t>(s_bsc_u8[(wn + ni * 8) >> 5]);
                bool zero_b = (raw_sfb == 255u);
                uint32_t b0 = zero_b ? 0u : *reinterpret_cast<const uint32_t*>(&s_b[rn0][tid4 * 4]);
                uint32_t b1 = zero_b ? 0u : *reinterpret_cast<const uint32_t*>(&s_b[rn0][tid4 * 4 + 16]);
                uint32_t sfb = zero_b ? 127u : raw_sfb;
                mma_mxf8_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                  a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        int gm0 = m_base + wm + mi * 16 + group;
        int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni) {
            int gn0 = n_blk + wn + ni * 8 + tid4 * 2;
            tc_store_out_elem(y, gm0, gn0,     M, N, acc[mi][ni][0], accumulate);
            tc_store_out_elem(y, gm0, gn0 + 1, M, N, acc[mi][ni][1], accumulate);
            tc_store_out_elem(y, gm1, gn0,     M, N, acc[mi][ni][2], accumulate);
            tc_store_out_elem(y, gm1, gn0 + 1, M, N, acc[mi][ni][3], accumulate);
        }
    }
    pdl_trigger_next();
}

// Fused Single-Pass Shared-Expert w1 + w3 + Clamped SwiGLU MXFP8 GEMV (8 warps/block + software-pipelined prefetch).
template <int M_TILE, bool EXACT_M = false>
__global__ void mxfp8_fused_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_scale,
    const uint8_t* __restrict__ w3,
    const uint8_t* __restrict__ w3_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K,
    float swiglu_limit) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_n   = blockIdx.x * 8 + warp_id;
    const int m_base  = blockIdx.y * M_TILE;
    if (row_n >= N || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);

    const int k_blocks = (K + 31) >> 5;
    const uint8_t* s1row = w1_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
    const uint8_t* s3row = w3_scale + static_cast<size_t>(row_n >> 5) * k_blocks;
    const int n_chunks16 = K >> 4;
    const uint4* w1_ptr = reinterpret_cast<const uint4*>(w1 + static_cast<size_t>(row_n) * K);
    const uint4* w3_ptr = reinterpret_cast<const uint4*>(w3 + static_cast<size_t>(row_n) * K);

    const uint4* x_ptrs[M_TILE];
    float g_acc[M_TILE], u_acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        int gm = (EXACT_M || m < m_cnt) ? (m_base + m) : m_base;
        x_ptrs[m] = reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K);
        g_acc[m] = 0.0f;
        u_acc[m] = 0.0f;
    }

    pdl_wait_producer();
    if (lane < n_chunks16) {
        uint4 wv1 = qg_ld_cs_u4(w1_ptr + lane);
        uint8_t s1_b = __ldg(s1row + (lane >> 1));
        uint4 wv3 = qg_ld_cs_u4(w3_ptr + lane);
        uint8_t s3_b = __ldg(s3row + (lane >> 1));
        for (int ci = lane; ci < n_chunks16; ci += 32) {
            const int nci = ci + 32;
            uint4 wv1_n = make_uint4(0, 0, 0, 0);
            uint4 wv3_n = make_uint4(0, 0, 0, 0);
            uint8_t s1_n = 255u, s3_n = 255u;
            if (nci < n_chunks16) {
                wv1_n = qg_ld_cs_u4(w1_ptr + nci);
                s1_n  = __ldg(s1row + (nci >> 1));
                wv3_n = qg_ld_cs_u4(w3_ptr + nci);
                s3_n  = __ldg(s3row + (nci >> 1));
            }
            float sc1 = ue8m0_decode(s1_b);
            float sc3 = ue8m0_decode(s3_b);
            float2 wf1[8], wf3[8];
            mxfp8_decode_u4(wv1, wf1);
            mxfp8_decode_u4(wv3, wf3);

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (EXACT_M || m < m_cnt) {
                    const uint4* xm8 = x_ptrs[m];
                    uint4 xv0 = __ldg(xm8 + ci * 2);
                    uint4 xv1 = __ldg(xm8 + ci * 2 + 1);
                    g_acc[m] = fmaf(mxfp8_dot16_bf16(xv0, xv1, wf1), sc1, g_acc[m]);
                    u_acc[m] = fmaf(mxfp8_dot16_bf16(xv0, xv1, wf3), sc3, u_acc[m]);
                }
            }
            wv1 = wv1_n; s1_b = s1_n;
            wv3 = wv3_n; s3_b = s3_n;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (EXACT_M || m < m_cnt) {
            float gv = warp_sum(g_acc[m]);
            float uv = warp_sum(u_acc[m]);
            if (lane == 0) {
                // Preserve exact BF16 intermediate rounding of separate w1(x)->BF16 & w3(x)->BF16 projections!
                gv = __bfloat162float(__float2bfloat16(gv));
                uv = __bfloat162float(__float2bfloat16(uv));
                if (swiglu_limit > 0.0f) {
                    uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                    gv = fminf(gv, swiglu_limit);
                }
                out[static_cast<size_t>(m_base + m) * N + row_n] =
                    __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
            }
        }
    }
    pdl_trigger_next();
}

template <typename OutT>
void launch_mxfp8_tc_impl(const __nv_bfloat16* x, const uint8_t* wd, const uint8_t* ws,
                          OutT* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(wd) & 15u) == 0u);
    if (!aligned16 || (K % 32 != 0)) {
        if (K % 32 != 0) {
            throw std::invalid_argument("launch_mxfp8_tc_impl: K must be a multiple of 32");
        }
        if constexpr (std::is_same_v<OutT, float>) {
            launch_tc_batched_gemm_f32(x, wd, ws, y, M, N, K, 1, accumulate, stream);
        } else {
            launch_tc_batched_gemm_bf16(x, wd, ws, y, M, N, K, 1, accumulate, stream);
        }
        return;
    }
    uint8_t* act_fp8 = nullptr;
    uint8_t* act_sc = nullptr;
    if (M >= 32 && (K % 64 == 0) && N >= 128 && ((M + 63) / 64 <= 65535) &&
        g_mxfp8_act_scratch.acquire(static_cast<size_t>(M) * K, stream, act_fp8, act_sc)) {
        int qblks = static_cast<int>(((static_cast<int64_t>(M) * (K >> 5)) + 63) / 64);
        quant_bf16_to_mxfp8_row32_kernel<<<qblks, 256, 0, stream>>>(x, act_fp8, act_sc, M, K);
        SPARK_KERNEL_CHECK();
        bool done128 = false;
        if constexpr (std::is_same_v<OutT, float>) {
            done128 = try_launch_mxfp8_tma_or_splitk_f32(act_fp8, act_sc, wd, ws, y, M, N, K, accumulate, stream) ||
                      try_launch_mxfp8_128x128x64_ldm_f32(act_fp8, act_sc, wd, ws, y, M, N, K, accumulate, stream);
        } else {
            done128 = try_launch_mxfp8_tma_or_splitk_bf16(act_fp8, act_sc, wd, ws, y, M, N, K, accumulate, stream) ||
                      try_launch_mxfp8_128x128x64_ldm_bf16(act_fp8, act_sc, wd, ws, y, M, N, K, 1, N, false, accumulate, stream);
        }
        if (!done128) {
            dim3 grid((N + 127) / 128, (M + 63) / 64);
            launch_pdl(mxfp8_hw_tc_gemm_64x128x64_kernel<OutT, false>, grid, dim3(256), 0, stream,
                act_fp8, act_sc, wd, ws, y, M, N, K, 1, N, accumulate);
        }
    } else if (M <= 16) {
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        launch_pdl(mxfp8_hw_tc_gemm_16x64x64_kernel<OutT, false>, grid, dim3(256), 0, stream,
            x, wd, ws, y, M, N, K, 1, N, accumulate);
    } else if (M <= 32) {
        dim3 grid((N + 63) / 64, (M + 31) / 32);
        launch_pdl(mxfp8_fp8_tc_gemm_kernel<OutT, 32, 64, 2, 4, false>, grid, dim3(256), 0, stream,
            x, wd, ws, y, M, N, K, 1, N, accumulate);
    } else if (M <= 64) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        launch_pdl(mxfp8_fp8_tc_gemm_kernel<OutT, 64, 64, 2, 4, false>, grid, dim3(256), 0, stream,
            x, wd, ws, y, M, N, K, 1, N, accumulate);
    } else {
        constexpr int kMaxChunkM = 65535 * 128;
        for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
            int cm = std::min(M - m0, kMaxChunkM);
            dim3 grid((N + 63) / 64, (cm + 127) / 128);
            launch_pdl(mxfp8_fp8_tc_gemm_kernel<OutT, 128, 64, 4, 2, false>, grid, dim3(256), 0, stream,
                x + static_cast<size_t>(m0) * K, wd, ws,
                y + static_cast<size_t>(m0) * N, cm, N, K, 1, N, accumulate);
        }
    }
}

}  // namespace

void release_mxfp8_act_scratch(cudaStream_t stream) {
    g_mxfp8_act_scratch.release(stream);
}

void launch_mxfp8_tc_gemm_bf16(const __nv_bfloat16* x, const uint8_t* wd, const uint8_t* ws,
                               __nv_bfloat16* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    launch_mxfp8_tc_impl<__nv_bfloat16>(x, wd, ws, y, M, N, K, accumulate, stream);
}

void launch_mxfp8_tc_gemm_f32(const __nv_bfloat16* x, const uint8_t* wd, const uint8_t* ws,
                              float* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    launch_mxfp8_tc_impl<float>(x, wd, ws, y, M, N, K, accumulate, stream);
}

void launch_mxfp8_grouped_wo_a_tc(const __nv_bfloat16* o, const uint8_t* wd, const uint8_t* ws,
                                  __nv_bfloat16* out, int M, int n_local_groups, int o_lora_rank, int group_in_dim,
                                  cudaStream_t stream) {
    if (M <= 0 || n_local_groups <= 0 || o_lora_rank <= 0 || group_in_dim <= 0) return;
    if (((reinterpret_cast<uintptr_t>(o) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(wd) & 15u) != 0u) ||
        (o_lora_rank % 64 != 0) || (group_in_dim % 32 != 0)) {
        throw std::invalid_argument(
            "launch_mxfp8_grouped_wo_a_tc: requires 16B-aligned pointers, o_lora_rank % 64 == 0, group_in_dim % 32 == 0");
    }
    const int total = n_local_groups * o_lora_rank;
    if (M <= 16) {
        dim3 grid((total + 63) / 64, (M + 15) / 16);
        launch_pdl(mxfp8_hw_tc_gemm_16x64x64_kernel<__nv_bfloat16, true>, grid, dim3(256), 0, stream,
            o, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
    } else if (M >= 32 && (o_lora_rank % 128 == 0) && (group_in_dim % 64 == 0) && ((M + 63) / 64 <= 65535)) {
        const int mg = M * n_local_groups;
        uint8_t* act_fp8 = nullptr;
        uint8_t* act_sc = nullptr;
        if (g_mxfp8_act_scratch.acquire(static_cast<size_t>(mg) * group_in_dim, stream, act_fp8, act_sc)) {
            int qblks = static_cast<int>(((static_cast<int64_t>(mg) * (group_in_dim >> 5)) + 63) / 64);
            quant_bf16_to_mxfp8_row32_kernel<<<qblks, 256, 0, stream>>>(o, act_fp8, act_sc, mg, group_in_dim);
            SPARK_KERNEL_CHECK();
            if (!try_launch_mxfp8_128x128x64_ldm_bf16(
                    act_fp8, act_sc, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, true, false, stream)) {
                dim3 grid((total + 127) / 128, (M + 63) / 64);
                launch_pdl(mxfp8_hw_tc_gemm_64x128x64_kernel<__nv_bfloat16, true>, grid, dim3(256), 0, stream,
                    act_fp8, act_sc, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
            }
        } else if (M <= 64) {
            dim3 grid((total + 63) / 64, (M + 63) / 64);
            launch_pdl(mxfp8_fp8_tc_gemm_kernel<__nv_bfloat16, 64, 64, 2, 4, true>, grid, dim3(256), 0, stream,
                o, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
        } else {
            dim3 grid((total + 63) / 64, (M + 127) / 128);
            launch_pdl(mxfp8_fp8_tc_gemm_kernel<__nv_bfloat16, 128, 64, 4, 2, true>, grid, dim3(256), 0, stream,
                o, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
        }
    } else if (M < 32) {
        dim3 grid((total + 63) / 64, (M + 31) / 32);
        launch_pdl(mxfp8_fp8_tc_gemm_kernel<__nv_bfloat16, 32, 64, 2, 4, true>, grid, dim3(256), 0, stream,
            o, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
    } else if (M <= 64) {
        dim3 grid((total + 63) / 64, (M + 63) / 64);
        launch_pdl(mxfp8_fp8_tc_gemm_kernel<__nv_bfloat16, 64, 64, 2, 4, true>, grid, dim3(256), 0, stream,
            o, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
    } else {
        constexpr int kMaxChunkM = 65535 * 128;
        for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
            int cm = std::min(M - m0, kMaxChunkM);
            dim3 grid((total + 63) / 64, (cm + 127) / 128);
            launch_pdl(mxfp8_fp8_tc_gemm_kernel<__nv_bfloat16, 128, 64, 4, 2, true>, grid, dim3(256), 0, stream,
                o + static_cast<size_t>(m0) * n_local_groups * group_in_dim, wd, ws,
                out + static_cast<size_t>(m0) * total, cm, total, group_in_dim, n_local_groups, o_lora_rank, false);
        }
    }
}

}  // namespace detail

void launch_shared_w13_swiglu(
    const __nv_bfloat16* x,
    const MappedTensor& w1,
    const MappedTensor& w3,
    __nv_bfloat16* tmp_g,
    __nv_bfloat16* tmp_u,
    __nv_bfloat16* out_act,
    int M,
    int inter_dim,
    int hidden_size,
    float swiglu_limit,
    cudaStream_t stream) {
    if (M <= 0 || inter_dim <= 0 || hidden_size <= 0) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) |
                             reinterpret_cast<uintptr_t>(w1.data) |
                             reinterpret_cast<uintptr_t>(w3.data)) & 15u) == 0u;
    if (aligned16 && M >= 1 && M <= 8 && (hidden_size % 16 == 0) &&
        w1.dtype == TensorDType::MXFP8_UE8M0 && w3.dtype == TensorDType::MXFP8_UE8M0) {
        auto run_sh = [&](auto m_tag, auto exact_tag) {
            constexpr int MT = decltype(m_tag)::value;
            constexpr bool EX = decltype(exact_tag)::value;
            dim3 grid((inter_dim + 7) / 8, (M + MT - 1) / MT);
            launch_pdl(detail::mxfp8_fused_w13_swiglu_kernel<MT, EX>, grid, dim3(256), 0, stream,
                x, static_cast<const uint8_t*>(w1.data), static_cast<const uint8_t*>(w1.scale),
                static_cast<const uint8_t*>(w3.data), static_cast<const uint8_t*>(w3.scale),
                out_act, M, inter_dim, hidden_size, swiglu_limit);
        };
        if (M == 1) run_sh(std::integral_constant<int, 1>{}, std::true_type{});
        else if (M == 2) run_sh(std::integral_constant<int, 2>{}, std::true_type{});
        else if (M == 3) run_sh(std::integral_constant<int, 3>{}, std::true_type{});
        else if (M == 4) run_sh(std::integral_constant<int, 4>{}, std::true_type{});
        else if (M == 5) run_sh(std::integral_constant<int, 5>{}, std::true_type{});
        else if (M == 6) run_sh(std::integral_constant<int, 6>{}, std::true_type{});
        else if (M == 7) run_sh(std::integral_constant<int, 7>{}, std::true_type{});
        else run_sh(std::integral_constant<int, 8>{}, std::true_type{});
        return;
    }
    if (aligned16 && M > 8 && (hidden_size % 64 == 0) && ((M + 63) / 64 <= 65535) &&
        w1.dtype == TensorDType::MXFP8_UE8M0 && w3.dtype == TensorDType::MXFP8_UE8M0) {
        uint8_t* act_fp8 = nullptr;
        uint8_t* act_sc = nullptr;
        if (detail::g_mxfp8_act_scratch.acquire(static_cast<size_t>(M) * hidden_size, stream, act_fp8, act_sc)) {
            const int qblks = static_cast<int>(((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64);
            detail::quant_bf16_to_mxfp8_row32_kernel<<<qblks, 256, 0, stream>>>(x, act_fp8, act_sc, M, hidden_size);
            SPARK_KERNEL_CHECK();
            if (launch_shared_w13_swiglu_mxfp8_prequant_tc(
                    act_fp8, act_sc, w1, w3, out_act, M, inter_dim, hidden_size, swiglu_limit, stream)) {
                return;
            }
        }
    }
    launch_linear(x, w1, tmp_g, M, inter_dim, hidden_size, false, stream);
    launch_linear(x, w3, tmp_u, M, inter_dim, hidden_size, false, stream);
    launch_swiglu_clamped(tmp_g, tmp_u, nullptr, out_act, M, inter_dim, swiglu_limit, stream);
}

void launch_quant_bf16_to_mxfp8_gemm_act(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    int M,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0 || (K % 32) != 0) return;
    const int qblks = static_cast<int>(((static_cast<int64_t>(M) * (K >> 5)) + 63) / 64);
    detail::quant_bf16_to_mxfp8_row32_kernel<<<qblks, 256, 0, stream>>>(x, out_fp8, out_sc, M, K);
    SPARK_KERNEL_CHECK();
}

bool launch_linear_mxfp8_prequant(
    const uint8_t* x_fp8,
    const uint8_t* x_sc,
    const MappedTensor& weight,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    bool accumulate,
    cudaStream_t stream) {
    if (!x_fp8 || !x_sc || weight.dtype != TensorDType::MXFP8_UE8M0) return false;
    if (M <= 0 || (K % 64) != 0 || N < 128 || ((M + 63) / 64 > 65535)) return false;
    if (((reinterpret_cast<uintptr_t>(x_fp8) | reinterpret_cast<uintptr_t>(weight.data)) & 15u) != 0u) return false;
    const auto* wd = static_cast<const uint8_t*>(weight.data);
    const auto* ws = static_cast<const uint8_t*>(weight.scale);
    if (!detail::try_launch_mxfp8_tma_or_splitk_bf16(x_fp8, x_sc, wd, ws, y, M, N, K, accumulate, stream) &&
        !detail::try_launch_mxfp8_128x128x64_ldm_bf16(
            x_fp8, x_sc, wd, ws, y, M, N, K, 1, N, false, accumulate, stream)) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        launch_pdl(detail::mxfp8_hw_tc_gemm_64x128x64_kernel<__nv_bfloat16, false>, grid, dim3(256), 0, stream,
                   x_fp8, x_sc, wd, ws, y, M, N, K, 1, N, accumulate);
    }
    return true;
}

bool launch_linear_mxfp8_prequant_f32_out(
    const uint8_t* x_fp8,
    const uint8_t* x_sc,
    const MappedTensor& weight,
    float* y,
    int M,
    int N,
    int K,
    bool accumulate,
    cudaStream_t stream) {
    if (!x_fp8 || !x_sc || weight.dtype != TensorDType::MXFP8_UE8M0) return false;
    if (M <= 0 || (K % 64) != 0 || N < 128 || ((M + 63) / 64 > 65535)) return false;
    if (((reinterpret_cast<uintptr_t>(x_fp8) | reinterpret_cast<uintptr_t>(weight.data)) & 15u) != 0u) return false;
    const auto* wd = static_cast<const uint8_t*>(weight.data);
    const auto* ws = static_cast<const uint8_t*>(weight.scale);
    if (!detail::try_launch_mxfp8_tma_or_splitk_f32(x_fp8, x_sc, wd, ws, y, M, N, K, accumulate, stream) &&
        !detail::try_launch_mxfp8_128x128x64_ldm_f32(x_fp8, x_sc, wd, ws, y, M, N, K, accumulate, stream)) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        launch_pdl(detail::mxfp8_hw_tc_gemm_64x128x64_kernel<float, false>, grid, dim3(256), 0, stream,
                   x_fp8, x_sc, wd, ws, y, M, N, K, 1, N, accumulate);
    }
    return true;
}

}  // namespace kernels
}  // namespace spark
