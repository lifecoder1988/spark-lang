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

__device__ __forceinline__ void qg_cp_async16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void qg_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void qg_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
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
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;  // Verified sm_121a scale_vec::1X: t4=0 -> grp, t4=1 -> grp+8
    const size_t x_row_stride = GROUPED ? (static_cast<size_t>(G) * K) : static_cast<size_t>(K);
    const size_t x_g_off = GROUPED ? (static_cast<size_t>(g_idx) * K) : 0u;
    const size_t xsc_row_stride = GROUPED ? (static_cast<size_t>(G) * k_blocks) : static_cast<size_t>(k_blocks);
    const size_t xsc_g_off = GROUPED ? (static_cast<size_t>(g_idx) * k_blocks) : 0u;

    __shared__ __align__(16) uint8_t sA[2][BM][BK];
    __shared__ __align__(16) uint8_t sB[2][BN][BK];
    __shared__ uint8_t sSA[2][BM][2];
    __shared__ uint8_t sSB[2][4][2];  // BN/32 = 4 blocks x 2 k-halves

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

    auto store_elem = [&](int gm, int gn, float val) {
        if (gm < M && gn < N) {
            size_t idx = static_cast<size_t>(gm) * N + gn;
            if constexpr (std::is_same_v<OutT, float>) {
                y[idx] = accumulate ? (y[idx] + val) : val;
            } else {
                float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                y[idx] = __float2bfloat16(prev + val);
            }
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = mb + wm + mi * 16 + grp;
        int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gn0 = nb + wn + ni * 8 + t4 * 2;
            store_elem(gm0, gn0,     acc[mi][ni][0]);
            store_elem(gm0, gn0 + 1, acc[mi][ni][1]);
            store_elem(gm1, gn0,     acc[mi][ni][2]);
            store_elem(gm1, gn0 + 1, acc[mi][ni][3]);
        }
    }
    pdl_trigger_next();
}

__device__ __forceinline__ uint32_t mxfp8_shfl_u4_elem(uint4 v, int src_lane, int tid4) {
    uint32_t c0 = __shfl_sync(0xffffffff, v.x, src_lane);
    uint32_t c1 = __shfl_sync(0xffffffff, v.y, src_lane);
    uint32_t c2 = __shfl_sync(0xffffffff, v.z, src_lane);
    uint32_t c3 = __shfl_sync(0xffffffff, v.w, src_lane);
    uint32_t lo = (tid4 & 1) ? c1 : c0;
    uint32_t hi = (tid4 & 1) ? c3 : c2;
    return (tid4 & 2) ? hi : lo;
}

// Native Blackwell sm_121a hardware MXFP8 block-scaled Tensor Core GEMM for M <= 16 (BM=16, BN=64, BK=64).
// - Eliminates the M=9..16 double-DRAM-read cliff (1x streaming weight read with ld.global.cs.v4.u32)
//   and halves padded M rows vs BM=32.
// - Zero s_b SMEM: each warp's 8 row-groups x 4 threads prefetch a full 64B cache line per row 1 BK=64
//   step ahead in registers and unpack b0/b1 via warp shuffles, while 128 threads quantize X[16, 64]
//   on-chip (BF16 -> per-32 UE8M0 + E4M3) with zero global scratch allocation (100% CUDA-Graph safe).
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

        // 1. Software-pipeline next 64B weight cache line for ki2 + 2 into registers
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

        // 2. Coalesced BF16 X[m_base..m_base+15, ki2*32..ki2*32+63] load + fused per-32 UE8M0 FP8 quant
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

        // 3. Execute up to two sm_121a m16n8k32 hardware block-scaled MXFP8 MMAs from registers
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

    auto store_elem = [&](int gm, int gn, float val) {
        if (gm < M && gn < N) {
            size_t idx = static_cast<size_t>(gm) * N + gn;
            if constexpr (std::is_same_v<OutT, float>) {
                y[idx] = accumulate ? (y[idx] + val) : val;
            } else {
                float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                y[idx] = __float2bfloat16(prev + val);
            }
        }
    };
    const int gm0 = m_base + group;
    const int gn0 = n_blk + wn + tid4 * 2;
    store_elem(gm0,     gn0,     d0);
    store_elem(gm0,     gn0 + 1, d1);
    store_elem(gm0 + 8, gn0,     d2);
    store_elem(gm0 + 8, gn0 + 1, d3);
    pdl_trigger_next();
}

// High-throughput Blackwell sm_121a FP8 Tensor Core GEMM for MXFP8 Prefill (M > 16) & C=4 Batched Verify!
// - Coalesced 128-bit uint4 loads of both BF16 X (with fused per-32 UE8M0 FP8 E4M3 quantization matching
//   official 1214 act_quant) and raw MXFP8 E4M3 W (zero E4M3->FP16->FP32->BF16 dequant overhead!).
// - BM in {32, 64, 128}, BN=64, BK=32 (4x-8x less weight DRAM traffic than old BM=16 BF16 TC kernel!).
// - 8 warps (256 threads), WM * WN == 8. GROUPED=true supports block-diagonal wo_a when R % 64 == 0.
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

    const int r_in = tid >> 2;  // 0..63 (4 threads per 32-elem row -> 8 BF16 each)
    const int c8   = tid & 3;

    pdl_wait_producer();
    for (int k0 = 0; k0 < K; k0 += 32) {
        // 1. Coalesced load X[m_base..m_base+BM-1, k0..k0+31] + fused per-32 UE8M0 FP8 E4M3 quant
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

        // 2. Coalesced 128-bit load of raw MXFP8 W[n_blk..n_blk+BN-1, k0..k0+31] + 2 UE8M0 scales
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

        // 3. Native sm_121a hardware MXFP8 block-scaled MMA (zero scalar fmaf rescaling!)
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

    auto store_elem = [&](int gm, int gn, float val) {
        if (gm < M && gn < N) {
            size_t idx = static_cast<size_t>(gm) * N + gn;
            if constexpr (std::is_same_v<OutT, float>) {
                y[idx] = accumulate ? (y[idx] + val) : val;
            } else {
                float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                y[idx] = __float2bfloat16(prev + val);
            }
        }
    };
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        int gm0 = m_base + wm + mi * 16 + group;
        int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni) {
            int gn0 = n_blk + wn + ni * 8 + tid4 * 2;
            store_elem(gm0, gn0,     acc[mi][ni][0]);
            store_elem(gm0, gn0 + 1, acc[mi][ni][1]);
            store_elem(gm1, gn0,     acc[mi][ni][2]);
            store_elem(gm1, gn0 + 1, acc[mi][ni][3]);
        }
    }
    pdl_trigger_next();
}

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

    // Shared tile of A[16, 32] BF16 (only 1024 bytes, reused across all 4 warps = 32 output rows!)
    __shared__ uint16_t s_a[16][32];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int k_blocks = K >> 5;
    const int w_row = n_base + group;
    const bool valid_n = (w_row < N);

    pdl_wait_producer();
    for (int k0 = 0; k0 < K; k0 += 32) {
        // Cooperatively load A[m_base..m_base+15, k0..k0+31] (16*32 = 512 BF16 = 4 elems/thread!)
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

        // Two k=16 Tensor Core MMA steps cover the 32-element block (ALL 32 warp lanes execute mma.sync!)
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

    // Store m16n8 output fragment
    auto store_elem = [&](int gm, int gn, float val) {
        if (gm < M && gn < N) {
            size_t idx = static_cast<size_t>(gm) * N + gn;
            if constexpr (std::is_same_v<OutT, float>) {
                y[idx] = accumulate ? (y[idx] + val) : val;
            } else {
                float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                y[idx] = __float2bfloat16(prev + val);
            }
        }
    };
    store_elem(m_base + group,     n_base + tid4 * 2,     d0);
    store_elem(m_base + group,     n_base + tid4 * 2 + 1, d1);
    store_elem(m_base + group + 8, n_base + tid4 * 2,     d2);
    store_elem(m_base + group + 8, n_base + tid4 * 2 + 1, d3);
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
        constexpr int kMaxChunkM = 65535 * 16;
        for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
            int cm = std::min(M - m0, kMaxChunkM);
            dim3 grid((N + 31) / 32, (cm + 15) / 16);
            launch_pdl(tc_batched_gemm_kernel<OutT, 1>, grid, dim3(128), 0, stream,
                       x + static_cast<size_t>(m0) * K, wd, ws,
                       y + static_cast<size_t>(m0) * N, cm, N, K, accumulate);
        }
        return;
    }
    uint8_t* act_fp8 = nullptr;
    uint8_t* act_sc = nullptr;
    if (M > 64 && (K % 64 == 0) && N >= 256 && ((M + 63) / 64 <= 65535) &&
        g_mxfp8_act_scratch.acquire(static_cast<size_t>(M) * K, stream, act_fp8, act_sc)) {
        int qblks = static_cast<int>(((static_cast<int64_t>(M) * (K >> 5)) + 63) / 64);
        quant_bf16_to_mxfp8_row32_kernel<<<qblks, 256, 0, stream>>>(x, act_fp8, act_sc, M, K);
        SPARK_KERNEL_CHECK();
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        launch_pdl(mxfp8_hw_tc_gemm_64x128x64_kernel<OutT, false>, grid, dim3(256), 0, stream,
            act_fp8, act_sc, wd, ws, y, M, N, K, 1, N, accumulate);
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

// High-throughput double-buffered BF16 Tensor Core GEMM for M=9..16 batched decode / verify
// (BM=16, BN=64, BK=32, 256 threads = 8 warps, 12.8 KB SMEM, 100% CUDA-Graph safe).
template <typename OutT>
__global__ void bf16_tc_gemm_16x64x32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    constexpr int BM = 16, BN = 64, BK = 32;
    constexpr int STR = 40;  // 32 + 8 BF16 padding -> zero LDS bank conflicts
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

    auto store_elem = [&](int gm, int gn, float val) {
        if (gm < M && gn < N) {
            size_t idx = static_cast<size_t>(gm) * N + gn;
            if constexpr (std::is_same_v<OutT, float>) {
                y[idx] = accumulate ? (y[idx] + val) : val;
            } else {
                float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                y[idx] = __float2bfloat16(prev + val);
            }
        }
    };
    const int r0 = m0 + grp;
    const int c0 = n0 + wn + t4 * 2;
    store_elem(r0,     c0,     d0);
    store_elem(r0,     c0 + 1, d1);
    store_elem(r0 + 8, c0,     d2);
    store_elem(r0 + 8, c0 + 1, d3);
    pdl_trigger_next();
}

// High-throughput double-buffered BF16 Tensor Core GEMM (BM=64, BN=128, BK=32, 256 threads = 8 warps).
// Cuts DRAM traffic 4x vs 16x32 tile for large-M Vision ViT/Aligner & LLM BF16 projections!
template <typename OutT>
__global__ void bf16_tc_gemm_64x128x32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    constexpr int BM = 64, BN = 128, BK = 32;
    constexpr int STR = 40;  // 32 + 8 BF16 padding -> zero LDS bank conflicts
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm = (wid >> 2) * 32;  // 0 or 32
    const int wn = (wid & 3) * 32;   // 0, 32, 64, 96
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    __shared__ __align__(16) __nv_bfloat16 s_a[2][BM * STR];
    __shared__ __align__(16) __nv_bfloat16 s_b[2][BN * STR];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto issue_stage = [&](int stage, int k_off) {
        // Load s_a: 64 rows x 4 uint4 = 256 uint4 (1 per thread)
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
        // Load s_b: 128 rows x 4 uint4 = 512 uint4 (2 per thread)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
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
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const __nv_bfloat16* ap = &s_a[cur][(wm + mi * 16 + (lane & 15)) * STR + k_sub + ((lane >> 4) * 8)];
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ap));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frag[mi][0]), "=r"(a_frag[mi][1]), "=r"(a_frag[mi][2]), "=r"(a_frag[mi][3])
                             : "r"(addr));
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                const __nv_bfloat16* bp = &s_b[cur][(wn + ni * 8 + (lane & 7)) * STR + k_sub + (((lane >> 3) & 1) * 8)];
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bp));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                      a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    auto store_elem = [&](int gm, int gn, float val) {
        if (gm < M && gn < N) {
            size_t idx = static_cast<size_t>(gm) * N + gn;
            if constexpr (std::is_same_v<OutT, float>) {
                y[idx] = accumulate ? (y[idx] + val) : val;
            } else {
                float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                y[idx] = __float2bfloat16(prev + val);
            }
        }
    };
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m0 + wm + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = n0 + wn + ni * 8 + t4 * 2;
            store_elem(r0, c0,     acc[mi][ni][0]);
            store_elem(r0, c0 + 1, acc[mi][ni][1]);
            store_elem(r1, c0,     acc[mi][ni][2]);
            store_elem(r1, c0 + 1, acc[mi][ni][3]);
        }
    }
    pdl_trigger_next();
}

void release_mxfp8_act_scratch(cudaStream_t stream) {
    g_mxfp8_act_scratch.release(stream);
}

void launch_tc_batched_gemm_bf16(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                 __nv_bfloat16* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (mode == 0 && (K % 32 == 0) &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0)) {
        if (M >= 32 || (M > 16 && N >= 4096)) {
            constexpr int kMaxChunkM = 65535 * 64;
            for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
                int cm = std::min(M - m0, kMaxChunkM);
                dim3 grid((N + 127) / 128, (cm + 63) / 64);
                launch_pdl(bf16_tc_gemm_64x128x32_kernel<__nv_bfloat16>, grid, dim3(256), 0, stream,
                           x + static_cast<size_t>(m0) * K, static_cast<const __nv_bfloat16*>(w),
                           y + static_cast<size_t>(m0) * N, cm, N, K, accumulate);
            }
            return;
        }
        if (M >= 9) {
            dim3 grid((N + 63) / 64, (M + 15) / 16);
            launch_pdl(bf16_tc_gemm_16x64x32_kernel<__nv_bfloat16>, grid, dim3(256), 0, stream,
                       x, static_cast<const __nv_bfloat16*>(w), y, M, N, K, accumulate);
            return;
        }
    }
    constexpr int kMaxChunkM = 65535 * 16;
    for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
        int cm = std::min(M - m0, kMaxChunkM);
        dim3 grid((N + 31) / 32, (cm + 15) / 16);
        const __nv_bfloat16* x_chunk = x + static_cast<size_t>(m0) * K;
        __nv_bfloat16* y_chunk = y + static_cast<size_t>(m0) * N;
        if (mode == 0) {
            launch_pdl(tc_batched_gemm_kernel<__nv_bfloat16, 0>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        } else if (mode == 1) {
            launch_pdl(tc_batched_gemm_kernel<__nv_bfloat16, 1>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        } else {
            launch_pdl(tc_batched_gemm_kernel<__nv_bfloat16, 2>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        }
    }
}

void launch_tc_batched_gemm_f32(const __nv_bfloat16* x, const void* w, const uint8_t* ws,
                                float* y, int M, int N, int K, int mode, bool accumulate, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (mode == 0 && (K % 32 == 0) &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15u) == 0)) {
        if (M >= 32 || (M > 16 && N >= 4096)) {
            constexpr int kMaxChunkM = 65535 * 64;
            for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
                int cm = std::min(M - m0, kMaxChunkM);
                dim3 grid((N + 127) / 128, (cm + 63) / 64);
                launch_pdl(bf16_tc_gemm_64x128x32_kernel<float>, grid, dim3(256), 0, stream,
                           x + static_cast<size_t>(m0) * K, static_cast<const __nv_bfloat16*>(w),
                           y + static_cast<size_t>(m0) * N, cm, N, K, accumulate);
            }
            return;
        }
        if (M >= 9) {
            dim3 grid((N + 63) / 64, (M + 15) / 16);
            launch_pdl(bf16_tc_gemm_16x64x32_kernel<float>, grid, dim3(256), 0, stream,
                       x, static_cast<const __nv_bfloat16*>(w), y, M, N, K, accumulate);
            return;
        }
    }
    constexpr int kMaxChunkM = 65535 * 16;
    for (int m0 = 0; m0 < M; m0 += kMaxChunkM) {
        int cm = std::min(M - m0, kMaxChunkM);
        dim3 grid((N + 31) / 32, (cm + 15) / 16);
        const __nv_bfloat16* x_chunk = x + static_cast<size_t>(m0) * K;
        float* y_chunk = y + static_cast<size_t>(m0) * N;
        if (mode == 0) {
            launch_pdl(tc_batched_gemm_kernel<float, 0>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        } else if (mode == 1) {
            launch_pdl(tc_batched_gemm_kernel<float, 1>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        } else {
            launch_pdl(tc_batched_gemm_kernel<float, 2>, grid, dim3(128), 0, stream, x_chunk, w, ws, y_chunk, cm, N, K, accumulate);
        }
    }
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
    } else if (M <= 32) {
        dim3 grid((total + 63) / 64, (M + 31) / 32);
        launch_pdl(mxfp8_fp8_tc_gemm_kernel<__nv_bfloat16, 32, 64, 2, 4, true>, grid, dim3(256), 0, stream,
            o, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
    } else if (M <= 64) {
        dim3 grid((total + 63) / 64, (M + 63) / 64);
        launch_pdl(mxfp8_fp8_tc_gemm_kernel<__nv_bfloat16, 64, 64, 2, 4, true>, grid, dim3(256), 0, stream,
            o, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
    } else if (M > 64 && (o_lora_rank % 128 == 0) && (group_in_dim % 64 == 0) && ((M + 63) / 64 <= 65535)) {
        const int mg = M * n_local_groups;
        uint8_t* act_fp8 = nullptr;
        uint8_t* act_sc = nullptr;
        if (g_mxfp8_act_scratch.acquire(static_cast<size_t>(mg) * group_in_dim, stream, act_fp8, act_sc)) {
            int qblks = static_cast<int>(((static_cast<int64_t>(mg) * (group_in_dim >> 5)) + 63) / 64);
            quant_bf16_to_mxfp8_row32_kernel<<<qblks, 256, 0, stream>>>(o, act_fp8, act_sc, mg, group_in_dim);
            SPARK_KERNEL_CHECK();
            dim3 grid((total + 127) / 128, (M + 63) / 64);
            launch_pdl(mxfp8_hw_tc_gemm_64x128x64_kernel<__nv_bfloat16, true>, grid, dim3(256), 0, stream,
                act_fp8, act_sc, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
        } else {
            dim3 grid((total + 63) / 64, (M + 127) / 128);
            launch_pdl(mxfp8_fp8_tc_gemm_kernel<__nv_bfloat16, 128, 64, 4, 2, true>, grid, dim3(256), 0, stream,
                o, wd, ws, out, M, total, group_in_dim, n_local_groups, o_lora_rank, false);
        }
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
}  // namespace kernels
}  // namespace spark
