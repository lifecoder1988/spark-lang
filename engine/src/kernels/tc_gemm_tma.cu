#include "gemm_internal.cuh"
#include "moe_internal.cuh"

#include <cuda.h>
#include <algorithm>
#include <array>
#include <mutex>
#include <unordered_map>

namespace spark {
namespace kernels {

namespace {

using namespace detail;

// ============================================================================
// Wave 9A: sm_121a 2D Hardware TMA (cp.async.bulk.tensor.2d) + SWIZZLE_64B
//          128x128x64 MXFP8 Tensor Core GEMM (48.8 KiB SMEM -> 2 CTAs/SM!)
//          + Deterministic Narrow-N Split-K 64x64x64 MXFP8 TC GEMM
// ============================================================================

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
using PfnCuTensorMapEncodeTiled = CUresult (*)(
    CUtensorMap*,
    CUtensorMapDataType,
    cuuint32_t,
    void*,
    const cuuint64_t*,
    const cuuint64_t*,
    const cuuint32_t*,
    const cuuint32_t*,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);

PfnCuTensorMapEncodeTiled resolve_tma_encode_fn() {
    static PfnCuTensorMapEncodeTiled fn = []() -> PfnCuTensorMapEncodeTiled {
        void* sym = nullptr;
        cudaDriverEntryPointQueryResult st{};
        cudaError_t err = cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st);
        if (err != cudaSuccess || st != cudaDriverEntryPointSuccess || sym == nullptr) {
            cudaGetLastError();
            return nullptr;
        }
        return reinterpret_cast<PfnCuTensorMapEncodeTiled>(sym);
    }();
    return fn;
}

struct TmaDescKey {
    const void* ptr = nullptr;
    int rows = 0;
    int cols = 0;
    uint16_t tile_m = 128;
    uint16_t tile_k = 64;
    bool operator==(const TmaDescKey& o) const noexcept {
        return ptr == o.ptr && rows == o.rows && cols == o.cols &&
               tile_m == o.tile_m && tile_k == o.tile_k;
    }
};

struct TmaDescCache {
    static constexpr size_t kSets = 512;
    static constexpr size_t kWays = 4;  // 2048-entry 4-way set-associative O(1) cache (zero 40-layer thrash!)
    std::mutex mu;
    std::array<TmaDescKey, kSets * kWays> keys{};
    std::array<CUtensorMap, kSets * kWays> vals{};
    std::array<uint8_t, kSets * kWays> valid{};
    std::array<uint8_t, kSets> next_way{};

    static size_t set_index(const TmaDescKey& k) noexcept {
        uint64_t h = reinterpret_cast<uintptr_t>(k.ptr) >> 4;
        h ^= (static_cast<uint64_t>(static_cast<uint32_t>(k.rows)) * 0x9E3779B97F4A7C15ULL);
        h ^= (static_cast<uint64_t>(static_cast<uint32_t>(k.cols)) * 0xBF58476D1CE4E5B9ULL);
        h ^= (static_cast<uint64_t>(k.tile_m) << 16) ^ static_cast<uint64_t>(k.tile_k);
        h ^= (h >> 30);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= (h >> 27);
        return static_cast<size_t>(h & (kSets - 1u));
    }

    bool get_or_encode(const void* ptr, int rows, int cols, CUtensorMap& out,
                       uint32_t tile_m = 128u, uint32_t tile_k = 64u) {
        auto encode_fn = resolve_tma_encode_fn();
        if (!encode_fn || !ptr || rows <= 0 || cols <= 0 || (cols % static_cast<int>(tile_k)) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) return false;
        const TmaDescKey key{ptr, rows, cols, static_cast<uint16_t>(tile_m), static_cast<uint16_t>(tile_k)};
        const size_t set_id = set_index(key);
        const size_t base = set_id * kWays;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (size_t w = 0; w < kWays; ++w) {
                if (valid[base + w] && keys[base + w] == key) {
                    out = vals[base + w];
                    return true;
                }
            }
        }
        CUtensorMap tm{};
        cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
        cuuint64_t gstr[1] = {static_cast<cuuint64_t>(cols)};
        cuuint32_t bdim[2] = {tile_k, tile_m};
        cuuint32_t estr[2] = {1u, 1u};
        CUresult res = encode_fn(
            &tm,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2u,
            const_cast<void*>(ptr),
            gdim,
            gstr,
            bdim,
            estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            (tile_k == 64u) ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (res != CUDA_SUCCESS) return false;
        {
            std::lock_guard<std::mutex> lk(mu);
            size_t slot = base + (next_way[set_id] & (kWays - 1u));
            for (size_t w = 0; w < kWays; ++w) {
                if (!valid[base + w]) { slot = base + w; break; }
            }
            keys[slot] = key;
            vals[slot] = tm;
            valid[slot] = 1u;
            next_way[set_id] = static_cast<uint8_t>((next_way[set_id] + 1u) & (kWays - 1u));
        }
        out = tm;
        return true;
    }
};

TmaDescCache g_tma_desc_cache;
#endif

static __device__ __forceinline__ void tma_mbar_init(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
#else
    (void)mbar; (void)count;
#endif
}

static __device__ __forceinline__ void tma_mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

static __device__ __forceinline__ void tma_mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
#else
    (void)mbar; (void)tx_bytes;
#endif
}

static __device__ __forceinline__ void tma_load_2d_u8(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1) : "memory");
#else
    (void)smem_dst; (void)tmap; (void)mbar; (void)c0; (void)c1;
#endif
}

static __device__ __forceinline__ void tma_mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        "  .reg .pred P1;\n"
        "$L_tma_wait_%=:\n"
        "  mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 10000000;\n"
        "  @!P1 bra $L_tma_wait_%=;\n"
        "}\n" :: "r"(addr), "r"(phase) : "memory");
#else
    (void)mbar; (void)phase;
#endif
}

template <typename OutT>
static __device__ __forceinline__ void tc_store_out_pair(
    OutT* __restrict__ y, int gm, int gn0, int M, int N, float v0, float v1, bool accumulate) {
    if (gm >= M) return;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        if (!accumulate && (gn0 + 1) < N) {
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(gm) * N + gn0);
            *dst2 = __floats2bfloat162_rn(v0, v1);
            return;
        }
    } else if constexpr (std::is_same_v<OutT, float>) {
        if (!accumulate && (gn0 + 1) < N) {
            float2* dst2 = reinterpret_cast<float2*>(y + static_cast<size_t>(gm) * N + gn0);
            *dst2 = make_float2(v0, v1);
            return;
        }
    }
    tc_store_out_elem(y, gm, gn0, M, N, v0, accumulate);
    tc_store_out_elem(y, gm, gn0 + 1, M, N, v1, accumulate);
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
// 2D TMA SWIZZLE_64B MXFP8 128x128x64 TC GEMM: 48.8 KiB SMEM -> 2 CTAs/SM on GB10 (99 KiB SMEM/SM)!
template <typename OutT>
__global__ void __launch_bounds__(256, 2) mxfp8_hw_tc_gemm_128x128x64_tma_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ w_scale,
    OutT* __restrict__ y,
    int M, int N, int K,
    bool accumulate) {
    constexpr int BM = 128, BN = 128, BK = 64, ST = 3;
    constexpr uint32_t kTxBytes = static_cast<uint32_t>(BM * BK + BN * BK);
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
    const int k_blocks = K >> 5, num_k = K >> 6;
    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    uint8_t* sA_base = dyn_smem;
    uint8_t* sB_base = dyn_smem + ST * BM * BK;
    auto sSA = reinterpret_cast<uint8_t (*)[BM][2]>(dyn_smem + ST * (BM + BN) * BK);
    auto sSB = reinterpret_cast<uint8_t (*)[4][2]>(dyn_smem + ST * (BM + BN) * BK + ST * BM * 2);
    auto mbar = reinterpret_cast<uint64_t*>(dyn_smem + ST * (BM + BN) * BK + ST * BM * 2 + ST * 4 * 2);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < ST; ++s) tma_mbar_init(&mbar[s], 1u);
        tma_mbar_fence_init();
    }
    __syncthreads();

    auto issue_stage = [&](int k_iter, int st) __attribute__((always_inline)) {
        const int k0 = k_iter << 6, kb0 = k_iter << 1;
        if (tid == 0) {
            tma_mbar_expect_tx(&mbar[st], kTxBytes);
            tma_load_2d_u8(sA_base + st * BM * BK, &tmap_a, &mbar[st], k0, mb);
            tma_load_2d_u8(sB_base + st * BN * BK, &tmap_b, &mbar[st], k0, nb);
        }
        {
            const int r = tid >> 1, ks = tid & 1;
            sSA[st][r][ks] = (mb + r < M)
                ? __ldg(x_sc + static_cast<size_t>(mb + r) * k_blocks + kb0 + ks)
                : 127u;
        }
        if (tid < 8) {
            const int sb_r = (nb >> 5) + (tid >> 1), ks = tid & 1;
            sSB[st][tid >> 1][ks] = (sb_r * 32 < N)
                ? __ldg(w_scale + static_cast<size_t>(sb_r) * k_blocks + kb0 + ks)
                : 255u;
        }
    };

    float acc[2][8][4] = {};
    pdl_wait_producer();
    if (num_k > 0) issue_stage(0, 0);
    if (num_k > 1) issue_stage(1, 1);
    __syncthreads();

    int cur = 0;
    uint32_t phase = 0u;
    for (int ki = 0; ki < num_k; ++ki) {
        if (ki + 2 < num_k) {
            const int st_pf = (cur + 2 >= ST) ? (cur + 2 - ST) : (cur + 2);
            issue_stage(ki + 2, st_pf);
        }
        tma_mbar_wait_parity(&mbar[cur], phase);
        const uint8_t* sA_cur = sA_base + cur * BM * BK;
        const uint8_t* sB_cur = sB_base + cur * BN * BK;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 32;
            uint32_t a_frag[2][4], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r_a = wm + mi * 16 + (lane & 15);
                const int c_a = (ko + (lane >> 4) * 16) ^ (((r_a >> 1) & 3) << 4);
                moe_ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                sA_cur + r_a * BK + c_a);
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
                    const int r_b = n_tile + (lane & 7);
                    const int c_b = (ko + ((lane >> 3) & 1) * 16) ^ (((r_b >> 1) & 3) << 4);
                    moe_ldmatrix_x2(b0, b1, sB_cur + r_b * BK + c_b);
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_mxf8_m16n8k32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                      a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                                      b0, b1, sfa[mi], sfb);
                }
            }
        }
        __syncthreads();
        if (++cur == ST) { cur = 0; phase ^= 1u; }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = mb + wm + mi * 16 + grp, gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int gn0 = nb + wn + ni * 8 + t4 * 2;
            tc_store_out_pair(y, gm0, gn0, M, N, acc[mi][ni][0], acc[mi][ni][1], accumulate);
            tc_store_out_pair(y, gm1, gn0, M, N, acc[mi][ni][2], acc[mi][ni][3], accumulate);
        }
    }
    pdl_trigger_next();
}
#endif

// ============================================================================
// Deterministic Narrow-N Split-K 64x64x64 MXFP8 TC GEMM (saturates 48 SMs!)
// ============================================================================

struct SplitKTcScratch {
    std::mutex mu;
    struct Entry { float* buf = nullptr; size_t cap = 0; };
    std::unordered_map<uintptr_t, Entry> map;

    float* acquire(size_t n_floats, cudaStream_t stream) {
        const uintptr_t key = reinterpret_cast<uintptr_t>(stream);
        std::lock_guard<std::mutex> lk(mu);
        auto& e = map[key];
        if (e.cap < n_floats) {
            if (e.buf) {
                cudaStreamSynchronize(stream);
                cudaFree(e.buf);
                e.buf = nullptr;
                e.cap = 0;
            }
            size_t alloc_f = std::max(n_floats, static_cast<size_t>(1ULL << 20));
            if (cudaMalloc(&e.buf, alloc_f * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            e.cap = alloc_f;
        }
        return e.buf;
    }

    void release(cudaStream_t stream) {
        const uintptr_t key = reinterpret_cast<uintptr_t>(stream);
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(key);
        if (it != map.end()) {
            if (it->second.buf) cudaFree(it->second.buf);
            map.erase(it);
        }
    }
};

SplitKTcScratch g_splitk_tc_scratch;

__global__ void __launch_bounds__(256, 2) mxfp8_hw_tc_gemm_64x64x64_splitk_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ partial_out,
    int M, int N, int K,
    int split_k) {
    constexpr int BM = 64, BN = 64, BK = 64, ST = 3;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int wm = (wid >> 1) * 16;  // 0, 16, 32, 48
    const int wn = (wid & 1) * 32;   // 0, 32
    const int mb = static_cast<int>(blockIdx.y) * BM;
    const int nb = static_cast<int>(blockIdx.x) * BN;
    const int sk = static_cast<int>(blockIdx.z);
    const int k_blocks = K >> 5, num_k = K >> 6;
    const int k_per_sk = (num_k + split_k - 1) / split_k;
    const int k_beg = sk * k_per_sk;
    const int k_end = min(num_k, k_beg + k_per_sk);
    if (k_beg >= k_end) return;

    const int sf_row_off = (t4 & 1) ? (grp + 8) : grp;
    __shared__ __align__(16) uint8_t sA[ST][BM][BK];
    __shared__ __align__(16) uint8_t sB[ST][BN][BK];
    __shared__ uint8_t sSA[ST][BM][2];
    __shared__ uint8_t sSB[ST][2][2];

    const int ar = tid >> 2, ac = (tid & 3) * 16;
    const int ac_swz = ac ^ ((ar & 3) << 4);
    const bool valid_a = (mb + ar < M);
    const bool valid_b = (nb + ar < N);

    auto load_stage = [&](int k_iter, int st) __attribute__((always_inline)) {
        const int k0 = k_iter << 6, kb0 = k_iter << 1;
        if (valid_a) qg_cp_async16(&sA[st][ar][ac_swz], x_fp8 + static_cast<size_t>(mb + ar) * K + k0 + ac);
        else *reinterpret_cast<uint4*>(&sA[st][ar][ac_swz]) = make_uint4(0u, 0u, 0u, 0u);
        if (valid_b) qg_cp_async16(&sB[st][ar][ac_swz], w + static_cast<size_t>(nb + ar) * K + k0 + ac);
        else *reinterpret_cast<uint4*>(&sB[st][ar][ac_swz]) = make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128) {
            const int r = tid >> 1, ks = tid & 1;
            sSA[st][r][ks] = (mb + r < M) ? __ldg(x_sc + static_cast<size_t>(mb + r) * k_blocks + kb0 + ks) : 127u;
        }
        if (tid < 4) {
            const int sb_idx = tid >> 1, ks = tid & 1;
            const int sb_r = (nb >> 5) + sb_idx;
            sSB[st][sb_idx][ks] = (sb_r * 32 < N) ? __ldg(w_scale + static_cast<size_t>(sb_r) * k_blocks + kb0 + ks) : 255u;
        }
        qg_cp_async_commit();
    };

    float acc[4][4] = {};
    pdl_wait_producer();
    load_stage(k_beg, 0);
    int cur = 0;
    for (int ki = k_beg; ki < k_end; ++ki) {
        const int nxt = (cur + 1 == ST) ? 0 : (cur + 1);
        if (ki + 1 < k_end) { load_stage(ki + 1, nxt); qg_cp_async_wait<1>(); }
        else qg_cp_async_wait<0>();
        __syncthreads();

        const int sb_slot = wn >> 5;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 32;
            const int r0 = wm + grp, r1 = r0 + 8;
            const int swz0 = (r0 & 3) << 4;
            const int c0 = ko + t4 * 4;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][c0 ^ swz0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][c0 ^ swz0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[cur][r0][(c0 + 16) ^ swz0]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[cur][r1][(c0 + 16) ^ swz0]);
            const uint32_t sfa = static_cast<uint32_t>(sSA[cur][wm + sf_row_off][ks]);
            const uint32_t raw_sfb = static_cast<uint32_t>(sSB[cur][sb_slot][ks]);
            const bool zero_b = (raw_sfb == 255u);
            const uint32_t sfb = zero_b ? 127u : raw_sfb;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n0 = wn + ni * 8 + grp;
                const int swzb = (n0 & 3) << 4;
                const uint32_t b0 = zero_b ? 0u : *reinterpret_cast<const uint32_t*>(&sB[cur][n0][c0 ^ swzb]);
                const uint32_t b1 = zero_b ? 0u : *reinterpret_cast<const uint32_t*>(&sB[cur][n0][(c0 + 16) ^ swzb]);
                mma_mxf8_m16n8k32(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        cur = nxt;
    }

    float* p_dst = partial_out + static_cast<size_t>(sk) * M * N;
    const int gm0 = mb + wm + grp, gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn0 = nb + wn + ni * 8 + t4 * 2;
        tc_store_out_pair(p_dst, gm0, gn0, M, N, acc[ni][0], acc[ni][1], false);
        tc_store_out_pair(p_dst, gm1, gn0, M, N, acc[ni][2], acc[ni][3], false);
    }
    pdl_trigger_next();
}

template <typename OutT>
__global__ void mxfp8_splitk_reduce_kernel(
    const float* __restrict__ partial,
    OutT* __restrict__ y,
    size_t total_elems,
    int split_k,
    bool accumulate) {
    pdl_wait_producer();
    const size_t idx2 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx = idx2 * 2u;
    if (idx >= total_elems) { pdl_trigger_next(); return; }
    if (idx + 1u < total_elems) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < split_k; ++k) {
            float2 v = *reinterpret_cast<const float2*>(partial + static_cast<size_t>(k) * total_elems + idx);
            s0 += v.x;
            s1 += v.y;
        }
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            if (accumulate) {
                float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(y + idx));
                s0 += p.x;
                s1 += p.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(y + idx) = __floats2bfloat162_rn(s0, s1);
        } else {
            if (accumulate) {
                float2 p = *reinterpret_cast<const float2*>(y + idx);
                s0 += p.x;
                s1 += p.y;
            }
            *reinterpret_cast<float2*>(y + idx) = make_float2(s0, s1);
        }
    } else {
        float s0 = 0.0f;
        for (int k = 0; k < split_k; ++k) s0 += partial[static_cast<size_t>(k) * total_elems + idx];
        gemm_store_idx(y, idx, s0, accumulate);
    }
    pdl_trigger_next();
}

template <typename OutT>
bool try_launch_tma_128x128_impl(
    const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd, const uint8_t* ws,
    OutT* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    if (M < 256 || N < 256 || (K % 64) != 0 || ((M + 127) / 128 > 65535)) return false;
    static const bool arch_ok = []() {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 9;
    }();
    if (!arch_ok) return false;
    constexpr int kSmemTma = 50048;  // 48.875 KiB -> 2 CTAs/SM on GB10 (99 KiB SMEM/SM)
    static const bool smem_ok = []() {
        cudaError_t err = cudaFuncSetAttribute(
            mxfp8_hw_tc_gemm_128x128x64_tma_kernel<OutT>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemTma);
        if (err != cudaSuccess) { cudaGetLastError(); return false; }
        return true;
    }();
    if (!smem_ok) return false;
    CUtensorMap tm_a{}, tm_b{};
    if (!g_tma_desc_cache.get_or_encode(act_fp8, M, K, tm_a) ||
        !g_tma_desc_cache.get_or_encode(wd, N, K, tm_b)) {
        return false;
    }
    dim3 grid((N + 127) / 128, (M + 127) / 128);
    launch_pdl(mxfp8_hw_tc_gemm_128x128x64_tma_kernel<OutT>, grid, dim3(256), kSmemTma, stream,
               tm_a, tm_b, act_sc, ws, y, M, N, K, accumulate);
    return true;
#else
    (void)act_fp8; (void)act_sc; (void)wd; (void)ws; (void)y; (void)M; (void)N; (void)K; (void)accumulate; (void)stream;
    return false;
#endif
}

template <typename OutT>
bool try_launch_splitk_64x64_impl(
    const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd, const uint8_t* ws,
    OutT* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    if (M < 64 || M > 1024 || N < 128 || N > 1536 || K < 2048 || (K % 256) != 0) return false;
    const int base_tiles = ((N + 63) / 64) * ((M + 63) / 64);
    if (base_tiles >= 48) return false;
    const int num_k = K >> 6;
    int split_k = (base_tiles <= 12 && num_k >= 32) ? 8 : 4;
    const size_t mn = static_cast<size_t>(M) * N;
    while (split_k > 2 && mn * static_cast<size_t>(split_k) * sizeof(float) > (32ULL << 20)) {
        split_k >>= 1;
    }
    if (split_k < 2 || num_k < split_k * 4) return false;
    float* partial = g_splitk_tc_scratch.acquire(mn * static_cast<size_t>(split_k), stream);
    if (!partial) return false;
    dim3 grid((N + 63) / 64, (M + 63) / 64, split_k);
    launch_pdl(mxfp8_hw_tc_gemm_64x64x64_splitk_kernel, grid, dim3(256), 0, stream,
               act_fp8, act_sc, wd, ws, partial, M, N, K, split_k);
    const int red_blks = static_cast<int>((((mn + 1u) / 2u) + 255u) / 256u);
    launch_pdl(mxfp8_splitk_reduce_kernel<OutT>, dim3(red_blks), dim3(256), 0, stream,
               partial, y, mn, split_k, accumulate);
    return true;
}

}  // namespace

namespace detail {

bool try_launch_mxfp8_tma_or_splitk_bf16(
    const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd, const uint8_t* ws,
    __nv_bfloat16* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    if (try_launch_splitk_64x64_impl<__nv_bfloat16>(act_fp8, act_sc, wd, ws, y, M, N, K, accumulate, stream)) {
        return true;
    }
    return try_launch_tma_128x128_impl<__nv_bfloat16>(act_fp8, act_sc, wd, ws, y, M, N, K, accumulate, stream);
}

bool try_launch_mxfp8_tma_or_splitk_f32(
    const uint8_t* act_fp8, const uint8_t* act_sc, const uint8_t* wd, const uint8_t* ws,
    float* y, int M, int N, int K, bool accumulate, cudaStream_t stream) {
    if (try_launch_splitk_64x64_impl<float>(act_fp8, act_sc, wd, ws, y, M, N, K, accumulate, stream)) {
        return true;
    }
    return try_launch_tma_128x128_impl<float>(act_fp8, act_sc, wd, ws, y, M, N, K, accumulate, stream);
}

void release_mxfp8_tma_scratch(cudaStream_t stream) {
    g_splitk_tc_scratch.release(stream);
}

}  // namespace detail
}  // namespace kernels
}  // namespace spark
