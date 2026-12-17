#pragma once

#include "spark/kernels.cuh"
#include "spark/exl3_codebook.cuh"
#include "spark/memory.hpp"
#include "spark/pdl.cuh"

#include <cuda_fp16.h>
#include <atomic>
#include <climits>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace spark {
namespace kernels {

namespace detail {

__device__ static const float kMoeFP4Table[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float moe_ue8m0_decode(uint8_t u) {
    return (u == 255) ? 0.0f : __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ float moe_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float moe_fwht16(float v, int lane16) {
    const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    #pragma unroll
    for (int stride = 1; stride < 16; stride <<= 1) {
        float peer = __shfl_xor_sync(hw_mask, v, stride);
        v = (lane16 & stride) ? (peer - v) : (v + peer);
    }
    return v * 0.25f;
}

__device__ __forceinline__ uint4 moe_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void moe_extract_smem_u32x2(
    const uint32_t* st, int n_words, int bit_off, uint32_t& lo, uint32_t& hi) {
    int wi = bit_off >> 5;
    int br = bit_off & 31;
    uint32_t w0 = st[wi];
    uint32_t w1 = (wi + 1 < n_words) ? st[wi + 1] : 0u;
    uint32_t w2 = (wi + 2 < n_words) ? st[wi + 2] : 0u;
    lo = __funnelshift_r(w0, w1, br);
    hi = __funnelshift_r(w1, w2, br);
}

__device__ __forceinline__ uint64_t moe_extract_smem_u64(const uint32_t* st, int n_words, int bit_off) {
    uint32_t lo, hi;
    moe_extract_smem_u32x2(st, n_words, bit_off, lo, hi);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

// High-bandwidth 128-bit vectorized MXFP4 matvec for 1 output row on 1 warp (32 lanes).
__device__ __forceinline__ float warp_mxfp4_row(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wp,
    const uint8_t* __restrict__ ws,
    int row_n,
    int K,
    int lane) {
    const uint4* wn16 = reinterpret_cast<const uint4*>(wp + static_cast<size_t>(row_n) * (K >> 1));
    const int k_blocks = K >> 5;
    const uint8_t* srow = ws + static_cast<size_t>(row_n) * k_blocks;
    const uint4* xm8 = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int kb = lane; kb < k_blocks; kb += 32) {
        uint4 pk = __ldg(wn16 + kb);
        float sc = moe_ue8m0_decode(__ldg(srow + kb));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
        float blk_acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 xv = xm8[kb * 4 + g];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t byte_v = pb[g * 4 + j];
                float2 xf = __bfloat1622float2(x2[j]);
                blk_acc = fmaf(xf.x, __ldg(&kMoeFP4Table[byte_v & 0x0Fu]), blk_acc);
                blk_acc = fmaf(xf.y, __ldg(&kMoeFP4Table[(byte_v >> 4) & 0x0Fu]), blk_acc);
            }
        }
        acc = fmaf(blk_acc, sc, acc);
    }
    return moe_warp_sum(acc);
}

template <int MAX_G>
__device__ __forceinline__ void warp_mxfp4_row_grouped(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ row_ids,
    int cnt,
    const uint8_t* __restrict__ wp,
    const uint8_t* __restrict__ ws,
    int row_n,
    int K,
    int lane,
    float out[MAX_G]) {
    if (cnt == 1) {
        out[0] = warp_mxfp4_row(x + static_cast<size_t>(row_ids[0]) * K, wp, ws, row_n, K, lane);
        return;
    }
    const uint4* wn16 = reinterpret_cast<const uint4*>(wp + static_cast<size_t>(row_n) * (K >> 1));
    const int k_blocks = K >> 5;
    const uint8_t* srow = ws + static_cast<size_t>(row_n) * k_blocks;

    float acc[MAX_G];
    #pragma unroll
    for (int j = 0; j < MAX_G; ++j) acc[j] = 0.0f;

    for (int kb = lane; kb < k_blocks; kb += 32) {
        uint4 pk = __ldg(wn16 + kb);
        float sc = moe_ue8m0_decode(__ldg(srow + kb));
        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pk);
        float w_dec[32];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint8_t bv = pb[i];
            w_dec[i * 2]     = __ldg(&kMoeFP4Table[bv & 0x0Fu]) * sc;
            w_dec[i * 2 + 1] = __ldg(&kMoeFP4Table[(bv >> 4) & 0x0Fu]) * sc;
        }
        #pragma unroll
        for (int j = 0; j < MAX_G; ++j) {
            if (j < cnt) {
                const uint4* xm8 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row_ids[j]) * K);
                float s = acc[j];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint4 xv = __ldg(xm8 + kb * 4 + g);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 xf = __bfloat1622float2(x2[k]);
                        s = fmaf(xf.x, w_dec[g * 8 + k * 2], s);
                        s = fmaf(xf.y, w_dec[g * 8 + k * 2 + 1], s);
                    }
                }
                acc[j] = s;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < MAX_G; ++j) {
        if (j < cnt) out[j] = moe_warp_sum(acc[j]);
    }
}

// 4-Warp Split-K Coalesced Row-Trellis EXL3 + 16-pt RHT evaluator for 16 output rows (nt) per block!
template <int ROW_BITS_T>
__device__ __forceinline__ float block_exl3_tile16(
    const __nv_bfloat16* __restrict__ x,
    const void* w_data,
    const void* w_scale,
    const void* w_aux,
    uint32_t bpw_x100,
    uint32_t flags,
    int nt,
    int N,
    int K,
    int warp_id,
    int lane,
    float s_xrot[4][2][16],
    uint32_t s_tile[4][2][32],
    float s_red[4][16]) {
    int lane16 = lane & 15;
    int half_warp = lane >> 4;
    const uint8_t* tiles = static_cast<const uint8_t*>(w_data);
    const __half* scales = static_cast<const __half*>(w_scale);
    const int8_t* su = (w_aux && (flags & 1u)) ? static_cast<const int8_t*>(w_aux) : nullptr;
    const int8_t* sv = su ? (su + N) : nullptr;

    const int n_tiles_k = K >> 4;
    const int row_bits  = (ROW_BITS_T > 0) ? ROW_BITS_T : ((16 * static_cast<int>(bpw_x100)) / 100);
    const int tile_bytes = (16 * row_bits) >> 3;
    const int n_words    = tile_bytes >> 2;
    const size_t row_tile_base = static_cast<size_t>(nt) * n_tiles_k;
    const int hw_id = warp_id * 2 + half_warp;

    float y_rot = 0.0f;
    for (int kt = hw_id; kt < n_tiles_k; kt += 8) {
        float xv = __bfloat162float(x[kt * 16 + lane16]);
        if (sv) xv *= static_cast<float>(sv[kt * 16 + lane16]);
        s_xrot[warp_id][half_warp][lane16] = moe_fwht16(xv, lane16);

        size_t tidx = row_tile_base + kt;
        const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tiles + tidx * tile_bytes);
        uint32_t* st = s_tile[warp_id][half_warp];
        if (lane16 < n_words) st[lane16] = __ldg(t32 + lane16);
        if (lane16 + 16 < n_words) st[lane16 + 16] = __ldg(t32 + lane16 + 16);
        __syncwarp(half_warp ? 0xFFFF0000u : 0x0000FFFFu);

        float sc = __half2float(__ldg(scales + tidx));
        uint64_t rword = moe_extract_smem_u64(st, n_words, lane16 * row_bits);

        const float* xr = s_xrot[warp_id][half_warp];
        uint32_t state = kExl3InitState;
        float dot = 0.0f;
        if constexpr (ROW_BITS_T > 0) {
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int prev_b = exl3_col_bit_offset(c, ROW_BITS_T);
                const int next_b = exl3_col_bit_offset(c + 1, ROW_BITS_T);
                const int kbits  = next_b - prev_b;
                const uint32_t mask = (1u << kbits) - 1u;
                uint32_t bits = static_cast<uint32_t>(rword >> prev_b) & mask;
                state = ((state << kbits) | bits) & 0xFFFFu;
                dot = fmaf(exl3_lut_decode(state), xr[c], dot);
            }
        } else {
            int prev_b = 0;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                int next_b = exl3_col_bit_offset(c + 1, row_bits);
                int kbits  = next_b - prev_b;
                uint32_t bits = static_cast<uint32_t>((rword >> prev_b) & ((1ULL << kbits) - 1ULL));
                prev_b = next_b;
                state = ((state << kbits) | bits) & 0xFFFFu;
                dot = fmaf(exl3_lut_decode(state), xr[c], dot);
            }
        }
        y_rot = fmaf(dot, sc, y_rot);
    }

    y_rot += __shfl_down_sync(0xffffffff, y_rot, 16);
    if (half_warp == 0) s_red[warp_id][lane16] = y_rot;
    __syncthreads();

    float yv = 0.0f;
    if (warp_id == 0) {
        float tot = (half_warp == 0)
            ? (s_red[0][lane16] + s_red[1][lane16] + s_red[2][lane16] + s_red[3][lane16])
            : 0.0f;
        yv = moe_fwht16(tot, lane16);
        if (half_warp == 0 && su && (nt * 16 + lane16) < N) {
            yv *= static_cast<float>(su[nt * 16 + lane16]);
        }
    }
    __syncthreads();
    return yv;
}

// ============================================================================
// High-Bandwidth 228+ GB/s Double-Buffered 128-bit Coalesced EXL3 MoE Engine (256 threads/block)
// + Singleton (cnt=1, REG:40) vs Grouped (cnt=2..4, ~48 regs) Zero-Sync GPU Split!
// ============================================================================
struct MoeGroupScratch {
    static constexpr int MAX_SLOTS = 4096;     // Covers up to M=682, topk=6 for grouped g2/g4 prefill!
    static constexpr int MAX_DET_SLOTS = 256;  // Deterministic per-slot w2 scratch (<= 5.2 MB @ D=5120, zero atomicAdd!)
    static constexpr int MAX_G = 4;
    // Generic/MXFP4 grouped slots
    int32_t* d_n_groups = nullptr;
    int32_t* d_group_local_e = nullptr;
    int32_t* d_group_cnt = nullptr;
    int32_t* d_group_slots = nullptr;
    int32_t* d_group_toks = nullptr;
    // EXL3 3-way split: singletons (cnt==1), pairs (cnt==2), wide groups (cnt=3..4)
    int32_t* d_n_s1 = nullptr;
    int32_t* d_s1_local_e = nullptr;
    int32_t* d_s1_slot = nullptr;
    int32_t* d_s1_tok = nullptr;
    int32_t* d_n_g2 = nullptr;
    int32_t* d_g2_local_e = nullptr;
    int32_t* d_g2_slots = nullptr;
    int32_t* d_g2_toks = nullptr;
    int32_t* d_n_g4 = nullptr;
    int32_t* d_g4_local_e = nullptr;
    int32_t* d_g4_cnt = nullptr;
    int32_t* d_g4_slots = nullptr;
    int32_t* d_g4_toks = nullptr;

    // Persistent immutable base deterministic per-slot w2 output buffer [MAX_DET_SLOTS, 5120] FP32
    // (allocated ONCE and never freed/resized so captured decode/verify CUDA Graphs stay valid!)
    static constexpr size_t kBaseSlotYFloats = static_cast<size_t>(MAX_DET_SLOTS) * 5120ULL;
    float* d_slot_y_base = nullptr;
    float* d_slot_y_large = nullptr;
    size_t slot_y_large_cap = 0;

    // Persistent zero-sync GPU counting-sort + tile descriptors for EXL3 FP8 TC Prefill (< 256 KB @ M=4096)
    int32_t* d_tc_counts = nullptr;
    int32_t* d_tc_offsets = nullptr;
    int32_t* d_tc_cursor = nullptr;
    int32_t* d_tc_num_tiles = nullptr;
    int32_t* d_tc_sorted_tok = nullptr;
    int32_t* d_tc_sorted_e = nullptr;
    float* d_tc_sorted_w = nullptr;
    int32_t* d_tc_tile_e = nullptr;
    int32_t* d_tc_tile_m0 = nullptr;
    int32_t* d_tc_tile_mc = nullptr;
    uint8_t* d_tc_x_fp8 = nullptr;
    uint8_t* d_tc_x_sc = nullptr;
    size_t tc_x_cap = 0;
    int tc_exp_cap = 0;
    int tc_slot_cap = 0;
    int tc_tile_cap = 0;

    // Persistent non-blocking fork-join streams/events for concurrent s1/g2/g4 EXL3 execution (CUDA Graph safe!)
    cudaStream_t s_g2 = nullptr;
    cudaStream_t s_g4 = nullptr;
    cudaEvent_t ev_split = nullptr;
    cudaEvent_t ev_g2_done = nullptr;
    cudaEvent_t ev_g4_done = nullptr;

    std::atomic<bool> inited{false};
    std::atomic<bool> base_slot_y_ready{false};
    std::mutex mu;

    static void check_not_capturing(cudaStream_t stream, const char* what) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
            throw std::runtime_error(std::string("MoeGroupScratch: cannot allocate ") + what + " during CUDA Graph capture");
        }
    }

    void ensure(cudaStream_t stream) {
        if (inited.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu);
        if (inited.load(std::memory_order_relaxed)) return;
        check_not_capturing(stream, "group buffers");
        SPARK_CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_group_local_e, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_group_cnt, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_group_slots, MAX_SLOTS * MAX_G * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_group_toks, MAX_SLOTS * MAX_G * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_n_s1, sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_s1_local_e, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_s1_slot, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_s1_tok, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_n_g2, sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g2_local_e, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g2_slots, MAX_SLOTS * 2 * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g2_toks, MAX_SLOTS * 2 * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_n_g4, sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g4_local_e, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g4_cnt, MAX_SLOTS * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g4_slots, MAX_SLOTS * MAX_G * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaMalloc(&d_g4_toks, MAX_SLOTS * MAX_G * sizeof(int32_t)));
        SPARK_CUDA_CHECK(cudaStreamCreateWithFlags(&s_g2, cudaStreamNonBlocking));
        SPARK_CUDA_CHECK(cudaStreamCreateWithFlags(&s_g4, cudaStreamNonBlocking));
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_split, cudaEventDisableTiming));
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_g2_done, cudaEventDisableTiming));
        SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_g4_done, cudaEventDisableTiming));
        inited.store(true, std::memory_order_release);
    }
    float* ensure_slot_y(size_t need_floats, cudaStream_t stream) {
        if (need_floats <= kBaseSlotYFloats) {
            if (base_slot_y_ready.load(std::memory_order_acquire)) return d_slot_y_base;
            std::lock_guard<std::mutex> lk(mu);
            if (!base_slot_y_ready.load(std::memory_order_relaxed)) {
                check_not_capturing(stream, "d_slot_y_base");
                SPARK_CUDA_CHECK(cudaMalloc(&d_slot_y_base, kBaseSlotYFloats * sizeof(float)));
                base_slot_y_ready.store(true, std::memory_order_release);
            }
            return d_slot_y_base;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (need_floats > slot_y_large_cap || !d_slot_y_large) {
            check_not_capturing(stream, "d_slot_y_large");
            if (d_slot_y_large) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaFree(d_slot_y_large);
                d_slot_y_large = nullptr;
                slot_y_large_cap = 0;
            }
            SPARK_CUDA_CHECK(cudaMalloc(&d_slot_y_large, need_floats * sizeof(float)));
            slot_y_large_cap = need_floats;
        }
        return d_slot_y_large;
    }
    void ensure_tc_prefill(int n_exp, int n_slots, int max_tiles, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        bool synced = false;
        auto sync_once = [&]() {
            if (!synced) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                synced = true;
            }
        };
        if (n_exp > tc_exp_cap) {
            check_not_capturing(stream, "tc_exp");
            if (d_tc_counts) {
                sync_once();
                cudaFree(d_tc_counts); d_tc_counts = nullptr;
                cudaFree(d_tc_offsets); d_tc_offsets = nullptr;
                cudaFree(d_tc_cursor); d_tc_cursor = nullptr;
                cudaFree(d_tc_num_tiles); d_tc_num_tiles = nullptr;
                tc_exp_cap = 0;
            }
            int new_cap = std::max(n_exp, 512);
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_counts, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_offsets, (new_cap + 1) * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_cursor, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_num_tiles, sizeof(int32_t)));
            tc_exp_cap = new_cap;
        }
        if (n_slots > tc_slot_cap) {
            check_not_capturing(stream, "tc_slots");
            if (d_tc_sorted_tok) {
                sync_once();
                cudaFree(d_tc_sorted_tok); d_tc_sorted_tok = nullptr;
                cudaFree(d_tc_sorted_e); d_tc_sorted_e = nullptr;
                cudaFree(d_tc_sorted_w); d_tc_sorted_w = nullptr;
                tc_slot_cap = 0;
            }
            int new_cap = std::max(n_slots, 16384);
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_sorted_tok, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_sorted_e, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_sorted_w, new_cap * sizeof(float)));
            tc_slot_cap = new_cap;
        }
        if (max_tiles > tc_tile_cap) {
            check_not_capturing(stream, "tc_tiles");
            if (d_tc_tile_e) {
                sync_once();
                cudaFree(d_tc_tile_e); d_tc_tile_e = nullptr;
                cudaFree(d_tc_tile_m0); d_tc_tile_m0 = nullptr;
                cudaFree(d_tc_tile_mc); d_tc_tile_mc = nullptr;
                tc_tile_cap = 0;
            }
            int new_cap = std::max(max_tiles, 2048);
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_tile_e, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_tile_m0, new_cap * sizeof(int32_t)));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_tile_mc, new_cap * sizeof(int32_t)));
            tc_tile_cap = new_cap;
        }
    }
    void ensure_tc_x(size_t elems, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (elems > tc_x_cap || !d_tc_x_fp8) {
            check_not_capturing(stream, "tc_x");
            if (d_tc_x_fp8 || d_tc_x_sc) {
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (d_tc_x_fp8) { cudaFree(d_tc_x_fp8); d_tc_x_fp8 = nullptr; }
                if (d_tc_x_sc) { cudaFree(d_tc_x_sc); d_tc_x_sc = nullptr; }
                tc_x_cap = 0;
            }
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_x_fp8, elems));
            SPARK_CUDA_CHECK(cudaMalloc(&d_tc_x_sc, (elems + 31) / 32));
            tc_x_cap = elems;
        }
    }
    // Intentionally omit CUDA teardown in static destructor to avoid cudaErrorCudartUnloading UB at exit.
};

MoeGroupScratch& moe_group_scratch();

}  // namespace detail
}  // namespace kernels
}  // namespace spark
