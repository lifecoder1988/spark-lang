#include "moe_internal.cuh"

#include <cuda_fp8.h>

namespace spark {
namespace kernels {
using namespace detail;

__device__ __forceinline__ uint8_t moe_ue8m0_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (bits & ((1u << 23) - 1u)) exp += 1;
    exp = min(max(exp, 0), 254);
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t moe_f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
    return out;
#else
    __nv_fp8_e4m3 qa(a), qb(b);
    return static_cast<uint16_t>(qa.__x) | (static_cast<uint16_t>(qb.__x) << 8);
#endif
}

__device__ __forceinline__ uint4 moe_ld_cs_u4_safe(const void* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        return moe_ld_cs_u4(static_cast<const uint4*>(ptr));
    }
    const uint8_t* b = static_cast<const uint8_t*>(ptr);
    auto rd32 = [&](int off) -> uint32_t {
        if ((reinterpret_cast<uintptr_t>(b + off) & 3u) == 0u) {
            return __ldcs(reinterpret_cast<const uint32_t*>(b + off));
        }
        return static_cast<uint32_t>(__ldg(b + off + 0)) |
               (static_cast<uint32_t>(__ldg(b + off + 1)) << 8) |
               (static_cast<uint32_t>(__ldg(b + off + 2)) << 16) |
               (static_cast<uint32_t>(__ldg(b + off + 3)) << 24);
    };
    return make_uint4(rd32(0), rd32(4), rd32(8), rd32(12));
}

// One block of 128 threads (4 warps = 4 half-warps active per 16x16 tile? Even cleaner: 256 threads = 8 warps,
// warps 0..3 each decode one 16x16 tile of the 32x32 output block, all 256 threads pack MXFP8 E4M3 + UE8M0!).
// Grid: (K / 32, N / 32), Block: 256 threads. Uses ld.global.cs for cold EXL3 reads, normal writes to stay L2-hot!
template <int ROW_BITS>
__global__ void exl3_dequant_to_mxfp8_32x32_kernel(
    const uint8_t* __restrict__ tiles,
    const __half* __restrict__ scales,
    const int8_t* __restrict__ su,
    const int8_t* __restrict__ sv,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int N,
    int K) {
    constexpr int TILE_BYTES = (16 * ROW_BITS) >> 3;
    constexpr int N_WORDS = TILE_BYTES >> 2;
    const int kb = blockIdx.x;
    const int k0 = kb * 32;
    const int n_tiles_k = K >> 4;
    const int n_blocks_n = N >> 5;
    const int tid = threadIdx.x;

    __shared__ float s_lut[256];
    __shared__ uint32_t s_raw[4][N_WORDS + 2];
    __shared__ float s_blk[32][32];
    __shared__ float s_wmax[8];
    __shared__ float s_inv;

    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);
    __syncthreads();

    for (int nb = blockIdx.y; nb < n_blocks_n; nb += gridDim.y) {
        const int n0 = nb * 32;
        // First 64 threads (4 half-warps of 16) decode the 4 16x16 tiles in parallel!
        if (tid < 64) {
            const int t_id = tid >> 4;    // 0..3
            const int lane16 = tid & 15;  // 0..15
            const int tr = t_id >> 1;     // 0..1
            const int tc = t_id & 1;      // 0..1
            const int nt = nb * 2 + tr;
            const int kt = kb * 2 + tc;
            const size_t tidx = static_cast<size_t>(nt) * n_tiles_k + kt;
            const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tiles + tidx * TILE_BYTES);
            uint32_t* sr = s_raw[t_id];
            if (lane16 < N_WORDS) sr[lane16] = __ldcs(&t32[lane16]);
            if (lane16 + 16 < N_WORDS) sr[lane16 + 16] = __ldcs(&t32[lane16 + 16]);
            if (lane16 < 2) sr[N_WORDS + lane16] = 0u;
            __syncwarp();

            uint32_t lo, hi;
            moe_extract_smem_u32x2(sr, N_WORDS, lane16 * ROW_BITS, lo, hi);
            uint32_t state = kExl3InitState;
            float row_v[16];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int prev_b = exl3_col_bit_offset(c, ROW_BITS);
                const int next_b = exl3_col_bit_offset(c + 1, ROW_BITS);
                const int kbits = next_b - prev_b;
                const uint32_t mask = (1u << kbits) - 1u;
                uint32_t bits;
                if (next_b <= 32) bits = (lo >> prev_b) & mask;
                else if (prev_b >= 32) bits = (hi >> (prev_b - 32)) & mask;
                else bits = __funnelshift_r(lo, hi, prev_b) & mask;
                state = ((state << kbits) | bits) & 0xFFFFu;
                row_v[c] = s_lut[((state * 2654435761u) >> 24) & 0xFFu];
            }
            // Apply normalized 16-pt FWHT along K (columns) in registers!
            #pragma unroll
            for (int stride = 1; stride < 16; stride <<= 1) {
                #pragma unroll
                for (int base = 0; base < 16; base += 2 * stride) {
                    #pragma unroll
                    for (int j = 0; j < stride; ++j) {
                        float a = row_v[base + j];
                        float b = row_v[base + j + stride];
                        row_v[base + j] = a + b;
                        row_v[base + j + stride] = a - b;
                    }
                }
            }
            // Apply normalized 16-pt FWHT along N (rows) via warp shuffle across lane16!
            const float sc = __half2float(__ldg(scales + tidx)) * 0.25f;  // 0.25 from K-FWHT; N-FWHT does its own *0.25
            const float su_v = su ? static_cast<float>(__ldg(su + nt * 16 + lane16)) : 1.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                float v = moe_fwht16(row_v[c], lane16) * sc * su_v;
                float sv_v = sv ? static_cast<float>(__ldg(sv + kt * 16 + c)) : 1.0f;
                s_blk[tr * 16 + lane16][tc * 16 + c] = v * sv_v;
            }
        }
        __syncthreads();

        // All 256 threads reduce amax over 32x32 (4 consecutive floats per thread -> 2 e4m3x2 = uint32_t store!)
        const int r = tid >> 3;         // 0..31
        const int c4 = (tid & 7) * 4;   // 0, 4, ..., 28
        float v0 = s_blk[r][c4 + 0];
        float v1 = s_blk[r][c4 + 1];
        float v2 = s_blk[r][c4 + 2];
        float v3 = s_blk[r][c4 + 3];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, off));
        int wid = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) s_wmax[wid] = amax;
        __syncthreads();
        if (tid < 8) {
            float bm = s_wmax[tid];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_down_sync(0xffu, bm, off));
            if (tid == 0) {
                uint8_t su8 = moe_ue8m0_ceil(fmaxf(bm, 1e-12f) / 448.0f);
                out_scale[static_cast<size_t>(nb) * (K >> 5) + kb] = su8;
                float sc_f = moe_ue8m0_decode(su8);
                s_inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            }
        }
        __syncthreads();
        float inv = s_inv;
        uint16_t q0 = moe_f32x2_to_e4m3x2(v0 * inv, v1 * inv);
        uint16_t q1 = moe_f32x2_to_e4m3x2(v2 * inv, v3 * inv);
        *reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(n0 + r) * K + (k0 + c4)) =
            static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
        __syncthreads();
    }
}

void launch_exl3_dequant_to_mxfp8(
    const void* tiles_packed,
    const void* tile_scales,
    const void* aux_signs,
    uint32_t flags,
    int bpw_x100,
    uint8_t* out_fp8,
    uint8_t* out_scale,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (N % 32) != 0 || (K % 32) != 0) {
        throw std::invalid_argument("launch_exl3_dequant_to_mxfp8: N and K must be positive multiples of 32");
    }
    const int8_t* su = (aux_signs && (flags & 1u)) ? static_cast<const int8_t*>(aux_signs) : nullptr;
    const int8_t* sv = su ? (su + N) : nullptr;
    dim3 grid(K / 32, std::min(N / 32, 65535));
    const auto* t_ptr = static_cast<const uint8_t*>(tiles_packed);
    const auto* s_ptr = static_cast<const __half*>(tile_scales);
    switch (bpw_x100) {
        case 200:
            exl3_dequant_to_mxfp8_32x32_kernel<32><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K);
            break;
        case 225:
            exl3_dequant_to_mxfp8_32x32_kernel<36><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K);
            break;
        case 250:
            exl3_dequant_to_mxfp8_32x32_kernel<40><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K);
            break;
        case 275:
            exl3_dequant_to_mxfp8_32x32_kernel<44><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K);
            break;
        case 300:
            exl3_dequant_to_mxfp8_32x32_kernel<48><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K);
            break;
        case 350:
            exl3_dequant_to_mxfp8_32x32_kernel<56><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K);
            break;
        case 400:
            exl3_dequant_to_mxfp8_32x32_kernel<64><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K);
            break;
        default:
            throw std::invalid_argument("launch_exl3_dequant_to_mxfp8: unsupported bpw_x100=" + std::to_string(bpw_x100));
    }
    SPARK_KERNEL_CHECK();
}

// ============================================================================
// Sprint 9: Zero-Sync Fused On-Chip EXL3 -> FP8 E4M3 -> sm_121a m16n8k32 TC
// Grouped MoE Prefill (reads each expert weight ONCE, 0 global dequant bytes!)
// ============================================================================
__device__ __forceinline__ float moe_pow2_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if (bits & ((1u << 23) - 1u)) exp += 1;
    return __uint_as_float(static_cast<uint32_t>(exp + 127) << 23);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1200
__device__ __forceinline__ float moe_dot_e4m3x4_sw(uint32_t x, uint32_t y) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 fx, fy;
        fx.__x = static_cast<uint8_t>((x >> (i * 8)) & 0xFFu);
        fy.__x = static_cast<uint8_t>((y >> (i * 8)) & 0xFFu);
        s = fmaf(static_cast<float>(fx), static_cast<float>(fy), s);
    }
    return s;
}

__device__ __forceinline__ void moe_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    #pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const int la = (group << 2) | tt;
        const int lb0 = (tid4 << 3) | tt;
        const int lb1 = lb0 + 4;
        const uint32_t qa0 = __shfl_sync(0xffffffff, a0, la);
        const uint32_t qa1 = __shfl_sync(0xffffffff, a1, la);
        const uint32_t qa2 = __shfl_sync(0xffffffff, a2, la);
        const uint32_t qa3 = __shfl_sync(0xffffffff, a3, la);
        const uint32_t qb0_c0 = __shfl_sync(0xffffffff, b0, lb0);
        const uint32_t qb1_c0 = __shfl_sync(0xffffffff, b1, lb0);
        const uint32_t qb0_c1 = __shfl_sync(0xffffffff, b0, lb1);
        const uint32_t qb1_c1 = __shfl_sync(0xffffffff, b1, lb1);
        d0 += moe_dot_e4m3x4_sw(qa0, qb0_c0) + moe_dot_e4m3x4_sw(qa2, qb1_c0);
        d1 += moe_dot_e4m3x4_sw(qa0, qb0_c1) + moe_dot_e4m3x4_sw(qa2, qb1_c1);
        d2 += moe_dot_e4m3x4_sw(qa1, qb0_c0) + moe_dot_e4m3x4_sw(qa3, qb1_c0);
        d3 += moe_dot_e4m3x4_sw(qa1, qb0_c1) + moe_dot_e4m3x4_sw(qa3, qb1_c1);
    }
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
#endif

__device__ __forceinline__ void moe_mma_mxf8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
          "r"(sfb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#elif defined(__CUDA_ARCH__)
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    moe_mma_m16n8k32_e4m3(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
    const int lane = threadIdx.x & 31;
    const int tid4 = lane & 3;
    const float sfa_row0 = moe_ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfa, lane & ~1)));
    const float sfa_row8 = moe_ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfa, (lane & ~1) | 1)));
    const float sfb_c0   = moe_ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfb, (tid4 * 2) << 2)));
    const float sfb_c1   = moe_ue8m0_decode(static_cast<uint8_t>(__shfl_sync(0xffffffff, sfb, (tid4 * 2 + 1) << 2)));
    d0 = fmaf(t0, sfa_row0 * sfb_c0, d0);
    d1 = fmaf(t1, sfa_row0 * sfb_c1, d1);
    d2 = fmaf(t2, sfa_row8 * sfb_c0, d2);
    d3 = fmaf(t3, sfa_row8 * sfb_c1, d3);
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

template <int BM>
__global__ void moe_tc_count_and_tiles_kernel(
    const int32_t* __restrict__ topk_indices,
    int exp_start,
    int n_local_experts,
    int n_slots,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ num_tiles,
    int32_t* __restrict__ tile_e,
    int32_t* __restrict__ tile_m0,
    int32_t* __restrict__ tile_mc) {
    const int tid = threadIdx.x;
    for (int e = tid; e < n_local_experts; e += 256) {
        counts[e] = 0;
        cursor[e] = 0;
    }
    __syncthreads();
    for (int s = tid; s < n_slots; s += 256) {
        int le = topk_indices[s] - exp_start;
        if (le >= 0 && le < n_local_experts) {
            atomicAdd(&counts[le], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        int nt = 0;
        for (int e = 0; e < n_local_experts; ++e) {
            offsets[e] = total;
            int c = counts[e];
            for (int m0 = 0; m0 < c; m0 += BM) {
                tile_e[nt] = e;
                tile_m0[nt] = total + m0;
                tile_mc[nt] = (c - m0 < BM) ? (c - m0) : BM;
                ++nt;
            }
            total += c;
        }
        offsets[n_local_experts] = total;
        *num_tiles = nt;
    }
}

__global__ void moe_tc_scatter_slots_kernel(
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    int exp_start,
    int n_local_experts,
    int topk,
    int n_slots,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_e,
    float* __restrict__ sorted_w) {
    int s = blockIdx.x * 256 + threadIdx.x;
    if (s >= n_slots) return;
    int le = topk_indices[s] - exp_start;
    if (le < 0 || le >= n_local_experts) return;
    int pos = offsets[le] + atomicAdd(&cursor[le], 1);
    sorted_tok[pos] = s / topk;
    sorted_e[pos] = le;
    sorted_w[pos] = topk_weights[s];
}

__device__ __forceinline__ void moe_cp_async8(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint2*>(smem_ptr) = *reinterpret_cast<const uint2*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void moe_cp_async16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void moe_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void moe_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

template <bool STREAM_STORE>
__device__ __forceinline__ void moe_rot16_quant32_write(
    float v[8],
    const int8_t* sv,
    int k_off8,
    int c8,
    unsigned mask4,
    uint8_t* out_fp8_row,
    uint8_t* out_sc_row,
    int kb) {
    if (sv) {
        uint2 sv_u = __ldg(reinterpret_cast<const uint2*>(sv + k_off8));
        const int8_t* sv_b = reinterpret_cast<const int8_t*>(&sv_u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (sv_b[j] < 0) v[j] = -v[j];
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) { float a = v[j], b = v[j + 1]; v[j] = a + b; v[j + 1] = a - b; }
    #pragma unroll
    for (int base = 0; base < 8; base += 4) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) { float a = v[base + j], b = v[base + j + 2]; v[base + j] = a + b; v[base + j + 2] = a - b; }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) { float a = v[j], b = v[j + 4]; v[j] = a + b; v[j + 4] = a - b; }
    const bool hi8 = (c8 & 1) != 0;
    float amax = 1e-4f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float peer = __shfl_xor_sync(mask4, v[j], 1);
        float r = (hi8 ? (peer - v[j]) : (v[j] + peer)) * 0.25f;
        v[j] = r;
        amax = fmaxf(amax, fabsf(r));
    }
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
    const uint8_t sa_u8 = moe_ue8m0_ceil(amax / 448.0f);
    const float sc_a = moe_ue8m0_decode(sa_u8);
    const float inv_a = (sc_a > 0.0f) ? (1.0f / sc_a) : 0.0f;
    const uint16_t q0 = moe_f32x2_to_e4m3x2(v[0] * inv_a, v[1] * inv_a);
    const uint16_t q1 = moe_f32x2_to_e4m3x2(v[2] * inv_a, v[3] * inv_a);
    const uint16_t q2 = moe_f32x2_to_e4m3x2(v[4] * inv_a, v[5] * inv_a);
    const uint16_t q3 = moe_f32x2_to_e4m3x2(v[6] * inv_a, v[7] * inv_a);
    const uint32_t w0 = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
    const uint32_t w1 = static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16);
    uint2* dst2 = reinterpret_cast<uint2*>(out_fp8_row + k_off8);
    if constexpr (STREAM_STORE) {
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(dst2), "r"(w0), "r"(w1));
    } else {
        *dst2 = make_uint2(w0, w1);
    }
    if (c8 == 0) out_sc_row[kb] = sa_u8;
}

// Pre-gather, multiply sv, apply H16 FWHT, and quantize to MXFP8 ONCE per sorted slot (eliminates 9x redundant
// gather+FWHT+quant across w1/w3 N-blocks!). Uses 2D grid (zero int div) and streaming st.global.cs so the
// 20-40 MiB BF16 input X stays hot in L2 cache across all 6 routed experts per token.
template <int MODE>
__global__ void moe_tc_prerot_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_e,
    const int32_t* __restrict__ d_total_rows,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    int N,
    int K) {
    const int k_blocks = K >> 5;
    const int row = blockIdx.x;
    const int kb = blockIdx.y * 64 + (threadIdx.x >> 2);
    const int c8 = threadIdx.x & 3;
    if (row >= *d_total_rows || kb >= k_blocks) return;

    const int tok = sorted_tok[row];
    const int le = sorted_e[row];
    const ExpertWeightDesc& ed = local_experts[le];
    const void* w_aux = (MODE == 0) ? ed.w1_aux : ed.w3_aux;
    const int8_t* sv = (w_aux && (ed.flags & 1u)) ? (static_cast<const int8_t*>(w_aux) + N) : nullptr;
    const int k_off8 = (kb << 5) + c8 * 8;

    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * K + k_off8));
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fj = __bfloat1622float2(x2[j]);
        v[j * 2 + 0] = fj.x;
        v[j * 2 + 1] = fj.y;
    }
    const unsigned mask4 = 0xFu << (threadIdx.x & 28);
    moe_rot16_quant32_write<true>(
        v, sv, k_off8, c8, mask4,
        out_fp8 + static_cast<size_t>(row) * K,
        out_sc + static_cast<size_t>(row) * k_blocks, kb);
}

// Fused clamped SwiGLU + w2 sv * H16 FWHT + MXFP8 quantization (eliminates act_buf BF16 write/read AND 40x
// redundant FWHT+quant across w2 N-blocks!). Uses cache-allocate stores because output (13.5-27 MiB) is
// immediately reused 40x across w2 N-blocks.
__global__ void moe_tc_swiglu_prerot_quant_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ token_scale,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ sorted_e,
    const int32_t* __restrict__ d_total_rows,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    int hidden_size,
    int inter_dim,
    float swiglu_limit) {
    const int k_blocks = inter_dim >> 5;
    const int row = blockIdx.x;
    const int kb = blockIdx.y * 64 + (threadIdx.x >> 2);
    const int c8 = threadIdx.x & 3;
    if (row >= *d_total_rows || kb >= k_blocks) return;

    const int le = sorted_e[row];
    const ExpertWeightDesc& ed = local_experts[le];
    const int8_t* sv = (ed.w2_aux && (ed.flags & 1u)) ? (static_cast<const int8_t*>(ed.w2_aux) + hidden_size) : nullptr;
    const int k_off8 = (kb << 5) + c8 * 8;
    const size_t base = static_cast<size_t>(row) * inter_dim + k_off8;
    const float sc = token_scale ? token_scale[row] : 1.0f;

    uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + base));
    uint4 uv = __ldg(reinterpret_cast<const uint4*>(up + base));
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    float v[8];
    auto sw = [&](float g, float u) -> float {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        return (g / (1.0f + __expf(-g))) * u * sc;
    };
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(g2[j]);
        float2 uf = __bfloat1622float2(u2[j]);
        v[j * 2 + 0] = sw(gf.x, uf.x);
        v[j * 2 + 1] = sw(gf.y, uf.y);
    }
    const unsigned mask4 = 0xFu << (threadIdx.x & 28);
    moe_rot16_quant32_write<false>(
        v, sv, k_off8, c8, mask4,
        out_fp8 + static_cast<size_t>(row) * inter_dim,
        out_sc + static_cast<size_t>(row) * k_blocks, kb);
}

template <int RB_CONST>
__device__ __forceinline__ void moe_decode_exl3_row16_e4m3(
    const uint32_t* sr,
    int lane16,
    float mul_me,
    const float* s_lut,
    uint32_t (&p)[4]) {
    const int bo = lane16 * RB_CONST;
    const int wi = bo >> 5;
    const int br = bo & 31;
    const uint32_t lo = __funnelshift_r(sr[wi], sr[wi + 1], br);
    const uint32_t hi = __funnelshift_r(sr[wi + 1], sr[wi + 2], br);
    uint32_t state = kExl3InitState;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float fv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = g * 4 + j;
            const int prev_b = exl3_col_bit_offset(c, RB_CONST);
            const int next_b = exl3_col_bit_offset(c + 1, RB_CONST);
            const int kbits = next_b - prev_b;
            const uint32_t mask = (1u << kbits) - 1u;
            uint32_t bits;
            if (next_b <= 32) bits = (lo >> prev_b) & mask;
            else if (prev_b >= 32) bits = (hi >> (prev_b - 32)) & mask;
            else bits = __funnelshift_r(lo, hi, prev_b) & mask;
            state = ((state << kbits) | bits) & 0xFFFFu;
            fv[j] = s_lut[((state * 2654435761u) >> 24) & 0xFFu] * mul_me;
        }
        p[g] = static_cast<uint32_t>(moe_f32x2_to_e4m3x2(fv[0], fv[1])) |
               (static_cast<uint32_t>(moe_f32x2_to_e4m3x2(fv[2], fv[3])) << 16);
    }
}

// MODE: 0 = w1 (BF16 out[gm, gn]), 1 = w3 (BF16 out[gm, gn]), 2 = w2 (atomicAdd FP32 y_acc[sorted_tok[gm], gn])
// ROW_BITS > 0: specialized compile-time row_bits ({40, 44, 48});
// ROW_BITS == 0: mixed per-expert or arbitrary bitrate in {200, 225, 250, 275, 300, 350, 400} (MAX_WORDS = 32).
template <int ROW_BITS, int BM, int MODE>
__global__ void exl3_grouped_fp8_tc_gemm_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc,
    const int32_t* __restrict__ sorted_tok,
    void* __restrict__ out_ptr,
    int N,
    int K,
    int uniform_bpw_x100) {
    static_assert(BM % 16 == 0, "BM must be a multiple of 16");
    constexpr int BN = 128;
    constexpr int RM = BM / 16;
    constexpr int RN = 2;
    constexpr int SA_ST = 3;
    constexpr int MAX_WORDS = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 5) : 32;
    static_assert(ROW_BITS == 0 || ((2 * ((16 * ROW_BITS) >> 3)) % 16 == 0),
                  "2 consecutive EXL3 tiles must be 16-byte aligned");

    const int tile_idx = blockIdx.y;
    // Wait for upstream tile/quantizer producer BEFORE reading *d_num_tiles or tile metadata!
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tc = lane >> 4;
    const int lane16 = lane & 15;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int wn = warp_id * 16;
    const int n_blk = blockIdx.x * BN;
    const int sf_row_off = (tid4 & 1) ? (group + 8) : group;

    const int le = tile_e[tile_idx];
    const int m_start = tile_m0[tile_idx];
    const int m_cnt = tile_mc[tile_idx];
    const ExpertWeightDesc ed = local_experts[le];
    const int eff_bpw = (ROW_BITS > 0) ? 0 : ((uniform_bpw_x100 > 0) ? uniform_bpw_x100 : static_cast<int>(ed.bpw_x100));
    const int row_bits = (ROW_BITS > 0) ? ROW_BITS : ((16 * eff_bpw) / 100);
    if constexpr (ROW_BITS == 0) {
        if (row_bits < 16 || row_bits > 64 || (row_bits & 3) != 0) {
            pdl_trigger_next();
            return;
        }
    }
    const int tile_bytes = (ROW_BITS > 0) ? ((16 * ROW_BITS) >> 3) : ((16 * row_bits) >> 3);
    const int n_words = tile_bytes >> 2;
    const int u4_per_w = (2 * tile_bytes) >> 4;  // 8..16 uint4s for bpw=2.00..4.00

    const uint8_t* tiles = static_cast<const uint8_t*>(
        (MODE == 0) ? ed.w1_data : ((MODE == 1) ? ed.w3_data : ed.w2_data));
    const __half* scales = static_cast<const __half*>(
        (MODE == 0) ? ed.w1_scale : ((MODE == 1) ? ed.w3_scale : ed.w2_scale));
    const void* w_aux = (MODE == 0) ? ed.w1_aux : ((MODE == 1) ? ed.w3_aux : ed.w2_aux);
    const int8_t* su = (w_aux && (ed.flags & 1u)) ? static_cast<const int8_t*>(w_aux) : nullptr;
    const int n_tiles_k = K >> 4;
    const int k_blocks = K >> 5;
    const int num_k = K >> 5;

    union __align__(16) SmemStorage {
        struct {
            float s_lut[256];
            __align__(16) uint32_t s_raw[8][2 * MAX_WORDS + 4];
            __align__(16) uint8_t s_a[SA_ST][BM][32];
            __align__(16) uint8_t s_b[8][16][32];
            uint8_t s_asc[SA_ST][BM];
        } main;
        float s_y[16][132];
    };
    __shared__ SmemStorage smem;
    __shared__ int32_t s_tok[BM];

    smem.main.s_lut[tid] = __ldg(&kExl3GaussLut[tid]);
    if constexpr (ROW_BITS > 0) {
        if (lane < 4) smem.main.s_raw[warp_id][2 * MAX_WORDS + lane] = 0u;
    } else {
        for (int i = lane; i < 2 * MAX_WORDS + 4; i += 32) {
            smem.main.s_raw[warp_id][i] = 0u;
        }
    }
    if constexpr (MODE == 2) {
        if (tid < BM) s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
    }

    const int nt = (n_blk >> 4) + warp_id;
    const bool valid_n = (nt * 16 < N);
    const uint8_t* nt_tiles = tiles + static_cast<size_t>(nt) * n_tiles_k * tile_bytes;
    const __half* nt_scales = scales + static_cast<size_t>(nt) * n_tiles_k;
    const bool tiles_aligned16 = ((reinterpret_cast<uintptr_t>(nt_tiles) & 15u) == 0u);
    const int r_in = tid >> 2;  // 0..63 (4 threads per 32-elem row)
    const int c8 = tid & 3;

    auto load_x_stage = [&](int ki, int st) __attribute__((always_inline)) {
        const int k0 = ki << 5;
        #pragma unroll
        for (int r0 = 0; r0 < BM; r0 += 64) {
            const int lr = r0 + r_in;
            if (lr < BM) {
                if (lr < m_cnt) {
                    const int gm = m_start + lr;
                    moe_cp_async8(&smem.main.s_a[st][lr][c8 * 8],
                                  x_fp8 + static_cast<size_t>(gm) * K + k0 + c8 * 8);
                    if (c8 == 0) smem.main.s_asc[st][lr] = __ldg(x_sc + static_cast<size_t>(gm) * k_blocks + ki);
                } else {
                    *reinterpret_cast<uint2*>(&smem.main.s_a[st][lr][c8 * 8]) = make_uint2(0u, 0u);
                    if (c8 == 0) smem.main.s_asc[st][lr] = 127u;
                }
            }
        }
    };

    uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
    __half pf_s = __float2half(0.0f);
    if (valid_n && num_k > 0) {
        if (tiles_aligned16 && lane < u4_per_w) {
            pf_w = moe_ld_cs_u4(reinterpret_cast<const uint4*>(nt_tiles) + lane);
        }
        if (lane < 2) pf_s = __ldg(nt_scales + lane);
    }
    if (num_k > 0) {
        load_x_stage(0, 0);
        moe_cp_async_commit();
    }
    __syncthreads();  // Wait for s_lut + s_raw padding + s_tok

    float acc[RM][RN][4];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi)
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int sw_b_wr = (tc ^ (lane16 & 1)) * 16;
    const int sw_b_rd = (group & 1) << 4;
    int cur = 0;
    for (int ki = 0; ki < num_k; ++ki) {
        const int nxt = (cur + 1 == SA_ST) ? 0 : (cur + 1);
        if (ki + 1 < num_k) {
            load_x_stage(ki + 1, nxt);
            moe_cp_async_commit();
        }

        uint32_t sfb = 127u;
        if (valid_n) {
            if (tiles_aligned16) {
                if (lane < u4_per_w) reinterpret_cast<uint4*>(smem.main.s_raw[warp_id])[lane] = pf_w;
            } else {
                const uint32_t* t32 = reinterpret_cast<const uint32_t*>(nt_tiles + ki * (2 * tile_bytes));
                uint32_t* dst32 = smem.main.s_raw[warp_id];
                if (lane < 2 * n_words) dst32[lane] = __ldcs(&t32[lane]);
                if (lane + 32 < 2 * n_words) dst32[lane + 32] = __ldcs(&t32[lane + 32]);
            }
            const float sc_me = __half2float(__shfl_sync(0xffffffff, pf_s, tc));
            if (ki + 1 < num_k) {
                if (tiles_aligned16 && lane < u4_per_w) {
                    pf_w = moe_ld_cs_u4(reinterpret_cast<const uint4*>(nt_tiles + (ki + 1) * (2 * tile_bytes)) + lane);
                }
                if (lane < 2) pf_s = __ldg(nt_scales + (ki + 1) * 2 + lane);
            }
            const float sc_peer = __shfl_xor_sync(0xffffffff, sc_me, 16);
            const float max_sc = fmaxf(fabsf(sc_me), fabsf(sc_peer));
            const uint8_t sb_u8 = (max_sc > 1e-12f) ? moe_ue8m0_ceil((max_sc * 2.885635f) / 448.0f) : 127u;
            const float sb_f = moe_ue8m0_decode(sb_u8);
            const float mul_me = (max_sc > 1e-12f && sb_f > 0.0f) ? (sc_me / sb_f) : 0.0f;
            sfb = static_cast<uint32_t>(sb_u8);
            __syncwarp();

            const uint32_t* sr = &smem.main.s_raw[warp_id][tc * n_words];
            uint32_t p[4];
            if constexpr (ROW_BITS > 0) {
                moe_decode_exl3_row16_e4m3<ROW_BITS>(sr, lane16, mul_me, smem.main.s_lut, p);
            } else {
                switch (row_bits) {
                    case 32: moe_decode_exl3_row16_e4m3<32>(sr, lane16, mul_me, smem.main.s_lut, p); break;
                    case 36: moe_decode_exl3_row16_e4m3<36>(sr, lane16, mul_me, smem.main.s_lut, p); break;
                    case 40: moe_decode_exl3_row16_e4m3<40>(sr, lane16, mul_me, smem.main.s_lut, p); break;
                    case 44: moe_decode_exl3_row16_e4m3<44>(sr, lane16, mul_me, smem.main.s_lut, p); break;
                    case 48: moe_decode_exl3_row16_e4m3<48>(sr, lane16, mul_me, smem.main.s_lut, p); break;
                    case 56: moe_decode_exl3_row16_e4m3<56>(sr, lane16, mul_me, smem.main.s_lut, p); break;
                    case 64: moe_decode_exl3_row16_e4m3<64>(sr, lane16, mul_me, smem.main.s_lut, p); break;
                    default: {
                        const int bo = lane16 * row_bits;
                        const int wi = bo >> 5;
                        const int br = bo & 31;
                        const uint32_t lo = __funnelshift_r(sr[wi], sr[wi + 1], br);
                        const uint32_t hi = __funnelshift_r(sr[wi + 1], sr[wi + 2], br);
                        uint32_t state = kExl3InitState;
                        int prev_b = 0;
                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            float fv[4];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int c = g * 4 + j;
                                const int next_b = exl3_col_bit_offset(c + 1, row_bits);
                                const int kbits = next_b - prev_b;
                                const uint32_t mask = (1u << kbits) - 1u;
                                uint32_t bits;
                                if (next_b <= 32) bits = (lo >> prev_b) & mask;
                                else if (prev_b >= 32) bits = (hi >> (prev_b - 32)) & mask;
                                else bits = __funnelshift_r(lo, hi, prev_b) & mask;
                                prev_b = next_b;
                                state = ((state << kbits) | bits) & 0xFFFFu;
                                fv[j] = smem.main.s_lut[((state * 2654435761u) >> 24) & 0xFFu] * mul_me;
                            }
                            p[g] = static_cast<uint32_t>(moe_f32x2_to_e4m3x2(fv[0], fv[1])) |
                                   (static_cast<uint32_t>(moe_f32x2_to_e4m3x2(fv[2], fv[3])) << 16);
                        }
                        break;
                    }
                }
            }
            *reinterpret_cast<uint4*>(&smem.main.s_b[warp_id][lane16][sw_b_wr]) =
                make_uint4(p[0], p[1], p[2], p[3]);
        } else {
            *reinterpret_cast<uint4*>(&smem.main.s_b[warp_id][lane16][sw_b_wr]) =
                make_uint4(0u, 0u, 0u, 0u);
        }

        if (ki + 1 < num_k) moe_cp_async_wait<1>();
        else moe_cp_async_wait<0>();
        __syncthreads();  // Single sync per k-step (SA_ST=3 keeps s_a[nxt] disjoint from prev MMA!)

        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&smem.main.s_b[warp_id][group][(tid4 * 4) ^ sw_b_rd]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&smem.main.s_b[warp_id][group][(tid4 * 4 + 16) ^ sw_b_rd]);
        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&smem.main.s_b[warp_id][group + 8][(tid4 * 4) ^ sw_b_rd]);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&smem.main.s_b[warp_id][group + 8][(tid4 * 4 + 16) ^ sw_b_rd]);

        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
            if (mi * 16 >= m_cnt) break;
            const int rm0 = mi * 16 + group;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][tid4 * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][tid4 * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][tid4 * 4 + 16]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][tid4 * 4 + 16]);
            const uint32_t sfa = static_cast<uint32_t>(smem.main.s_asc[cur][mi * 16 + sf_row_off]);
            moe_mma_mxf8_m16n8k32(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                                  a0, a1, a2, a3, b00, b01, sfa, sfb);
            moe_mma_mxf8_m16n8k32(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                                  a0, a1, a2, a3, b10, b11, sfa, sfb);
        }
        cur = nxt;
    }

    // Wait for all warps to finish reading smem.main before aliasing smem.s_y
    __syncthreads();

    // 4. Epilogue: apply H16 * su ONCE per 16-row chunk via union SMEM s_y[16][128] (coalesced writes!)
    const int hw = tid >> 4;  // 0..15
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        const int m_chunk = mi * 16;
        if (m_chunk >= m_cnt) break;
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni) {
            const int ln0 = wn + ni * 8 + tid4 * 2;
            smem.s_y[group][ln0]         = acc[mi][ni][0];
            smem.s_y[group][ln0 + 1]     = acc[mi][ni][1];
            smem.s_y[group + 8][ln0]     = acc[mi][ni][2];
            smem.s_y[group + 8][ln0 + 1] = acc[mi][ni][3];
        }
        __syncthreads();

        const int lm = m_chunk + hw;
        const int tok_out = (MODE == 2 && lm < m_cnt) ? s_tok[lm] : -1;
        #pragma unroll
        for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
            const int gn = n_blk + nt_loc * 16 + lane16;
            float val = (lm < m_cnt) ? smem.s_y[hw][nt_loc * 16 + lane16] : 0.0f;
            val = moe_fwht16(val, lane16);
            if (lm < m_cnt && gn < N) {
                if (su) val *= static_cast<float>(__ldg(su + gn));
                if constexpr (MODE < 2) {
                    auto* dst = static_cast<__nv_bfloat16*>(out_ptr);
                    dst[static_cast<size_t>(m_start + lm) * N + gn] = __float2bfloat16(val);
                } else {
                    auto* dst = static_cast<float*>(out_ptr);
                    atomicAdd(&dst[static_cast<size_t>(tok_out) * N + gn], val);
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger_next();
}

template <int ROW_BITS, int BM>
static void dispatch_exl3_tc_prefill_impl(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    __nv_bfloat16* g_buf,
    __nv_bfloat16* u_buf,
    __nv_bfloat16* act_buf,
    float* y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int n_slots,
    int uniform_bpw_x100,
    cudaStream_t stream) {
    (void)act_buf;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / BM);
    auto& sc = moe_group_scratch(stream);
    sc.ensure_tc_prefill(n_local_experts, n_slots, max_tiles, stream);
    sc.ensure_tc_x(static_cast<size_t>(n_slots) * std::max(hidden_size, inter_dim), stream);
    moe_tc_count_and_tiles_kernel<BM><<<1, 256, 0, stream>>>(
        topk_indices, exp_start, n_local_experts, n_slots,
        sc.d_tc_counts, sc.d_tc_offsets,
        sc.d_tc_cursor, sc.d_tc_num_tiles,
        sc.d_tc_tile_e, sc.d_tc_tile_m0,
        sc.d_tc_tile_mc);
    SPARK_KERNEL_CHECK();
    moe_tc_scatter_slots_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(
        topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots,
        sc.d_tc_offsets, sc.d_tc_cursor,
        sc.d_tc_sorted_tok, sc.d_tc_sorted_e,
        sc.d_tc_sorted_w);
    SPARK_KERNEL_CHECK();
    dim3 q13_grid(n_slots, ((hidden_size >> 5) + 63) / 64);
    const int32_t* d_tot_rows = sc.d_tc_offsets + n_local_experts;
    dim3 g13((inter_dim + 127) / 128, max_tiles);
    moe_tc_prerot_quant_kernel<0><<<q13_grid, 256, 0, stream>>>(
        x, local_experts, sc.d_tc_sorted_tok, sc.d_tc_sorted_e,
        d_tot_rows, sc.d_tc_x_fp8, sc.d_tc_x_sc, inter_dim, hidden_size);
    SPARK_KERNEL_CHECK();
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 0>, g13, dim3(256), 0, stream,
               sc.d_tc_x_fp8, sc.d_tc_x_sc,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               static_cast<void*>(g_buf), inter_dim, hidden_size, uniform_bpw_x100);
    moe_tc_prerot_quant_kernel<1><<<q13_grid, 256, 0, stream>>>(
        x, local_experts, sc.d_tc_sorted_tok, sc.d_tc_sorted_e,
        d_tot_rows, sc.d_tc_x_fp8, sc.d_tc_x_sc, inter_dim, hidden_size);
    SPARK_KERNEL_CHECK();
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 1>, g13, dim3(256), 0, stream,
               sc.d_tc_x_fp8, sc.d_tc_x_sc,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               static_cast<void*>(u_buf), inter_dim, hidden_size, uniform_bpw_x100);
    dim3 q2_grid(n_slots, ((inter_dim >> 5) + 63) / 64);
    moe_tc_swiglu_prerot_quant_kernel<<<q2_grid, 256, 0, stream>>>(
        g_buf, u_buf, sc.d_tc_sorted_w, local_experts,
        sc.d_tc_sorted_e, d_tot_rows,
        sc.d_tc_x_fp8, sc.d_tc_x_sc,
        hidden_size, inter_dim, swiglu_limit);
    SPARK_KERNEL_CHECK();
    dim3 g2((hidden_size + 127) / 128, max_tiles);
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 2>, g2, dim3(256), 0, stream,
               sc.d_tc_x_fp8, sc.d_tc_x_sc,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               static_cast<void*>(y_acc_f32), hidden_size, inter_dim, uniform_bpw_x100);
}

bool launch_moe_prefill_exl3_fp8_tc(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    __nv_bfloat16* g_buf,
    __nv_bfloat16* u_buf,
    __nv_bfloat16* act_buf,
    float* y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int M,
    int uniform_bpw_x100,
    cudaStream_t stream) {
    if (M <= 0 || topk <= 0 || n_local_experts <= 0 || n_local_experts > 1024) return false;
    if (hidden_size <= 0 || inter_dim <= 0 || (hidden_size % 32) != 0 || (inter_dim % 32) != 0) return false;
    if (!x || !local_experts || !topk_indices || !topk_weights || !g_buf || !u_buf || !y_acc_f32) return false;
    if (((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(g_buf) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(u_buf) & 15u) != 0u)) {
        return false;
    }
    if (uniform_bpw_x100 != 0 && !is_supported_exl3_bpw(uniform_bpw_x100)) return false;
    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 <= 0 || n_slots64 > INT_MAX) return false;
    if ((((hidden_size >> 5) + 63) / 64) > 65535 || (((inter_dim >> 5) + 63) / 64) > 65535) return false;
    const int n_slots = static_cast<int>(n_slots64);
    const int bm_sel = (M > 2560) ? 80 : (M > 1280) ? 48 : (M > 640) ? 32 : 16;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / bm_sel);
    if (max_tiles > 65535) return false;
    auto run_rb = [&](auto rb_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        if (M > 2560) {
            dispatch_exl3_tc_prefill_impl<RB, 80>(
                x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32,
                exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, uniform_bpw_x100, stream);
        } else if (M > 1280) {
            dispatch_exl3_tc_prefill_impl<RB, 48>(
                x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32,
                exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, uniform_bpw_x100, stream);
        } else if (M > 640) {
            dispatch_exl3_tc_prefill_impl<RB, 32>(
                x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32,
                exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, uniform_bpw_x100, stream);
        } else {
            dispatch_exl3_tc_prefill_impl<RB, 16>(
                x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32,
                exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, uniform_bpw_x100, stream);
        }
    };
    if (uniform_bpw_x100 == 250) run_rb(std::integral_constant<int, 40>{});
    else if (uniform_bpw_x100 == 275) run_rb(std::integral_constant<int, 44>{});
    else if (uniform_bpw_x100 == 300) run_rb(std::integral_constant<int, 48>{});
    else run_rb(std::integral_constant<int, 0>{});
    return true;
}

// ============================================================================
// Native MXFP4 (E2M1 + per-row per-32 UE8M0) -> Blackwell sm_121a m16n8k32 TC
// Grouped MoE Prefill (TP=3 / EP=3):
//   1. Quantizes x[0..M-1] ONCE to MXFP8 (shared across all topk=6 experts & both w1/w3!)
//   2. Fused w1 + w3 + Clamped SwiGLU + router_w + MXFP8 quantize (ZERO BF16 g/u intermediates!)
//   3. Grouped w2 TC GEMM with coalesced SMEM-staged atomicAdd scatter into y_acc_f32!
// Every 4-bit E2M1 value {+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6} maps 100% EXACTLY
// to an 8-bit E4M3 byte via kE2M1ToE4M3[16] with zero rounding error!
// ============================================================================
namespace {

// Exact lossless 4-bit E2M1 -> 8-bit E4M3 unpack for 4 nibbles simultaneously using 2x 1-cycle PRMT!
// Magnitude table: 0->0x00, 1->0x30 (0.5), 2->0x38 (1.0), 3->0x3C (1.5),
//                  4->0x40 (2.0), 5->0x44 (3.0), 6->0x48 (4.0), 7->0x4C (6.0); bit3 -> 0x80 sign.
__device__ __forceinline__ uint32_t unpack_e2m1x4_to_e4m3x4(uint16_t pk2) {
    const uint32_t sel = static_cast<uint32_t>(pk2) & 0x7777u;
    const uint32_t mag = __byte_perm(0x3C383000u, 0x4C484440u, sel);
    const uint32_t sgn = __byte_perm(0x00008000u, 0u, (static_cast<uint32_t>(pk2) >> 3) & 0x1111u);
    return mag | sgn;
}

__device__ __forceinline__ void mxfp4_shfl_unpack_k32(
    const uint4& cur_w,
    uint8_t cur_sc,
    int group,
    int tid4,
    int sub_s,
    uint32_t& b0,
    uint32_t& b1,
    uint32_t& sfb) {
    const int src_lane = (group << 2) | sub_s;
    const uint32_t wx = __shfl_sync(0xFFFFFFFFu, cur_w.x, src_lane);
    const uint32_t wy = __shfl_sync(0xFFFFFFFFu, cur_w.y, src_lane);
    const uint32_t wz = __shfl_sync(0xFFFFFFFFu, cur_w.z, src_lane);
    const uint32_t ww = __shfl_sync(0xFFFFFFFFu, cur_w.w, src_lane);
    const uint32_t sc_raw = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(cur_sc), src_lane);
    if (sc_raw == 255u) {
        b0 = 0u;
        b1 = 0u;
        sfb = 127u;
        return;
    }
    const uint32_t w01 = (tid4 & 2) ? wy : wx;
    const uint32_t w23 = (tid4 & 2) ? ww : wz;
    const uint16_t pk_lo = static_cast<uint16_t>((tid4 & 1) ? (w01 >> 16) : (w01 & 0xFFFFu));
    const uint16_t pk_hi = static_cast<uint16_t>((tid4 & 1) ? (w23 >> 16) : (w23 & 0xFFFFu));
    b0 = unpack_e2m1x4_to_e4m3x4(pk_lo);
    b1 = unpack_e2m1x4_to_e4m3x4(pk_hi);
    sfb = sc_raw;
}

// Coalesced 1-pass BF16 -> MXFP8 (E4M3 + per-32 UE8M0) for x[0..M-1] (4 threads per 32-elem block)
__global__ void moe_mxfp4_quant_x_row32_kernel(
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
    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xrow) + c8);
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
    uint8_t su8 = moe_ue8m0_ceil(amax / 448.0f);
    float sc_f = moe_ue8m0_decode(su8);
    float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    uint16_t q0 = moe_f32x2_to_e4m3x2(f[0].x * inv, f[0].y * inv);
    uint16_t q1 = moe_f32x2_to_e4m3x2(f[1].x * inv, f[1].y * inv);
    uint16_t q2 = moe_f32x2_to_e4m3x2(f[2].x * inv, f[2].y * inv);
    uint16_t q3 = moe_f32x2_to_e4m3x2(f[3].x * inv, f[3].y * inv);
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(m) * K + (kb << 5) + c8 * 8) =
        make_uint2(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16),
                   static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16));
    if (c8 == 0) out_sc[static_cast<size_t>(m) * k_blocks + kb] = su8;
}

// Fused Native MXFP4 Grouped TC GEMM: w1 + w3 + Clamped SwiGLU + router_w + per-32 MXFP8 quantize!
//   - BK=64 (16B cp.async.cg) halves CTA barrier overhead; STRIDE=80 eliminates all 32-bank SMEM conflicts!
//   - Streaming st.global.cs.u32 on out_x2_fp8 keeps 20 MiB x_fp8 resident in GB10's 24 MiB L2 cache!
//   - Supports BM up to 160 so 384-expert TP=3 at M=4096 (BM=96) & M=8192 (BM=160) avoids 2nd cold DRAM weight reads!
// Grid: ((inter_dim + 63) / 64, max_tiles), Block: 256 threads (8 warps x 8 output cols = BN=64).
template <int BM, int MIN_BLOCKS = (BM <= 96 ? 2 : 1)>
__global__ __launch_bounds__(256, MIN_BLOCKS) void mxfp4_grouped_tc_w13_swiglu_kernel(
    const uint8_t* __restrict__ x_fp8,       // [M, hidden_size]
    const uint8_t* __restrict__ x_sc,        // [M, hidden_size / 32]
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    uint8_t* __restrict__ out_x2_fp8,        // [n_slots, inter_dim]
    uint8_t* __restrict__ out_x2_sc,         // [n_slots, inter_dim / 32]
    int N,                                   // inter_dim (multiple of 32)
    int K,                                   // hidden_size (multiple of 32)
    float swiglu_limit) {
    static_assert(BM % 16 == 0 && BM <= 160, "BM must be a multiple of 16 up to 160");
    constexpr int BN = 64;
    constexpr int RM = BM / 16;
    constexpr int SA_ST = 3;       // 3-stage ring prevents WAR race without extra barrier (<= 40.6 KB static SMEM @ BM=160)
    constexpr int SA_STRIDE = 80;  // 64B (2 x k32) + 16B bank-conflict-free padding (20 banks/row!)

    const int tile_idx = blockIdx.y;
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int tid4 = lane & 3;    // 0..3
    const int n_blk = blockIdx.x * BN;
    const int wn = warp_id * 8;
    const int sf_row_off = (tid4 & 1) ? (group + 8) : group;

    const int le = tile_e[tile_idx];
    const int m_start = tile_m0[tile_idx];
    const int m_cnt = tile_mc[tile_idx];
    const int m_active_pad = (m_cnt + 15) & ~15;
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w1p = static_cast<const uint8_t*>(ed.w1_data);
    const uint8_t* w1s = static_cast<const uint8_t*>(ed.w1_scale);
    const uint8_t* w3p = static_cast<const uint8_t*>(ed.w3_data);
    const uint8_t* w3s = static_cast<const uint8_t*>(ed.w3_scale);
    const int k_blocks = K >> 5;
    const int num_pairs = (k_blocks + 1) >> 1;
    const int k_half = K >> 1;

    union __align__(16) SmemW13 {
        struct {
            __align__(16) uint8_t s_a[SA_ST][BM][SA_STRIDE];
            uint8_t s_asc[SA_ST][2][BM];
        } main;
        float s_act[16][BN + 4];
    };
    __shared__ SmemW13 smem;
    __shared__ int32_t s_tok[BM];
    __shared__ float s_rw[BM];

    if (tid < BM) {
        if (tid < m_cnt) {
            s_tok[tid] = sorted_tok[m_start + tid];
            s_rw[tid] = sorted_w[m_start + tid];
        } else {
            s_tok[tid] = -1;
            s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int r_in = tid >> 2;  // 0..63 (4 threads x 16B = 64B = 2 x k32 per row!)
    const int c8 = tid & 3;
    auto load_x_stage64 = [&](int pair_idx, int st) __attribute__((always_inline)) {
        const int ki = pair_idx << 1;
        const int k0 = ki << 5;
        const bool has_second = (ki + 1 < k_blocks);
        #pragma unroll
        for (int r0 = 0; r0 < BM; r0 += 64) {
            const int lr = r0 + r_in;
            if (lr < BM && lr < m_active_pad) {
                const int tok = s_tok[lr];
                if (tok >= 0 && (has_second || c8 < 2)) {
                    moe_cp_async16(&smem.main.s_a[st][lr][c8 * 16],
                                   x_fp8 + static_cast<size_t>(tok) * K + k0 + c8 * 16);
                } else {
                    *reinterpret_cast<uint4*>(&smem.main.s_a[st][lr][c8 * 16]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (c8 == 0) {
                    smem.main.s_asc[st][0][lr] = (tok >= 0) ? __ldg(x_sc + static_cast<size_t>(tok) * k_blocks + ki) : 127u;
                } else if (c8 == 1) {
                    smem.main.s_asc[st][1][lr] = (tok >= 0 && has_second)
                        ? __ldg(x_sc + static_cast<size_t>(tok) * k_blocks + ki + 1)
                        : 127u;
                }
            }
        }
    };

    const int w_gn = n_blk + wn + group;
    const bool w_valid = (w_gn < N);
    const uint8_t* w1_row_b = w_valid ? (w1p + static_cast<size_t>(w_gn) * k_half) : nullptr;
    const uint8_t* w3_row_b = w_valid ? (w3p + static_cast<size_t>(w_gn) * k_half) : nullptr;
    const uint8_t* w1_sc_row = w_valid ? (w1s + static_cast<size_t>(w_gn) * k_blocks) : nullptr;
    const uint8_t* w3_sc_row = w_valid ? (w3s + static_cast<size_t>(w_gn) * k_blocks) : nullptr;
    const bool w_aligned16 = (((reinterpret_cast<uintptr_t>(w1p) | reinterpret_cast<uintptr_t>(w3p)) & 15u) == 0u);

    auto load_w13_vec = [&](int blk_idx, uint4& out1, uint4& out3) __attribute__((always_inline)) {
        if (w_aligned16) {
            out1 = moe_ld_cs_u4(reinterpret_cast<const uint4*>(w1_row_b) + blk_idx);
            out3 = moe_ld_cs_u4(reinterpret_cast<const uint4*>(w3_row_b) + blk_idx);
        } else {
            out1 = moe_ld_cs_u4_safe(w1_row_b + static_cast<size_t>(blk_idx) * 16);
            out3 = moe_ld_cs_u4_safe(w3_row_b + static_cast<size_t>(blk_idx) * 16);
        }
    };

    uint4 pf_w1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_w3 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t pf_sc1 = 255u;
    uint8_t pf_sc3 = 255u;
    if (num_pairs > 0) {
        load_x_stage64(0, 0);
        moe_cp_async_commit();
        if (w_valid && tid4 < k_blocks) {
            load_w13_vec(tid4, pf_w1, pf_w3);
            pf_sc1 = __ldg(w1_sc_row + tid4);
            pf_sc3 = __ldg(w3_sc_row + tid4);
        }
    }

    float g_acc[RM][4];
    float u_acc[RM][4];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        g_acc[mi][0] = g_acc[mi][1] = g_acc[mi][2] = g_acc[mi][3] = 0.0f;
        u_acc[mi][0] = u_acc[mi][1] = u_acc[mi][2] = u_acc[mi][3] = 0.0f;
    }

    int cur = 0;
    for (int ki4 = 0; ki4 < k_blocks; ki4 += 4) {
        const uint4 cur_w1 = pf_w1;
        const uint4 cur_w3 = pf_w3;
        const uint8_t cur_sc1 = pf_sc1;
        const uint8_t cur_sc3 = pf_sc3;

        // Issue next 64B cache-line prefetch for ki4+4 BEFORE the 2 BK=64 (4 x k32) MMA pairs!
        const int nki_blk = ki4 + 4 + tid4;
        if (w_valid && nki_blk < k_blocks) {
            load_w13_vec(nki_blk, pf_w1, pf_w3);
            pf_sc1 = __ldg(w1_sc_row + nki_blk);
            pf_sc3 = __ldg(w3_sc_row + nki_blk);
        } else {
            pf_w1 = make_uint4(0u, 0u, 0u, 0u);
            pf_w3 = make_uint4(0u, 0u, 0u, 0u);
            pf_sc1 = 255u;
            pf_sc3 = 255u;
        }

        #pragma unroll
        for (int p_sub = 0; p_sub < 2; ++p_sub) {
            const int ki0 = ki4 + p_sub * 2;
            if (ki0 >= k_blocks) break;
            const int pair_idx = ki0 >> 1;
            const int nxt = (cur + 1 == SA_ST) ? 0 : (cur + 1);
            if (pair_idx + 1 < num_pairs) {
                load_x_stage64(pair_idx + 1, nxt);
                moe_cp_async_commit();
            }

            uint32_t b1_a0, b1_a1, sfb1_a, b3_a0, b3_a1, sfb3_a;
            mxfp4_shfl_unpack_k32(cur_w1, cur_sc1, group, tid4, p_sub * 2, b1_a0, b1_a1, sfb1_a);
            mxfp4_shfl_unpack_k32(cur_w3, cur_sc3, group, tid4, p_sub * 2, b3_a0, b3_a1, sfb3_a);

            uint32_t b1_b0 = 0u, b1_b1 = 0u, sfb1_b = 127u;
            uint32_t b3_b0 = 0u, b3_b1 = 0u, sfb3_b = 127u;
            const bool has_ki1 = (ki0 + 1 < k_blocks);
            if (has_ki1) {
                mxfp4_shfl_unpack_k32(cur_w1, cur_sc1, group, tid4, p_sub * 2 + 1, b1_b0, b1_b1, sfb1_b);
                mxfp4_shfl_unpack_k32(cur_w3, cur_sc3, group, tid4, p_sub * 2 + 1, b3_b0, b3_b1, sfb3_b);
            }

            if (pair_idx + 1 < num_pairs) moe_cp_async_wait<1>();
            else moe_cp_async_wait<0>();
            __syncthreads();

            #pragma unroll
            for (int mi = 0; mi < RM; ++mi) {
                if (mi * 16 >= m_cnt) break;
                const int rm0 = mi * 16 + group;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][tid4 * 4 + 16]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][tid4 * 4 + 16]);
                const uint32_t sfa = static_cast<uint32_t>(smem.main.s_asc[cur][0][mi * 16 + sf_row_off]);
                moe_mma_mxf8_m16n8k32(g_acc[mi][0], g_acc[mi][1], g_acc[mi][2], g_acc[mi][3],
                                      a0, a1, a2, a3, b1_a0, b1_a1, sfa, sfb1_a);
                moe_mma_mxf8_m16n8k32(u_acc[mi][0], u_acc[mi][1], u_acc[mi][2], u_acc[mi][3],
                                      a0, a1, a2, a3, b3_a0, b3_a1, sfa, sfb3_a);
            }
            if (has_ki1) {
                #pragma unroll
                for (int mi = 0; mi < RM; ++mi) {
                    if (mi * 16 >= m_cnt) break;
                    const int rm0 = mi * 16 + group;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][32 + tid4 * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][32 + tid4 * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][32 + tid4 * 4 + 16]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][32 + tid4 * 4 + 16]);
                    const uint32_t sfa = static_cast<uint32_t>(smem.main.s_asc[cur][1][mi * 16 + sf_row_off]);
                    moe_mma_mxf8_m16n8k32(g_acc[mi][0], g_acc[mi][1], g_acc[mi][2], g_acc[mi][3],
                                          a0, a1, a2, a3, b1_b0, b1_b1, sfa, sfb1_b);
                    moe_mma_mxf8_m16n8k32(u_acc[mi][0], u_acc[mi][1], u_acc[mi][2], u_acc[mi][3],
                                          a0, a1, a2, a3, b3_b0, b3_b1, sfa, sfb3_b);
                }
            }
            cur = nxt;
        }
    }

    __syncthreads();

    // Fused Epilogue: Clamped SwiGLU * router_w -> 2x 32-elem MXFP8 blocks via streaming stores (protects L2 x_fp8)!
    auto swiglu_mul = [swiglu_limit](float gv, float uv, float rw) -> float {
        if (swiglu_limit > 0.0f) {
            uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            gv = fminf(gv, swiglu_limit);
        }
        return (gv / (1.0f + expf(-gv))) * uv * rw;
    };

    const int n_blocks = N >> 5;
    const int q_r = tid >> 4;          // 0..15 (row within 16-row chunk)
    const int q_blk = (tid >> 3) & 1;  // 0..1 (which 32-elem block of BN=64)
    const int q_c4 = (tid & 7) * 4;    // 0, 4, ..., 28

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        const int m_chunk = mi * 16;
        if (m_chunk >= m_cnt) break;
        const int r0 = m_chunk + group;
        const int r1 = r0 + 8;
        const float rw0 = (r0 < m_cnt) ? s_rw[r0] : 0.0f;
        const float rw1 = (r1 < m_cnt) ? s_rw[r1] : 0.0f;
        const int ln0 = wn + tid4 * 2;
        smem.s_act[group][ln0]         = swiglu_mul(g_acc[mi][0], u_acc[mi][0], rw0);
        smem.s_act[group][ln0 + 1]     = swiglu_mul(g_acc[mi][1], u_acc[mi][1], rw0);
        smem.s_act[group + 8][ln0]     = swiglu_mul(g_acc[mi][2], u_acc[mi][2], rw1);
        smem.s_act[group + 8][ln0 + 1] = swiglu_mul(g_acc[mi][3], u_acc[mi][3], rw1);
        __syncthreads();

        const int lm = m_chunk + q_r;
        const int gn_blk0 = n_blk + q_blk * 32;
        if (lm < m_cnt && gn_blk0 < N) {
            const float* sp = &smem.s_act[q_r][q_blk * 32 + q_c4];
            float v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            const uint32_t mask8 = 0xFFu << (tid & 24);
            amax = fmaxf(amax, __shfl_xor_sync(mask8, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(mask8, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(mask8, amax, 4));
            uint8_t su8 = moe_ue8m0_ceil(fmaxf(amax, 1e-12f) / 448.0f);
            float sc_f = moe_ue8m0_decode(su8);
            float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            uint16_t q0 = moe_f32x2_to_e4m3x2(v0 * inv, v1 * inv);
            uint16_t q1 = moe_f32x2_to_e4m3x2(v2 * inv, v3 * inv);
            const size_t gm = static_cast<size_t>(m_start + lm);
            const uint32_t packed_q = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
            uint32_t* dst_q = reinterpret_cast<uint32_t*>(out_x2_fp8 + gm * N + gn_blk0 + q_c4);
            asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(dst_q), "r"(packed_q));
            if (q_c4 == 0) {
                out_x2_sc[gm * n_blocks + (gn_blk0 >> 5)] = su8;
            }
        }
        __syncthreads();
    }
    pdl_trigger_next();
}

// Native MXFP4 Grouped TC GEMM for w2 (BN=128: 8 warps x 16 rows/warp, BK=64, STRIDE=80) + coalesced SMEM scatter-add!
// Grid: ((hidden_size + 127) / 128, max_tiles), Block: 256 threads.
template <int BM, int MIN_BLOCKS = (BM <= 96 ? 2 : 1)>
__global__ __launch_bounds__(256, MIN_BLOCKS) void mxfp4_grouped_tc_w2_kernel(
    const uint8_t* __restrict__ x2_fp8,      // [n_slots, inter_dim]
    const uint8_t* __restrict__ x2_sc,       // [n_slots, inter_dim / 32]
    const ExpertWeightDesc* __restrict__ local_experts,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_mc,
    const int32_t* __restrict__ sorted_tok,
    float* __restrict__ y_acc_f32,           // [M, hidden_size]
    int N,                                   // hidden_size (multiple of 32)
    int K) {                                 // inter_dim (multiple of 32)
    static_assert(BM % 16 == 0 && BM <= 160, "BM must be a multiple of 16 up to 160");
    constexpr int BN = 128;
    constexpr int RM = BM / 16;
    constexpr int RN = 2;
    constexpr int SA_ST = 3;       // 3-stage ring prevents WAR race without extra barrier (<= 40.0 KB static SMEM @ BM=160)
    constexpr int SA_STRIDE = 80;

    const int tile_idx = blockIdx.y;
    pdl_wait_producer();
    if (tile_idx >= *d_num_tiles) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int tid4 = lane & 3;    // 0..3
    const int n_blk = blockIdx.x * BN;
    const int wn = warp_id * 16;
    const int sf_row_off = (tid4 & 1) ? (group + 8) : group;

    const int le = tile_e[tile_idx];
    const int m_start = tile_m0[tile_idx];
    const int m_cnt = tile_mc[tile_idx];
    const int m_active_pad = (m_cnt + 15) & ~15;
    const ExpertWeightDesc ed = local_experts[le];
    const uint8_t* w2p = static_cast<const uint8_t*>(ed.w2_data);
    const uint8_t* w2s = static_cast<const uint8_t*>(ed.w2_scale);
    const int k_blocks = K >> 5;
    const int num_pairs = (k_blocks + 1) >> 1;
    const int k_half = K >> 1;

    union __align__(16) SmemW2 {
        struct {
            __align__(16) uint8_t s_a[SA_ST][BM][SA_STRIDE];
            uint8_t s_asc[SA_ST][2][BM];
        } main;
        float s_y[16][132];
    };
    __shared__ SmemW2 smem;
    __shared__ int32_t s_tok[BM];

    if (tid < BM) s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
    __syncthreads();

    const int r_in = tid >> 2;  // 0..63
    const int c8 = tid & 3;
    auto load_x_stage64 = [&](int pair_idx, int st) __attribute__((always_inline)) {
        const int ki = pair_idx << 1;
        const int k0 = ki << 5;
        const bool has_second = (ki + 1 < k_blocks);
        #pragma unroll
        for (int r0 = 0; r0 < BM; r0 += 64) {
            const int lr = r0 + r_in;
            if (lr < BM && lr < m_active_pad) {
                const bool valid_r = (lr < m_cnt);
                const size_t gm = static_cast<size_t>(m_start + lr);
                if (valid_r && (has_second || c8 < 2)) {
                    moe_cp_async16(&smem.main.s_a[st][lr][c8 * 16],
                                   x2_fp8 + gm * K + k0 + c8 * 16);
                } else {
                    *reinterpret_cast<uint4*>(&smem.main.s_a[st][lr][c8 * 16]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (c8 == 0) {
                    smem.main.s_asc[st][0][lr] = valid_r ? __ldg(x2_sc + gm * k_blocks + ki) : 127u;
                } else if (c8 == 1) {
                    smem.main.s_asc[st][1][lr] = (valid_r && has_second)
                        ? __ldg(x2_sc + gm * k_blocks + ki + 1)
                        : 127u;
                }
            }
        }
    };

    const int w_gn0 = n_blk + wn + group;
    const int w_gn1 = w_gn0 + 8;
    const bool w_v0 = (w_gn0 < N);
    const bool w_v1 = (w_gn1 < N);
    const uint8_t* w2_row0_b = w_v0 ? (w2p + static_cast<size_t>(w_gn0) * k_half) : nullptr;
    const uint8_t* w2_row1_b = w_v1 ? (w2p + static_cast<size_t>(w_gn1) * k_half) : nullptr;
    const uint8_t* w2_sc0_row = w_v0 ? (w2s + static_cast<size_t>(w_gn0) * k_blocks) : nullptr;
    const uint8_t* w2_sc1_row = w_v1 ? (w2s + static_cast<size_t>(w_gn1) * k_blocks) : nullptr;
    const bool w2_aligned16 = ((reinterpret_cast<uintptr_t>(w2p) & 15u) == 0u);

    auto load_w2_vec = [&](const uint8_t* row_b, int blk_idx) __attribute__((always_inline)) -> uint4 {
        if (w2_aligned16) {
            return moe_ld_cs_u4(reinterpret_cast<const uint4*>(row_b) + blk_idx);
        }
        return moe_ld_cs_u4_safe(row_b + static_cast<size_t>(blk_idx) * 16);
    };

    uint4 pf_w0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_w1 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t pf_sc0 = 255u;
    uint8_t pf_sc1 = 255u;
    if (num_pairs > 0) {
        load_x_stage64(0, 0);
        moe_cp_async_commit();
        if (w_v0 && tid4 < k_blocks) {
            pf_w0 = load_w2_vec(w2_row0_b, tid4);
            pf_sc0 = __ldg(w2_sc0_row + tid4);
        }
        if (w_v1 && tid4 < k_blocks) {
            pf_w1 = load_w2_vec(w2_row1_b, tid4);
            pf_sc1 = __ldg(w2_sc1_row + tid4);
        }
    }

    float acc[RM][RN][4];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi)
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int cur = 0;
    for (int ki4 = 0; ki4 < k_blocks; ki4 += 4) {
        const uint4 cur_w0 = pf_w0;
        const uint4 cur_w1 = pf_w1;
        const uint8_t cur_sc0 = pf_sc0;
        const uint8_t cur_sc1 = pf_sc1;

        const int nki_blk = ki4 + 4 + tid4;
        if (w_v0 && nki_blk < k_blocks) {
            pf_w0 = load_w2_vec(w2_row0_b, nki_blk);
            pf_sc0 = __ldg(w2_sc0_row + nki_blk);
        } else {
            pf_w0 = make_uint4(0u, 0u, 0u, 0u);
            pf_sc0 = 255u;
        }
        if (w_v1 && nki_blk < k_blocks) {
            pf_w1 = load_w2_vec(w2_row1_b, nki_blk);
            pf_sc1 = __ldg(w2_sc1_row + nki_blk);
        } else {
            pf_w1 = make_uint4(0u, 0u, 0u, 0u);
            pf_sc1 = 255u;
        }

        #pragma unroll
        for (int p_sub = 0; p_sub < 2; ++p_sub) {
            const int ki0 = ki4 + p_sub * 2;
            if (ki0 >= k_blocks) break;
            const int pair_idx = ki0 >> 1;
            const int nxt = (cur + 1 == SA_ST) ? 0 : (cur + 1);
            if (pair_idx + 1 < num_pairs) {
                load_x_stage64(pair_idx + 1, nxt);
                moe_cp_async_commit();
            }

            uint32_t b00_a, b01_a, sfb0_a, b10_a, b11_a, sfb1_a;
            mxfp4_shfl_unpack_k32(cur_w0, cur_sc0, group, tid4, p_sub * 2, b00_a, b01_a, sfb0_a);
            mxfp4_shfl_unpack_k32(cur_w1, cur_sc1, group, tid4, p_sub * 2, b10_a, b11_a, sfb1_a);

            uint32_t b00_b = 0u, b01_b = 0u, sfb0_b = 127u;
            uint32_t b10_b = 0u, b11_b = 0u, sfb1_b = 127u;
            const bool has_ki1 = (ki0 + 1 < k_blocks);
            if (has_ki1) {
                mxfp4_shfl_unpack_k32(cur_w0, cur_sc0, group, tid4, p_sub * 2 + 1, b00_b, b01_b, sfb0_b);
                mxfp4_shfl_unpack_k32(cur_w1, cur_sc1, group, tid4, p_sub * 2 + 1, b10_b, b11_b, sfb1_b);
            }

            if (pair_idx + 1 < num_pairs) moe_cp_async_wait<1>();
            else moe_cp_async_wait<0>();
            __syncthreads();

            #pragma unroll
            for (int mi = 0; mi < RM; ++mi) {
                if (mi * 16 >= m_cnt) break;
                const int rm0 = mi * 16 + group;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][tid4 * 4 + 16]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][tid4 * 4 + 16]);
                const uint32_t sfa = static_cast<uint32_t>(smem.main.s_asc[cur][0][mi * 16 + sf_row_off]);
                moe_mma_mxf8_m16n8k32(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                                      a0, a1, a2, a3, b00_a, b01_a, sfa, sfb0_a);
                moe_mma_mxf8_m16n8k32(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                                      a0, a1, a2, a3, b10_a, b11_a, sfa, sfb1_a);
            }
            if (has_ki1) {
                #pragma unroll
                for (int mi = 0; mi < RM; ++mi) {
                    if (mi * 16 >= m_cnt) break;
                    const int rm0 = mi * 16 + group;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][32 + tid4 * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][32 + tid4 * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][32 + tid4 * 4 + 16]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][32 + tid4 * 4 + 16]);
                    const uint32_t sfa = static_cast<uint32_t>(smem.main.s_asc[cur][1][mi * 16 + sf_row_off]);
                    moe_mma_mxf8_m16n8k32(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                                          a0, a1, a2, a3, b00_b, b01_b, sfa, sfb0_b);
                    moe_mma_mxf8_m16n8k32(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                                          a0, a1, a2, a3, b10_b, b11_b, sfa, sfb1_b);
                }
            }
            cur = nxt;
        }
    }

    __syncthreads();

    // Coalesced SMEM-staged scatter-add into y_acc_f32 (256 threads = 2 rows x 128 contiguous cols!)
    const int s_row_off = tid >> 7;  // 0..1
    const int s_col = tid & 127;     // 0..127
    const int gn = n_blk + s_col;
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        const int m_chunk = mi * 16;
        if (m_chunk >= m_cnt) break;
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni) {
            const int ln0 = wn + ni * 8 + tid4 * 2;
            smem.s_y[group][ln0]         = acc[mi][ni][0];
            smem.s_y[group][ln0 + 1]     = acc[mi][ni][1];
            smem.s_y[group + 8][ln0]     = acc[mi][ni][2];
            smem.s_y[group + 8][ln0 + 1] = acc[mi][ni][3];
        }
        __syncthreads();
        if (gn < N) {
            #pragma unroll
            for (int r0 = 0; r0 < 16; r0 += 2) {
                const int lr = r0 + s_row_off;
                const int lm = m_chunk + lr;
                if (lm < m_cnt) {
                    const int tok = s_tok[lm];
                    if (tok >= 0) {
                        atomicAdd(&y_acc_f32[static_cast<size_t>(tok) * N + gn], smem.s_y[lr][s_col]);
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger_next();
}

template <int BM>
static void dispatch_mxfp4_tc_prefill_impl(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    uint8_t* x2_fp8_buf,
    uint8_t* x2_sc_buf,
    float* y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int M,
    int n_slots,
    cudaStream_t stream) {
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / BM);
    auto& sc = moe_group_scratch(stream);
    sc.ensure_tc_prefill(n_local_experts, n_slots, max_tiles, stream);
    sc.ensure_tc_x(static_cast<size_t>(M) * hidden_size, stream);

    moe_tc_count_and_tiles_kernel<BM><<<1, 256, 0, stream>>>(
        topk_indices, exp_start, n_local_experts, n_slots,
        sc.d_tc_counts, sc.d_tc_offsets,
        sc.d_tc_cursor, sc.d_tc_num_tiles,
        sc.d_tc_tile_e, sc.d_tc_tile_m0,
        sc.d_tc_tile_mc);
    SPARK_KERNEL_CHECK();
    moe_tc_scatter_slots_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(
        topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots,
        sc.d_tc_offsets, sc.d_tc_cursor,
        sc.d_tc_sorted_tok, sc.d_tc_sorted_e,
        sc.d_tc_sorted_w);
    SPARK_KERNEL_CHECK();

    const int64_t qblks64 = ((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64;
    const int qblks = static_cast<int>(qblks64);
    moe_mxfp4_quant_x_row32_kernel<<<qblks, 256, 0, stream>>>(
        x, sc.d_tc_x_fp8, sc.d_tc_x_sc, M, hidden_size);
    SPARK_KERNEL_CHECK();

    dim3 g13((inter_dim + 63) / 64, max_tiles);
    launch_pdl(mxfp4_grouped_tc_w13_swiglu_kernel<BM>, g13, dim3(256), 0, stream,
               sc.d_tc_x_fp8, sc.d_tc_x_sc,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               sc.d_tc_sorted_w, x2_fp8_buf, x2_sc_buf,
               inter_dim, hidden_size, swiglu_limit);

    dim3 g2((hidden_size + 127) / 128, max_tiles);
    launch_pdl(mxfp4_grouped_tc_w2_kernel<BM>, g2, dim3(256), 0, stream,
               x2_fp8_buf, x2_sc_buf,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               y_acc_f32, hidden_size, inter_dim);
}

}  // namespace

bool launch_moe_prefill_mxfp4_tc(
    const __nv_bfloat16* x,
    const ExpertWeightDesc* local_experts,
    const int32_t* topk_indices,
    const float* topk_weights,
    uint8_t* x2_fp8_buf,
    uint8_t* x2_sc_buf,
    float* y_acc_f32,
    int exp_start,
    int n_local_experts,
    int topk,
    int hidden_size,
    int inter_dim,
    float swiglu_limit,
    int M,
    cudaStream_t stream) {
    if (M <= 0 || topk <= 0 || n_local_experts <= 0 || n_local_experts > 1024) return false;
    if (hidden_size <= 0 || inter_dim <= 0 || (hidden_size % 32) != 0 || (inter_dim % 32) != 0) return false;
    if (!x || !local_experts || !topk_indices || !topk_weights || !x2_fp8_buf || !x2_sc_buf || !y_acc_f32) return false;
    if (((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(x2_fp8_buf) & 15u) != 0u)) {
        return false;
    }
    const int64_t n_slots64 = static_cast<int64_t>(M) * static_cast<int64_t>(topk);
    if (n_slots64 <= 0 || n_slots64 > INT_MAX) return false;
    const int64_t qblks64 = ((static_cast<int64_t>(M) * (hidden_size >> 5)) + 63) / 64;
    if (qblks64 > INT_MAX) return false;
    const int n_slots = static_cast<int>(n_slots64);
    // Select BM by average slots per local expert (n_slots / n_local_experts) instead of raw M so 384-expert TP=3
    // never splits 47% of experts into 2 cold-DRAM tiles at M=4096 (avg=64 -> BM=96) or 3 tiles at M=8192 (avg=128 -> BM=160)!
    const int avg_slots = (n_slots + n_local_experts - 1) / n_local_experts;
    const int bm_sel = (avg_slots > 80) ? 160 :
                       (avg_slots > 48) ? 96  :
                       (avg_slots > 36) ? 64  :
                       (avg_slots > 20) ? 48  :
                       (avg_slots > 10) ? 32  : 16;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / bm_sel);
    if (max_tiles > 65535) return false;
    if (bm_sel == 160) {
        dispatch_mxfp4_tc_prefill_impl<160>(
            x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32,
            exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream);
    } else if (bm_sel == 96) {
        dispatch_mxfp4_tc_prefill_impl<96>(
            x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32,
            exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream);
    } else if (bm_sel == 64) {
        dispatch_mxfp4_tc_prefill_impl<64>(
            x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32,
            exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream);
    } else if (bm_sel == 48) {
        dispatch_mxfp4_tc_prefill_impl<48>(
            x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32,
            exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream);
    } else if (bm_sel == 32) {
        dispatch_mxfp4_tc_prefill_impl<32>(
            x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32,
            exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream);
    } else {
        dispatch_mxfp4_tc_prefill_impl<16>(
            x, local_experts, topk_indices, topk_weights, x2_fp8_buf, x2_sc_buf, y_acc_f32,
            exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, M, n_slots, stream);
    }
    return true;
}

}  // namespace kernels
}  // namespace spark
