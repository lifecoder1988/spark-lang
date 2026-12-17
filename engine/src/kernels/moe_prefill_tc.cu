#include "moe_internal.cuh"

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
    return 0;
#endif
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
    const int nb = blockIdx.y;
    const int k0 = kb * 32;
    const int n0 = nb * 32;
    const int n_tiles_k = K >> 4;
    const int tid = threadIdx.x;

    __shared__ float s_lut[256];
    __shared__ uint32_t s_raw[4][N_WORDS + 2];
    __shared__ float s_blk[32][32];
    __shared__ float s_wmax[8];
    __shared__ float s_inv;

    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);
    __syncthreads();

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
        if (lane16 < N_WORDS) sr[lane16] = t32[lane16];
        if (lane16 + 16 < N_WORDS) sr[lane16 + 16] = t32[lane16 + 16];
        if (lane16 < 2) sr[N_WORDS + lane16] = 0u;
        __syncwarp();

        uint32_t lo, hi;
        moe_extract_smem_u32x2(sr, N_WORDS, lane16 * ROW_BITS, lo, hi);
        uint32_t state = kExl3InitState;
        float row_v[16];
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            constexpr int pb = (0);
            (void)pb;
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
            uint8_t su8 = moe_ue8m0_ceil(fmaxf(bm, 1e-12f) * (1.0f / 448.0f));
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
    dim3 grid(K / 32, N / 32);
    int row_bits = (16 * bpw_x100) / 100;
    if (row_bits == 40 && bpw_x100 == 250) {
        exl3_dequant_to_mxfp8_32x32_kernel<40><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(tiles_packed), static_cast<const __half*>(tile_scales),
            su, sv, out_fp8, out_scale, N, K);
    } else if (row_bits == 44 && bpw_x100 == 275) {
        exl3_dequant_to_mxfp8_32x32_kernel<44><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(tiles_packed), static_cast<const __half*>(tile_scales),
            su, sv, out_fp8, out_scale, N, K);
    } else if (row_bits == 48 && bpw_x100 == 300) {
        exl3_dequant_to_mxfp8_32x32_kernel<48><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(tiles_packed), static_cast<const __half*>(tile_scales),
            su, sv, out_fp8, out_scale, N, K);
    } else {
        throw std::invalid_argument("launch_exl3_dequant_to_mxfp8: unsupported bpw_x100=" + std::to_string(bpw_x100));
    }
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
#endif
}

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
#else
    (void)sfa; (void)sfb;
    moe_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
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
    const uint8_t sa_u8 = moe_ue8m0_ceil(amax * (1.0f / 448.0f));
    const float inv_a = 1.0f / __uint_as_float(static_cast<uint32_t>(sa_u8) << 23);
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

// MODE: 0 = w1 (BF16 out[gm, gn]), 1 = w3 (BF16 out[gm, gn]), 2 = w2 (atomicAdd FP32 y_acc[sorted_tok[gm], gn])
// Single-sync (1 __syncthreads() per BK=32) warp-local EXL3 -> FP8 -> sm_121a hardware MXFP8 TC kernel!
// - WM=1, WN=8: each warp decodes and consumes its OWN 16 output rows [wid*16..wid*16+15] (zero cross-warp
//   s_b barrier, zero s_bsc SMEM, b00/b01/b10/b11 preloaded once across all RM M-tiles!).
// - Warp-coalesced 128-bit ld.global.cs.v4.u32 + 1-ahead register prefetch of 2 consecutive EXL3 tiles
//   (160/176/192 bytes = 10/11/12 uint4s for bpw=2.50/2.75/3.00).
// - 3-stage cp.async.ca.shared.global s_a[3][BM][32] overlaps X[ki+1] load with EXL3 decode + MMA[ki]
//   using only 1 __syncthreads() per iteration.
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
    int K) {
    static_assert(BM % 16 == 0, "BM must be a multiple of 16");
    constexpr int BN = 128;
    constexpr int RM = BM / 16;
    constexpr int RN = 2;
    constexpr int SA_ST = 3;
    constexpr int TILE_BYTES = (16 * ROW_BITS) >> 3;
    constexpr int N_WORDS = TILE_BYTES >> 2;
    static_assert((2 * TILE_BYTES) % 16 == 0, "2 consecutive EXL3 tiles must be 16-byte aligned");
    constexpr int U4_PER_W = (2 * TILE_BYTES) >> 4;  // 10 (2.50), 11 (2.75), 12 (3.00)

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
            __align__(16) uint32_t s_raw[8][2 * N_WORDS + 4];
            __align__(16) uint8_t s_a[SA_ST][BM][32];
            __align__(16) uint8_t s_b[8][16][32];
            uint8_t s_asc[SA_ST][BM];
        } main;
        float s_y[16][BN];
    };
    __shared__ SmemStorage smem;
    __shared__ int32_t s_tok[BM];

    smem.main.s_lut[tid] = __ldg(&kExl3GaussLut[tid]);
    if (lane < 4) smem.main.s_raw[warp_id][2 * N_WORDS + lane] = 0u;
    if constexpr (MODE == 2) {
        if (tid < BM) s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
    }

    const int nt = (n_blk >> 4) + warp_id;
    const bool valid_n = (nt * 16 < N);
    const uint8_t* nt_tiles = tiles + static_cast<size_t>(nt) * n_tiles_k * TILE_BYTES;
    const __half* nt_scales = scales + static_cast<size_t>(nt) * n_tiles_k;
    const bool tiles_aligned16 = ((reinterpret_cast<uintptr_t>(tiles) & 15u) == 0u);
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
        if (tiles_aligned16 && lane < U4_PER_W) {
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

        uint32_t sfb = 0u;
        if (valid_n) {
            if (tiles_aligned16) {
                if (lane < U4_PER_W) reinterpret_cast<uint4*>(smem.main.s_raw[warp_id])[lane] = pf_w;
            } else {
                const uint32_t* t32 = reinterpret_cast<const uint32_t*>(nt_tiles + ki * (2 * TILE_BYTES));
                uint32_t* dst32 = smem.main.s_raw[warp_id];
                dst32[lane] = __ldcs(&t32[lane]);
                if (lane + 32 < 2 * N_WORDS) dst32[lane + 32] = __ldcs(&t32[lane + 32]);
            }
            const float sc_me = __half2float(__shfl_sync(0xffffffff, pf_s, tc));
            if (ki + 1 < num_k) {
                if (tiles_aligned16 && lane < U4_PER_W) {
                    pf_w = moe_ld_cs_u4(reinterpret_cast<const uint4*>(nt_tiles + (ki + 1) * (2 * TILE_BYTES)) + lane);
                }
                if (lane < 2) pf_s = __ldg(nt_scales + (ki + 1) * 2 + lane);
            }
            const float sc_peer = __shfl_xor_sync(0xffffffff, sc_me, 16);
            const float max_sc = fmaxf(fabsf(sc_me), fabsf(sc_peer));
            const uint8_t sb_u8 = (max_sc > 1e-12f) ? moe_ue8m0_ceil(max_sc * (2.885635f / 448.0f)) : 0u;
            const float mul_me = (sb_u8 > 0u) ? (sc_me / __uint_as_float(static_cast<uint32_t>(sb_u8) << 23)) : 0.0f;
            sfb = static_cast<uint32_t>(sb_u8);
            __syncwarp();

            const uint32_t* sr = &smem.main.s_raw[warp_id][tc * N_WORDS];
            const int bo = lane16 * ROW_BITS;
            const int wi = bo >> 5;
            const int br = bo & 31;
            const uint32_t lo = __funnelshift_r(sr[wi], sr[wi + 1], br);
            const uint32_t hi = __funnelshift_r(sr[wi + 1], sr[wi + 2], br);
            uint32_t state = kExl3InitState;
            uint32_t p[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float fv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = g * 4 + j;
                    const int prev_b = exl3_col_bit_offset(c, ROW_BITS);
                    const int next_b = exl3_col_bit_offset(c + 1, ROW_BITS);
                    const int kbits = next_b - prev_b;
                    const uint32_t mask = (1u << kbits) - 1u;
                    uint32_t bits;
                    if (next_b <= 32) bits = (lo >> prev_b) & mask;
                    else if (prev_b >= 32) bits = (hi >> (prev_b - 32)) & mask;
                    else bits = __funnelshift_r(lo, hi, prev_b) & mask;
                    state = ((state << kbits) | bits) & 0xFFFFu;
                    fv[j] = smem.main.s_lut[((state * 2654435761u) >> 24) & 0xFFu] * mul_me;
                }
                p[g] = static_cast<uint32_t>(moe_f32x2_to_e4m3x2(fv[0], fv[1])) |
                       (static_cast<uint32_t>(moe_f32x2_to_e4m3x2(fv[2], fv[3])) << 16);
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
    cudaStream_t stream) {
    (void)act_buf;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / BM);
    moe_group_scratch().ensure_tc_prefill(n_local_experts, n_slots, max_tiles, stream);
    moe_group_scratch().ensure_tc_x(static_cast<size_t>(n_slots) * std::max(hidden_size, inter_dim), stream);
    moe_tc_count_and_tiles_kernel<BM><<<1, 256, 0, stream>>>(
        topk_indices, exp_start, n_local_experts, n_slots,
        moe_group_scratch().d_tc_counts, moe_group_scratch().d_tc_offsets,
        moe_group_scratch().d_tc_cursor, moe_group_scratch().d_tc_num_tiles,
        moe_group_scratch().d_tc_tile_e, moe_group_scratch().d_tc_tile_m0,
        moe_group_scratch().d_tc_tile_mc);
    moe_tc_scatter_slots_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(
        topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots,
        moe_group_scratch().d_tc_offsets, moe_group_scratch().d_tc_cursor,
        moe_group_scratch().d_tc_sorted_tok, moe_group_scratch().d_tc_sorted_e,
        moe_group_scratch().d_tc_sorted_w);
    dim3 q13_grid(n_slots, ((hidden_size >> 5) + 63) / 64);
    const int32_t* d_tot_rows = moe_group_scratch().d_tc_offsets + n_local_experts;
    dim3 g13((inter_dim + 127) / 128, max_tiles);
    moe_tc_prerot_quant_kernel<0><<<q13_grid, 256, 0, stream>>>(
        x, local_experts, moe_group_scratch().d_tc_sorted_tok, moe_group_scratch().d_tc_sorted_e,
        d_tot_rows, moe_group_scratch().d_tc_x_fp8, moe_group_scratch().d_tc_x_sc, inter_dim, hidden_size);
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 0>, g13, dim3(256), 0, stream,
               moe_group_scratch().d_tc_x_fp8, moe_group_scratch().d_tc_x_sc,
               local_experts, moe_group_scratch().d_tc_num_tiles,
               moe_group_scratch().d_tc_tile_e, moe_group_scratch().d_tc_tile_m0,
               moe_group_scratch().d_tc_tile_mc, moe_group_scratch().d_tc_sorted_tok,
               static_cast<void*>(g_buf), inter_dim, hidden_size);
    moe_tc_prerot_quant_kernel<1><<<q13_grid, 256, 0, stream>>>(
        x, local_experts, moe_group_scratch().d_tc_sorted_tok, moe_group_scratch().d_tc_sorted_e,
        d_tot_rows, moe_group_scratch().d_tc_x_fp8, moe_group_scratch().d_tc_x_sc, inter_dim, hidden_size);
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 1>, g13, dim3(256), 0, stream,
               moe_group_scratch().d_tc_x_fp8, moe_group_scratch().d_tc_x_sc,
               local_experts, moe_group_scratch().d_tc_num_tiles,
               moe_group_scratch().d_tc_tile_e, moe_group_scratch().d_tc_tile_m0,
               moe_group_scratch().d_tc_tile_mc, moe_group_scratch().d_tc_sorted_tok,
               static_cast<void*>(u_buf), inter_dim, hidden_size);
    dim3 q2_grid(n_slots, ((inter_dim >> 5) + 63) / 64);
    moe_tc_swiglu_prerot_quant_kernel<<<q2_grid, 256, 0, stream>>>(
        g_buf, u_buf, moe_group_scratch().d_tc_sorted_w, local_experts,
        moe_group_scratch().d_tc_sorted_e, d_tot_rows,
        moe_group_scratch().d_tc_x_fp8, moe_group_scratch().d_tc_x_sc,
        hidden_size, inter_dim, swiglu_limit);
    dim3 g2((hidden_size + 127) / 128, max_tiles);
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 2>, g2, dim3(256), 0, stream,
               moe_group_scratch().d_tc_x_fp8, moe_group_scratch().d_tc_x_sc,
               local_experts, moe_group_scratch().d_tc_num_tiles,
               moe_group_scratch().d_tc_tile_e, moe_group_scratch().d_tc_tile_m0,
               moe_group_scratch().d_tc_tile_mc, moe_group_scratch().d_tc_sorted_tok,
               static_cast<void*>(y_acc_f32), hidden_size, inter_dim);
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
    if ((hidden_size % 32) != 0 || (inter_dim % 32) != 0) return false;
    if (uniform_bpw_x100 != 250 && uniform_bpw_x100 != 275 && uniform_bpw_x100 != 300) return false;
    const int n_slots = M * topk;
    const int bm_sel = (M > 2560) ? 80 : (M > 1280) ? 48 : (M > 640) ? 32 : 16;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / bm_sel);
    if (max_tiles > 65535) return false;
    auto run_rb = [&](auto rb_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        if (M > 2560) {
            dispatch_exl3_tc_prefill_impl<RB, 80>(
                x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32,
                exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, stream);
        } else if (M > 1280) {
            dispatch_exl3_tc_prefill_impl<RB, 48>(
                x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32,
                exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, stream);
        } else if (M > 640) {
            dispatch_exl3_tc_prefill_impl<RB, 32>(
                x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32,
                exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, stream);
        } else {
            dispatch_exl3_tc_prefill_impl<RB, 16>(
                x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32,
                exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, stream);
        }
    };
    if (uniform_bpw_x100 == 250) run_rb(std::integral_constant<int, 40>{});
    else if (uniform_bpw_x100 == 275) run_rb(std::integral_constant<int, 44>{});
    else run_rb(std::integral_constant<int, 48>{});
    return true;
}

}  // namespace kernels
}  // namespace spark
