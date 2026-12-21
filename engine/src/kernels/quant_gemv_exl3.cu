#include "gemm_internal.cuh"

#include <algorithm>

namespace spark {
namespace kernels {
using namespace detail;

namespace {

// ============================================================================
// 4-WARP SPLIT-K COALESCED ROW-TRELLIS EXL3/QTIP + 16-PT RHT GEMV/GEMM!
// ============================================================================
template <int ROW_BITS_T>
__global__ void exl3_trellis_rht_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ tiles_packed,
    const __half* __restrict__ tile_scales,
    const int8_t* __restrict__ su_signs,
    const int8_t* __restrict__ sv_signs,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K,
    int bpw_x100,
    bool accumulate) {
    int warp_id   = threadIdx.x >> 5;
    int lane      = threadIdx.x & 31;
    int lane16    = lane & 15;
    int half_warp = lane >> 4;
    int nt        = blockIdx.x;
    int row_m     = blockIdx.y;
    if (nt * 16 >= N || row_m >= M) return;

    const int n_tiles_k = K >> 4;
    const int row_bits  = (ROW_BITS_T > 0) ? ROW_BITS_T : ((16 * bpw_x100) / 100);
    const int tile_bytes = (16 * row_bits) >> 3;
    const int n_words    = tile_bytes >> 2;

    __shared__ float s_xrot[4][2][16];
    __shared__ uint32_t s_tile[4][2][32];
    __shared__ float s_red[4][16];

    float y_rot_acc = 0.0f;
    const __nv_bfloat16* xm = x + static_cast<size_t>(row_m) * K;
    const size_t row_tile_base = static_cast<size_t>(nt) * n_tiles_k;
    const int hw_id = warp_id * 2 + half_warp;

    for (int kt = hw_id; kt < n_tiles_k; kt += 8) {
        float xv = __bfloat162float(xm[kt * 16 + lane16]);
        if (sv_signs) xv *= static_cast<float>(sv_signs[kt * 16 + lane16]);
        s_xrot[warp_id][half_warp][lane16] = fwht16_exact(xv, lane16);

        size_t tile_idx = row_tile_base + kt;
        const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tiles_packed + tile_idx * tile_bytes);
        uint32_t* st = s_tile[warp_id][half_warp];
        if (lane16 < n_words) st[lane16] = __ldg(t32 + lane16);
        if (lane16 + 16 < n_words) st[lane16 + 16] = __ldg(t32 + lane16 + 16);
        __syncwarp(half_warp ? 0xFFFF0000u : 0x0000FFFFu);

        float sc = __half2float(__ldg(tile_scales + tile_idx));
        uint64_t rword = extract_smem_u64(st, n_words, lane16 * row_bits);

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
        y_rot_acc = fmaf(dot, sc, y_rot_acc);
    }

    y_rot_acc += __shfl_down_sync(0xffffffff, y_rot_acc, 16);
    if (half_warp == 0) s_red[warp_id][lane16] = y_rot_acc;
    __syncthreads();

    if (warp_id == 0) {
        float tot = (half_warp == 0)
            ? (s_red[0][lane16] + s_red[1][lane16] + s_red[2][lane16] + s_red[3][lane16])
            : 0.0f;
        float y_val = fwht16_exact(tot, lane16);
        if (half_warp == 0) {
            int out_n = nt * 16 + lane16;
            if (out_n < N) {
                if (su_signs) y_val *= static_cast<float>(su_signs[out_n]);
                size_t idx = static_cast<size_t>(row_m) * N + out_n;
                float prev = accumulate ? __bfloat162float(y[idx]) : 0.0f;
                y[idx] = __float2bfloat16(prev + y_val);
            }
        }
    }
}

}  // namespace

void launch_exl3_trellis_gemm(
    const __nv_bfloat16* x,
    const uint8_t* tiles_packed,
    const __half* tile_scales,
    const int8_t* su_signs,
    const int8_t* sv_signs,
    __nv_bfloat16* y,
    int M, int N, int K,
    int bpw_x100,
    bool accumulate,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K % 16) != 0) {
        throw std::invalid_argument("launch_exl3_trellis_gemm: K must be a multiple of 16");
    }
    int row_bits = (16 * bpw_x100) / 100;
    for (int m0 = 0; m0 < M; m0 += 65535) {
        int cm = std::min(M - m0, 65535);
        const __nv_bfloat16* xc = x + static_cast<size_t>(m0) * K;
        __nv_bfloat16* yc = y + static_cast<size_t>(m0) * N;
        dim3 grid((N + 15) / 16, cm);
        if (row_bits == 44) {
            exl3_trellis_rht_gemm_kernel<44><<<grid, 128, 0, stream>>>(
                xc, tiles_packed, tile_scales, su_signs, sv_signs, yc, cm, N, K, bpw_x100, accumulate);
        } else if (row_bits == 48) {
            exl3_trellis_rht_gemm_kernel<48><<<grid, 128, 0, stream>>>(
                xc, tiles_packed, tile_scales, su_signs, sv_signs, yc, cm, N, K, bpw_x100, accumulate);
        } else if (row_bits == 40) {
            exl3_trellis_rht_gemm_kernel<40><<<grid, 128, 0, stream>>>(
                xc, tiles_packed, tile_scales, su_signs, sv_signs, yc, cm, N, K, bpw_x100, accumulate);
        } else {
            exl3_trellis_rht_gemm_kernel<0><<<grid, 128, 0, stream>>>(
                xc, tiles_packed, tile_scales, su_signs, sv_signs, yc, cm, N, K, bpw_x100, accumulate);
        }
        SPARK_KERNEL_CHECK();
    }
}

}  // namespace kernels
}  // namespace spark
