#include "spark/exl3_quant_capi.h"
#include "spark/exl3_codebook.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

// 16x16 normalized Walsh-Hadamard transform on GPU
__global__ void rht_2d_kernel(
    const float* __restrict__ w_in,
    const int8_t* __restrict__ su,
    const int8_t* __restrict__ sv,
    float* __restrict__ w_out,
    int N,
    int K,
    bool invert) {
    __shared__ float tile[16][16];
    int nt = blockIdx.y;
    int kt = blockIdx.x;
    int r = threadIdx.y;
    int c = threadIdx.x;
    int row = nt * 16 + r;
    int col = kt * 16 + c;

    float v = w_in[static_cast<size_t>(row) * K + col];
    if (!invert) {
        if (su) v *= static_cast<float>(su[row]);
        if (sv) v *= static_cast<float>(sv[col]);
    }
    tile[r][c] = v;
    __syncthreads();

    for (int stride = 1; stride < 16; stride <<= 1) {
        float cur = tile[r][c];
        float peer = tile[r][c ^ stride];
        __syncthreads();
        tile[r][c] = (c & stride) ? (peer - cur) : (cur + peer);
        __syncthreads();
    }
    tile[r][c] *= 0.25f;
    __syncthreads();

    for (int stride = 1; stride < 16; stride <<= 1) {
        float cur = tile[r][c];
        float peer = tile[r ^ stride][c];
        __syncthreads();
        tile[r][c] = (r & stride) ? (peer - cur) : (cur + peer);
        __syncthreads();
    }
    float out_v = tile[r][c] * 0.25f;
    if (invert) {
        if (su) out_v *= static_cast<float>(su[row]);
        if (sv) out_v *= static_cast<float>(sv[col]);
    }
    w_out[static_cast<size_t>(row) * K + col] = out_v;
}

// Compute per-tile FP16 RMS scale for all (N/16)*(K/16) tiles (1 block per tile).
__global__ void compute_tile_scales_kernel(
    const float* __restrict__ w_rot,
    __half* __restrict__ tile_scales,
    int N,
    int K) {
    __shared__ float s_sq[256];
    int kt = blockIdx.x;
    int nt = blockIdx.y;
    int tid = threadIdx.x;
    int r = tid >> 4, c = tid & 15;
    float v = w_rot[static_cast<size_t>(nt * 16 + r) * K + (kt * 16 + c)];
    s_sq[tid] = v * v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        float rms = sqrtf(s_sq[0] * (1.0f / 256.0f) + 1e-12f);
        if (!isfinite(rms)) rms = 1e-6f;
        rms = fminf(fmaxf(rms, 1e-6f), 65504.0f);
        tile_scales[static_cast<size_t>(nt) * (K >> 4) + kt] = __float2half(rms);
    }
}

// Fast warp-shuffle + shared-memory bitonic sort for 256 elements (256 threads/block).
// Eliminates 25 of 36 __syncthreads() barriers by performing all intra-warp (j <= 16) stages in registers!
__device__ __forceinline__ void bitonic_sort_256(float* keys, uint32_t* vals, int tid) {
    // k = 2, 4, 8, 16, 32: 100% intra-warp in registers (ZERO __syncthreads()!)
    float k_reg = keys[tid];
    uint32_t v_reg = vals[tid];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        bool asc = ((tid & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            float k_peer = __shfl_xor_sync(0xffffffff, k_reg, j);
            uint32_t v_peer = __shfl_xor_sync(0xffffffff, v_reg, j);
            bool take_min = asc ^ ((tid & j) != 0);
            bool swap = take_min ? (k_peer < k_reg) : (k_peer > k_reg);
            if (swap) {
                k_reg = k_peer;
                v_reg = v_peer;
            }
        }
    }
    keys[tid] = k_reg;
    vals[tid] = v_reg;
    __syncthreads();

    // k = 64, 128, 256: inter-warp via smem for j >= 32, then intra-warp in registers for j <= 16!
    #pragma unroll
    for (int k = 64; k <= 256; k <<= 1) {
        bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                float ki = keys[tid], kj = keys[ixj];
                if ((asc && ki > kj) || (!asc && ki < kj)) {
                    keys[tid] = kj; keys[ixj] = ki;
                    uint32_t vi = vals[tid]; vals[tid] = vals[ixj]; vals[ixj] = vi;
                }
            }
            __syncthreads();
        }
        k_reg = keys[tid];
        v_reg = vals[tid];
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            float k_peer = __shfl_xor_sync(0xffffffff, k_reg, j);
            uint32_t v_peer = __shfl_xor_sync(0xffffffff, v_reg, j);
            bool take_min = asc ^ ((tid & j) != 0);
            bool swap = take_min ? (k_peer < k_reg) : (k_peer > k_reg);
            if (swap) {
                k_reg = k_peer;
                v_reg = v_peer;
            }
        }
        keys[tid] = k_reg;
        vals[tid] = v_reg;
        __syncthreads();
    }
}

// Fast warp-shuffle + shared-memory bitonic sort for 512 elements (256 threads/block, 2 elems/thread).
__device__ __forceinline__ void bitonic_sort_512(float* keys, uint32_t* vals, int tid) {
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int i = tid + pass * 256;
        float k_reg = keys[i];
        uint32_t v_reg = vals[i];
        #pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            bool asc = ((i & k) == 0);
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                float k_peer = __shfl_xor_sync(0xffffffff, k_reg, j);
                uint32_t v_peer = __shfl_xor_sync(0xffffffff, v_reg, j);
                bool take_min = asc ^ ((i & j) != 0);
                bool swap = take_min ? (k_peer < k_reg) : (k_peer > k_reg);
                if (swap) { k_reg = k_peer; v_reg = v_peer; }
            }
        }
        keys[i] = k_reg;
        vals[i] = v_reg;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 64; k <= 512; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int i = tid + pass * 256;
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    float ki = keys[i], kj = keys[ixj];
                    if ((asc && ki > kj) || (!asc && ki < kj)) {
                        keys[i] = kj; keys[ixj] = ki;
                        uint32_t vi = vals[i]; vals[i] = vals[ixj]; vals[ixj] = vi;
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int i = tid + pass * 256;
            bool asc = ((i & k) == 0);
            float k_reg = keys[i];
            uint32_t v_reg = vals[i];
            #pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                float k_peer = __shfl_xor_sync(0xffffffff, k_reg, j);
                uint32_t v_peer = __shfl_xor_sync(0xffffffff, v_reg, j);
                bool take_min = asc ^ ((i & j) != 0);
                bool swap = take_min ? (k_peer < k_reg) : (k_peer > k_reg);
                if (swap) { k_reg = k_peer; v_reg = v_peer; }
            }
            keys[i] = k_reg;
            vals[i] = v_reg;
        }
        __syncthreads();
    }
}

// ============================================================================
// ROW-PARALLEL 16-STEP VITERBI QUANTIZER (16x MORE PARALLELISM!)
// Grid: (N, K/16) -> ONE block per 16-weight tile row (N on grid.x so N > 65535 never hits maxGridSize.y!)
// Only 16 timesteps per block instead of 256 -> ~10x faster 543B quantization!
// Bit-exact match with quant_gemv.cu & moe_kernels.cu 32-lane row-trellis decode!
// ============================================================================
__global__ void exl3_row_viterbi_quant_kernel(
    const float* __restrict__ w_rot,
    const float* __restrict__ h_diag,
    const __half* __restrict__ tile_scales,
    uint64_t* __restrict__ row_words_out,  // [n_tiles * 16] raw row bitstrings (packed after)
    float* __restrict__ w_rot_recon,
    int N,
    int K,
    int bpw_x100,
    int req_beam) {
    (void)N;
    const int row = blockIdx.x;
    const int kt = blockIdx.y;
    const int nt = row >> 4;
    const int r_in_tile = row & 15;
    const int tid = threadIdx.x;  // 0..255

    const int n_tiles_k = K >> 4;
    const size_t tile_idx = static_cast<size_t>(nt) * n_tiles_k + kt;
    const int row_bits = (16 * bpw_x100) / 100;

    const int max_beam = (bpw_x100 <= 300) ? 64 : 32;
    const int beam = (req_beam > 0 && req_beam < max_beam) ? req_beam : max_beam;
    const bool use_256 = (bpw_x100 <= 300 && beam <= 32);

    __shared__ float s_target[16];
    __shared__ float s_imp[16];
    __shared__ uint16_t s_cur_states[64];
    __shared__ float s_cur_costs[64];
    __shared__ float s_cand_costs[512];
    __shared__ uint32_t s_cand_meta[512];
    __shared__ uint8_t s_back_parent[16][64];
    __shared__ uint8_t s_back_sym[16][64];

    float sc = __half2float(tile_scales[tile_idx]);
    float inv_sc = (fabsf(sc) > 0.0f) ? (1.0f / sc) : 0.0f;

    if (tid < 16) {
        s_target[tid] = w_rot[static_cast<size_t>(row) * K + (kt * 16 + tid)] * inv_sc;
        // Exact diagonal of H_rot = H_16 * diag(h_diag) * H_16 is the uniform 16-col tile mean.
        float tile_imp = 1.0f;
        if (h_diag) {
            float sum_h = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) sum_h += fmaxf(h_diag[kt * 16 + j], 1e-6f);
            tile_imp = sum_h * (1.0f / 16.0f);
        }
        s_imp[tid] = tile_imp;
    }
    if (tid == 0) {
        s_cur_states[0] = static_cast<uint16_t>(spark::kernels::kExl3InitState);
        s_cur_costs[0] = 0.0f;
    }
    int cur_width = 1;
    __syncthreads();

    int prev_bit = 0;
    for (int c = 0; c < 16; ++c) {
        int next_bit = spark::kernels::exl3_col_bit_offset(c + 1, row_bits);
        int kbits = next_bit - prev_bit;
        prev_bit = next_bit;

        int n_sym = 1 << kbits;
        int n_cand = cur_width * n_sym;
        float tgt = s_target[c];
        float imp = s_imp[c];

        if (use_256) {
            if (tid < n_cand) {
                int parent = tid / n_sym;
                int sym = tid % n_sym;
                uint32_t st = ((static_cast<uint32_t>(s_cur_states[parent]) << kbits) | static_cast<uint32_t>(sym)) & 0xFFFFu;
                float diff = spark::kernels::exl3_lut_decode(st) - tgt;
                s_cand_costs[tid] = s_cur_costs[parent] + imp * diff * diff;
                s_cand_meta[tid] = (st << 16) | (static_cast<uint32_t>(parent) << 8) | static_cast<uint32_t>(sym);
            } else {
                s_cand_costs[tid] = 1e30f;
                s_cand_meta[tid] = 0u;
            }
            __syncthreads();
            if (n_cand > beam || c == 15) bitonic_sort_256(s_cand_costs, s_cand_meta, tid);
        } else {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = tid + p * 256;
                if (idx < n_cand) {
                    int parent = idx / n_sym;
                    int sym = idx % n_sym;
                    uint32_t st = ((static_cast<uint32_t>(s_cur_states[parent]) << kbits) | static_cast<uint32_t>(sym)) & 0xFFFFu;
                    float diff = spark::kernels::exl3_lut_decode(st) - tgt;
                    s_cand_costs[idx] = s_cur_costs[parent] + imp * diff * diff;
                    s_cand_meta[idx] = (st << 16) | (static_cast<uint32_t>(parent) << 8) | static_cast<uint32_t>(sym);
                } else {
                    s_cand_costs[idx] = 1e30f;
                    s_cand_meta[idx] = 0u;
                }
            }
            __syncthreads();
            if (n_cand > beam || c == 15) bitonic_sort_512(s_cand_costs, s_cand_meta, tid);
        }

        int keep = (n_cand < beam) ? n_cand : beam;
        if (tid < keep) {
            uint32_t meta = s_cand_meta[tid];
            s_cur_states[tid] = static_cast<uint16_t>(meta >> 16);
            s_cur_costs[tid]  = s_cand_costs[tid];
            s_back_parent[c][tid] = static_cast<uint8_t>((meta >> 8) & 0xFFu);
            s_back_sym[c][tid]    = static_cast<uint8_t>(meta & 0xFFu);
        }
        cur_width = keep;
        __syncthreads();
    }

    if (tid == 0) {
        uint8_t syms[16];
        int idx = 0;
        for (int c = 15; c >= 0; --c) {
            syms[c] = s_back_sym[c][idx];
            idx = s_back_parent[c][idx];
        }
        uint64_t rword = 0;
        uint32_t state = spark::kernels::kExl3InitState;
        int pb = 0;
        for (int c = 0; c < 16; ++c) {
            int nb = spark::kernels::exl3_col_bit_offset(c + 1, row_bits);
            int k = nb - pb;
            uint32_t sym = syms[c] & ((1u << k) - 1u);
            rword |= static_cast<uint64_t>(sym) << pb;
            pb = nb;
            if (w_rot_recon) {
                state = ((state << k) | sym) & 0xFFFFu;
                // Store unit-scale quantized values; refit_tile_scales_kernel computes exact L2 scale s*!
                w_rot_recon[static_cast<size_t>(row) * K + (kt * 16 + c)] =
                    spark::kernels::exl3_lut_decode(state);
            }
        }
        row_words_out[tile_idx * 16 + r_in_tile] = rword;
    }
}

// Least-squares optimal per-tile scale refit: s* = <W_rot, Q_unit> / <Q_unit, Q_unit>
// Eliminates quantization amplitude shrinkage at ZERO extra bit or decode cost!
__global__ void refit_tile_scales_kernel(
    const float* __restrict__ w_rot,
    float* __restrict__ w_rot_recon,  // in: Q_unit, out: s*_f16 * Q_unit
    __half* __restrict__ tile_scales,
    int N,
    int K) {
    __shared__ float s_num[256];
    __shared__ float s_den[256];
    __shared__ float s_sc;
    int kt = blockIdx.x;
    int nt = blockIdx.y;
    int tid = threadIdx.x;
    int r = tid >> 4, c = tid & 15;
    size_t idx = static_cast<size_t>(nt * 16 + r) * K + (kt * 16 + c);
    float wv = w_rot[idx];
    float qv = w_rot_recon[idx];
    s_num[tid] = wv * qv;
    s_den[tid] = qv * qv;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_num[tid] += s_num[tid + s];
            s_den[tid] += s_den[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sc = (s_den[0] > 1e-12f) ? (s_num[0] / s_den[0]) : 1e-6f;
        if (!isfinite(sc)) sc = 1e-6f;
        sc = fminf(fmaxf(sc, -65504.0f), 65504.0f);
        __half sc_h = __float2half(sc);
        tile_scales[static_cast<size_t>(nt) * (K >> 4) + kt] = sc_h;
        s_sc = __half2float(sc_h);
    }
    __syncthreads();
    w_rot_recon[idx] = qv * s_sc;
}

// Pack 16 per-row uint64 bitstrings per tile into compact `tile_bytes` byte buffer (1 thread per tile).
__global__ void pack_tile_rows_kernel(
    const uint64_t* __restrict__ row_words,
    uint8_t* __restrict__ tiles_packed,
    size_t n_tiles,
    int row_bits,
    int tile_bytes) {
    size_t tile_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tile_idx >= n_tiles) return;
    uint8_t* dst = tiles_packed + tile_idx * tile_bytes;
    for (int i = 0; i < tile_bytes; ++i) dst[i] = 0;

    const uint64_t* rw = row_words + tile_idx * 16;
    for (int r = 0; r < 16; ++r) {
        int bit_off = r * row_bits;
        int bi = bit_off >> 3;
        int br = bit_off & 7;  // 0 or 4
        uint64_t w = rw[r];
        int need = (br + row_bits + 7) >> 3;
        for (int i = 0; i < need && (bi + i) < tile_bytes; ++i) {
            uint8_t b = 0;
            if (br == 0) {
                b = static_cast<uint8_t>((w >> (i * 8)) & 0xFFULL);
            } else {
                if (i == 0) b = static_cast<uint8_t>((w & 0xFULL) << 4);
                else b = static_cast<uint8_t>((w >> (i * 8 - 4)) & 0xFFULL);
            }
            dst[bi + i] |= b;
        }
    }
}

__global__ void mse_cosine_reduce_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    double* __restrict__ out4,
    size_t n) {
    __shared__ double sm[4][256];
    int tid = threadIdx.x;
    double err = 0.0, ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        double x = a[i], y = b[i], d = x - y;
        err += d * d; ab += x * y; aa += x * x; bb += y * y;
    }
    sm[0][tid] = err; sm[1][tid] = ab; sm[2][tid] = aa; sm[3][tid] = bb;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) for (int k = 0; k < 4; ++k) sm[k][tid] += sm[k][tid + s];
        __syncthreads();
    }
    if (tid == 0) for (int k = 0; k < 4; ++k) atomicAdd(&out4[k], sm[k][0]);
}

}  // namespace

extern "C" {

int spark_exl3_quantize_f32_ex(
    const float* w_host_f32,
    const float* h_diag_host_f32,
    int N,
    int K,
    int bpw_x100,
    int beam_width,
    uint64_t seed,
    uint8_t* out_tiles_packed,
    uint16_t* out_tile_scales_f16,
    int8_t* out_su,
    int8_t* out_sv,
    float* out_mse,
    float* out_cos) {
    if (!w_host_f32 || !out_tiles_packed || !out_tile_scales_f16 || !out_su || !out_sv) return -1;
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 16) != 0) return -1;
    if ((N / 16) > 65535 || (K / 16) > 65535) return -1;
    if (bpw_x100 <= 0 || ((16 * bpw_x100) % 100) != 0) return -2;
    int row_bits = (16 * bpw_x100) / 100;
    if (row_bits < 16 || (row_bits % 4) != 0 || row_bits > 64) return -2;
    int tile_bytes = (16 * row_bits) >> 3;
    size_t n_tiles = static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16);
    size_t n_elems = static_cast<size_t>(N) * static_cast<size_t>(K);

    std::mt19937_64 rng(seed);
    for (int i = 0; i < N; ++i) out_su[i] = (rng() & 1ULL) ? 1 : -1;
    for (int j = 0; j < K; ++j) out_sv[j] = (rng() & 1ULL) ? 1 : -1;

    float *d_w = nullptr, *d_wrot = nullptr, *d_wrot_rec = nullptr, *d_wrec = nullptr, *d_hdiag = nullptr;
    int8_t *d_su = nullptr, *d_sv = nullptr;
    uint64_t* d_rwords = nullptr;
    uint8_t* d_tiles = nullptr;
    __half* d_scales = nullptr;
    double* d_stats = nullptr;

    auto cleanup = [&]() {
        if (d_w) cudaFree(d_w);
        if (d_wrot) cudaFree(d_wrot);
        if (d_wrot_rec) cudaFree(d_wrot_rec);
        if (d_wrec) cudaFree(d_wrec);
        if (d_hdiag) cudaFree(d_hdiag);
        if (d_su) cudaFree(d_su);
        if (d_sv) cudaFree(d_sv);
        if (d_rwords) cudaFree(d_rwords);
        if (d_tiles) cudaFree(d_tiles);
        if (d_scales) cudaFree(d_scales);
        if (d_stats) cudaFree(d_stats);
    };

    if (cudaMalloc(&d_w, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wrot, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wrot_rec, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wrec, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_su, N) != cudaSuccess ||
        cudaMalloc(&d_sv, K) != cudaSuccess ||
        cudaMalloc(&d_rwords, n_tiles * 16 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_tiles, n_tiles * tile_bytes) != cudaSuccess ||
        cudaMalloc(&d_scales, n_tiles * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_stats, 4 * sizeof(double)) != cudaSuccess) {
        cleanup();
        return -3;
    }

    if (h_diag_host_f32) {
        if (cudaMalloc(&d_hdiag, K * sizeof(float)) != cudaSuccess) { cleanup(); return -4; }
        if (cudaMemcpy(d_hdiag, h_diag_host_f32, K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup();
            return -4;
        }
    }

    if (cudaMemcpy(d_w, w_host_f32, n_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_su, out_su, N, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_sv, out_sv, K, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(d_stats, 0, 4 * sizeof(double)) != cudaSuccess) {
        cleanup();
        return -4;
    }

    dim3 tile_grid(K / 16, N / 16);
    rht_2d_kernel<<<tile_grid, dim3(16, 16)>>>(d_w, d_su, d_sv, d_wrot, N, K, false);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }
    compute_tile_scales_kernel<<<tile_grid, 256>>>(d_wrot, d_scales, N, K);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }

    dim3 row_grid(N, K / 16);
    exl3_row_viterbi_quant_kernel<<<row_grid, 256>>>(
        d_wrot, d_hdiag, d_scales, d_rwords, d_wrot_rec, N, K, bpw_x100, beam_width);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }
    refit_tile_scales_kernel<<<tile_grid, 256>>>(d_wrot, d_wrot_rec, d_scales, N, K);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }

    pack_tile_rows_kernel<<<static_cast<unsigned int>((n_tiles + 255) / 256), 256>>>(
        d_rwords, d_tiles, n_tiles, row_bits, tile_bytes);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }

    rht_2d_kernel<<<tile_grid, dim3(16, 16)>>>(d_wrot_rec, d_su, d_sv, d_wrec, N, K, true);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }
    mse_cosine_reduce_kernel<<<256, 256>>>(d_w, d_wrec, d_stats, n_elems);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[libspark_quant] CUDA error: %s\n", cudaGetErrorString(err));
        cleanup();
        return -5;
    }

    double h_stats[4] = {0.0, 0.0, 0.0, 0.0};
    if (cudaMemcpy(h_stats, d_stats, sizeof(h_stats), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_tiles_packed, d_tiles, n_tiles * tile_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_tile_scales_f16, d_scales, n_tiles * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        return -6;
    }

    if (out_mse) *out_mse = static_cast<float>(h_stats[0] / static_cast<double>(n_elems));
    if (out_cos) *out_cos = static_cast<float>(h_stats[1] / (std::sqrt(h_stats[2] * h_stats[3]) + 1e-12));

    cleanup();
    return 0;
}

int spark_exl3_quantize_f32(
    const float* w_host_f32,
    const float* h_diag_host_f32,
    int N,
    int K,
    int bpw_x100,
    uint64_t seed,
    uint8_t* out_tiles_packed,
    uint16_t* out_tile_scales_f16,
    int8_t* out_su,
    int8_t* out_sv,
    float* out_mse,
    float* out_cos) {
    return spark_exl3_quantize_f32_ex(
        w_host_f32, h_diag_host_f32, N, K, bpw_x100, 64, seed,
        out_tiles_packed, out_tile_scales_f16, out_su, out_sv, out_mse, out_cos);
}

// GPU Block-LDL (LDLQ) helper: quantize a [N, B] column-slice using caller-provided su[N], sv[B]
// and return both packed EXL3 tiles/scales AND exact reconstructed weights out_recon_f32[N, B]
// so the caller can compute E_b = W_b - Q_b and propagate Schur/LDL error to remaining columns!
int spark_exl3_quantize_block_f32(
    const float* w_host_f32,
    const float* h_diag_host_f32,
    const int8_t* su_host,
    const int8_t* sv_host,
    int N,
    int B,
    int bpw_x100,
    int beam_width,
    uint8_t* out_tiles_packed,
    uint16_t* out_tile_scales_f16,
    float* out_recon_f32) {
    if (!w_host_f32 || !su_host || !sv_host || !out_tiles_packed || !out_tile_scales_f16 || !out_recon_f32) return -1;
    if (N <= 0 || B <= 0 || (N % 16) != 0 || (B % 16) != 0) return -1;
    if ((N / 16) > 65535 || (B / 16) > 65535) return -1;
    if (bpw_x100 <= 0 || ((16 * bpw_x100) % 100) != 0) return -2;
    int row_bits = (16 * bpw_x100) / 100;
    if (row_bits < 16 || (row_bits % 4) != 0 || row_bits > 64) return -2;
    int tile_bytes = (16 * row_bits) >> 3;
    size_t n_tiles = static_cast<size_t>(N / 16) * static_cast<size_t>(B / 16);
    size_t n_elems = static_cast<size_t>(N) * static_cast<size_t>(B);

    float *d_w = nullptr, *d_wrot = nullptr, *d_wrot_rec = nullptr, *d_wrec = nullptr, *d_hdiag = nullptr;
    int8_t *d_su = nullptr, *d_sv = nullptr;
    uint64_t* d_rwords = nullptr;
    uint8_t* d_tiles = nullptr;
    __half* d_scales = nullptr;

    auto cleanup = [&]() {
        if (d_w) cudaFree(d_w);
        if (d_wrot) cudaFree(d_wrot);
        if (d_wrot_rec) cudaFree(d_wrot_rec);
        if (d_wrec) cudaFree(d_wrec);
        if (d_hdiag) cudaFree(d_hdiag);
        if (d_su) cudaFree(d_su);
        if (d_sv) cudaFree(d_sv);
        if (d_rwords) cudaFree(d_rwords);
        if (d_tiles) cudaFree(d_tiles);
        if (d_scales) cudaFree(d_scales);
    };

    if (cudaMalloc(&d_w, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wrot, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wrot_rec, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wrec, n_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_su, N) != cudaSuccess ||
        cudaMalloc(&d_sv, B) != cudaSuccess ||
        cudaMalloc(&d_rwords, n_tiles * 16 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_tiles, n_tiles * tile_bytes) != cudaSuccess ||
        cudaMalloc(&d_scales, n_tiles * sizeof(__half)) != cudaSuccess) {
        cleanup();
        return -3;
    }

    if (h_diag_host_f32) {
        if (cudaMalloc(&d_hdiag, B * sizeof(float)) != cudaSuccess) { cleanup(); return -4; }
        if (cudaMemcpy(d_hdiag, h_diag_host_f32, B * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup();
            return -4;
        }
    }

    if (cudaMemcpy(d_w, w_host_f32, n_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_su, su_host, N, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_sv, sv_host, B, cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return -4;
    }

    dim3 tile_grid(B / 16, N / 16);
    rht_2d_kernel<<<tile_grid, dim3(16, 16)>>>(d_w, d_su, d_sv, d_wrot, N, B, false);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }
    compute_tile_scales_kernel<<<tile_grid, 256>>>(d_wrot, d_scales, N, B);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }

    dim3 row_grid(N, B / 16);
    exl3_row_viterbi_quant_kernel<<<row_grid, 256>>>(
        d_wrot, d_hdiag, d_scales, d_rwords, d_wrot_rec, N, B, bpw_x100, beam_width);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }
    refit_tile_scales_kernel<<<tile_grid, 256>>>(d_wrot, d_wrot_rec, d_scales, N, B);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }
    pack_tile_rows_kernel<<<static_cast<unsigned int>((n_tiles + 255) / 256), 256>>>(
        d_rwords, d_tiles, n_tiles, row_bits, tile_bytes);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }
    rht_2d_kernel<<<tile_grid, dim3(16, 16)>>>(d_wrot_rec, d_su, d_sv, d_wrec, N, B, true);
    if (cudaGetLastError() != cudaSuccess) { cleanup(); return -5; }

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cleanup();
        return -5;
    }
    if (cudaMemcpy(out_tiles_packed, d_tiles, n_tiles * tile_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_tile_scales_f16, d_scales, n_tiles * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_recon_f32, d_wrec, n_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        return -6;
    }
    cleanup();
    return 0;
}

}  // extern "C"
