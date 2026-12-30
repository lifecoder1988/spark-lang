#include "csa2_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

template <int BH>
constexpr size_t csa2_prefill_dyn_smem_bytes() {
    // Q is preloaded into registers via s_kv before the KV loop; s_s uses exact BH rows (stride 33, 0 bank conflicts).
    // For BH=24: 33,280 + 12,672 + 2,048 = 48,000 B (<= 48 KiB default static SMEM limit!).
    constexpr int BH_PAD = (BH == 24) ? 32 : BH;
    return (32 * 520 * 2) + (4 * BH * 33 * 4) + (BH_PAD * 32 * 2);
}

template <int N_WARPS>
static __device__ __forceinline__ void csa2_prefill_load_kv_tile(
    __nv_bfloat16* __restrict__ s_kv,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const int32_t* __restrict__ idxs,
    int t0,
    int tile_n,
    int sw_len,
    int comp_len,
    int wid,
    int lane) {
    constexpr int D = 512;
    constexpr int D_STR = 520;
    constexpr int ROWS_PER_WARP = 32 / N_WARPS;
    const bool sw_aligned16 = (sw_kv != nullptr) && ((reinterpret_cast<uintptr_t>(sw_kv) & 15u) == 0u);
    #pragma unroll 1
    for (int p = 0; p < ROWS_PER_WARP; ++p) {
        const int r = p * N_WARPS + wid;
        const int32_t kv_idx = (idxs && r < tile_n) ? __ldg(idxs + t0 + r) : -1;
        __nv_bfloat16* dst_row = s_kv + r * D_STR;
        if (kv_idx >= 0 && kv_idx < sw_len && sw_kv) {
            if (sw_aligned16) {
                const uint4* src = reinterpret_cast<const uint4*>(sw_kv + static_cast<size_t>(kv_idx) * D);
                uint4* dst = reinterpret_cast<uint4*>(dst_row);
                moe_cp_async16(dst + lane, src + lane);
                moe_cp_async16(dst + lane + 32, src + lane + 32);
            } else {
                const __nv_bfloat16* src = sw_kv + static_cast<size_t>(kv_idx) * D;
                for (int d = lane; d < D; d += 32) dst_row[d] = __ldg(src + d);
            }
        } else if (kv_idx >= sw_len && comp_kv_fp4 && comp_kv_scale && (kv_idx - sw_len) < comp_len) {
            const int cidx = kv_idx - sw_len;
            const uint8_t* fp4_row = comp_kv_fp4 + static_cast<size_t>(cidx) * (D >> 1);
            const uint8_t* sc_row = comp_kv_scale + static_cast<size_t>(cidx) * (D >> 4);
            const float sc = fp8_e4m3_to_f32(__ldg(sc_row + lane));
            const uint64_t pack8 = __ldg(reinterpret_cast<const uint64_t*>(fp4_row) + lane);
            uint4 o0, o1;
            __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
            __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float2 wf0 = hw_e2m1x2_to_f32x2(static_cast<uint8_t>((pack8 >> (b * 8)) & 0xFFu));
                const float2 wf1 = hw_e2m1x2_to_f32x2(static_cast<uint8_t>((pack8 >> ((b + 4) * 8)) & 0xFFu));
                b0[b] = __float22bfloat162_rn(make_float2(wf0.x * sc, wf0.y * sc));
                b1[b] = __float22bfloat162_rn(make_float2(wf1.x * sc, wf1.y * sc));
            }
            uint4* dst4 = reinterpret_cast<uint4*>(dst_row + lane * 16);
            dst4[0] = o0;
            dst4[1] = o1;
        } else {
            uint4* dst = reinterpret_cast<uint4*>(dst_row);
            dst[lane] = make_uint4(0, 0, 0, 0);
            dst[lane + 32] = make_uint4(0, 0, 0, 0);
        }
    }
    moe_cp_async_commit();
    moe_cp_async_wait<0>();
}

template <int BH>
static __device__ __forceinline__ void csa2_prefill_online_softmax_tile(
    const float* __restrict__ s_s,
    uint32_t valid_mask,
    __nv_bfloat16* __restrict__ s_p,
    float* __restrict__ s_m,
    float* __restrict__ s_l,
    float* __restrict__ s_alpha,
    float softmax_scale,
    int wid,
    int lane) {
    constexpr int BKV = 32;
    constexpr int S_STR = 33;
    constexpr int ACTIVE_WARPS = BH / 2;
    if (wid >= ACTIVE_WARPS) return;
    const bool r_valid = ((valid_mask >> lane) & 1u) != 0u;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lh = wid * 2 + p;
        const int r = lane;
        const float dot = (s_s[lh * S_STR + r] + s_s[(BH + lh) * S_STR + r]) +
                          (s_s[(2 * BH + lh) * S_STR + r] + s_s[(3 * BH + lh) * S_STR + r]);
        const float val = r_valid ? (dot * softmax_scale) : -INFINITY;
        float rmax = val;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, off));
        const float old_m = s_m[lh];
        const float old_l = s_l[lh];
        const float new_m = fmaxf(old_m, rmax);
        const float alpha = (old_l > 0.0f) ? ((old_m == new_m) ? 1.0f : __expf(old_m - new_m)) : 0.0f;
        const float pv = (r_valid && val > -INFINITY && new_m > -INFINITY) ? __expf(val - new_m) : 0.0f;
        s_p[lh * BKV + r] = __float2bfloat16(pv);
        float psum = pv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffff, psum, off);
        if (r == 0) {
            s_l[lh] = old_l * alpha + psum;
            s_m[lh] = new_m;
            s_alpha[lh] = alpha;
        }
    }
}

static __device__ __forceinline__ float csa2_prefill_head_out_scale(
    const float* __restrict__ attn_sink, int gh, float m_val, float l_raw) {
    const float sink = attn_sink ? attn_sink[gh] : -INFINITY;
    const float m_fin = (l_raw > 0.0f) ? fmaxf(m_val, sink) : sink;
    const float alpha = (l_raw > 0.0f && m_fin > -INFINITY) ? expf(m_val - m_fin) : 0.0f;
    const float sink_e = (attn_sink && sink > -INFINITY && m_fin > -INFINITY) ? expf(sink - m_fin) : 0.0f;
    const float l_fin = l_raw * alpha + sink_e;
    return (l_fin > 0.0f) ? (alpha / l_fin) : 0.0f;
}

static __device__ __forceinline__ void csa2_prefill_store_head_row(
    __nv_bfloat16* __restrict__ out, const float* __restrict__ attn_sink,
    const float o_acc[8][4], int row_pair_offset, int s, int gh, int n_heads,
    int d_base, int t4, float m_val, float l_raw) {
    constexpr int D = 512;
    if (gh >= n_heads) return;
    const float sc = csa2_prefill_head_out_scale(attn_sink, gh, m_val, l_raw);
    __nv_bfloat16* op = out + (static_cast<size_t>(s) * n_heads + gh) * D;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int d0 = d_base + ni * 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(op + d0) =
            __float22bfloat162_rn(make_float2(o_acc[ni][row_pair_offset] * sc,
                                              o_acc[ni][row_pair_offset + 1] * sc));
    }
}

static __device__ __forceinline__ void csa2_prefill_store_partial_row(
    float* __restrict__ partial_o, float* __restrict__ partial_ml,
    const float o_acc[8][4], int row_pair_offset, int s, int gh, int n_heads,
    int sk, int split_k, int d_base, int t4, float m_val, float l_raw) {
    constexpr int D = 512;
    if (gh >= n_heads) return;
    const size_t slot = (static_cast<size_t>(s) * n_heads + gh) * split_k + sk;
    if (d_base == 0 && t4 == 0) {
        partial_ml[slot * 2] = m_val;
        partial_ml[slot * 2 + 1] = l_raw;
    }
    float* po = partial_o + slot * D;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int d0 = d_base + ni * 8 + t4 * 2;
        *reinterpret_cast<float2*>(po + d0) =
            make_float2(o_acc[ni][row_pair_offset], o_acc[ni][row_pair_offset + 1]);
    }
}

template <int BH>
static __device__ __forceinline__ void csa2_prefill_qk_tile_mma(
    const uint32_t q0_reg[8][4],
    const __nv_bfloat16* __restrict__ s_kv,
    float* __restrict__ s_s,
    int wk_q,
    int wn_half,
    int m_off_q,
    int k_beg_q,
    int lane,
    int grp,
    int t4) {
    constexpr int D_STR = 520;
    constexpr int S_STR = 33;
    #pragma unroll 1
    for (int nq = 0; nq < 2; ++nq) {
        const int n_off = wn_half * 16 + nq * 8;
        float sd0_0 = 0.0f, sd0_1 = 0.0f, sd0_2 = 0.0f, sd0_3 = 0.0f;
        const __nv_bfloat16* k_ld = s_kv + (n_off + (lane & 7)) * D_STR + (((lane >> 3) & 1) * 8) + k_beg_q;
        uint32_t b0, b1;
        csa2_ldmatrix_x2(b0, b1, k_ld);
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t nb0 = 0u, nb1 = 0u;
            if (ks + 1 < 8) csa2_ldmatrix_x2(nb0, nb1, k_ld + (ks + 1) * 16);
            csa2_mma_m16n8k16_bf16(sd0_0, sd0_1, sd0_2, sd0_3,
                                   q0_reg[ks][0], q0_reg[ks][1], q0_reg[ks][2], q0_reg[ks][3], b0, b1);
            b0 = nb0; b1 = nb1;
        }
        const int col0 = n_off + t4 * 2;
        float* ss0 = s_s + (wk_q * BH + m_off_q) * S_STR + col0;
        ss0[grp * S_STR]     = sd0_0;
        ss0[grp * S_STR + 1] = sd0_1;
        if (m_off_q + grp + 8 < BH) {
            ss0[(grp + 8) * S_STR]     = sd0_2;
            ss0[(grp + 8) * S_STR + 1] = sd0_3;
        }
    }
}

template <int BH, bool SPLIT_K, int THREADS>
static __device__ __forceinline__ void csa2_sparse_attn_tc_body(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ idxs,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int s,
    int n_heads,
    int sw_len,
    int comp_len,
    int total_topk,
    int split_k,
    float softmax_scale) {
    static_assert(BH == 16 || BH == 24 || BH == 32, "BH must be 16, 24, or 32");
    constexpr int BH_PAD = (BH == 24) ? 32 : BH;
    constexpr int D = 512;
    constexpr int D_STR = 520;
    constexpr int BKV = 32;
    constexpr int S_STR = 33;
    constexpr int N_WARPS = THREADS / 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int h_base = blockIdx.x * BH;
    if (h_base >= n_heads) return;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __nv_bfloat16* s_kv = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    float* s_s = reinterpret_cast<float*>(s_kv + BKV * D_STR);
    __nv_bfloat16* s_p = reinterpret_cast<__nv_bfloat16*>(s_s + 4 * BH * S_STR);

    __shared__ float s_m[BH_PAD];
    __shared__ float s_l[BH_PAD];
    __shared__ float s_alpha[BH_PAD];

    for (int i = tid; i < BH_PAD * 64; i += THREADS) {
        const int lh = i >> 6;
        const int d8 = (i & 63) * 8;
        const int gh = h_base + lh;
        const uint4 v = (lh < BH && gh < n_heads)
            ? __ldg(reinterpret_cast<const uint4*>(q + (static_cast<size_t>(s) * n_heads + gh) * D + d8))
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(s_kv + lh * D_STR + d8) = v;
    }
    if constexpr (BH_PAD > BH) {
        for (int i = BH * BKV + tid; i < BH_PAD * BKV; i += THREADS) {
            s_p[i] = __float2bfloat16(0.0f);
        }
    }
    if (tid < BH_PAD) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = (tid < BH) ? 1.0f : 0.0f;
    }
    __syncthreads();

    const int wm_q = (BH >= 24) ? ((wid >> 3) & 1) : 0;
    const int wk_q = (wid >> 1) & 3;
    const int wn_half = wid & 1;
    const int m_off_q = wm_q * 16;
    const int k_beg_q = wk_q * 128;

    uint32_t q0_reg[8][4];
    const __nv_bfloat16* q0_ld = s_kv + (m_off_q + (lane & 15)) * D_STR + ((lane >> 4) * 8) + k_beg_q;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        csa2_ldmatrix_x4(q0_reg[ks][0], q0_reg[ks][1], q0_reg[ks][2], q0_reg[ks][3], q0_ld + ks * 16);
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;
    }

    const int m_off_o = (BH >= 24) ? ((wid >> 3) * 16) : 0;
    const int d_base = (wid & 7) * 64;
    const bool has_comp = (comp_kv_fp4 != nullptr && comp_kv_scale != nullptr && comp_len > 0);
    const int sk = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int total_tiles = (total_topk + BKV - 1) / BKV;
    const int t_beg = SPLIT_K ? ((sk * (total_tiles / split_k) + min(sk, total_tiles % split_k)) * BKV) : 0;
    const int t_end = SPLIT_K ? min(total_topk, t_beg + ((total_tiles / split_k) + ((sk < (total_tiles % split_k)) ? 1 : 0)) * BKV)
                              : total_topk;

    for (int t0 = t_beg; t0 < t_end; t0 += BKV) {
        const int tile_n = min(BKV, t_end - t0);
        const int32_t probe_idx = (idxs && lane < tile_n) ? __ldg(idxs + t0 + lane) : -1;
        const bool lane_valid = (probe_idx >= 0) &&
                                ((probe_idx < sw_len && sw_kv != nullptr) ||
                                 (has_comp && (probe_idx - sw_len) < comp_len));
        const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, lane_valid);
        if (valid_mask == 0u) continue;

        csa2_prefill_load_kv_tile<N_WARPS>(
            s_kv, sw_kv, comp_kv_fp4, comp_kv_scale, idxs, t0, tile_n, sw_len, comp_len, wid, lane);
        __syncthreads();

        csa2_prefill_qk_tile_mma<BH>(q0_reg, s_kv, s_s, wk_q, wn_half, m_off_q, k_beg_q, lane, grp, t4);
        __syncthreads();

        csa2_prefill_online_softmax_tile<BH>(
            s_s, valid_mask, s_p, s_m, s_l, s_alpha, softmax_scale, wid, lane);
        __syncthreads();

        const float al0 = s_alpha[m_off_o + grp];
        const float al1 = s_alpha[m_off_o + grp + 8];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_acc[ni][0] *= al0; o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al1; o_acc[ni][3] *= al1;
        }
        #pragma unroll 1
        for (int kv_k = 0; kv_k < BKV; kv_k += 16) {
            uint32_t pa0, pa1, pa2, pa3;
            csa2_ldmatrix_x4(pa0, pa1, pa2, pa3, s_p + (m_off_o + (lane & 15)) * BKV + kv_k + ((lane >> 4) * 8));
            const __nv_bfloat16* v_ld_base = s_kv + (kv_k + (lane & 15)) * D_STR + d_base;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                uint32_t v0, v1;
                csa2_ldmatrix_x2_trans(v0, v1, v_ld_base + ni * 8);
                csa2_mma_m16n8k16_bf16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                       pa0, pa1, pa2, pa3, v0, v1);
            }
        }
        __syncthreads();
    }

    const int lh0 = m_off_o + grp;
    const int lh1 = lh0 + 8;
    if constexpr (SPLIT_K) {
        if (lh0 < BH) {
            csa2_prefill_store_partial_row(partial_o, partial_ml, o_acc, 0, s, h_base + lh0, n_heads,
                                           sk, split_k, d_base, t4, s_m[lh0], s_l[lh0]);
        }
        if (lh1 < BH) {
            csa2_prefill_store_partial_row(partial_o, partial_ml, o_acc, 2, s, h_base + lh1, n_heads,
                                           sk, split_k, d_base, t4, s_m[lh1], s_l[lh1]);
        }
    } else {
        if (lh0 < BH) {
            csa2_prefill_store_head_row(out, attn_sink, o_acc, 0, s, h_base + lh0, n_heads, d_base, t4, s_m[lh0], s_l[lh0]);
        }
        if (lh1 < BH) {
            csa2_prefill_store_head_row(out, attn_sink, o_acc, 2, s, h_base + lh1, n_heads, d_base, t4, s_m[lh1], s_l[lh1]);
        }
    }
}

// High-occupancy Q-in-register BF16 Tensor Core MQA CSA2 sparse attention (prefill & Split-K decode/verify).
// (HEAD_DIM=512, BH in {16, 24, 32}, BKV=32; 512 threads / 16 warps for BH=24 & 32 -> <= 126 regs, 0-byte PTX spill).
template <int BH, bool SPLIT_K = false, int THREADS = ((BH >= 24) ? 512 : 256), int MIN_BLOCKS = ((BH == 16) ? 2 : 1)>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS) csa2_sparse_attn_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sw_kv,
    const uint8_t* __restrict__ comp_kv_fp4,
    const uint8_t* __restrict__ comp_kv_scale,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int seqlen,
    int n_heads,
    int sw_len,
    int comp_len,
    int total_topk,
    int split_k,
    float softmax_scale) {
    const int s = blockIdx.y;
    if (s >= seqlen) return;
    const int32_t* idxs = topk_idxs + static_cast<size_t>(s) * total_topk;
    csa2_sparse_attn_tc_body<BH, SPLIT_K, THREADS>(
        q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, idxs, out, partial_o, partial_ml,
        s, n_heads, sw_len, comp_len, total_topk, split_k, softmax_scale);
}

// Batched multi-sequence Tensor Core CSA2 sparse attention (replaces SIMT FP32 batched kernel for C >= 2).
template <int BH, bool SPLIT_K = false, int THREADS = ((BH >= 24) ? 512 : 256), int MIN_BLOCKS = ((BH == 16) ? 2 : 1)>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS) csa2_batched_sparse_attn_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const BatchAttnTokenDesc* __restrict__ descs,
    const float* __restrict__ attn_sink,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int total_tokens,
    int n_heads,
    int split_k,
    float softmax_scale) {
    const int s = blockIdx.y;
    if (s >= total_tokens) return;
    const BatchAttnTokenDesc d = descs[s];
    const int total_topk = d.sw_topk + d.comp_topk;
    csa2_sparse_attn_tc_body<BH, SPLIT_K, THREADS>(
        q, d.sw_kv, d.comp_kv_fp4, d.comp_kv_scale, attn_sink, d.topk_idxs, out, partial_o, partial_ml,
        s, n_heads, d.sw_len, d.comp_len, total_topk, split_k, softmax_scale);
}

template <int BH, bool SPLIT_K>
bool launch_csa2_prefill_tc_specialized(
    const __nv_bfloat16* q, const __nv_bfloat16* sw_kv,
    const uint8_t* comp_kv_fp4, const uint8_t* comp_kv_scale,
    const float* attn_sink, const int32_t* topk_idxs, __nv_bfloat16* out,
    float* partial_o, float* partial_ml,
    int seqlen, int n_heads, int sw_len, int comp_len, int total_topk, int split_k,
    float softmax_scale, cudaStream_t stream) {
    constexpr size_t kSmem = csa2_prefill_dyn_smem_bytes<BH>();
    constexpr int kThreads = (BH >= 24) ? 512 : 256;
    static bool smem_ok = []() {
        if constexpr (kSmem <= 49152) return true;
        cudaError_t err = cudaFuncSetAttribute(
            csa2_sparse_attn_prefill_tc_kernel<BH, SPLIT_K>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmem));
        if (err != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }();
    if (!smem_ok) return false;
    for (int s0 = 0; s0 < seqlen; s0 += 65535) {
        const int cs = std::min(seqlen - s0, 65535);
        dim3 grid((n_heads + BH - 1) / BH, cs, SPLIT_K ? split_k : 1);
        csa2_sparse_attn_prefill_tc_kernel<BH, SPLIT_K><<<grid, kThreads, kSmem, stream>>>(
            q + static_cast<size_t>(s0) * n_heads * 512,
            sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink,
            topk_idxs + static_cast<size_t>(s0) * total_topk,
            out + static_cast<size_t>(s0) * n_heads * 512,
            partial_o ? (partial_o + static_cast<size_t>(s0) * n_heads * split_k * 512) : nullptr,
            partial_ml ? (partial_ml + static_cast<size_t>(s0) * n_heads * split_k * 2) : nullptr,
            cs, n_heads, sw_len, comp_len, total_topk, split_k, softmax_scale);
        SPARK_KERNEL_CHECK();
    }
    return true;
}

template <int BH, bool SPLIT_K>
bool launch_csa2_batched_tc_specialized(
    const __nv_bfloat16* q, const BatchAttnTokenDesc* descs,
    const float* attn_sink, __nv_bfloat16* out,
    float* partial_o, float* partial_ml,
    int total_tokens, int n_heads, int split_k,
    float softmax_scale, cudaStream_t stream) {
    constexpr size_t kSmem = csa2_prefill_dyn_smem_bytes<BH>();
    constexpr int kThreads = (BH >= 24) ? 512 : 256;
    static bool smem_ok = []() {
        if constexpr (kSmem <= 49152) return true;
        cudaError_t err = cudaFuncSetAttribute(
            csa2_batched_sparse_attn_tc_kernel<BH, SPLIT_K>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmem));
        if (err != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }();
    if (!smem_ok) return false;
    for (int s0 = 0; s0 < total_tokens; s0 += 65535) {
        const int cs = std::min(total_tokens - s0, 65535);
        dim3 grid((n_heads + BH - 1) / BH, cs, SPLIT_K ? split_k : 1);
        csa2_batched_sparse_attn_tc_kernel<BH, SPLIT_K><<<grid, kThreads, kSmem, stream>>>(
            q + static_cast<size_t>(s0) * n_heads * 512,
            descs + s0, attn_sink,
            out + static_cast<size_t>(s0) * n_heads * 512,
            partial_o ? (partial_o + static_cast<size_t>(s0) * n_heads * split_k * 512) : nullptr,
            partial_ml ? (partial_ml + static_cast<size_t>(s0) * n_heads * split_k * 2) : nullptr,
            cs, n_heads, split_k, softmax_scale);
        SPARK_KERNEL_CHECK();
    }
    return true;
}

}  // namespace

namespace detail {

bool try_launch_csa2_sparse_attn_tc(
    const __nv_bfloat16* q,
    const __nv_bfloat16* sw_kv,
    const uint8_t* comp_kv_fp4,
    const uint8_t* comp_kv_scale,
    const float* attn_sink,
    const int32_t* topk_idxs,
    __nv_bfloat16* out,
    float* partial_o,
    float* partial_ml,
    int seqlen,
    int n_heads,
    int sw_len,
    int comp_len,
    int total_topk,
    int split_k,
    float softmax_scale,
    cudaStream_t stream) {
    const bool q_aligned16 = ((reinterpret_cast<uintptr_t>(q) & 15u) == 0u) &&
                             (!sw_kv || ((reinterpret_cast<uintptr_t>(sw_kv) & 15u) == 0u));
    if (!q_aligned16 || !topk_idxs || seqlen <= 0 || total_topk < 16) return false;
    if (split_k > 1) {
        if (!partial_o || !partial_ml || n_heads < 16 || total_topk < 128) return false;
        if (n_heads <= 16) {
            return launch_csa2_prefill_tc_specialized<16, true>(
                q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, topk_idxs, out, partial_o, partial_ml,
                seqlen, n_heads, sw_len, comp_len, total_topk, split_k, softmax_scale, stream);
        }
        if (n_heads <= 24) {
            return launch_csa2_prefill_tc_specialized<24, true>(
                q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, topk_idxs, out, partial_o, partial_ml,
                seqlen, n_heads, sw_len, comp_len, total_topk, split_k, softmax_scale, stream);
        }
        return launch_csa2_prefill_tc_specialized<32, true>(
            q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, topk_idxs, out, partial_o, partial_ml,
            seqlen, n_heads, sw_len, comp_len, total_topk, split_k, softmax_scale, stream);
    }
    if (seqlen < 16) return false;
    if (n_heads <= 16) {
        return launch_csa2_prefill_tc_specialized<16, false>(
            q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, topk_idxs, out, nullptr, nullptr,
            seqlen, n_heads, sw_len, comp_len, total_topk, 1, softmax_scale, stream);
    }
    if (n_heads <= 24) {
        return launch_csa2_prefill_tc_specialized<24, false>(
            q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, topk_idxs, out, nullptr, nullptr,
            seqlen, n_heads, sw_len, comp_len, total_topk, 1, softmax_scale, stream);
    }
    return launch_csa2_prefill_tc_specialized<32, false>(
        q, sw_kv, comp_kv_fp4, comp_kv_scale, attn_sink, topk_idxs, out, nullptr, nullptr,
        seqlen, n_heads, sw_len, comp_len, total_topk, 1, softmax_scale, stream);
}

bool try_launch_csa2_batched_sparse_attn_tc(
    const __nv_bfloat16* q,
    const BatchAttnTokenDesc* descs,
    const float* attn_sink,
    __nv_bfloat16* out,
    float* partial_o,
    float* partial_ml,
    int total_tokens,
    int n_heads,
    int max_total_topk,
    int split_k,
    float softmax_scale,
    cudaStream_t stream) {
    if (((reinterpret_cast<uintptr_t>(q) & 15u) != 0u) || !descs || total_tokens <= 0 ||
        n_heads < 16 || max_total_topk < 16) {
        return false;
    }
    if (split_k > 1) {
        if (!partial_o || !partial_ml || max_total_topk < 128) return false;
        if (n_heads <= 16) {
            return launch_csa2_batched_tc_specialized<16, true>(
                q, descs, attn_sink, out, partial_o, partial_ml, total_tokens, n_heads, split_k, softmax_scale, stream);
        }
        if (n_heads <= 24) {
            return launch_csa2_batched_tc_specialized<24, true>(
                q, descs, attn_sink, out, partial_o, partial_ml, total_tokens, n_heads, split_k, softmax_scale, stream);
        }
        return launch_csa2_batched_tc_specialized<32, true>(
            q, descs, attn_sink, out, partial_o, partial_ml, total_tokens, n_heads, split_k, softmax_scale, stream);
    }
    if (n_heads <= 16) {
        return launch_csa2_batched_tc_specialized<16, false>(
            q, descs, attn_sink, out, nullptr, nullptr, total_tokens, n_heads, 1, softmax_scale, stream);
    }
    if (n_heads <= 24) {
        return launch_csa2_batched_tc_specialized<24, false>(
            q, descs, attn_sink, out, nullptr, nullptr, total_tokens, n_heads, 1, softmax_scale, stream);
    }
    return launch_csa2_batched_tc_specialized<32, false>(
        q, descs, attn_sink, out, nullptr, nullptr, total_tokens, n_heads, 1, softmax_scale, stream);
}

}  // namespace detail

namespace {

// Engram gated residual injection (exact match with model.py Engram.forward lines 355-365; uint4 register-cached x).
__global__ void engram_gate_inject_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ kv,
    const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_w,
    const uint8_t* __restrict__ image_mask,
    int seqlen,
    int hc_mult,
    int dim,
    float eps) {
    (void)seqlen;
    const int c = blockIdx.x, s = blockIdx.y;
    if (image_mask && image_mask[s] != 0) return;
    const int tid = threadIdx.x;
    __shared__ float smem_h[32], smem_k[32], smem_dot[32];
    __shared__ float s_gate;

    __nv_bfloat16* x_ptr = x + (static_cast<size_t>(s) * hc_mult + c) * dim;
    const __nv_bfloat16* key_ptr = kv + (static_cast<size_t>(s) * (hc_mult + 1) + c) * dim;
    const __nv_bfloat16* val_ptr = kv + (static_cast<size_t>(s) * (hc_mult + 1) + hc_mult) * dim;
    const __nv_bfloat16* qw_ptr  = q_w + static_cast<size_t>(c) * dim;
    const __nv_bfloat16* kw_ptr  = k_w + static_cast<size_t>(c) * dim;

    const bool vec_ok = ((dim & 7) == 0) && (dim <= 8192) &&
                        (((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(key_ptr) |
                           reinterpret_cast<uintptr_t>(val_ptr) | reinterpret_cast<uintptr_t>(qw_ptr) |
                           reinterpret_cast<uintptr_t>(kw_ptr)) & 15u) == 0u);
    uint4 x_reg[4];
    const int n_u4 = dim >> 3;
    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    if (vec_ok) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x_ptr);
        const uint4* k4 = reinterpret_cast<const uint4*>(key_ptr);
        const uint4* qw4 = reinterpret_cast<const uint4*>(qw_ptr);
        const uint4* kw4 = reinterpret_cast<const uint4*>(kw_ptr);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = tid + r * 256;
            if (i < n_u4) {
                const uint4 xv = x4[i], kvv = __ldg(k4 + i), qv = __ldg(qw4 + i), kwv = __ldg(kw4 + i);
                x_reg[r] = xv;
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kvv);
                const __nv_bfloat162* qwb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                const __nv_bfloat162* kwb = reinterpret_cast<const __nv_bfloat162*>(&kwv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 hf = __bfloat1622float2(xb[j]), kf = __bfloat1622float2(kb[j]);
                    const float2 qf = __bfloat1622float2(qwb[j]), wf = __bfloat1622float2(kwb[j]);
                    h_sq = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, h_sq));
                    k_sq = fmaf(kf.x, kf.x, fmaf(kf.y, kf.y, k_sq));
                    dot  = fmaf(hf.x * (qf.x * wf.x), kf.x, fmaf(hf.y * (qf.y * wf.y), kf.y, dot));
                }
            }
        }
    } else {
        for (int d = tid; d < dim; d += blockDim.x) {
            const float hv = __bfloat162float(x_ptr[d]), kv_v = __bfloat162float(key_ptr[d]);
            const float w = __bfloat162float(qw_ptr[d]) * __bfloat162float(kw_ptr[d]);
            h_sq += hv * hv; k_sq += kv_v * kv_v; dot += hv * w * kv_v;
        }
    }

    const int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        h_sq += __shfl_down_sync(0xffffffff, h_sq, off);
        k_sq += __shfl_down_sync(0xffffffff, k_sq, off);
        dot  += __shfl_down_sync(0xffffffff, dot, off);
    }
    if (lane == 0) { smem_h[wid] = h_sq; smem_k[wid] = k_sq; smem_dot[wid] = dot; }
    __syncthreads();
    if (wid == 0) {
        const int nw = blockDim.x >> 5;
        float hs = (lane < nw) ? smem_h[lane] : 0.0f;
        float ks = (lane < nw) ? smem_k[lane] : 0.0f;
        float ds = (lane < nw) ? smem_dot[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            hs += __shfl_down_sync(0xffffffff, hs, off);
            ks += __shfl_down_sync(0xffffffff, ks, off);
            ds += __shfl_down_sync(0xffffffff, ds, off);
        }
        if (lane == 0) {
            const float rstd = rsqrtf(hs / dim + eps) * rsqrtf(ks / dim + eps);
            const float ndot = ds * rstd * rsqrtf(static_cast<float>(dim));
            const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(ndot), 1e-6f)), ndot);
            s_gate = 1.0f / (1.0f + expf(-signed_sqrt));
        }
    }
    __syncthreads();

    const float g = s_gate;
    if (vec_ok) {
        uint4* x4 = reinterpret_cast<uint4*>(x_ptr);
        const uint4* v4 = reinterpret_cast<const uint4*>(val_ptr);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = tid + r * 256;
            if (i < n_u4) {
                const uint4 xv = x_reg[r], vv = __ldg(v4 + i);
                uint4 ov;
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
                __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 hf = __bfloat1622float2(xb[j]), vf = __bfloat1622float2(vb[j]);
                    ob[j] = __float22bfloat162_rn(make_float2(fmaf(g, vf.x, hf.x), fmaf(g, vf.y, hf.y)));
                }
                x4[i] = ov;
            }
        }
    } else {
        for (int d = tid; d < dim; d += blockDim.x) {
            x_ptr[d] = __float2bfloat16(__bfloat162float(x_ptr[d]) + g * __bfloat162float(val_ptr[d]));
        }
    }
}

}  // namespace

void launch_engram_gate_inject(
    __nv_bfloat16* x,
    const __nv_bfloat16* kv,
    const __nv_bfloat16* q_w,
    const __nv_bfloat16* k_w,
    int seqlen,
    int hc_mult,
    int dim,
    float eps,
    cudaStream_t stream,
    const uint8_t* image_mask) {
    if (seqlen <= 0 || hc_mult <= 0 || dim <= 0) return;
    for (int s0 = 0; s0 < seqlen; s0 += 65535) {
        const int cs = std::min(seqlen - s0, 65535);
        engram_gate_inject_kernel<<<dim3(hc_mult, cs), 256, 0, stream>>>(
            x + static_cast<size_t>(s0) * hc_mult * dim,
            kv + static_cast<size_t>(s0) * (hc_mult + 1) * dim,
            q_w, k_w, image_mask ? (image_mask + s0) : nullptr, cs, hc_mult, dim, eps);
        SPARK_KERNEL_CHECK();
    }
}

}  // namespace kernels
}  // namespace spark
