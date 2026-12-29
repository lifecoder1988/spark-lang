#include "csa2_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

template <int BH>
constexpr size_t csa2_prefill_dyn_smem_bytes() {
    // Q is preloaded into registers via s_kv before the KV loop; s_s padded to stride 33 (0 bank conflicts!).
    constexpr int BH_PAD = (BH == 24) ? 32 : BH;
    return (32 * 520 * 2) + (4 * BH_PAD * 33 * 4) + (BH_PAD * 32 * 2);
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
    #pragma unroll 1
    for (int p = 0; p < ROWS_PER_WARP; ++p) {
        const int r = p * N_WARPS + wid;
        const int32_t kv_idx = (r < tile_n) ? __ldg(idxs + t0 + r) : -1;
        __nv_bfloat16* dst_row = s_kv + r * D_STR;
        if (kv_idx >= 0 && kv_idx < sw_len) {
            const uint4* src = reinterpret_cast<const uint4*>(sw_kv + static_cast<size_t>(kv_idx) * D);
            uint4* dst = reinterpret_cast<uint4*>(dst_row);
            dst[lane] = __ldg(src + lane);
            dst[lane + 32] = __ldg(src + lane + 32);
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
}

template <int BH, int BH_PAD>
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
        const float dot = (s_s[lh * S_STR + r] + s_s[(BH_PAD + lh) * S_STR + r]) +
                          (s_s[(2 * BH_PAD + lh) * S_STR + r] + s_s[(3 * BH_PAD + lh) * S_STR + r]);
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
    const int s = blockIdx.y;
    if (s >= seqlen || h_base >= n_heads) return;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __nv_bfloat16* s_kv = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    float* s_s = reinterpret_cast<float*>(s_kv + BKV * D_STR);
    __nv_bfloat16* s_p = reinterpret_cast<__nv_bfloat16*>(s_s + 4 * BH_PAD * S_STR);

    __shared__ float s_m[BH_PAD];
    __shared__ float s_l[BH_PAD];
    __shared__ float s_alpha[BH_PAD];

    // Stage Q[0..BH_PAD-1, 0..511] through s_kv once and preload 128-dim warp slice into registers!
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

    const int32_t* idxs = topk_idxs + static_cast<size_t>(s) * total_topk;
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
        const int32_t probe_idx = (lane < tile_n) ? __ldg(idxs + t0 + lane) : -1;
        const bool lane_valid = (probe_idx >= 0) &&
                                ((probe_idx < sw_len) || (has_comp && (probe_idx - sw_len) < comp_len));
        const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, lane_valid);
        if (valid_mask == 0u) continue;

        csa2_prefill_load_kv_tile<N_WARPS>(
            s_kv, sw_kv, comp_kv_fp4, comp_kv_scale, idxs, t0, tile_n, sw_len, comp_len, wid, lane);
        __syncthreads();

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
            float* ss0 = s_s + (wk_q * BH_PAD + m_off_q) * S_STR + col0;
            ss0[grp * S_STR]           = sd0_0;
            ss0[grp * S_STR + 1]       = sd0_1;
            ss0[(grp + 8) * S_STR]     = sd0_2;
            ss0[(grp + 8) * S_STR + 1] = sd0_3;
        }
        __syncthreads();

        csa2_prefill_online_softmax_tile<BH, BH_PAD>(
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

}  // namespace detail
}  // namespace kernels
}  // namespace spark
