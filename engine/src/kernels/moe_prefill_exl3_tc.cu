#include "moe_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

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
    __shared__ float s_blk[32][33];  // +1 pad eliminates 16-way bank conflict!
    __shared__ float s_wmax[8];
    __shared__ float s_inv;

    s_lut[tid] = __ldg(&kExl3GaussLut[tid]);
    __syncthreads();

    for (int nb = blockIdx.y; nb < n_blocks_n; nb += gridDim.y) {
        const int n0 = nb * 32;
        if (tid < 64) {
            const int t_id = tid >> 4;
            const int lane16 = tid & 15;
            const int tr = t_id >> 1;
            const int tc = t_id & 1;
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
            #pragma unroll
            for (int stride = 1; stride < 16; stride <<= 1) {
                #pragma unroll
                for (int base = 0; base < 16; base += 2 * stride) {
                    #pragma unroll
                    for (int j = 0; j < stride; ++j) {
                        float a = row_v[base + j], b = row_v[base + j + stride];
                        row_v[base + j] = a + b;
                        row_v[base + j + stride] = a - b;
                    }
                }
            }
            const float sc = __half2float(__ldg(scales + tidx)) * 0.25f;
            const float su_v = su ? static_cast<float>(__ldg(su + nt * 16 + lane16)) : 1.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                float v = moe_fwht16(row_v[c], lane16) * sc * su_v;
                float sv_v = sv ? static_cast<float>(__ldg(sv + kt * 16 + c)) : 1.0f;
                s_blk[tr * 16 + lane16][tc * 16 + c] = v * sv_v;
            }
        }
        __syncthreads();

        const int r = tid >> 3;
        const int c4 = (tid & 7) * 4;
        float v0 = s_blk[r][c4 + 0], v1 = s_blk[r][c4 + 1], v2 = s_blk[r][c4 + 2], v3 = s_blk[r][c4 + 3];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, off));
        int wid = tid >> 5, lane = tid & 31;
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

template <bool STREAM_STORE>
static __device__ __forceinline__ void moe_rot16_quant32_write(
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
    pdl_wait_producer();
    const int k_blocks = K >> 5;
    const int row = blockIdx.x;
    const int kb = blockIdx.y * 64 + (threadIdx.x >> 2);
    const int c8 = threadIdx.x & 3;
    if (row >= *d_total_rows || kb >= k_blocks) { pdl_trigger_next(); return; }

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
    pdl_trigger_next();
}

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
    pdl_wait_producer();
    const int k_blocks = inter_dim >> 5;
    const int row = blockIdx.x;
    const int kb = blockIdx.y * 64 + (threadIdx.x >> 2);
    const int c8 = threadIdx.x & 3;
    if (row >= *d_total_rows || kb >= k_blocks) { pdl_trigger_next(); return; }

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
    pdl_trigger_next();
}

template <int RB_CONST>
static __device__ __forceinline__ void moe_decode_exl3_row16_e4m3(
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

static __device__ __forceinline__ void moe_decode_exl3_row16_e4m3_rt(
    const uint32_t* sr,
    int row_bits,
    int lane16,
    float mul_me,
    const float* s_lut,
    uint32_t (&p)[4]) {
    switch (row_bits) {
        case 32: moe_decode_exl3_row16_e4m3<32>(sr, lane16, mul_me, s_lut, p); break;
        case 36: moe_decode_exl3_row16_e4m3<36>(sr, lane16, mul_me, s_lut, p); break;
        case 40: moe_decode_exl3_row16_e4m3<40>(sr, lane16, mul_me, s_lut, p); break;
        case 44: moe_decode_exl3_row16_e4m3<44>(sr, lane16, mul_me, s_lut, p); break;
        case 48: moe_decode_exl3_row16_e4m3<48>(sr, lane16, mul_me, s_lut, p); break;
        case 56: moe_decode_exl3_row16_e4m3<56>(sr, lane16, mul_me, s_lut, p); break;
        case 64: moe_decode_exl3_row16_e4m3<64>(sr, lane16, mul_me, s_lut, p); break;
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
                    fv[j] = s_lut[((state * 2654435761u) >> 24) & 0xFFu] * mul_me;
                }
                p[g] = static_cast<uint32_t>(moe_f32x2_to_e4m3x2(fv[0], fv[1])) |
                       (static_cast<uint32_t>(moe_f32x2_to_e4m3x2(fv[2], fv[3])) << 16);
            }
            break;
        }
    }
}

template <int BM, int SA_ST>
static __device__ __forceinline__ void exl3_tc_load_x_stage(
    uint8_t s_a[SA_ST][BM][32],
    uint8_t s_asc[SA_ST][BM],
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    int m_start,
    int m_cnt,
    int K,
    int k_blocks,
    int r_in,
    int c8,
    int ki,
    int st) {
    const int k0 = ki << 5;
    #pragma unroll
    for (int r0 = 0; r0 < BM; r0 += 64) {
        const int lr = r0 + r_in;
        if (lr < BM) {
            const int sw_c8 = (c8 * 8) ^ ((lr & 1) << 4);
            if (lr < m_cnt) {
                const int gm = m_start + lr;
                moe_cp_async8(&s_a[st][lr][sw_c8], x_fp8 + static_cast<size_t>(gm) * K + k0 + c8 * 8);
                if (c8 == 0) s_asc[st][lr] = __ldg(x_sc + static_cast<size_t>(gm) * k_blocks + ki);
            } else {
                *reinterpret_cast<uint2*>(&s_a[st][lr][sw_c8]) = make_uint2(0u, 0u);
                if (c8 == 0) s_asc[st][lr] = 127u;
            }
        }
    }
}

template <int ROW_BITS, int MAX_WORDS>
static __device__ __forceinline__ uint32_t exl3_tc_unpack_b_stage(
    bool valid_n,
    bool tiles_aligned16,
    int ki,
    int num_k,
    int u4_per_w,
    int tile_bytes,
    int n_words,
    int row_bits,
    int warp_id,
    int lane,
    int tc,
    int lane16,
    int sw_b_wr,
    const uint8_t* nt_tiles,
    const __half* nt_scales,
    uint4& pf_w,
    __half& pf_s,
    uint32_t s_raw[8][2 * MAX_WORDS + 4],
    const float* s_lut,
    uint8_t s_b[8][16][32]) {
    if (!valid_n) {
        *reinterpret_cast<uint4*>(&s_b[warp_id][lane16][sw_b_wr]) = make_uint4(0u, 0u, 0u, 0u);
        return 127u;
    }
    if (tiles_aligned16) {
        if (lane < u4_per_w) reinterpret_cast<uint4*>(s_raw[warp_id])[lane] = pf_w;
    } else {
        const uint32_t* t32 = reinterpret_cast<const uint32_t*>(nt_tiles + ki * (2 * tile_bytes));
        uint32_t* dst32 = s_raw[warp_id];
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
    __syncwarp();

    const uint32_t* sr = &s_raw[warp_id][tc * n_words];
    uint32_t p[4];
    if constexpr (ROW_BITS > 0) {
        moe_decode_exl3_row16_e4m3<ROW_BITS>(sr, lane16, mul_me, s_lut, p);
    } else {
        moe_decode_exl3_row16_e4m3_rt(sr, row_bits, lane16, mul_me, s_lut, p);
    }
    *reinterpret_cast<uint4*>(&s_b[warp_id][lane16][sw_b_wr]) = make_uint4(p[0], p[1], p[2], p[3]);
    return static_cast<uint32_t>(sb_u8);
}

template <int RM, int RN, int MODE>
static __device__ __forceinline__ void exl3_tc_epilogue_store(
    const float acc[RM][RN][4],
    const int32_t* __restrict__ s_tok,
    const int8_t* __restrict__ su,
    float s_y[16][132],
    void* __restrict__ out_ptr,
    int m_start,
    int m_cnt,
    int n_blk,
    int N,
    int tid,
    int wn,
    int group,
    int tid4,
    int lane16) {
    const int hw = tid >> 4;
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        const int m_chunk = mi * 16;
        if (m_chunk >= m_cnt) break;
        #pragma unroll
        for (int ni = 0; ni < RN; ++ni) {
            const int ln0 = wn + ni * 8 + tid4 * 2;
            s_y[group][ln0]         = acc[mi][ni][0];
            s_y[group][ln0 + 1]     = acc[mi][ni][1];
            s_y[group + 8][ln0]     = acc[mi][ni][2];
            s_y[group + 8][ln0 + 1] = acc[mi][ni][3];
        }
        __syncthreads();

        const int lm = m_chunk + hw;
        const int tok_out = (MODE == 2 && lm < m_cnt) ? s_tok[lm] : -1;
        #pragma unroll
        for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
            const int gn = n_blk + nt_loc * 16 + lane16;
            float val = (lm < m_cnt) ? s_y[hw][nt_loc * 16 + lane16] : 0.0f;
            val = moe_fwht16(val, lane16);
            if (lm < m_cnt && gn < N) {
                if (su) val *= static_cast<float>(__ldg(su + gn));
                if constexpr (MODE < 2) {
                    static_cast<__nv_bfloat16*>(out_ptr)[static_cast<size_t>(m_start + lm) * N + gn] = __float2bfloat16(val);
                } else {
                    atomicAdd(&static_cast<float*>(out_ptr)[static_cast<size_t>(tok_out) * N + gn], val);
                }
            }
        }
        __syncthreads();
    }
}

// MODE: 0 = w1 (BF16 out[gm, gn]), 1 = w3 (BF16 out[gm, gn]), 2 = w2 (atomicAdd FP32 y_acc[sorted_tok[gm], gn])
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
    const int m_cnt = tile_mc[tile_idx] & kTileCountMask;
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
    const int u4_per_w = (2 * tile_bytes) >> 4;

    const uint8_t* tiles = static_cast<const uint8_t*>((MODE == 0) ? ed.w1_data : ((MODE == 1) ? ed.w3_data : ed.w2_data));
    const __half* scales = static_cast<const __half*>((MODE == 0) ? ed.w1_scale : ((MODE == 1) ? ed.w3_scale : ed.w2_scale));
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
        for (int i = lane; i < 2 * MAX_WORDS + 4; i += 32) smem.main.s_raw[warp_id][i] = 0u;
    }
    if constexpr (MODE == 2) {
        if (tid < BM) s_tok[tid] = (tid < m_cnt) ? sorted_tok[m_start + tid] : -1;
    }

    const int nt = (n_blk >> 4) + warp_id;
    const bool valid_n = (nt * 16 < N);
    const uint8_t* nt_tiles = tiles + static_cast<size_t>(nt) * n_tiles_k * tile_bytes;
    const __half* nt_scales = scales + static_cast<size_t>(nt) * n_tiles_k;
    const bool tiles_aligned16 = ((reinterpret_cast<uintptr_t>(nt_tiles) & 15u) == 0u);
    const int r_in = tid >> 2;
    const int c8 = tid & 3;

    uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
    __half pf_s = __float2half(0.0f);
    if (valid_n && num_k > 0) {
        if (tiles_aligned16 && lane < u4_per_w) pf_w = moe_ld_cs_u4(reinterpret_cast<const uint4*>(nt_tiles) + lane);
        if (lane < 2) pf_s = __ldg(nt_scales + lane);
    }
    if (num_k > 0) {
        exl3_tc_load_x_stage<BM, SA_ST>(smem.main.s_a, smem.main.s_asc, x_fp8, x_sc, m_start, m_cnt, K, k_blocks, r_in, c8, 0, 0);
        moe_cp_async_commit();
    }
    __syncthreads();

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
            exl3_tc_load_x_stage<BM, SA_ST>(smem.main.s_a, smem.main.s_asc, x_fp8, x_sc, m_start, m_cnt, K, k_blocks, r_in, c8, ki + 1, nxt);
            moe_cp_async_commit();
        }

        const uint32_t sfb = exl3_tc_unpack_b_stage<ROW_BITS, MAX_WORDS>(
            valid_n, tiles_aligned16, ki, num_k, u4_per_w, tile_bytes, n_words, row_bits,
            warp_id, lane, tc, lane16, sw_b_wr, nt_tiles, nt_scales, pf_w, pf_s,
            smem.main.s_raw, smem.main.s_lut, smem.main.s_b);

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
            const int sw_a = sw_b_rd;  // (group & 1) << 4 matches both rm0 and rm0 + 8!
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][(tid4 * 4) ^ sw_a]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][(tid4 * 4) ^ sw_a]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0][(tid4 * 4 + 16) ^ sw_a]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_a[cur][rm0 + 8][(tid4 * 4 + 16) ^ sw_a]);
            const uint32_t sfa = static_cast<uint32_t>(smem.main.s_asc[cur][mi * 16 + sf_row_off]);
            moe_mma_mxf8_m16n8k32(acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3], a0, a1, a2, a3, b00, b01, sfa, sfb);
            moe_mma_mxf8_m16n8k32(acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3], a0, a1, a2, a3, b10, b11, sfa, sfb);
        }
        cur = nxt;
    }

    __syncthreads();
    exl3_tc_epilogue_store<RM, RN, MODE>(
        acc, s_tok, su, smem.s_y, out_ptr, m_start, m_cnt, n_blk, N, tid, wn, group, tid4, lane16);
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

    detail::launch_moe_tc_bucket_and_scatter(
        BM, topk_indices, topk_weights, exp_start, n_local_experts, topk, n_slots, sc, stream);

    dim3 q13_grid(n_slots, ((hidden_size >> 5) + 63) / 64);
    const int32_t* d_tot_rows = sc.d_tc_offsets + n_local_experts;
    dim3 g13((inter_dim + 127) / 128, max_tiles);
    launch_pdl(moe_tc_prerot_quant_kernel<0>, q13_grid, dim3(256), 0, stream,
               x, local_experts, sc.d_tc_sorted_tok, sc.d_tc_sorted_e,
               d_tot_rows, sc.d_tc_x_fp8, sc.d_tc_x_sc, inter_dim, hidden_size);
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 0>, g13, dim3(256), 0, stream,
               sc.d_tc_x_fp8, sc.d_tc_x_sc,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               static_cast<void*>(g_buf), inter_dim, hidden_size, uniform_bpw_x100);
    launch_pdl(moe_tc_prerot_quant_kernel<1>, q13_grid, dim3(256), 0, stream,
               x, local_experts, sc.d_tc_sorted_tok, sc.d_tc_sorted_e,
               d_tot_rows, sc.d_tc_x_fp8, sc.d_tc_x_sc, inter_dim, hidden_size);
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 1>, g13, dim3(256), 0, stream,
               sc.d_tc_x_fp8, sc.d_tc_x_sc,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               static_cast<void*>(u_buf), inter_dim, hidden_size, uniform_bpw_x100);
    dim3 q2_grid(n_slots, ((inter_dim >> 5) + 63) / 64);
    launch_pdl(moe_tc_swiglu_prerot_quant_kernel, q2_grid, dim3(256), 0, stream,
               g_buf, u_buf, sc.d_tc_sorted_w, local_experts,
               sc.d_tc_sorted_e, d_tot_rows,
               sc.d_tc_x_fp8, sc.d_tc_x_sc,
               hidden_size, inter_dim, swiglu_limit);
    dim3 g2((hidden_size + 127) / 128, max_tiles);
    launch_pdl(exl3_grouped_fp8_tc_gemm_kernel<ROW_BITS, BM, 2>, g2, dim3(256), 0, stream,
               sc.d_tc_x_fp8, sc.d_tc_x_sc,
               local_experts, sc.d_tc_num_tiles,
               sc.d_tc_tile_e, sc.d_tc_tile_m0,
               sc.d_tc_tile_mc, sc.d_tc_sorted_tok,
               static_cast<void*>(y_acc_f32), hidden_size, inter_dim, uniform_bpw_x100);
}

}  // namespace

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
        case 200: exl3_dequant_to_mxfp8_32x32_kernel<32><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K); break;
        case 225: exl3_dequant_to_mxfp8_32x32_kernel<36><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K); break;
        case 250: exl3_dequant_to_mxfp8_32x32_kernel<40><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K); break;
        case 275: exl3_dequant_to_mxfp8_32x32_kernel<44><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K); break;
        case 300: exl3_dequant_to_mxfp8_32x32_kernel<48><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K); break;
        case 350: exl3_dequant_to_mxfp8_32x32_kernel<56><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K); break;
        case 400: exl3_dequant_to_mxfp8_32x32_kernel<64><<<grid, 256, 0, stream>>>(t_ptr, s_ptr, su, sv, out_fp8, out_scale, N, K); break;
        default:
            throw std::invalid_argument("launch_exl3_dequant_to_mxfp8: unsupported bpw_x100=" + std::to_string(bpw_x100));
    }
    SPARK_KERNEL_CHECK();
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
    cudaStream_t stream,
    int n_total_experts) {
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
    const int eff_total_exp = std::max(n_local_experts, n_total_experts);
    const int avg_slots = (n_slots + eff_total_exp - 1) / eff_total_exp;
    const int bm_sel = (avg_slots > 40) ? 80 : (avg_slots > 20) ? 48 : (avg_slots > 10) ? 32 : 16;
    const int max_tiles = std::min(n_slots, n_local_experts + (n_slots - 1) / bm_sel);
    if (max_tiles > 65535) return false;
    auto run_rb = [&](auto rb_tag) {
        constexpr int RB = decltype(rb_tag)::value;
        if (bm_sel == 80) {
            dispatch_exl3_tc_prefill_impl<RB, 80>(x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, uniform_bpw_x100, stream);
        } else if (bm_sel == 48) {
            dispatch_exl3_tc_prefill_impl<RB, 48>(x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, uniform_bpw_x100, stream);
        } else if (bm_sel == 32) {
            dispatch_exl3_tc_prefill_impl<RB, 32>(x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, uniform_bpw_x100, stream);
        } else {
            dispatch_exl3_tc_prefill_impl<RB, 16>(x, local_experts, topk_indices, topk_weights, g_buf, u_buf, act_buf, y_acc_f32, exp_start, n_local_experts, topk, hidden_size, inter_dim, swiglu_limit, n_slots, uniform_bpw_x100, stream);
        }
    };
    if (uniform_bpw_x100 == 250) run_rb(std::integral_constant<int, 40>{});
    else if (uniform_bpw_x100 == 275) run_rb(std::integral_constant<int, 44>{});
    else if (uniform_bpw_x100 == 300) run_rb(std::integral_constant<int, 48>{});
    else run_rb(std::integral_constant<int, 0>{});
    return true;
}

}  // namespace kernels
}  // namespace spark
