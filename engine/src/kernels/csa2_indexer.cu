#include "csa2_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {

// Vectorized 1-warp-per-block (32 elems) in-place FP8 E4M3 + UE8M0 block=32 quant-dequant
__global__ void act_quant_fp8_inplace_kernel(
    __nv_bfloat16* __restrict__ x, int rows, int dim, int blks_per_row) {
    const int64_t total_blks = static_cast<int64_t>(rows) * blks_per_row;
    const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t warp_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         warp_global < total_blks;
         warp_global += warp_stride) {
        int64_t row = warp_global / blks_per_row;
        int64_t blk = warp_global % blks_per_row;
        __nv_bfloat16* p = x + static_cast<size_t>(row) * static_cast<size_t>(dim)
                             + static_cast<size_t>(blk) * 32 + lane;
        float v = __bfloat162float(*p);
        float amax = fmaxf(fabsf(v), 1e-4f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        float sc = fast_pow2_ceil(amax / 448.0f);
        float q = fminf(fmaxf(v * (1.0f / sc), -448.0f), 448.0f);
        *p = __float2bfloat16(fp8_e4m3_to_f32(f32_to_fp8_e4m3(q)) * sc);
    }
}

// In-place FP4 E2M1 + E4M3 (block=16) or UE8M0 (block=32) quant-dequant
__global__ void act_quant_fp4_inplace_kernel(
    __nv_bfloat16* x, int rows, int dim, int block_size, bool use_e4m3_scale) {
    const int64_t n_blks_per_row = dim / block_size;
    const int64_t total_blks = static_cast<int64_t>(rows) * n_blks_per_row;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         blk < total_blks;
         blk += stride) {
        int64_t r = blk / n_blks_per_row;
        int64_t b = blk % n_blks_per_row;
        __nv_bfloat16* p = x + static_cast<size_t>(r) * static_cast<size_t>(dim)
                             + static_cast<size_t>(b) * static_cast<size_t>(block_size);

        float amax = use_e4m3_scale ? (6.0f * (1.0f / 512.0f)) : (6.0f * 1e-37f);
        for (int i = 0; i < block_size; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(p[i])));
        }
        float sc = use_e4m3_scale ? fp8_e4m3_to_f32(f32_to_fp8_e4m3(amax / 6.0f))
                                  : fast_pow2_ceil(amax / 6.0f);
        float inv = 1.0f / sc;
        for (int i = 0; i < block_size; ++i) {
            float q = fminf(fmaxf(__bfloat162float(p[i]) * inv, -6.0f), 6.0f);
            uint8_t nib = f32_to_e2m1_nibble(q);
            p[i] = __float2bfloat16(e2m1_nibble_to_f32(nib) * sc);
        }
    }
}

// Pack BF16 latent [n_tokens, head_dim] into compact FP4 E2M1 + E4M3 (block=16) KV cache (~288 B/tok!)
__global__ void pack_fp4_kv_kernel(
    const __nv_bfloat16* __restrict__ kv_in,
    uint8_t* __restrict__ kv_fp4_out,
    uint8_t* __restrict__ kv_scale_out,
    int n_tokens,
    int head_dim) {
    const int64_t n_blks = head_dim / 16;
    const int64_t total_blks = static_cast<int64_t>(n_tokens) * n_blks;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         blk < total_blks;
         blk += stride) {
        int64_t t = blk / n_blks;
        int64_t b = blk % n_blks;
        const __nv_bfloat16* src = kv_in + static_cast<size_t>(t) * static_cast<size_t>(head_dim)
                                         + static_cast<size_t>(b) * 16;

        float amax = 6.0f * (1.0f / 512.0f);
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
        }
        uint8_t sc_raw = f32_to_fp8_e4m3(amax / 6.0f);
        float sc = fp8_e4m3_to_f32(sc_raw);
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        kv_scale_out[static_cast<size_t>(t) * static_cast<size_t>(n_blks) + static_cast<size_t>(b)] = sc_raw;
        uint8_t* dst = kv_fp4_out + static_cast<size_t>(t) * static_cast<size_t>(head_dim / 2)
                                  + static_cast<size_t>(b) * 8;
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = f32_to_e2m1_nibble(fminf(fmaxf(__bfloat162float(src[2 * i]) * inv, -6.0f), 6.0f));
            uint8_t hi = f32_to_e2m1_nibble(fminf(fmaxf(__bfloat162float(src[2 * i + 1]) * inv, -6.0f), 6.0f));
            dst[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// CSA2 Hierarchical Sparse Indexer scoring kernel (scalar fallback)
__global__ void csa2_indexer_scores_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    int index_head_dim,
    float head_weight_scale) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    if (t >= comp_len || s >= seqlen) return;

    const __nv_bfloat16* kp = k_idx + static_cast<size_t>(t) * index_head_dim;
    const __nv_bfloat16* wp = weights + static_cast<size_t>(s) * n_local_heads;
    float total = 0.0f;

    for (int h = 0; h < n_local_heads; ++h) {
        const __nv_bfloat16* qp = q_idx + (static_cast<size_t>(s) * n_local_heads + h) * index_head_dim;
        float dot = 0.0f;
        for (int d = 0; d < index_head_dim; ++d) {
            dot = fmaf(__bfloat162float(qp[d]), __bfloat162float(kp[d]), dot);
        }
        if (dot > 0.0f) {
            total = fmaf(dot, __bfloat162float(wp[h]) * head_weight_scale, total);
        }
    }
    scores_out[static_cast<size_t>(s) * comp_len + t] = total;
}

// Flattened-Head BF16 Tensor Core CSA2 Indexer score kernel for Decode / DSpark Verify (seqlen < 8, D = 128).
__global__ void csa2_indexer_scores_decode_tc_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    float head_weight_scale) {
    constexpr int BN = 32, BH = 16, D = 128, D_STR = 136;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int tb = blockIdx.x * BN;

    __shared__ __align__(16) __nv_bfloat16 s_k[BN][D_STR];
    __shared__ __align__(16) __nv_bfloat16 s_q[BH][D_STR];
    __shared__ float s_w[BH];

    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
        const int lt = i >> 4;
        const int d8 = (i & 15) * 8;
        const int gt = tb + lt;
        *reinterpret_cast<uint4*>(&s_k[lt][d8]) = (gt < comp_len)
            ? __ldg(reinterpret_cast<const uint4*>(k_idx + static_cast<size_t>(gt) * D + d8))
            : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    uint32_t b_reg[8][2];
    const int nr = wid * 8 + grp;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16;
        b_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&s_k[nr][k0 + t4 * 2]);
        b_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&s_k[nr][k0 + t4 * 2 + 8]);
    }

    for (int s = 0; s < seqlen; ++s) {
        float s_tot0 = 0.0f;
        float s_tot1 = 0.0f;
        for (int h0 = 0; h0 < n_local_heads; h0 += BH) {
            #pragma unroll
            for (int i = tid; i < 256; i += 128) {
                const int lh = i >> 4;
                const int d8 = (i & 15) * 8;
                const int gh = h0 + lh;
                *reinterpret_cast<uint4*>(&s_q[lh][d8]) = (gh < n_local_heads)
                    ? __ldg(reinterpret_cast<const uint4*>(q_idx + (static_cast<size_t>(s) * n_local_heads + gh) * D + d8))
                    : make_uint4(0, 0, 0, 0);
            }
            if (tid < BH) {
                const int gh = h0 + tid;
                s_w[tid] = (gh < n_local_heads)
                    ? (__bfloat162float(__ldg(weights + static_cast<size_t>(s) * n_local_heads + gh)) * head_weight_scale)
                    : 0.0f;
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k0 = ks * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp][k0 + t4 * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][k0 + t4 * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp][k0 + t4 * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][k0 + t4 * 2 + 8]);
                csa2_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_reg[ks][0], b_reg[ks][1]);
            }

            const float w0 = s_w[grp];
            const float w1 = s_w[grp + 8];
            if (d0 > 0.0f) s_tot0 = fmaf(d0, w0, s_tot0);
            if (d2 > 0.0f) s_tot0 = fmaf(d2, w1, s_tot0);
            if (d1 > 0.0f) s_tot1 = fmaf(d1, w0, s_tot1);
            if (d3 > 0.0f) s_tot1 = fmaf(d3, w1, s_tot1);
            __syncthreads();
        }

        s_tot0 += __shfl_xor_sync(0xffffffff, s_tot0, 4);
        s_tot1 += __shfl_xor_sync(0xffffffff, s_tot1, 4);
        s_tot0 += __shfl_xor_sync(0xffffffff, s_tot0, 8);
        s_tot1 += __shfl_xor_sync(0xffffffff, s_tot1, 8);
        s_tot0 += __shfl_xor_sync(0xffffffff, s_tot0, 16);
        s_tot1 += __shfl_xor_sync(0xffffffff, s_tot1, 16);

        if (grp == 0) {
            const int gt0 = tb + wid * 8 + t4 * 2;
            if (gt0 < comp_len)     scores_out[static_cast<size_t>(s) * comp_len + gt0]     = s_tot0;
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(s) * comp_len + gt0 + 1] = s_tot1;
        }
    }
}

// High-throughput 3-stage cp.async + ldmatrix BF16 Tensor Core CSA2 Indexer score kernel
// (BM=64, BN=64, index_head_dim=128, exact causal upper-triangle block skip when start_pos >= 0 && ratio > 0).
__global__ void __launch_bounds__(256, 1) csa2_indexer_scores_tc_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    float head_weight_scale,
    int start_pos,
    int ratio) {
    constexpr int BM = 64, BN = 64, D = 128, D_STR = 136, ST = 3;
    const int tb = blockIdx.x * BN;
    const int sb = blockIdx.y * BM;
    if (sb >= seqlen || tb >= comp_len) return;
    if (start_pos >= 0 && ratio > 0) {
        const int max_s = min(seqlen - 1, sb + BM - 1);
        const int max_reach = (start_pos + max_s + 1) / ratio;
        if (tb >= max_reach) return;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int wm = (wid >> 1) * 16;  // 0, 16, 32, 48
    const int wn = (wid & 1) * 32;   // 0, 32

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    auto s_k = reinterpret_cast<__nv_bfloat16 (*)[D_STR]>(dyn_smem);
    auto s_q = reinterpret_cast<__nv_bfloat16 (*)[BM][D_STR]>(dyn_smem + BN * D_STR * sizeof(__nv_bfloat16));

    auto cp16 = [](void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src));
#else
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
    };

    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        const int lt = i >> 4, d8 = (i & 15) * 8, gt = tb + lt;
        if (gt < comp_len) cp16(&s_k[lt][d8], k_idx + static_cast<size_t>(gt) * D + d8);
        else *reinterpret_cast<uint4*>(&s_k[lt][d8]) = make_uint4(0, 0, 0, 0);
    }

    auto load_q_head = [&](int h, int st) {
        #pragma unroll
        for (int i = tid; i < 1024; i += 256) {
            const int ls = i >> 4, d8 = (i & 15) * 8, gs = sb + ls;
            if (gs < seqlen) cp16(&s_q[st][ls][d8], q_idx + (static_cast<size_t>(gs) * n_local_heads + h) * D + d8);
            else *reinterpret_cast<uint4*>(&s_q[st][ls][d8]) = make_uint4(0, 0, 0, 0);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if (n_local_heads > 0) load_q_head(0, 0);
    if (n_local_heads > 1) load_q_head(1, 1);

    float tot[4][4] = {};
    const int gs0 = sb + wm + grp;
    const int gs1 = gs0 + 8;

    for (int h = 0; h < n_local_heads; ++h) {
        const int cur = h % ST;
        if (h + 2 < n_local_heads) {
            load_q_head(h + 2, (h + 2) % ST);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        } else if (h + 1 < n_local_heads) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        }
        __syncthreads();

        float dot[4][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < D; k0 += 16) {
            uint32_t a0, a1, a2, a3;
            csa2_ldmatrix_x4(a0, a1, a2, a3, &s_q[cur][wm + (lane & 15)][k0 + ((lane >> 4) * 8)]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                csa2_ldmatrix_x2(b0, b1, &s_k[wn + ni * 8 + (lane & 7)][k0 + (((lane >> 3) & 1) * 8)]);
                csa2_mma_m16n8k16_bf16(dot[ni][0], dot[ni][1], dot[ni][2], dot[ni][3],
                                       a0, a1, a2, a3, b0, b1);
            }
        }
        const float w0 = (gs0 < seqlen)
            ? (__bfloat162float(__ldg(weights + static_cast<size_t>(gs0) * n_local_heads + h)) * head_weight_scale) : 0.0f;
        const float w1 = (gs1 < seqlen)
            ? (__bfloat162float(__ldg(weights + static_cast<size_t>(gs1) * n_local_heads + h)) * head_weight_scale) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (dot[ni][0] > 0.0f) tot[ni][0] = fmaf(dot[ni][0], w0, tot[ni][0]);
            if (dot[ni][1] > 0.0f) tot[ni][1] = fmaf(dot[ni][1], w0, tot[ni][1]);
            if (dot[ni][2] > 0.0f) tot[ni][2] = fmaf(dot[ni][2], w1, tot[ni][2]);
            if (dot[ni][3] > 0.0f) tot[ni][3] = fmaf(dot[ni][3], w1, tot[ni][3]);
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gt0 = tb + wn + ni * 8 + t4 * 2;
        if (gs0 < seqlen) {
            if (gt0 < comp_len) scores_out[static_cast<size_t>(gs0) * comp_len + gt0] = tot[ni][0];
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(gs0) * comp_len + gt0 + 1] = tot[ni][1];
        }
        if (gs1 < seqlen) {
            if (gt0 < comp_len) scores_out[static_cast<size_t>(gs1) * comp_len + gt0] = tot[ni][2];
            if (gt0 + 1 < comp_len) scores_out[static_cast<size_t>(gs1) * comp_len + gt0 + 1] = tot[ni][3];
        }
    }
}

static __device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

template <typename ValidFn, typename KeyFn>
static __device__ __forceinline__ void csa2_radix_select_kth_u32(
    int limit,
    int k_keep,
    int tid,
    int* s_hist,
    ValidFn&& is_valid,
    KeyFn&& get_key,
    uint32_t& out_thresh,
    int& out_rem_ties) {
    const int lane = tid & 31;
    uint32_t prefix = 0u;
    int rem_k = k_keep;
    bool underfull = false;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = (3 - pass) * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        s_hist[tid] = 0;
        __syncthreads();
        for (int i0 = 0; i0 < limit; i0 += 256) {
            const int i = i0 + tid;
            bool active = false;
            uint32_t b = 0u;
            if (i < limit && is_valid(i)) {
                const uint32_t u = get_key(i);
                if (pass == 0 || (u & mask) == prefix) {
                    active = true;
                    b = (u >> shift) & 0xFFu;
                }
            }
            const uint32_t act_mask = __ballot_sync(0xFFFFFFFFu, active);
            if (active) {
                const uint32_t peer_mask = __match_any_sync(act_mask, b);
                if (lane == (__ffs(peer_mask) - 1)) {
                    atomicAdd(&s_hist[b], __popc(peer_mask));
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, chosen = 0, found = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = s_hist[b];
                if (acc + c >= rem_k) {
                    chosen = b;
                    found = 1;
                    break;
                }
                acc += c;
            }
            s_hist[0] = chosen;
            s_hist[1] = acc;
            s_hist[2] = found;
        }
        __syncthreads();
        if (s_hist[2] == 0) {
            underfull = true;
            break;
        }
        const uint32_t bucket = static_cast<uint32_t>(s_hist[0]);
        rem_k -= s_hist[1];
        prefix |= (bucket << shift);
        __syncthreads();
    }
    out_thresh = underfull ? 0u : prefix;
    out_rem_ties = underfull ? k_keep : rem_k;
}

// 100% GPU Level-1 Candidate Block Selection (zero host sync!)
__global__ void csa2_gpu_cand_blocks_kernel(
    const float* __restrict__ scores,
    uint8_t* __restrict__ cand_mask_out,
    int comp_len,
    int start_pos,
    int ratio,
    int block_size,
    int topk_blocks) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t lane_mask = (1u << lane) - 1u;
    int reach = (ratio > 0) ? min((start_pos + s + 1) / ratio, comp_len) : 0;
    const int nblk = (comp_len + block_size - 1) / block_size;
    const int n_words = (nblk + 31) / 32;
    const int nblk_reach = (reach > 0) ? ((reach + block_size - 1) / block_size) : 0;
    const int keep_b = min(topk_blocks, nblk);
    const int last_b = (reach > 0) ? ((reach - 1) / block_size) : -1;

    const float* sc_row = scores + static_cast<size_t>(s) * comp_len;
    uint32_t* mask_u32 = reinterpret_cast<uint32_t*>(cand_mask_out) + static_cast<size_t>(s) * n_words;

    if (keep_b <= 0 || reach <= 0) {
        for (int w = tid; w < n_words; w += 256) mask_u32[w] = 0u;
        return;
    }
    if (keep_b >= nblk_reach) {
        for (int w = tid; w < n_words; w += 256) {
            const int b_base = w * 32;
            mask_u32[w] = (b_base + 32 <= nblk_reach)
                              ? 0xFFFFFFFFu
                              : ((b_base < nblk_reach) ? ((1u << (nblk_reach - b_base)) - 1u) : 0u);
        }
        return;
    }

    auto block_score_u32 = [&](int b) -> uint32_t {
        if (b == last_b) return float_to_ordered_u32(INFINITY);
        int beg = b * block_size;
        float mx = -INFINITY;
        int end = min(beg + block_size, reach);
        for (int t = beg; t < end; ++t) mx = fmaxf(mx, __ldg(sc_row + t));
        return float_to_ordered_u32(mx);
    };

    __shared__ int s_hist[256];
    uint32_t thresh = 0u;
    int rem_ties = 0;
    csa2_radix_select_kth_u32(
        nblk_reach, keep_b, tid, s_hist,
        [](int) { return true; },
        block_score_u32,
        thresh, rem_ties);

    __shared__ int s_w_tie[8];
    int tie_used = 0;
    for (int b0 = 0; b0 < nblk; b0 += 256) {
        int b = b0 + tid;
        bool is_gt = false, is_tie = false;
        if (b < nblk_reach) {
            uint32_t u = block_score_u32(b);
            is_gt = (u > thresh);
            is_tie = (u == thresh);
        }
        const uint32_t tie_ballot = __ballot_sync(0xFFFFFFFFu, is_tie);
        const int tie_in_warp = __popc(tie_ballot & lane_mask);
        if (lane == 0) s_w_tie[wid] = __popc(tie_ballot);
        __syncthreads();
        int tie_base = 0, tie_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int wc = s_w_tie[w];
            if (w < wid) tie_base += wc;
            tie_tot += wc;
        }
        const bool sel = (b < nblk) && (is_gt || (is_tie && (tie_used + tie_base + tie_in_warp < rem_ties)));
        const uint32_t sel_word = __ballot_sync(0xFFFFFFFFu, sel);
        tie_used += tie_tot;
        const int w_idx = (b0 >> 5) + wid;
        if (lane == 0 && w_idx < n_words) mask_u32[w_idx] = sel_word;
        __syncthreads();
    }
}

static __device__ __forceinline__ void csa2_topk_merge_body(
    const float* __restrict__ sc_row,
    const uint8_t* __restrict__ cm_row,
    int32_t* __restrict__ dst,
    int s,
    int start_pos,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode,
    int sw_hist_len,
    int sw_len_delta = 0,
    int cand_block_size = 0) {
    int tid = threadIdx.x;

    int cur_pos = start_pos + s;
    if (sw_hist_len >= 0) {
        int q_lin = sw_hist_len + s;
        int base = max(0, q_lin - win + 1);
        for (int j = tid; j < sw_topk; j += 256) {
            int idx = base + j;
            dst[j] = (idx <= q_lin) ? idx : -1;
        }
    } else if (start_pos == 0) {
        int base = max(0, s - win + 1);
        for (int j = tid; j < sw_topk; j += 256) {
            int idx = base + j;
            dst[j] = (idx <= s) ? idx : -1;
        }
    } else {
        int valid = min(cur_pos + 1, win);
        int first_pos = cur_pos - valid + 1;
        int ring_cap = (sw_len > 0) ? sw_len : win;
        for (int j = tid; j < sw_topk; j += 256) {
            dst[j] = (j < valid) ? ((first_pos + j) % ring_cap) : -1;
        }
    }

    if (comp_topk <= 0) return;
    if (mode == 1) {
        if (sw_len_delta != 0) {
            int32_t* cdst = dst + sw_topk;
            for (int j = tid; j < comp_topk; j += 256) {
                int32_t v = cdst[j];
                if (v >= 0) cdst[j] = v + sw_len_delta;
            }
        }
        return;
    }

    int reach = (ratio > 0) ? min((cur_pos + 1) / ratio, comp_len) : 0;
    int32_t* cdst = dst + sw_topk;

    if (mode == 2 || !sc_row || (!cm_row && reach <= comp_topk)) {
        int start_c = max(0, reach - comp_topk);
        for (int j = tid; j < comp_topk; j += 256) {
            int cidx = start_c + j;
            cdst[j] = (cidx < reach) ? (sw_len + cidx) : -1;
        }
        return;
    }

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const uint32_t* cm_u32 = (cand_block_size > 0) ? reinterpret_cast<const uint32_t*>(cm_row) : nullptr;
    auto is_cand_ok = [&](int t) -> bool {
        if (!cm_row) return true;
        if (cand_block_size <= 0) return cm_row[t] != 0;
        const int blk = (cand_block_size == 8) ? (t >> 3) : (t / cand_block_size);
        return ((__ldg(cm_u32 + (blk >> 5)) >> (blk & 31)) & 1u) != 0u;
    };

    __shared__ int s_hist[256];
    uint32_t thresh = 0u;
    int rem_ties = 0;
    if (reach > 0) {
        csa2_radix_select_kth_u32(
            reach, comp_topk, tid, s_hist,
            [&](int t) { return is_cand_ok(t); },
            [&](int t) {
                const float sv = __ldg(sc_row + t);
                return float_to_ordered_u32(isnan(sv) ? -INFINITY : sv);
            },
            thresh, rem_ties);
    }

    __shared__ int s_out_pos;
    __shared__ int s_tie_used;
    __shared__ int s_w_tie[8];
    __shared__ int s_w_sel[8];
    if (tid == 0) {
        s_out_pos = 0;
        s_tie_used = 0;
    }
    __syncthreads();

    for (int t0 = 0; t0 < reach; t0 += 256) {
        const int t = t0 + tid;
        bool is_gt = false, is_tie = false;
        const bool valid = (t < reach) && is_cand_ok(t);
        if (valid) {
            const float sv = __ldg(sc_row + t);
            const uint32_t u = float_to_ordered_u32(isnan(sv) ? -INFINITY : sv);
            is_gt = (u > thresh);
            is_tie = (u == thresh);
        }
        const uint32_t tie_ballot = __ballot_sync(0xFFFFFFFFu, is_tie);
        const int tie_in_warp = __popc(tie_ballot & lane_mask);
        if (lane == 0) s_w_tie[wid] = __popc(tie_ballot);
        __syncthreads();

        int tie_base = 0, tie_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_w_tie[w];
            if (w < wid) tie_base += wc;
            tie_tot += wc;
        }
        const bool sel = is_gt || (is_tie && (s_tie_used + tie_base + tie_in_warp < rem_ties));
        const uint32_t sel_ballot = __ballot_sync(0xFFFFFFFFu, sel);
        const int sel_in_warp = __popc(sel_ballot & lane_mask);
        if (lane == 0) s_w_sel[wid] = __popc(sel_ballot);
        __syncthreads();

        int sel_base = 0, sel_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_w_sel[w];
            if (w < wid) sel_base += wc;
            sel_tot += wc;
        }
        if (sel) {
            const int out_i = s_out_pos + sel_base + sel_in_warp;
            if (out_i < comp_topk) cdst[out_i] = sw_len + t;
        }
        if (tid == 0) {
            s_out_pos += sel_tot;
            s_tie_used += tie_tot;
        }
        __syncthreads();
    }
    for (int j = s_out_pos + tid; j < comp_topk; j += 256) cdst[j] = -1;
}

__global__ void csa2_gpu_topk_merge_kernel(
    const float* __restrict__ scores,
    const uint8_t* __restrict__ cand_mask,
    int32_t* __restrict__ out_idxs,
    int start_pos,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode,
    int sw_hist_len,
    int sw_len_delta,
    int cand_block_size) {
    const int s = blockIdx.x;
    const int total_topk = sw_topk + comp_topk;
    const float* sc_row = scores ? (scores + static_cast<size_t>(s) * comp_len) : nullptr;
    const size_t cm_row_bytes = (cand_block_size > 0)
        ? (static_cast<size_t>(((comp_len + cand_block_size - 1) / cand_block_size + 31) / 32) * sizeof(uint32_t))
        : static_cast<size_t>(comp_len);
    const uint8_t* cm_row = cand_mask ? (cand_mask + static_cast<size_t>(s) * cm_row_bytes) : nullptr;
    csa2_topk_merge_body(sc_row, cm_row, out_idxs + static_cast<size_t>(s) * total_topk,
                         s, start_pos, win, sw_len, sw_topk, comp_len, comp_topk, ratio,
                         mode, sw_hist_len, sw_len_delta, cand_block_size);
}

__global__ void csa2_batched_topk_merge_kernel(
    const BatchAttnTokenDesc* __restrict__ descs,
    int win,
    int ratio,
    int cand_block_size) {
    const BatchAttnTokenDesc d = descs[blockIdx.x];
    csa2_topk_merge_body(d.idx_scores, d.cand_mask, d.topk_idxs,
                         d.local_s, d.start_pos, win, d.sw_len, d.sw_topk,
                         d.comp_len, d.comp_topk, ratio, d.merge_mode, d.sw_hist_len, 0, cand_block_size);
}

__global__ void compressor_pool_r2_kernel(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_sc,
    float* __restrict__ ring_kv,
    float* __restrict__ ring_sc,
    __nv_bfloat16* __restrict__ pooled_out,
    int seqlen,
    int start_pos,
    int head_dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    int out_g = 0;
    for (int s = 0; s < seqlen; ++s) {
        int gpos = start_pos + s;
        int cur_slot = gpos & 31;
        float kv_v = raw_kv[static_cast<size_t>(s) * head_dim + d];
        float sc_v = raw_sc[static_cast<size_t>(s) * head_dim + d];
        ring_kv[cur_slot * head_dim + d] = kv_v;
        ring_sc[cur_slot * head_dim + d] = sc_v;
        if ((gpos & 1) == 1) {
            int prev_slot = (gpos - 1) & 31;
            float kv0 = ring_kv[prev_slot * head_dim + d];
            float sc0 = ring_sc[prev_slot * head_dim + d];
            float mx = fmaxf(sc0, sc_v);
            float e0 = expf(sc0 - mx);
            float e1 = expf(sc_v - mx);
            float denom = fmaxf(e0 + e1, 1e-30f);
            pooled_out[static_cast<size_t>(out_g) * head_dim + d] =
                __float2bfloat16((e0 * kv0 + e1 * kv_v) / denom);
            ++out_g;
        }
    }
}

__global__ void compressor_pool_r2_prefill_kernel(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_sc,
    const float* __restrict__ ring_kv,
    const float* __restrict__ ring_sc,
    __nv_bfloat16* __restrict__ pooled_out,
    int seqlen,
    int start_pos,
    int head_dim,
    int new_groups) {
    (void)seqlen;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    for (int g = blockIdx.y; g < new_groups; g += gridDim.y) {
        int s1 = ((start_pos & 1) == 1) ? (2 * g) : (2 * g + 1);
        float kv1 = raw_kv[static_cast<size_t>(s1) * head_dim + d];
        float sc1 = raw_sc[static_cast<size_t>(s1) * head_dim + d];
        float kv0, sc0;
        if (s1 > 0) {
            kv0 = raw_kv[static_cast<size_t>(s1 - 1) * head_dim + d];
            sc0 = raw_sc[static_cast<size_t>(s1 - 1) * head_dim + d];
        } else {
            int prev_slot = (start_pos - 1) & 31;
            kv0 = ring_kv[prev_slot * head_dim + d];
            sc0 = ring_sc[prev_slot * head_dim + d];
        }
        float mx = fmaxf(sc0, sc1);
        float e0 = expf(sc0 - mx);
        float e1 = expf(sc1 - mx);
        float denom = fmaxf(e0 + e1, 1e-30f);
        pooled_out[static_cast<size_t>(g) * head_dim + d] =
            __float2bfloat16((e0 * kv0 + e1 * kv1) / denom);
    }
}

__global__ void compressor_pool_r2_ring_tail_kernel(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_sc,
    float* __restrict__ ring_kv,
    float* __restrict__ ring_sc,
    int seqlen,
    int start_pos,
    int head_dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    int s_start = (seqlen > 32) ? (seqlen - 32) : 0;
    for (int s = s_start; s < seqlen; ++s) {
        int slot = (start_pos + s) & 31;
        ring_kv[slot * head_dim + d] = raw_kv[static_cast<size_t>(s) * head_dim + d];
        ring_sc[slot * head_dim + d] = raw_sc[static_cast<size_t>(s) * head_dim + d];
    }
}

}  // namespace

void launch_act_quant_fp8_inplace(__nv_bfloat16* x, int rows, int dim, cudaStream_t stream) {
    if (rows <= 0) return;
    if (dim <= 0 || (dim % 32) != 0) {
        throw std::invalid_argument("launch_act_quant_fp8_inplace: dim must be positive and a multiple of 32");
    }
    int blks_per_row = dim / 32;
    int64_t total_blks = static_cast<int64_t>(rows) * blks_per_row;
    constexpr int kWarpsPerBlk = 8;
    int64_t blocks = std::min<int64_t>((total_blks + kWarpsPerBlk - 1) / kWarpsPerBlk, 1048576);
    act_quant_fp8_inplace_kernel<<<static_cast<unsigned int>(blocks), kWarpsPerBlk * 32, 0, stream>>>(
        x, rows, dim, blks_per_row);
    SPARK_KERNEL_CHECK();
}

void launch_act_quant_fp4_inplace(
    __nv_bfloat16* x, int rows, int dim, int block_size, bool use_e4m3_scale, cudaStream_t stream) {
    if (rows <= 0 || block_size <= 0 || dim < block_size) return;
    int64_t total = static_cast<int64_t>(rows) * (dim / block_size);
    if (total <= 0) return;
    int threads = 256;
    int64_t blocks = std::min<int64_t>((total + threads - 1) / threads, 1048576);
    act_quant_fp4_inplace_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        x, rows, dim, block_size, use_e4m3_scale);
    SPARK_KERNEL_CHECK();
}

void launch_pack_fp4_kv(
    const __nv_bfloat16* kv_in,
    uint8_t* kv_fp4_out,
    uint8_t* kv_scale_out,
    int n_tokens,
    int head_dim,
    cudaStream_t stream) {
    if (n_tokens <= 0 || head_dim < 16) return;
    int64_t total = static_cast<int64_t>(n_tokens) * (head_dim / 16);
    if (total <= 0) return;
    int threads = 256;
    int64_t blocks = std::min<int64_t>((total + threads - 1) / threads, 1048576);
    pack_fp4_kv_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        kv_in, kv_fp4_out, kv_scale_out, n_tokens, head_dim);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_indexer_scores(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* k_idx,
    const __nv_bfloat16* weights,
    float* scores_out,
    int seqlen,
    int comp_len,
    int n_local_heads,
    int index_head_dim,
    float head_weight_scale,
    cudaStream_t stream,
    int start_pos,
    int ratio) {
    if (seqlen <= 0 || comp_len <= 0) return;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(q_idx) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(k_idx) & 15u) == 0u);
    if (index_head_dim == 128 && aligned16) {
        if (seqlen < 8) {
            dim3 grid((comp_len + 31) / 32, 1);
            csa2_indexer_scores_decode_tc_kernel<<<grid, 128, 0, stream>>>(
                q_idx, k_idx, weights, scores_out, seqlen, comp_len, n_local_heads, head_weight_scale);
            SPARK_KERNEL_CHECK();
            return;
        }
        if (comp_len >= 16) {
            constexpr int kSmemIdx = (64 * 136 + 3 * 64 * 136) * sizeof(__nv_bfloat16);
            static bool smem_ok = []() {
                cudaError_t err = cudaFuncSetAttribute(
                    csa2_indexer_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemIdx);
                if (err != cudaSuccess) { cudaGetLastError(); return false; }
                return true;
            }();
            if (smem_ok) {
                constexpr int kMaxChunkS = 65535 * 64;
                for (int s0 = 0; s0 < seqlen; s0 += kMaxChunkS) {
                    const int cs = std::min(seqlen - s0, kMaxChunkS);
                    const int sub_start = (start_pos >= 0) ? (start_pos + s0) : -1;
                    int eff_comp = comp_len;
                    if (sub_start >= 0 && ratio > 0) {
                        eff_comp = std::min(comp_len, (sub_start + cs) / ratio);
                        if (eff_comp <= 0) continue;
                    }
                    dim3 grid((eff_comp + 63) / 64, (cs + 63) / 64);
                    csa2_indexer_scores_tc_kernel<<<grid, 256, kSmemIdx, stream>>>(
                        q_idx + static_cast<size_t>(s0) * n_local_heads * 128,
                        k_idx,
                        weights + static_cast<size_t>(s0) * n_local_heads,
                        scores_out + static_cast<size_t>(s0) * comp_len,
                        cs, comp_len, n_local_heads, head_weight_scale, sub_start, ratio);
                    SPARK_KERNEL_CHECK();
                }
                return;
            }
        }
    }
    for (int s0 = 0; s0 < seqlen; s0 += 65535) {
        int cs = std::min(seqlen - s0, 65535);
        dim3 grid((comp_len + 63) / 64, cs);
        csa2_indexer_scores_kernel<<<grid, 64, 0, stream>>>(
            q_idx + static_cast<size_t>(s0) * n_local_heads * index_head_dim,
            k_idx,
            weights + static_cast<size_t>(s0) * n_local_heads,
            scores_out + static_cast<size_t>(s0) * comp_len,
            cs, comp_len, n_local_heads, index_head_dim, head_weight_scale);
        SPARK_KERNEL_CHECK();
    }
}

void launch_csa2_gpu_cand_blocks(
    const float* scores,
    uint8_t* cand_mask_out,
    int seqlen,
    int comp_len,
    int start_pos,
    int ratio,
    int block_size,
    int topk_blocks,
    cudaStream_t stream) {
    if (block_size <= 0) {
        throw std::invalid_argument("launch_csa2_gpu_cand_blocks: block_size must be > 0");
    }
    if ((reinterpret_cast<uintptr_t>(cand_mask_out) & 3u) != 0u) {
        throw std::invalid_argument("launch_csa2_gpu_cand_blocks: cand_mask_out must be 4-byte aligned");
    }
    if (seqlen <= 0 || comp_len <= 0) return;
    csa2_gpu_cand_blocks_kernel<<<seqlen, 256, 0, stream>>>(
        scores, cand_mask_out, comp_len, start_pos, ratio, block_size, topk_blocks);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_gpu_topk_merge(
    const float* scores,
    const uint8_t* cand_mask,
    int32_t* out_idxs,
    int seqlen,
    int start_pos,
    int win,
    int sw_len,
    int sw_topk,
    int comp_len,
    int comp_topk,
    int ratio,
    int mode,
    cudaStream_t stream,
    int sw_hist_len,
    int sw_len_delta,
    int cand_block_size) {
    if (seqlen <= 0) return;
    csa2_gpu_topk_merge_kernel<<<seqlen, 256, 0, stream>>>(
        scores, cand_mask, out_idxs, start_pos, win, sw_len, sw_topk, comp_len, comp_topk,
        ratio, mode, sw_hist_len, sw_len_delta, cand_block_size);
    SPARK_KERNEL_CHECK();
}

void launch_csa2_batched_topk_merge(
    const BatchAttnTokenDesc* descs,
    int total_tokens,
    int win,
    int ratio,
    cudaStream_t stream,
    int cand_block_size) {
    if (total_tokens <= 0) return;
    csa2_batched_topk_merge_kernel<<<total_tokens, 256, 0, stream>>>(descs, win, ratio, cand_block_size);
    SPARK_KERNEL_CHECK();
}

void launch_compressor_pool_r2(
    const float* raw_kv,
    const float* raw_sc,
    float* ring_kv,
    float* ring_sc,
    __nv_bfloat16* pooled_out,
    int seqlen,
    int start_pos,
    int head_dim,
    cudaStream_t stream) {
    if (seqlen <= 0 || head_dim <= 0) return;
    int threads = 256;
    int blocks_x = (head_dim + threads - 1) / threads;
    int new_groups = ((start_pos + seqlen) / 2) - (start_pos / 2);
    if (seqlen > 31 && new_groups > 0) {
        dim3 grid(blocks_x, std::min(new_groups, 65535));
        compressor_pool_r2_prefill_kernel<<<grid, threads, 0, stream>>>(
            raw_kv, raw_sc, ring_kv, ring_sc, pooled_out, seqlen, start_pos, head_dim, new_groups);
        SPARK_KERNEL_CHECK();
        compressor_pool_r2_ring_tail_kernel<<<blocks_x, threads, 0, stream>>>(
            raw_kv, raw_sc, ring_kv, ring_sc, seqlen, start_pos, head_dim);
        SPARK_KERNEL_CHECK();
        return;
    }
    compressor_pool_r2_kernel<<<blocks_x, threads, 0, stream>>>(
        raw_kv, raw_sc, ring_kv, ring_sc, pooled_out, seqlen, start_pos, head_dim);
    SPARK_KERNEL_CHECK();
}

}  // namespace kernels
}  // namespace spark
