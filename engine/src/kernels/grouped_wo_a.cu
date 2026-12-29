#include "gemm_internal.cuh"

#include <algorithm>

namespace spark {
namespace kernels {
using namespace detail;

namespace {

__device__ __forceinline__ uint16_t ld_u16_byte_safe(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

// High-MLP 4-Row-per-Warp Block-diagonal grouped wo_a (BF16)
template <int ROWS_PER_WARP>
__global__ void grouped_wo_a_bf16_kernel(
    const __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ wo_a,
    __nv_bfloat16* __restrict__ out,
    int M, int G, int R, int D_in) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int gr_base = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    if (gr_base >= G * R) return;

    int g = gr_base / R;
    const __nv_bfloat16* w_base = wo_a + static_cast<size_t>(gr_base) * D_in;
    const bool w_aligned = ((reinterpret_cast<uintptr_t>(w_base) & 15u) == 0u) &&
                           (ROWS_PER_WARP == 1 || (D_in & 7) == 0);

    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        const __nv_bfloat16* om = o + (static_cast<size_t>(m) * G + g) * D_in;
        const bool vec_ok = w_aligned && ((reinterpret_cast<uintptr_t>(om) & 15u) == 0u);
        const int d8 = vec_ok ? (D_in >> 3) : 0;

        float acc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

        if (d8 > 0) {
            const uint4* o4 = reinterpret_cast<const uint4*>(om);
            for (int i = lane; i < d8; i += 32) {
                uint4 ov = o4[i];
                const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ov);
                float2 of[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) of[j] = __bfloat1622float2(o2[j]);

                uint4 wv[ROWS_PER_WARP];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    int gr = gr_base + r;
                    if (gr < G * R) {
                        wv[r] = __ldg(reinterpret_cast<const uint4*>(wo_a + static_cast<size_t>(gr) * D_in) + i);
                    }
                }
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if (gr_base + r < G * R) {
                        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv[r]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 wf = __bfloat1622float2(w2[j]);
                            acc[r] = fmaf(of[j].x, wf.x, acc[r]);
                            acc[r] = fmaf(of[j].y, wf.y, acc[r]);
                        }
                    }
                }
            }
        }
        for (int k = (d8 << 3) + lane; k < D_in; k += 32) {
            float ov_f = __bfloat162float(om[k]);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int gr = gr_base + r;
                if (gr < G * R) {
                    acc[r] = fmaf(ov_f, __bfloat162float(wo_a[static_cast<size_t>(gr) * D_in + k]), acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int gr = gr_base + r;
            if (gr < G * R) {
                float v = warp_sum(acc[r]);
                if (lane == 0) out[static_cast<size_t>(m) * (G * R) + gr] = __float2bfloat16(v);
            }
        }
    }
}

// Native Official 1214 MXFP8 Grouped wo_a with Hardware FP8x2 Decode!
template <int ROWS_PER_WARP>
__global__ void grouped_wo_a_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ o,
    const uint8_t* __restrict__ wo_a,
    const uint8_t* __restrict__ wo_a_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int G, int R, int D_in) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int gr_base = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;

    pdl_wait_producer();
    if (gr_base >= G * R) {
        pdl_trigger_next();
        return;
    }

    int g = gr_base / R;
    const int k_blocks = (D_in + 31) >> 5;
    const uint8_t* srow = wo_a_scale + static_cast<size_t>(gr_base >> 5) * k_blocks;
    const bool w_aligned = ((reinterpret_cast<uintptr_t>(wo_a + static_cast<size_t>(gr_base) * D_in) & 15u) == 0u) &&
                           (ROWS_PER_WARP == 1 || (D_in & 15) == 0);

    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        const __nv_bfloat16* om = o + (static_cast<size_t>(m) * G + g) * D_in;
        const bool vec_ok = w_aligned && ((reinterpret_cast<uintptr_t>(om) & 15u) == 0u);
        const int n_chunks16 = vec_ok ? (D_in >> 4) : 0;

        float acc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

        if (n_chunks16 > 0) {
            const uint4* o8 = reinterpret_cast<const uint4*>(om);
            for (int ci = lane; ci < n_chunks16; ci += 32) {
                uint4 ov0 = o8[ci * 2];
                uint4 ov1 = o8[ci * 2 + 1];
                float sc  = ue8m0_decode(__ldg(srow + (ci >> 1)));

                const __nv_bfloat162* o2a = reinterpret_cast<const __nv_bfloat162*>(&ov0);
                const __nv_bfloat162* o2b = reinterpret_cast<const __nv_bfloat162*>(&ov1);
                float2 ofa[4], ofb[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ofa[j] = __bfloat1622float2(o2a[j]);
                    ofb[j] = __bfloat1622float2(o2b[j]);
                }

                uint4 wv[ROWS_PER_WARP];
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    int gr = gr_base + r;
                    if (gr < G * R) {
                        wv[r] = qg_ld_cs_u4(reinterpret_cast<const uint4*>(wo_a + static_cast<size_t>(gr) * D_in) + ci);
                    }
                }
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    if (gr_base + r < G * R) {
                        const uint16_t* w2p = reinterpret_cast<const uint16_t*>(&wv[r]);
                        float blk_acc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 wf = hw_e4m3x2_to_f32x2(w2p[j]);
                            blk_acc = fmaf(ofa[j].x, wf.x, blk_acc);
                            blk_acc = fmaf(ofa[j].y, wf.y, blk_acc);
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 wf = hw_e4m3x2_to_f32x2(w2p[4 + j]);
                            blk_acc = fmaf(ofb[j].x, wf.x, blk_acc);
                            blk_acc = fmaf(ofb[j].y, wf.y, blk_acc);
                        }
                        acc[r] = fmaf(blk_acc, sc, acc[r]);
                    }
                }
            }
        }
        for (int k = (n_chunks16 << 4) + lane; k < D_in; k += 32) {
            float ov_f = __bfloat162float(om[k]);
            float sc = ue8m0_decode(__ldg(srow + (k >> 5)));
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int gr = gr_base + r;
                if (gr < G * R) {
                    __nv_fp8_e4m3 wb;
                    wb.__x = __ldg(wo_a + static_cast<size_t>(gr) * D_in + k);
                    acc[r] = fmaf(ov_f, static_cast<float>(wb) * sc, acc[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int gr = gr_base + r;
            if (gr < G * R) {
                float v = warp_sum(acc[r]);
                if (lane == 0) out[static_cast<size_t>(m) * (G * R) + gr] = __float2bfloat16(v);
            }
        }
    }
    pdl_trigger_next();
}

// Batched Tensor Core Grouped wo_a MXFP8 kernel (reads wo_a ONCE for up to 16 tokens in DSpark/Prefill!)
__global__ void grouped_wo_a_tc_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ o,
    const uint8_t* __restrict__ wo_a,
    const uint8_t* __restrict__ wo_a_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int G, int R, int D_in) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int group   = lane >> 2;
    int tid4    = lane & 3;

    int gr_blk  = blockIdx.x * 32;
    int n_base  = gr_blk + warp_id * 8;
    int g       = gr_blk / R;
    int w_row   = n_base + group;
    bool valid_n = (w_row < G * R);

    __shared__ uint16_t s_a[16][32];
    const int k_blocks = D_in >> 5;
    const int num_m_tiles = (M + 15) / 16;

    pdl_wait_producer();
    for (int by = blockIdx.y; by < num_m_tiles; by += gridDim.y) {
        int m_base = by * 16;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int k0 = 0; k0 < D_in; k0 += 32) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int idx = threadIdx.x + e * 128;
                int rm = idx >> 5;
                int ck = idx & 31;
                int gm = m_base + rm;
                uint16_t v = 0;
                if (gm < M) {
                    __nv_bfloat16 bf = o[(static_cast<size_t>(gm) * G + g) * D_in + (k0 + ck)];
                    v = *reinterpret_cast<const uint16_t*>(&bf);
                }
                s_a[rm][ck] = v;
            }
            __syncthreads();

            float sc = valid_n ? ue8m0_decode(__ldg(wo_a_scale + static_cast<size_t>(w_row >> 5) * k_blocks + (k0 >> 5))) : 0.0f;
            const uint8_t* wr = wo_a + static_cast<size_t>(w_row) * D_in;

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int ko = ks * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[group][ko + tid4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[group + 8][ko + tid4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[group][ko + tid4 * 2 + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[group + 8][ko + tid4 * 2 + 8]);

                uint32_t b0 = 0, b1 = 0;
                if (valid_n) {
                    int c0 = k0 + ko + tid4 * 2;
                    int c1 = c0 + 8;
                    float2 f0 = hw_e4m3x2_to_f32x2(ld_u16_byte_safe(wr + c0));
                    float2 f1 = hw_e4m3x2_to_f32x2(ld_u16_byte_safe(wr + c1));
                    b0 = pack_f32x2_to_bf16x2(f0.x * sc, f0.y * sc);
                    b1 = pack_f32x2_to_bf16x2(f1.x * sc, f1.y * sc);
                }
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
        }

        auto store_elem = [&](int gm, int gn, float val) {
            if (gm < M && gn < G * R) {
                out[static_cast<size_t>(gm) * (G * R) + gn] = __float2bfloat16(val);
            }
        };
        store_elem(m_base + group,     n_base + tid4 * 2,     d0);
        store_elem(m_base + group,     n_base + tid4 * 2 + 1, d1);
        store_elem(m_base + group + 8, n_base + tid4 * 2,     d2);
        store_elem(m_base + group + 8, n_base + tid4 * 2 + 1, d3);
    }
    pdl_trigger_next();
}

template <int M_TILE, bool EXACT_M = false>
__global__ void __launch_bounds__(256, 2) grouped_wo_a_batched_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ o,
    const uint8_t* __restrict__ wo_a,
    const uint8_t* __restrict__ wo_a_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int G, int R, int D_in) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gr      = blockIdx.x * 8 + warp_id;  // 8 warps/block + 2-stage software prefetch!
    const int m_base  = blockIdx.y * M_TILE;
    if (gr >= G * R || m_base >= M) return;
    const int m_cnt = EXACT_M ? M_TILE : min(M_TILE, M - m_base);

    const int g = gr / R;
    const int k_blocks = (D_in + 31) >> 5;
    const uint8_t* srow = wo_a_scale + static_cast<size_t>(gr >> 5) * k_blocks;
    const int n_chunks16 = D_in >> 4;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(wo_a + static_cast<size_t>(gr) * D_in);
    const size_t o_m_stride_u4 = (static_cast<size_t>(G) * D_in) >> 3;
    const uint4* o_base = reinterpret_cast<const uint4*>(o + (static_cast<size_t>(m_base) * G + g) * D_in);

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    pdl_wait_producer();
    if (lane < n_chunks16) {
        uint4 wv = qg_ld_cs_u4(w_ptr + lane);
        uint8_t sc_b = __ldg(srow + (lane >> 1));
        for (int ci = lane; ci < n_chunks16; ci += 32) {
            const int next_ci = ci + 32;
            uint4 wv_next = make_uint4(0, 0, 0, 0);
            uint8_t sc_next = 0;
            if (next_ci < n_chunks16) {
                wv_next = qg_ld_cs_u4(w_ptr + next_ci);
                sc_next = __ldg(srow + (next_ci >> 1));
            }
            float sc = ue8m0_decode(sc_b);
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&wv);
            float2 wf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = hw_e4m3x2_to_f32x2(p[j]);

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (EXACT_M || m < m_cnt) {
                    const uint4* o8 = o_base + static_cast<size_t>(m) * o_m_stride_u4;
                    uint4 ov0 = __ldg(o8 + ci * 2);
                    uint4 ov1 = __ldg(o8 + ci * 2 + 1);
                    const __nv_bfloat162* o2a = reinterpret_cast<const __nv_bfloat162*>(&ov0);
                    const __nv_bfloat162* o2b = reinterpret_cast<const __nv_bfloat162*>(&ov1);
                    float blk = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 oa = __bfloat1622float2(o2a[j]);
                        blk = fmaf(oa.x, wf[j].x, blk);
                        blk = fmaf(oa.y, wf[j].y, blk);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 ob = __bfloat1622float2(o2b[j]);
                        blk = fmaf(ob.x, wf[4 + j].x, blk);
                        blk = fmaf(ob.y, wf[4 + j].y, blk);
                    }
                    acc[m] = fmaf(blk, sc, acc[m]);
                }
            }
            wv = wv_next;
            sc_b = sc_next;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (EXACT_M || m < m_cnt) {
            float v = warp_sum(acc[m]);
            if (lane == 0) out[static_cast<size_t>(m_base + m) * (G * R) + gr] = __float2bfloat16(v);
        }
    }
    pdl_trigger_next();
}

}  // namespace

void launch_grouped_wo_a(
    const __nv_bfloat16* o,
    const __nv_bfloat16* wo_a,
    __nv_bfloat16* out,
    int M, int n_local_groups, int o_lora_rank, int group_in_dim,
    cudaStream_t stream) {
    if (M <= 0 || n_local_groups <= 0 || o_lora_rank <= 0 || group_in_dim <= 0) return;
    int total = n_local_groups * o_lora_rank;
    int grid_y = std::min(M, 65535);
    if (o_lora_rank % 4 == 0 && total >= 512) {
        dim3 grid((total + 15) / 16, grid_y);
        grouped_wo_a_bf16_kernel<4><<<grid, 128, 0, stream>>>(
            o, wo_a, out, M, n_local_groups, o_lora_rank, group_in_dim);
        SPARK_KERNEL_CHECK();
    } else {
        dim3 grid((total + 3) / 4, grid_y);
        grouped_wo_a_bf16_kernel<1><<<grid, 128, 0, stream>>>(
            o, wo_a, out, M, n_local_groups, o_lora_rank, group_in_dim);
        SPARK_KERNEL_CHECK();
    }
}

void launch_grouped_wo_a_tensor(
    const __nv_bfloat16* o,
    const MappedTensor& wo_a,
    __nv_bfloat16* out,
    int M, int n_local_groups, int o_lora_rank, int group_in_dim,
    cudaStream_t stream) {
    if (M <= 0 || n_local_groups <= 0 || o_lora_rank <= 0 || group_in_dim <= 0) return;
    if (wo_a.dtype == TensorDType::MXFP8_UE8M0) {
        int total = n_local_groups * o_lora_rank;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(o) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(wo_a.data) & 15u) == 0u);
        if (aligned16 && M >= 1 && M <= 8 && (o_lora_rank % 32 == 0) && (group_in_dim % 32 == 0)) {
            auto run_woa_b = [&](auto m_tag, auto exact_tag) {
                constexpr int MT = decltype(m_tag)::value;
                constexpr bool EX = decltype(exact_tag)::value;
                dim3 grid((total + 7) / 8, (M + MT - 1) / MT);
                launch_pdl(grouped_wo_a_batched_mxfp8_kernel<MT, EX>, grid, dim3(256), 0, stream,
                    o, static_cast<const uint8_t*>(wo_a.data),
                    static_cast<const uint8_t*>(wo_a.scale), out, M, n_local_groups, o_lora_rank, group_in_dim);
            };
            if (M == 1) run_woa_b(std::integral_constant<int, 1>{}, std::true_type{});
            else if (M == 2) run_woa_b(std::integral_constant<int, 2>{}, std::true_type{});
            else if (M == 3) run_woa_b(std::integral_constant<int, 3>{}, std::true_type{});
            else if (M == 4) run_woa_b(std::integral_constant<int, 4>{}, std::true_type{});
            else if (M == 5) run_woa_b(std::integral_constant<int, 5>{}, std::true_type{});
            else if (M == 6) run_woa_b(std::integral_constant<int, 6>{}, std::true_type{});
            else if (M == 7) run_woa_b(std::integral_constant<int, 7>{}, std::true_type{});
            else run_woa_b(std::integral_constant<int, 8>{}, std::true_type{});
        } else if (aligned16 && M > 8 && (o_lora_rank % 64 == 0) && (group_in_dim % 32 == 0)) {
            detail::launch_mxfp8_grouped_wo_a_tc(
                o, static_cast<const uint8_t*>(wo_a.data), static_cast<const uint8_t*>(wo_a.scale),
                out, M, n_local_groups, o_lora_rank, group_in_dim, stream);
        } else if (M > 8 && (o_lora_rank % 32 == 0) && (group_in_dim % 32 == 0)) {
            dim3 grid((total + 31) / 32, std::min((M + 15) / 16, 65535));
            launch_pdl(grouped_wo_a_tc_mxfp8_kernel, grid, dim3(128), 0, stream,
                o, static_cast<const uint8_t*>(wo_a.data),
                static_cast<const uint8_t*>(wo_a.scale), out, M, n_local_groups, o_lora_rank, group_in_dim);
        } else if (o_lora_rank % 32 == 0 && group_in_dim % 32 == 0 && total >= 512) {
            dim3 grid((total + 15) / 16, std::min(M, 65535));
            launch_pdl(grouped_wo_a_mxfp8_kernel<4>, grid, dim3(128), 0, stream,
                o, static_cast<const uint8_t*>(wo_a.data),
                static_cast<const uint8_t*>(wo_a.scale), out, M, n_local_groups, o_lora_rank, group_in_dim);
        } else {
            dim3 grid((total + 3) / 4, std::min(M, 65535));
            launch_pdl(grouped_wo_a_mxfp8_kernel<1>, grid, dim3(128), 0, stream,
                o, static_cast<const uint8_t*>(wo_a.data),
                static_cast<const uint8_t*>(wo_a.scale), out, M, n_local_groups, o_lora_rank, group_in_dim);
        }
    } else {
        launch_grouped_wo_a(o, static_cast<const __nv_bfloat16*>(wo_a.data),
                            out, M, n_local_groups, o_lora_rank, group_in_dim, stream);
    }
}

}  // namespace kernels
}  // namespace spark
