#include "moe_internal.cuh"

namespace spark {
namespace kernels {
using namespace detail;

namespace {
__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Parallel 128-thread per-token MoE router gate (sqrtsoftplus + bias + warp topk):
// Grid = n_tokens, Block = 128 -> ~2 us/layer (26x faster than single-thread 50 us/layer!)
__global__ void moe_gate_parallel_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const uint8_t* __restrict__ image_mask,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_indices,
    int n_experts,
    int topk,
    bool norm_topk_prob,
    float route_scale,
    float expert_topp) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* logits = router_logits + static_cast<size_t>(t) * n_experts;
    const float* eff_bias = (image_mask && bias_vl && image_mask[t] != 0) ? bias_vl : bias;

    __shared__ float s_sc[512];
    __shared__ float s_sel[512];
    __shared__ float s_wval[4];
    __shared__ int32_t s_widx[4];
    __shared__ float s_raw_out[16];
    __shared__ int32_t s_idx_out[16];

    for (int e = tid; e < n_experts; e += blockDim.x) {
        float sc = sqrtf(softplus_f32(logits[e]));
        s_sc[e] = sc;
        s_sel[e] = sc + (eff_bias ? eff_bias[e] : 0.0f);
    }
    __syncthreads();

    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int32_t bi = INT_MAX;
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float v = s_sel[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_down_sync(0xffffffff, bv, off);
            int32_t pi = __shfl_down_sync(0xffffffff, bi, off);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        if (lane == 0) { s_wval[wid] = bv; s_widx[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 4) ? s_wval[lane] : -INFINITY;
            bi = (lane < 4) ? s_widx[lane] : INT_MAX;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                float pv = __shfl_down_sync(0xffffffff, bv, off);
                int32_t pi = __shfl_down_sync(0xffffffff, bi, off);
                if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
            }
            if (lane == 0) {
                int32_t picked = (bi >= 0 && bi < n_experts) ? bi : 0;
                s_idx_out[k] = picked;
                s_raw_out[k] = s_sc[picked];
                s_sel[picked] = -INFINITY;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += s_raw_out[k];
        // Optional lossy top-p expert pruning (disabled when expert_topp >= 1.0f or <= 0.0f).
        // Keeps the highest-weight subset of the selected top-k reaching cumulative weight >= expert_topp.
        if (expert_topp > 0.0f && expert_topp < 1.0f && topk > 1 && wsum > 0.0f) {
            int ord[16];
            for (int k = 0; k < topk; ++k) ord[k] = k;
            for (int a = 0; a < topk; ++a) {
                for (int b = a + 1; b < topk; ++b) {
                    if (s_raw_out[ord[b]] > s_raw_out[ord[a]]) {
                        int tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp;
                    }
                }
            }
            float target = expert_topp * wsum;
            float cum = 0.0f;
            float kept_sum = 0.0f;
            bool keep[16];
            for (int k = 0; k < topk; ++k) keep[k] = false;
            for (int a = 0; a < topk; ++a) {
                int k = ord[a];
                keep[k] = true;
                cum += s_raw_out[k];
                kept_sum += s_raw_out[k];
                if (cum >= target) break;
            }
            float inv = norm_topk_prob ? (1.0f / (kept_sum + 1e-20f)) : 1.0f;
            for (int k = 0; k < topk; ++k) {
                if (keep[k]) {
                    topk_indices[t * topk + k] = s_idx_out[k];
                    topk_weights[t * topk + k] = s_raw_out[k] * inv * route_scale;
                } else {
                    topk_indices[t * topk + k] = -1;
                    topk_weights[t * topk + k] = 0.0f;
                }
            }
        } else {
            float inv = (norm_topk_prob && topk > 1) ? (1.0f / (wsum + 1e-20f)) : 1.0f;
            for (int k = 0; k < topk; ++k) {
                topk_indices[t * topk + k] = s_idx_out[k];
                topk_weights[t * topk + k] = s_raw_out[k] * inv * route_scale;
            }
        }
    }
}

__global__ void moe_gate_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const uint8_t* __restrict__ image_mask,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_indices,
    int n_tokens,
    int n_experts,
    int topk,
    bool norm_topk_prob,
    float route_scale,
    float expert_topp) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;

    const float* logits = router_logits + static_cast<size_t>(t) * n_experts;
    const float* eff_bias = (image_mask && bias_vl && image_mask[t] != 0) ? bias_vl : bias;
    float best_sel[16];
    float best_raw[16];
    int32_t best_idx[16];
    for (int k = 0; k < topk; ++k) {
        best_sel[k] = -INFINITY;
        best_raw[k] = 0.0f;
        best_idx[k] = 0;
    }

    for (int e = 0; e < n_experts; ++e) {
        float sc = sqrtf(softplus_f32(logits[e]));
        float sel = sc + (eff_bias ? eff_bias[e] : 0.0f);
        if (sel > best_sel[topk - 1]) {
            int pos = topk - 1;
            while (pos > 0 && sel > best_sel[pos - 1]) {
                best_sel[pos] = best_sel[pos - 1];
                best_raw[pos] = best_raw[pos - 1];
                best_idx[pos] = best_idx[pos - 1];
                --pos;
            }
            best_sel[pos] = sel;
            best_raw[pos] = sc;
            best_idx[pos] = e;
        }
    }

    float wsum = 0.0f;
    for (int k = 0; k < topk; ++k) wsum += best_raw[k];
    if (expert_topp > 0.0f && expert_topp < 1.0f && topk > 1 && wsum > 0.0f) {
        int ord[16];
        for (int k = 0; k < topk; ++k) ord[k] = k;
        for (int a = 0; a < topk; ++a) {
            for (int b = a + 1; b < topk; ++b) {
                if (best_raw[ord[b]] > best_raw[ord[a]]) {
                    int tmp = ord[a]; ord[a] = ord[b]; ord[b] = tmp;
                }
            }
        }
        float target = expert_topp * wsum;
        float cum = 0.0f;
        float kept_sum = 0.0f;
        bool keep[16];
        for (int k = 0; k < topk; ++k) keep[k] = false;
        for (int a = 0; a < topk; ++a) {
            int k = ord[a];
            keep[k] = true;
            cum += best_raw[k];
            kept_sum += best_raw[k];
            if (cum >= target) break;
        }
        float inv = norm_topk_prob ? (1.0f / (kept_sum + 1e-20f)) : 1.0f;
        for (int k = 0; k < topk; ++k) {
            if (keep[k]) {
                topk_indices[static_cast<size_t>(t) * topk + k] = best_idx[k];
                topk_weights[static_cast<size_t>(t) * topk + k] = best_raw[k] * inv * route_scale;
            } else {
                topk_indices[static_cast<size_t>(t) * topk + k] = -1;
                topk_weights[static_cast<size_t>(t) * topk + k] = 0.0f;
            }
        }
    } else {
        float inv = (norm_topk_prob && topk > 1) ? (1.0f / (wsum + 1e-20f)) : 1.0f;
        for (int k = 0; k < topk; ++k) {
            topk_indices[static_cast<size_t>(t) * topk + k] = best_idx[k];
            topk_weights[static_cast<size_t>(t) * topk + k] = best_raw[k] * inv * route_scale;
        }
    }
}

__global__ void swiglu_clamped_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ token_scale,
    __nv_bfloat16* __restrict__ out,
    int M,
    int inter_dim,
    float limit) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(inter_dim);
    if (tid >= total) return;

    size_t row = tid / static_cast<size_t>(inter_dim);
    float g = __bfloat162float(gate[tid]);
    float u = __bfloat162float(up[tid]);
    if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
    }
    float silu_g = g / (1.0f + expf(-g));
    float y = silu_g * u;
    if (token_scale) y *= token_scale[row];
    out[tid] = __float2bfloat16(y);
}

__global__ void add_f32_to_bf16_kernel(__nv_bfloat16* dst, const float* src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + src[i]);
}

__global__ void bf16_to_f32_add_kernel(float* dst, const __nv_bfloat16* src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += __bfloat162float(src[i]);
}

}  // namespace

namespace detail {
MoeGroupScratch& moe_group_scratch() {
    static MoeGroupScratch instance;
    return instance;
}
}  // namespace detail

void launch_moe_gate(
    const float* router_logits,
    const float* bias,
    float* topk_weights,
    int32_t* topk_indices,
    int n_tokens,
    int n_experts,
    int topk,
    bool norm_topk_prob,
    float route_scale,
    cudaStream_t stream,
    float expert_topp,
    const float* bias_vl,
    const uint8_t* image_mask) {
    if (n_tokens <= 0) return;
    if (topk <= 0 || topk > 16) {
        throw std::invalid_argument("launch_moe_gate: topk must be in [1, 16]");
    }
    if (n_experts <= 512) {
        moe_gate_parallel_kernel<<<n_tokens, 128, 0, stream>>>(
            router_logits, bias, bias_vl, image_mask, topk_weights, topk_indices,
            n_experts, topk, norm_topk_prob, route_scale, expert_topp);
        return;
    }
    int threads = 64;
    int blocks = (n_tokens + threads - 1) / threads;
    moe_gate_kernel<<<blocks, threads, 0, stream>>>(
        router_logits, bias, bias_vl, image_mask, topk_weights, topk_indices,
        n_tokens, n_experts, topk, norm_topk_prob, route_scale, expert_topp);
}

void launch_swiglu_clamped(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const float* token_scale,
    __nv_bfloat16* out,
    int M,
    int inter_dim,
    float swiglu_limit,
    cudaStream_t stream) {
    if (M <= 0 || inter_dim <= 0) return;
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(inter_dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    swiglu_clamped_kernel<<<blocks, threads, 0, stream>>>(
        gate, up, token_scale, out, M, inter_dim, swiglu_limit);
}

void launch_add_f32_to_bf16(__nv_bfloat16* dst, const float* src, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    add_f32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
}

void launch_bf16_to_f32_add(float* dst, const __nv_bfloat16* src, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    bf16_to_f32_add_kernel<<<blocks, threads, 0, stream>>>(dst, src, n);
}

}  // namespace kernels
}  // namespace spark
