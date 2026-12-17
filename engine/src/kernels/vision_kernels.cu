#include "spark/kernels.cuh"

#include <cmath>
#include <stdexcept>

namespace spark {
namespace kernels {

namespace {

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias_bf16,
    const float* __restrict__ bias_f32,
    int rows,
    int dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    if (idx >= total) return;
    int col = static_cast<int>(idx % static_cast<size_t>(dim));
    float b = bias_f32 ? bias_f32[col] : __bfloat162float(bias_bf16[col]);
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + b);
}

// Precompute 2D RoPE cos/sin tables [n_h * n_w, head_dim / 2] matching official vision.py:
//   rope_dim = head_dim / 2 (first half = h freqs, second half = w freqs)
//   inv_freq[i] = 1 / theta^(2*i / rope_dim) for i in 0 .. rope_dim/2 - 1
__global__ void vision_precompute_2d_rope_kernel(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int n_h,
    int n_w,
    int head_dim,
    float theta) {
    int half_d = head_dim / 2;
    int quarter_d = half_d / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_h * n_w * half_d;
    if (idx >= total) return;

    int d = idx % half_d;
    int patch = idx / half_d;
    int py = patch / n_w;
    int px = patch % n_w;

    int freq_i = (d < quarter_d) ? d : (d - quarter_d);
    float pos = (d < quarter_d) ? static_cast<float>(py) : static_cast<float>(px);
    float inv_freq = 1.0f / powf(theta, (2.0f * static_cast<float>(freq_i)) / static_cast<float>(half_d));
    float angle = pos * inv_freq;
    cos_out[idx] = cosf(angle);
    sin_out[idx] = sinf(angle);
}

// Split qkv [N, 3 * H * D] into q, k, v [N, H, D] and apply split-half 2D RoPE to q and k.
__global__ void vision_qkv_split_2d_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int n_tokens,
    int n_heads,
    int head_dim) {
    int half_d = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tokens * n_heads * half_d;
    if (idx >= total) return;

    int d = idx % half_d;
    int th = idx / half_d;
    int h = th % n_heads;
    int n = th / n_heads;

    int hd_total = n_heads * head_dim;
    const __nv_bfloat16* row = qkv + static_cast<size_t>(n) * 3 * hd_total;
    int off0 = h * head_dim + d;
    int off1 = off0 + half_d;

    float c = cos_tbl[static_cast<size_t>(n) * half_d + d];
    float s = sin_tbl[static_cast<size_t>(n) * half_d + d];

    // Q (split-half rotate_half: [-x2, x1])
    float q1 = __bfloat162float(row[off0]);
    float q2 = __bfloat162float(row[off1]);
    size_t out_base = static_cast<size_t>(n) * hd_total;
    q_out[out_base + off0] = __float2bfloat16(q1 * c - q2 * s);
    q_out[out_base + off1] = __float2bfloat16(q2 * c + q1 * s);

    // K (split-half rotate_half)
    const __nv_bfloat16* k_row = row + hd_total;
    float k1 = __bfloat162float(k_row[off0]);
    float k2 = __bfloat162float(k_row[off1]);
    k_out[out_base + off0] = __float2bfloat16(k1 * c - k2 * s);
    k_out[out_base + off1] = __float2bfloat16(k2 * c + k1 * s);

    // V (direct copy)
    const __nv_bfloat16* v_row = row + 2 * hd_total;
    v_out[out_base + off0] = v_row[off0];
    v_out[out_base + off1] = v_row[off1];
}

// Exact full bidirectional Scaled Dot-Product Attention (online softmax, FP32 accumulation).
// Grid: (n_heads, n_tokens), Block: 64 threads (covers head_dim=64 in 1 register/thread; strided for larger).
__global__ void vision_sdpa_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int n_tokens,
    int n_heads,
    int head_dim,
    float scale) {
    int h = blockIdx.x;
    int qi = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || qi >= n_tokens) return;

    int stride_t = n_heads * head_dim;
    const __nv_bfloat16* q_ptr = q + static_cast<size_t>(qi) * stride_t + h * head_dim;

    // Support head_dim up to 256 (max 4 elements/thread with blockDim=64)
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_elems = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_reg[n_elems++] = __bfloat162float(q_ptr[d]);
    }

    __shared__ float s_warp[2];
    __shared__ float s_dot_bcast;
    int lane = tid & 31;
    int wid = tid >> 5;

    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int ki = 0; ki < n_tokens; ++ki) {
        const __nv_bfloat16* k_ptr = k + static_cast<size_t>(ki) * stride_t + h * head_dim;
        float part = 0.0f;
        int idx_e = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            part = fmaf(q_reg[idx_e++], __bfloat162float(k_ptr[d]), part);
        }
        // 64-thread block reduction
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_down_sync(0xffffffff, part, off);
        }
        if (lane == 0) s_warp[wid] = part;
        __syncthreads();
        if (tid == 0) {
            s_dot_bcast = (s_warp[0] + s_warp[1]) * scale;
        }
        __syncthreads();

        float score = s_dot_bcast;
        float new_m = fmaxf(m_val, score);
        float alpha = (m_val > -1e29f) ? expf(m_val - new_m) : 0.0f;
        float p = expf(score - new_m);
        l_val = l_val * alpha + p;
        m_val = new_m;

        const __nv_bfloat16* v_ptr = v + static_cast<size_t>(ki) * stride_t + h * head_dim;
        idx_e = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            acc[idx_e] = fmaf(p, __bfloat162float(v_ptr[d]), acc[idx_e] * alpha);
            ++idx_e;
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    __nv_bfloat16* o_ptr = out + static_cast<size_t>(qi) * stride_t + h * head_dim;
    int idx_e = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        o_ptr[d] = __float2bfloat16(acc[idx_e++] * inv_l);
    }
}

// Vision SwiGLU: w1_out [N, 2 * inter] -> silu(gate) * up [N, inter] (NO clamping, matching vision.py!)
__global__ void vision_swiglu_chunk_kernel(
    const __nv_bfloat16* __restrict__ w1_out,
    __nv_bfloat16* __restrict__ out,
    int n_tokens,
    int inter_dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(inter_dim);
    if (idx >= total) return;
    size_t row = idx / static_cast<size_t>(inter_dim);
    size_t col = idx % static_cast<size_t>(inter_dim);
    const __nv_bfloat16* src = w1_out + row * static_cast<size_t>(2 * inter_dim);
    float g = __bfloat162float(src[col]);
    float u = __bfloat162float(src[inter_dim + col]);
    float silu_g = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(silu_g * u);
}

// Aligner spatial 3x3 unfold matching vision.py Aligner.forward:
//   x [n_h, n_w, C] -> right/bottom zero-pad to multiples of r -> channel-major unfold [n_llm_h * n_llm_w, C * r * r]
__global__ void vision_aligner_unfold_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int n_h,
    int n_w,
    int dim,
    int r) {
    int n_llm_h = (n_h + r - 1) / r;
    int n_llm_w = (n_w + r - 1) / r;
    int out_cols = dim * r * r;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_llm_h * n_llm_w) * static_cast<size_t>(out_cols);
    if (idx >= total) return;

    int o = static_cast<int>(idx / static_cast<size_t>(out_cols));
    int col = static_cast<int>(idx % static_cast<size_t>(out_cols));
    int lh = o / n_llm_w;
    int lw = o % n_llm_w;

    int rr = r * r;
    int c = col / rr;
    int rem = col % rr;
    int dy = rem / r;
    int dx = rem % r;

    int ih = lh * r + dy;
    int iw = lw * r + dx;
    if (ih < n_h && iw < n_w) {
        out[idx] = x[(static_cast<size_t>(ih) * n_w + iw) * dim + c];
    } else {
        out[idx] = __float2bfloat16(0.0f);
    }
}

// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))) matching PyTorch F.gelu default!
__global__ void gelu_exact_bf16_kernel(__nv_bfloat16* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    x[idx] = __float2bfloat16(g);
}

// Splice encoded image tokens + learned image_start/image_newline/image_end into emb_dev span.
__global__ void splice_image_embeddings_kernel(
    __nv_bfloat16* __restrict__ emb_span,
    const int8_t* __restrict__ types,
    const int32_t* __restrict__ aligner_idx,
    const __nv_bfloat16* __restrict__ aligner_out,
    const __nv_bfloat16* __restrict__ image_start,
    const __nv_bfloat16* __restrict__ image_newline,
    const __nv_bfloat16* __restrict__ image_end,
    int span_len,
    int dim) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(span_len) * static_cast<size_t>(dim);
    if (idx >= total) return;
    int s = static_cast<int>(idx / static_cast<size_t>(dim));
    int d = static_cast<int>(idx % static_cast<size_t>(dim));
    int8_t t = types[s];
    if (t == 0 && image_start) {
        emb_span[idx] = image_start[d];
    } else if (t == 1 && aligner_out) {
        int aidx = aligner_idx[s];
        if (aidx >= 0) emb_span[idx] = aligner_out[static_cast<size_t>(aidx) * dim + d];
    } else if (t == 2 && image_newline) {
        emb_span[idx] = image_newline[d];
    } else if (t == 3 && image_end) {
        emb_span[idx] = image_end[d];
    }
}

}  // namespace

void launch_add_bias_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias_bf16,
    const float* bias_f32,
    int rows,
    int dim,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || (!bias_bf16 && !bias_f32)) return;
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    add_bias_bf16_kernel<<<blocks, threads, 0, stream>>>(x, bias_bf16, bias_f32, rows, dim);
}

void launch_vision_precompute_2d_rope(
    float* cos_out,
    float* sin_out,
    int n_h,
    int n_w,
    int head_dim,
    float theta,
    cudaStream_t stream) {
    if (n_h <= 0 || n_w <= 0 || head_dim <= 0) return;
    int total = n_h * n_w * (head_dim / 2);
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    vision_precompute_2d_rope_kernel<<<blocks, threads, 0, stream>>>(
        cos_out, sin_out, n_h, n_w, head_dim, theta);
}

void launch_vision_qkv_split_2d_rope(
    const __nv_bfloat16* qkv,
    const float* cos_tbl,
    const float* sin_tbl,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int n_tokens,
    int n_heads,
    int head_dim,
    cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0 || head_dim <= 0) return;
    int total = n_tokens * n_heads * (head_dim / 2);
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    vision_qkv_split_2d_rope_kernel<<<blocks, threads, 0, stream>>>(
        qkv, cos_tbl, sin_tbl, q_out, k_out, v_out, n_tokens, n_heads, head_dim);
}

void launch_vision_sdpa(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int n_tokens,
    int n_heads,
    int head_dim,
    float scale,
    cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0 || head_dim <= 0) return;
    if (head_dim > 256) {
        throw std::invalid_argument("launch_vision_sdpa: head_dim > 256 not supported");
    }
    dim3 grid(n_heads, n_tokens);
    vision_sdpa_kernel<<<grid, 64, 0, stream>>>(q, k, v, out, n_tokens, n_heads, head_dim, scale);
}

void launch_vision_swiglu_chunk(
    const __nv_bfloat16* w1_out,
    __nv_bfloat16* out,
    int n_tokens,
    int inter_dim,
    cudaStream_t stream) {
    if (n_tokens <= 0 || inter_dim <= 0) return;
    size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(inter_dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vision_swiglu_chunk_kernel<<<blocks, threads, 0, stream>>>(w1_out, out, n_tokens, inter_dim);
}

void launch_vision_aligner_unfold(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int n_h,
    int n_w,
    int dim,
    int r,
    cudaStream_t stream) {
    if (n_h <= 0 || n_w <= 0 || dim <= 0 || r <= 0) return;
    int n_llm_h = (n_h + r - 1) / r;
    int n_llm_w = (n_w + r - 1) / r;
    size_t total = static_cast<size_t>(n_llm_h * n_llm_w) * static_cast<size_t>(dim * r * r);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    vision_aligner_unfold_kernel<<<blocks, threads, 0, stream>>>(x, out, n_h, n_w, dim, r);
}

void launch_gelu_exact_bf16(__nv_bfloat16* x, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    gelu_exact_bf16_kernel<<<blocks, threads, 0, stream>>>(x, n);
}

void launch_splice_image_embeddings(
    __nv_bfloat16* emb_span,
    const int8_t* types,
    const int32_t* aligner_idx,
    const __nv_bfloat16* aligner_out,
    const __nv_bfloat16* image_start,
    const __nv_bfloat16* image_newline,
    const __nv_bfloat16* image_end,
    int span_len,
    int dim,
    cudaStream_t stream) {
    if (span_len <= 0 || dim <= 0) return;
    size_t total = static_cast<size_t>(span_len) * static_cast<size_t>(dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    splice_image_embeddings_kernel<<<blocks, threads, 0, stream>>>(
        emb_span, types, aligner_idx, aligner_out, image_start, image_newline, image_end, span_len, dim);
}

}  // namespace kernels
}  // namespace spark
