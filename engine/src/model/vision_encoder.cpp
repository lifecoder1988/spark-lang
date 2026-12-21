#include "spark/vision.hpp"
#include "spark/kernels.cuh"

#include <cmath>
#include <stdexcept>
#include <string>

namespace spark {

namespace {

constexpr float kVisionNormEps = 1e-6f;

}  // namespace

VisionEncoder::VisionEncoder(const WeightStore& weights, const ModelConfig& cfg)
    : weights_(weights), cfg_(cfg) {
    if (!weights_.has("vision.patch_embed.proj.weight") || !weights_.has("aligner.w2.weight")) {
        available_ = false;
        return;
    }
    int detected = 0;
    while (weights_.has("vision.blocks." + std::to_string(detected) + ".norm1.weight")) {
        ++detected;
    }
    n_layers_ = (cfg_.vision_n_layers > 0 && detected >= cfg_.vision_n_layers)
                    ? cfg_.vision_n_layers
                    : detected;
    available_ = (n_layers_ > 0);
}

void VisionEncoder::apply_norm(const __nv_bfloat16* in,
                               const std::string& wname,
                               __nv_bfloat16* dst,
                               int rows,
                               int dim,
                               cudaStream_t stream) const {
    const auto& nw = weights_.get(wname);
    kernels::launch_rmsnorm(
        in,
        nw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(nw.data) : nullptr,
        nw.dtype == TensorDType::FP32 ? static_cast<const float*>(nw.data) : nullptr,
        dst, rows, dim, kVisionNormEps, stream);
}

void VisionEncoder::apply_bias(__nv_bfloat16* buf,
                               const std::string& bname,
                               int rows,
                               int dim,
                               cudaStream_t stream) const {
    const auto* bw = weights_.find(bname);
    if (!bw) return;
    kernels::launch_add_bias_bf16(
        buf,
        bw->dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(bw->data) : nullptr,
        bw->dtype == TensorDType::FP32 ? static_cast<const float*>(bw->data) : nullptr,
        rows, dim, stream);
}

void VisionEncoder::run_vit_block(int layer_idx,
                                  int n_patches,
                                  __nv_bfloat16* x,
                                  __nv_bfloat16* x_norm,
                                  __nv_bfloat16* sub_o,
                                  const float* cos_2d,
                                  const float* sin_2d,
                                  ScratchArena& scratch,
                                  size_t layer_mark,
                                  cudaStream_t stream) const {
    const int Vdim = cfg_.vision_dim;
    const int n_heads = cfg_.vision_n_heads;
    const int head_dim = Vdim / n_heads;
    const int inter = cfg_.vision_inter_dim;
    const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::string pfx = "vision.blocks." + std::to_string(layer_idx) + ".";

    {
        apply_norm(x, pfx + "norm1.weight", x_norm, n_patches, Vdim, stream);
        auto* qkv    = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_patches) * 3 * Vdim);
        auto* q      = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_patches) * Vdim);
        auto* k      = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_patches) * Vdim);
        auto* v      = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_patches) * Vdim);
        auto* attn_o = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_patches) * Vdim);
        kernels::launch_linear(x_norm, weights_.get(pfx + "attn.wqkv.weight"), qkv, n_patches, 3 * Vdim, Vdim, false, stream);
        apply_bias(qkv, pfx + "attn.wqkv.bias", n_patches, 3 * Vdim, stream);
        kernels::launch_vision_qkv_split_2d_rope(qkv, cos_2d, sin_2d, q, k, v, n_patches, n_heads, head_dim, stream);
        kernels::launch_vision_sdpa(q, k, v, attn_o, n_patches, n_heads, head_dim, sdpa_scale, stream);
        kernels::launch_linear(attn_o, weights_.get(pfx + "attn.wo.weight"), sub_o, n_patches, Vdim, Vdim, false, stream);
        apply_bias(sub_o, pfx + "attn.wo.bias", n_patches, Vdim, stream);
        kernels::launch_add_bf16_inplace(x, sub_o, static_cast<size_t>(n_patches) * Vdim, stream);
        scratch.restore(layer_mark);
    }

    {
        apply_norm(x, pfx + "norm2.weight", x_norm, n_patches, Vdim, stream);
        auto* mlp_gu = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_patches) * 2 * inter);
        auto* mlp_a  = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_patches) * inter);
        kernels::launch_linear(x_norm, weights_.get(pfx + "mlp.w1.weight"), mlp_gu, n_patches, 2 * inter, Vdim, false, stream);
        kernels::launch_vision_swiglu_chunk(mlp_gu, mlp_a, n_patches, inter, stream);
        kernels::launch_linear(mlp_a, weights_.get(pfx + "mlp.w2.weight"), sub_o, n_patches, Vdim, inter, false, stream);
        kernels::launch_add_bf16_inplace(x, sub_o, static_cast<size_t>(n_patches) * Vdim, stream);
        scratch.restore(layer_mark);
    }
}

void VisionEncoder::encode(const ImageInput& img,
                           __nv_bfloat16* out_aligner_dev,
                           ScratchArena& scratch,
                           cudaStream_t stream) const {
    if (!available_) {
        throw std::runtime_error("VisionEncoder::encode called without vision weights loaded in .spkw");
    }
    const int n_h = img.n_vit_h;
    const int n_w = img.n_vit_w;
    const int N = n_h * n_w;
    const int Vdim = cfg_.vision_dim;
    const int n_heads = cfg_.vision_n_heads;
    const int p = cfg_.vision_patch_size;
    const int r = cfg_.vision_downsample_ratio;
    const int patch_dim = 3 * p * p;
    const int n_llm = img.n_llm_h * img.n_llm_w;
    const int llm_dim = cfg_.hidden_size;

    if (n_h <= 0 || n_w <= 0 || r <= 0 || n_heads <= 0 || (Vdim % n_heads) != 0 ||
        img.n_llm_h != (n_h + r - 1) / r || img.n_llm_w != (n_w + r - 1) / r ||
        N <= 0 || img.patches_bf16.size() != static_cast<size_t>(N) * patch_dim) {
        throw std::invalid_argument("VisionEncoder::encode: malformed patch/aligner dimensions");
    }
    const int head_dim = Vdim / n_heads;
    const size_t base_mark = scratch.mark();

    // 1. Patch embedding: [N, 3*p*p] -> [N, Vdim]
    auto* x = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
    {
        const size_t patch_mark = scratch.mark();
        auto* patches_dev = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * patch_dim);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(patches_dev, img.patches_bf16.data(),
                                         img.patches_bf16.size() * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice, stream));
        kernels::launch_linear(patches_dev, weights_.get("vision.patch_embed.proj.weight"), x, N, Vdim, patch_dim, false, stream);
        apply_bias(x, "vision.patch_embed.proj.bias", N, Vdim, stream);
        scratch.restore(patch_mark);
    }

    // 2. 2D RoPE + ViT blocks + final ViT RMSNorm
    auto* x_norm = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
    {
        const size_t vit_mark = scratch.mark();
        auto* cos_2d = scratch.alloc<float>(static_cast<size_t>(N) * (head_dim / 2));
        auto* sin_2d = scratch.alloc<float>(static_cast<size_t>(N) * (head_dim / 2));
        kernels::launch_vision_precompute_2d_rope(cos_2d, sin_2d, n_h, n_w, head_dim, cfg_.vision_rope_theta, stream);

        auto* sub_o = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(N) * Vdim);
        const size_t layer_mark = scratch.mark();
        for (int l = 0; l < n_layers_; ++l) {
            run_vit_block(l, N, x, x_norm, sub_o, cos_2d, sin_2d, scratch, layer_mark, stream);
        }
        apply_norm(x, "vision.norm.weight", x_norm, N, Vdim, stream);
        scratch.restore(vit_mark);
    }

    // 3. 3x3 Aligner: unfold -> w1 + bias -> exact GELU -> w2 + bias -> [n_llm, llm_dim]
    const int unfold_dim = Vdim * r * r;
    auto* unfolded = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_llm) * unfold_dim);
    auto* al_mid   = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(n_llm) * llm_dim);
    kernels::launch_vision_aligner_unfold(x_norm, unfolded, n_h, n_w, Vdim, r, stream);
    kernels::launch_linear(unfolded, weights_.get("aligner.w1.weight"), al_mid, n_llm, llm_dim, unfold_dim, false, stream);
    apply_bias(al_mid, "aligner.w1.bias", n_llm, llm_dim, stream);
    kernels::launch_gelu_exact_bf16(al_mid, static_cast<size_t>(n_llm) * llm_dim, stream);
    kernels::launch_linear(al_mid, weights_.get("aligner.w2.weight"), out_aligner_dev, n_llm, llm_dim, llm_dim, false, stream);
    apply_bias(out_aligner_dev, "aligner.w2.bias", n_llm, llm_dim, stream);

    scratch.restore(base_mark);
}

}  // namespace spark
