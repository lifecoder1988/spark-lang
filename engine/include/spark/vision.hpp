#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "spark/config.hpp"
#include "spark/memory.hpp"
#include "spark/spkw_format.hpp"

namespace spark {

constexpr int8_t kTokenTypeText         = -1;
constexpr int8_t kTokenTypeImageStart   = 0;
constexpr int8_t kTokenTypeImage        = 1;
constexpr int8_t kTokenTypeImageNewline = 2;
constexpr int8_t kTokenTypeImageEnd     = 3;

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // [height * width * 3], RGB order
};

struct ImageInput {
    int start = 0;          // Start token index in expanded prompt_tokens
    int n_vit_h = 0;        // ViT patch grid height
    int n_vit_w = 0;        // ViT patch grid width
    int n_llm_h = 0;        // Post-aligner grid height = ceil(n_vit_h / r)
    int n_llm_w = 0;        // Post-aligner grid width  = ceil(n_vit_w / r)
    std::vector<int8_t> types;          // Length = n_llm_h * (n_llm_w + 1) + 2
    std::vector<uint16_t> patches_bf16; // [n_vit_h * n_vit_w * 3 * patch * patch] BF16

    int num_llm_tokens() const { return static_cast<int>(types.size()); }
    int num_vit_patches() const { return n_vit_h * n_vit_w; }
    int num_aligner_tokens() const { return n_llm_h * n_llm_w; }
};

// Decode standard Base64 string (ignores ASCII whitespace).
bool decode_base64(std::string_view b64, std::vector<uint8_t>& out);

// Decode PNG (with zlib), baseline JPEG, BMP (24/32-bit), or PPM (P6/P3) image bytes to RGB.
bool decode_image_bytes(const uint8_t* data, size_t len, RgbImage& out, std::string* err = nullptr);

// Decode an OpenAI image_url ("data:image/...;base64,..." or base64 payload) to RGB.
bool decode_image_url(std::string_view url, RgbImage& out, std::string* err = nullptr);

// Official DeepSeek-V4.1-Flash-1214 image grid planner (matching image_processor.py).
void plan_image_grid(int orig_w,
                     int orig_h,
                     const ModelConfig& cfg,
                     int& out_best_w,
                     int& out_best_h,
                     int& out_n_vit_h,
                     int& out_n_vit_w,
                     int& out_n_llm_h,
                     int& out_n_llm_w);

// Preprocess an RGB image into exact BF16 patches & token_types for the 32-layer ViT + Aligner.
bool preprocess_image(const RgbImage& img,
                      const ModelConfig& cfg,
                      ImageInput& out,
                      std::string* err = nullptr);

// Serialize / deserialize ImageInput vectors for multi-rank collective control broadcast.
void serialize_images(const std::vector<ImageInput>& images, std::vector<uint8_t>& out_bytes);
bool deserialize_images(const uint8_t* data, size_t len, std::vector<ImageInput>& out_images);

// 32-layer DeepSeek-V4.1 ViT + 3x3 Aligner GPU encoder.
class VisionEncoder {
public:
    VisionEncoder(const WeightStore& weights, const ModelConfig& cfg);

    bool is_available() const { return available_; }
    int num_layers() const { return n_layers_; }

    // Encode a single preprocessed image into `out_aligner_dev` [n_llm_h * n_llm_w, hidden_size] BF16.
    void encode(const ImageInput& img,
                __nv_bfloat16* out_aligner_dev,
                ScratchArena& scratch,
                cudaStream_t stream) const;

private:
    void apply_norm(const __nv_bfloat16* in,
                    const std::string& wname,
                    __nv_bfloat16* dst,
                    int rows,
                    int dim,
                    cudaStream_t stream) const;
    void apply_bias(__nv_bfloat16* buf,
                    const std::string& bname,
                    int rows,
                    int dim,
                    cudaStream_t stream) const;
    void run_vit_block(int layer_idx,
                       int n_patches,
                       __nv_bfloat16* x,
                       __nv_bfloat16* x_norm,
                       __nv_bfloat16* sub_o,
                       const float* cos_2d,
                       const float* sin_2d,
                       ScratchArena& scratch,
                       size_t layer_mark,
                       cudaStream_t stream) const;

    const WeightStore& weights_;
    ModelConfig cfg_;
    int n_layers_ = 0;
    bool available_ = false;
};

}  // namespace spark
