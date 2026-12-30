#include "model_internal.hpp"

#include <algorithm>
#include <cstring>

namespace spark {

namespace detail {

bool prepare_multimodal_radix_keys(const std::vector<int32_t>& prompt_tokens,
                                   const std::vector<ImageInput>* images,
                                   std::vector<int32_t>& out_radix_tokens,
                                   std::vector<RadixImageSpanKey>& out_span_keys) {
    out_radix_tokens.clear();
    out_span_keys.clear();
    if (images == nullptr || images->empty()) return true;
    const int plen = static_cast<int>(prompt_tokens.size());
    out_span_keys.reserve(images->size());
    for (const auto& img : *images) {
        const int n_tok = img.num_llm_tokens();
        if (img.start < 0 || n_tok <= 0 || img.start > plen - n_tok) {
            out_span_keys.clear();
            return false;
        }
        auto [h_lo, h_hi] = hash_image_payload_128(
            img.n_vit_h, img.n_vit_w, img.n_llm_h, img.n_llm_w,
            img.types.data(), img.types.size(),
            img.patches_bf16.data(), img.patches_bf16.size());
        out_span_keys.push_back(RadixImageSpanKey{img.start, n_tok, h_lo, h_hi});
    }
    out_radix_tokens = build_multimodal_radix_keys(prompt_tokens, out_span_keys);
    return true;
}

}  // namespace detail

std::vector<DeepSeekV41Model::CompressorCheckpoint> DeepSeekV41Model::save_compressor_checkpoints() const {
    std::vector<CompressorCheckpoint> out;
    out.reserve(cfg_.kv_source_layer_ids.size());
    for (int l : cfg_.kv_source_layer_ids) {
        if (l < 0 || l >= cfg_.num_hidden_layers) continue;
        CompressorCheckpoint ck;
        ck.comp_len = kv_caches_[l].comp_len;
        if (cfg_.compress_ratio(l) > 2 && !kv_caches_[l].comp_kv_state.empty()) {
            ck.comp_kv_state = kv_caches_[l].comp_kv_state;
            ck.comp_score_state = kv_caches_[l].comp_score_state;
        }
        out.push_back(std::move(ck));
    }
    return out;
}

void DeepSeekV41Model::rollback_compressor_after_verify(const std::vector<CompressorCheckpoint>& saved,
                                                        int verify_start_pos,
                                                        int accepted_tokens) {
    const int new_end_pos = verify_start_pos + accepted_tokens;
    size_t si = 0;
    for (int l : cfg_.kv_source_layer_ids) {
        if (l < 0 || l >= cfg_.num_hidden_layers) continue;
        const int ratio = std::max(1, cfg_.compress_ratio(l));
        kv_caches_[l].comp_len = new_end_pos / ratio;
        if (ratio > 2 && si < saved.size() && !saved[si].comp_kv_state.empty() &&
            (new_end_pos / ratio) == (verify_start_pos / ratio)) {
            const int pre_slots = verify_start_pos % ratio;
            if (pre_slots > 0) {
                const size_t elems = static_cast<size_t>(pre_slots) * cfg_.head_dim;
                std::memcpy(kv_caches_[l].comp_kv_state.data(), saved[si].comp_kv_state.data(), elems * sizeof(float));
                std::memcpy(kv_caches_[l].comp_score_state.data(), saved[si].comp_score_state.data(), elems * sizeof(float));
            }
        }
        ++si;
    }
}

RadixKVSnapshot DeepSeekV41Model::capture_kv_snapshot(int prefix_len,
                                                      const std::vector<uint16_t>* last_main_hidden,
                                                      bool capture_mtp_kv,
                                                      const RadixKVSnapshot* base_snap) {
    RadixKVSnapshot snap;
    snap.prefix_len = prefix_len;
    snap.active_kv_source_layer = active_kv_source_layer_;
    snap.has_mtp_kv = false;
    snap.layers.resize(cfg_.num_hidden_layers);
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    const int win_rows = std::min(prefix_len, win);
    const size_t row_bytes = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);
    const size_t fp4_rb = static_cast<size_t>(cfg_.head_dim / 2);
    const size_t sc_rb = static_cast<size_t>(cfg_.head_dim / 16);
    const size_t idx_rb = detail::index_k_row_bytes(cfg_);

    struct DeferredD2H {
        uint8_t* dst = nullptr;
        const uint8_t* pinned = nullptr;
        size_t bytes = 0;
    };
    std::vector<DeferredD2H> pending_copies;
    auto flush_pending = [&]() {
        if (pending_copies.empty()) return;
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (const auto& pc : pending_copies) std::memcpy(pc.dst, pc.pinned, pc.bytes);
        pending_copies.clear();
        batch_host_off_ = 0;
    };
    auto copy_d2h_fast = [&](uint8_t* dst, const void* src, size_t bytes) {
        if (bytes == 0) return;
        constexpr size_t kMaxPinChunk = 1024ULL * 1024ULL;
        if (bytes <= kMaxPinChunk) {
            if (batch_host_ring_ && batch_host_off_ + ((bytes + 63ULL) & ~63ULL) > batch_host_cap_) {
                flush_pending();
            }
            uint8_t* pin = alloc_batch_host_staging(bytes);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(pin, src, bytes, cudaMemcpyDeviceToHost, stream_));
            pending_copies.push_back(DeferredD2H{dst, pin, bytes});
        } else {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_));
        }
    };

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& kc = kv_caches_[l];
        auto& dst = snap.layers[l];
        dst.window_rows = win_rows;
        dst.window_kv_bytes.resize(static_cast<size_t>(win_rows) * row_bytes);
        if (win_rows > 0) {
            const int h_start = (prefix_len - win_rows) % win_cap;
            const int first_chunk = std::min(win_rows, win_cap - h_start);
            copy_d2h_fast(dst.window_kv_bytes.data(),
                          kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                          static_cast<size_t>(first_chunk) * row_bytes);
            const int rem = win_rows - first_chunk;
            if (rem > 0) {
                copy_d2h_fast(dst.window_kv_bytes.data() + static_cast<size_t>(first_chunk) * row_bytes,
                              kc.window_kv.data(), static_cast<size_t>(rem) * row_bytes);
            }
        }
        const int ratio = std::max(1, cfg_.compress_ratio(l));
        const int snap_comp = std::min(kc.comp_len, prefix_len / ratio);
        if (cfg_.is_kv_source(l) && snap_comp > 0) {
            dst.comp_len = snap_comp;
            const int blk_rows = CompKVBlock::kBlockRows;
            const int n_blks = (snap_comp + blk_rows - 1) / blk_rows;
            dst.comp_blocks.resize(static_cast<size_t>(n_blks));
            const auto* base_blks = (base_snap && l < static_cast<int>(base_snap->layers.size()))
                                        ? &base_snap->layers[static_cast<size_t>(l)].comp_blocks
                                        : nullptr;
            for (int b = 0; b < n_blks; ++b) {
                const int r0 = b * blk_rows;
                const int nr = std::min(blk_rows, snap_comp - r0);
                if (base_blks && b < static_cast<int>(base_blks->size()) && (*base_blks)[b] &&
                    nr == blk_rows && (*base_blks)[b]->n_rows == blk_rows &&
                    (*base_blks)[b]->index_k.size() == static_cast<size_t>(nr) * idx_rb) {
                    dst.comp_blocks[static_cast<size_t>(b)] = (*base_blks)[b];
                    continue;
                }
                auto blk = std::make_shared<CompKVBlock>();
                blk->n_rows = nr;
                blk->comp_kv_fp4.resize(static_cast<size_t>(nr) * fp4_rb);
                blk->comp_kv_scale.resize(static_cast<size_t>(nr) * sc_rb);
                blk->index_k.resize(static_cast<size_t>(nr) * idx_rb);
                copy_d2h_fast(blk->comp_kv_fp4.data(), kc.comp_kv_fp4.as<uint8_t>() + r0 * fp4_rb, blk->comp_kv_fp4.size());
                copy_d2h_fast(blk->comp_kv_scale.data(), kc.comp_kv_scale.as<uint8_t>() + r0 * sc_rb, blk->comp_kv_scale.size());
                copy_d2h_fast(blk->index_k.data(), kc.index_k.as<uint8_t>() + r0 * idx_rb, blk->index_k.size());
                dst.comp_blocks[static_cast<size_t>(b)] = std::move(blk);
            }
        }
    }
    if (capture_mtp_kv && has_dspark_ && !mtp_window_kv_.empty()) {
        snap.has_mtp_kv = true;
        snap.mtp_window_kv_bytes.resize(mtp_window_kv_.size());
        for (size_t m = 0; m < mtp_window_kv_.size(); ++m) {
            snap.mtp_window_kv_bytes[m].resize(static_cast<size_t>(win_rows) * row_bytes);
            if (win_rows > 0) {
                copy_d2h_fast(snap.mtp_window_kv_bytes[m].data(), mtp_window_kv_[m].data(),
                              snap.mtp_window_kv_bytes[m].size());
            }
        }
    }
    flush_pending();
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (last_main_hidden) snap.last_main_hidden_bf16 = *last_main_hidden;
    return snap;
}

void DeepSeekV41Model::restore_kv_snapshot(const RadixKVSnapshot& snap,
                                           const std::vector<int32_t>& prefix_tokens,
                                           const std::vector<ImageInput>* images) {
    token_history_.assign(prefix_tokens.begin(), prefix_tokens.begin() + snap.prefix_len);
    image_mask_history_.clear();
    if (images != nullptr && !images->empty()) {
        bool any_overlap = false;
        for (const auto& img : *images) {
            if (img.start < snap.prefix_len && img.start + img.num_llm_tokens() > 0) {
                any_overlap = true;
                break;
            }
        }
        if (any_overlap) {
            image_mask_history_.assign(static_cast<size_t>(snap.prefix_len), 0);
            for (const auto& img : *images) {
                const int s = std::max(0, img.start);
                const int e = std::min(snap.prefix_len, img.start + img.num_llm_tokens());
                for (int p = s; p < e; ++p) image_mask_history_[static_cast<size_t>(p)] = 1;
            }
        }
    }
    active_kv_source_layer_ = snap.active_kv_source_layer;
    shared_topk_seqlen_ = 0;
    shared_topk_sw_k_ = 0;
    shared_topk_comp_k_ = 0;
    shared_topk_sw_len_ = 0;
    shared_cand_seqlen_ = 0;
    shared_candidates_width_ = 0;
    shared_candidates_row_bytes_ = 0;

    auto copy_h2d_fast = [&](void* dst, const void* src, size_t bytes) {
        if (bytes == 0) return;
        if (bytes <= (1024ULL * 1024ULL)) {
            uint8_t* pin = alloc_batch_host_staging(bytes);
            std::memcpy(pin, src, bytes);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, pin, bytes, cudaMemcpyHostToDevice, stream_));
        } else {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
        }
    };

    const int win_cap = window_ring_cap();
    const size_t row_bytes = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& kc = kv_caches_[l];
        const auto& src = snap.layers[l];
        if (!src.window_kv_bytes.empty() && src.window_rows > 0) {
            const int win_rows = src.window_rows;
            const int h_start = (snap.prefix_len - win_rows) % win_cap;
            const int first_chunk = std::min(win_rows, win_cap - h_start);
            copy_h2d_fast(kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                          src.window_kv_bytes.data(), static_cast<size_t>(first_chunk) * row_bytes);
            const int rem = win_rows - first_chunk;
            if (rem > 0) {
                copy_h2d_fast(kc.window_kv.data(),
                              src.window_kv_bytes.data() + static_cast<size_t>(first_chunk) * row_bytes,
                              static_cast<size_t>(rem) * row_bytes);
            }
        }
        kc.comp_len = src.comp_len;
        std::fill(kc.comp_kv_state.begin(), kc.comp_kv_state.end(), 0.0f);
        std::fill(kc.comp_score_state.begin(), kc.comp_score_state.end(), -1e30f);
        if (kc.comp_kv_ring_dev.bytes() > 0) {
            kc.comp_kv_ring_dev.zero(stream_);
            kc.comp_score_ring_dev.zero(stream_);
        }
        if (cfg_.is_kv_source(l) && src.comp_len > 0) {
            const bool has_idx = !src.index_k.empty() || (!src.comp_blocks.empty() && src.comp_blocks[0] && !src.comp_blocks[0]->index_k.empty());
            if (detail::ensure_comp_kv_capacity(kc, cfg_, cfg_.compress_ratio(l), rope_len_,
                                                has_idx, 0, src.comp_len, stream_, "restore_kv_snapshot")) {
                invalidate_decode_graphs();
            }
            if (!src.comp_blocks.empty()) {
                size_t fp4_off = 0, sc_off = 0, idx_off = 0;
                for (const auto& blk : src.comp_blocks) {
                    if (!blk || blk->n_rows <= 0) continue;
                    copy_h2d_fast(kc.comp_kv_fp4.as<uint8_t>() + fp4_off, blk->comp_kv_fp4.data(), blk->comp_kv_fp4.size());
                    copy_h2d_fast(kc.comp_kv_scale.as<uint8_t>() + sc_off, blk->comp_kv_scale.data(), blk->comp_kv_scale.size());
                    if (!blk->index_k.empty()) {
                        copy_h2d_fast(kc.index_k.as<uint8_t>() + idx_off, blk->index_k.data(), blk->index_k.size());
                    }
                    fp4_off += blk->comp_kv_fp4.size();
                    sc_off += blk->comp_kv_scale.size();
                    idx_off += blk->index_k.size();
                }
            } else {
                copy_h2d_fast(kc.comp_kv_fp4.data(), src.comp_kv_fp4.data(), src.comp_kv_fp4.size());
                copy_h2d_fast(kc.comp_kv_scale.data(), src.comp_kv_scale.data(), src.comp_kv_scale.size());
                copy_h2d_fast(kc.index_k.data(), src.index_k.data(), src.index_k.size());
            }
        }
    }
    if (has_dspark_ && snap.has_mtp_kv && snap.mtp_window_kv_bytes.size() == mtp_window_kv_.size()) {
        for (size_t m = 0; m < mtp_window_kv_.size(); ++m) {
            if (!snap.mtp_window_kv_bytes[m].empty()) {
                copy_h2d_fast(mtp_window_kv_[m].data(), snap.mtp_window_kv_bytes[m].data(),
                              snap.mtp_window_kv_bytes[m].size());
            }
        }
    } else if (has_dspark_) {
        for (auto& mkv : mtp_window_kv_) mkv.zero(stream_);
    }
}

}  // namespace spark
