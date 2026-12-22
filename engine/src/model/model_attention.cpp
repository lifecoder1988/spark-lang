#include "model_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spark {

namespace {

void check_comp_kv_capacity(const LayerKVCache& kc, const ModelConfig& cfg, bool has_idx_wk,
                            int base_g, int new_groups, const char* caller) {
    const size_t fp4_row_b = static_cast<size_t>(cfg.head_dim / 2);
    const size_t sc_row_b = static_cast<size_t>(cfg.head_dim / 16);
    const size_t idx_row_b = static_cast<size_t>(cfg.index_head_dim) * sizeof(__nv_bfloat16);
    size_t comp_slots = (fp4_row_b > 0 && sc_row_b > 0)
                            ? std::min(kc.comp_kv_fp4.bytes() / fp4_row_b, kc.comp_kv_scale.bytes() / sc_row_b)
                            : 0;
    if (has_idx_wk && idx_row_b > 0) comp_slots = std::min(comp_slots, kc.index_k.bytes() / idx_row_b);
    if (base_g < 0 || static_cast<size_t>(base_g + new_groups) > comp_slots) {
        throw std::out_of_range(std::string("CSA2 compressed KV cache capacity exceeded in ") + caller);
    }
}

void update_cand_mask_and_merge_mode(const ModelConfig& cfg, int layer_id, int seqlen, int start_pos,
                                     int ratio, int comp_len, int comp_topk, const float* idx_sc,
                                     GpuBuffer& cand_mask_buf, int& cand_width, int& cand_seqlen,
                                     int& topk_seqlen, int& topk_comp_k, const uint8_t*& out_cand_mask,
                                     int& out_merge_mode, cudaStream_t stream) {
    const bool is_cand_src = (layer_id == cfg.candidate_source_layer_id);
    bool uses_cand = (cfg.candidate_source_layer_id >= 0 && layer_id > cfg.candidate_source_layer_id &&
                      cand_width == comp_len && cand_seqlen == seqlen);
    if (is_cand_src && cfg.candidate_block_size > 0 && cfg.candidate_topk_blocks > 0) {
        const size_t need_cm = static_cast<size_t>(seqlen) * comp_len;
        if (cand_mask_buf.bytes() < need_cm) cand_mask_buf.allocate(need_cm);
        kernels::launch_csa2_gpu_cand_blocks(idx_sc, cand_mask_buf.as<uint8_t>(), seqlen, comp_len,
                                             start_pos, ratio, cfg.candidate_block_size,
                                             cfg.candidate_topk_blocks, stream);
        cand_width = comp_len;
        cand_seqlen = seqlen;
        uses_cand = true;
    }
    out_cand_mask = uses_cand ? cand_mask_buf.as<uint8_t>() : nullptr;
    out_merge_mode = 0;
    topk_seqlen = seqlen;
    topk_comp_k = comp_topk;
}

void project_indexer_qw(const ModelConfig& cfg, const MappedTensor& idx_wqb, const MappedTensor& idx_wp,
                        const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
                        const float* cos_tbl, const float* sin_tbl, const int32_t* pos_dev,
                        __nv_bfloat16* idx_q, __nv_bfloat16* idx_w, int rows, int n_idx_local_h,
                        int rope_len, cudaStream_t stream) {
    kernels::launch_linear(qr_norm, idx_wqb, idx_q, rows, n_idx_local_h * cfg.index_head_dim, cfg.q_lora_rank, false, stream);
    kernels::launch_apply_rope_tail(idx_q, cos_tbl, sin_tbl, pos_dev, rows, n_idx_local_h,
                                    cfg.index_head_dim, cfg.qk_rope_head_dim, false, stream, rope_len);
    kernels::launch_act_quant_fp4_inplace(idx_q, rows * n_idx_local_h, cfg.index_head_dim, 32, false, stream);
    kernels::launch_linear(x_norm, idx_wp, idx_w, rows, n_idx_local_h, cfg.hidden_size, false, stream);
}

void project_indexer_k(const ModelConfig& cfg, const MappedTensor& idx_wk, const MappedTensor& ikn,
                       const __nv_bfloat16* lat_norm, const int32_t* gpos_dev, const float* cos_tbl,
                       const float* sin_tbl, __nv_bfloat16* idx_k_raw, __nv_bfloat16* idx_k_dst,
                       int groups, int rope_len, cudaStream_t stream) {
    kernels::launch_linear(lat_norm, idx_wk, idx_k_raw, groups, cfg.index_head_dim, cfg.head_dim, false, stream);
    detail::launch_rmsnorm_tensor(idx_k_raw, ikn, idx_k_dst, groups, cfg.index_head_dim, cfg.rms_norm_eps, stream);
    kernels::launch_apply_rope_tail(idx_k_dst, cos_tbl, sin_tbl, gpos_dev, groups, 1,
                                    cfg.index_head_dim, cfg.qk_rope_head_dim, false, stream, rope_len);
    kernels::launch_act_quant_fp4_inplace(idx_k_dst, groups, cfg.index_head_dim, 32, false, stream);
}

}  // namespace

void DeepSeekV41Model::attn_update_sliding_window(LayerKVCache& kc, const __nv_bfloat16* kv_norm,
                                                  int seqlen, int start_pos, const __nv_bfloat16*& out_sw_kv,
                                                  int& out_sw_len, int& out_sw_hist_len) {
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    const size_t row_bytes = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);

    auto write_ring_tail = [&](int write_start, int write_n, int w_slot) {
        const int w_first = std::min(write_n, win_cap - w_slot);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(w_slot) * cfg_.head_dim,
                                         kv_norm + static_cast<size_t>(write_start) * cfg_.head_dim,
                                         static_cast<size_t>(w_first) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        if (write_n > w_first) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.as<__nv_bfloat16>(),
                                             kv_norm + static_cast<size_t>(write_start + w_first) * cfg_.head_dim,
                                             static_cast<size_t>(write_n - w_first) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    };

    if (start_pos == 0) {
        if (seqlen <= win_cap) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.data(), kv_norm, static_cast<size_t>(seqlen) * row_bytes,
                                             cudaMemcpyDeviceToDevice, stream_));
        } else {
            const int write_start = seqlen - win;
            write_ring_tail(write_start, win, write_start % win_cap);
        }
        out_sw_kv = kv_norm;
        out_sw_len = seqlen;
        out_sw_hist_len = 0;
        return;
    }
    if (seqlen == 1) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(start_pos % win_cap) * cfg_.head_dim,
                                         kv_norm, row_bytes, cudaMemcpyDeviceToDevice, stream_));
        out_sw_kv = kc.window_kv.as<__nv_bfloat16>();
        out_sw_len = win_cap;
        out_sw_hist_len = -1;
        return;
    }

    const int hist_len = std::min(start_pos, win - 1);
    auto* sw_lin = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(hist_len + seqlen) * cfg_.head_dim);
    if (hist_len > 0) {
        const int h_start = (start_pos - hist_len) % win_cap;
        const int first_chunk = std::min(hist_len, win_cap - h_start);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin, kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                                         static_cast<size_t>(first_chunk) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        if (hist_len > first_chunk) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin + static_cast<size_t>(first_chunk) * cfg_.head_dim,
                                             kc.window_kv.as<__nv_bfloat16>(),
                                             static_cast<size_t>(hist_len - first_chunk) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin + static_cast<size_t>(hist_len) * cfg_.head_dim,
                                     kv_norm, static_cast<size_t>(seqlen) * row_bytes, cudaMemcpyDeviceToDevice, stream_));

    const int keep_cap = (seqlen <= kMaxGraphM) ? std::max(win, win_cap - hist_len) : win;
    const int write_start = std::max(0, seqlen - keep_cap);
    write_ring_tail(write_start, seqlen - write_start, (start_pos + write_start) % win_cap);
    out_sw_kv = sw_lin;
    out_sw_len = hist_len + seqlen;
    out_sw_hist_len = hist_len;
}

int DeepSeekV41Model::attn_pool_compressor_host(LayerKVCache& kc, const __nv_bfloat16* x_norm,
                                                const MappedTensor& comp_wkv, const MappedTensor& comp_wgate,
                                                __nv_bfloat16* comp_lat, int seqlen, int start_pos, int ratio) {
    auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    kernels::launch_linear_f32_out(x_norm, comp_wkv, raw_kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    kernels::launch_linear_f32_out(x_norm, comp_wgate, raw_sc, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<float> h_kv(static_cast<size_t>(seqlen) * cfg_.head_dim);
    std::vector<float> h_sc(static_cast<size_t>(seqlen) * cfg_.head_dim);
    SPARK_CUDA_CHECK(cudaMemcpy(h_kv.data(), raw_kv, h_kv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(h_sc.data(), raw_sc, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (ratio == 2 && kc.comp_kv_ring_dev.bytes() > 0 && start_pos > 0 && (start_pos & 1) == 1) {
        const size_t roff = static_cast<size_t>((start_pos - 1) & 31) * cfg_.head_dim;
        SPARK_CUDA_CHECK(cudaMemcpy(kc.comp_kv_state.data(), kc.comp_kv_ring_dev.as<float>() + roff,
                                    static_cast<size_t>(cfg_.head_dim) * sizeof(float), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(kc.comp_score_state.data(), kc.comp_score_ring_dev.as<float>() + roff,
                                    static_cast<size_t>(cfg_.head_dim) * sizeof(float), cudaMemcpyDeviceToHost));
    }

    int new_groups = 0;
    std::vector<uint16_t> pooled_bf16;
    for (int s = 0; s < seqlen; ++s) {
        const int gpos = start_pos + s;
        const int slot = gpos % ratio;
        std::memcpy(kc.comp_kv_state.data() + static_cast<size_t>(slot) * cfg_.head_dim,
                    h_kv.data() + static_cast<size_t>(s) * cfg_.head_dim, cfg_.head_dim * sizeof(float));
        std::memcpy(kc.comp_score_state.data() + static_cast<size_t>(slot) * cfg_.head_dim,
                    h_sc.data() + static_cast<size_t>(s) * cfg_.head_dim, cfg_.head_dim * sizeof(float));
        if ((gpos + 1) % ratio == 0) {
            const size_t old_sz = pooled_bf16.size();
            pooled_bf16.resize(old_sz + cfg_.head_dim);
            for (int d = 0; d < cfg_.head_dim; ++d) {
                float mx = -1e30f;
                for (int r = 0; r < ratio; ++r) mx = std::max(mx, kc.comp_score_state[r * cfg_.head_dim + d]);
                float denom = 0.0f, acc = 0.0f;
                for (int r = 0; r < ratio; ++r) {
                    const float e = std::exp(kc.comp_score_state[r * cfg_.head_dim + d] - mx);
                    denom += e;
                    acc += e * kc.comp_kv_state[r * cfg_.head_dim + d];
                }
                pooled_bf16[old_sz + d] = detail::f32_to_bf16(acc / std::max(denom, 1e-30f));
            }
            ++new_groups;
        }
    }
    if (ratio == 2 && kc.comp_kv_ring_dev.bytes() > 0 && ((start_pos + seqlen) & 1) == 1) {
        const size_t roff = static_cast<size_t>((start_pos + seqlen - 1) & 31) * cfg_.head_dim;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_ring_dev.as<float>() + roff,
                                         h_kv.data() + static_cast<size_t>(seqlen - 1) * cfg_.head_dim,
                                         cfg_.head_dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_score_ring_dev.as<float>() + roff,
                                         h_sc.data() + static_cast<size_t>(seqlen - 1) * cfg_.head_dim,
                                         cfg_.head_dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    if (new_groups > 0) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(comp_lat, pooled_bf16.data(), pooled_bf16.size() * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice, stream_));
    }
    return new_groups;
}

void DeepSeekV41Model::attn_update_kv_source_compressor(int layer_id, const __nv_bfloat16* x_norm,
                                                        const int32_t* pos_dev, const float* cos_tbl, const float* sin_tbl,
                                                        int seqlen, int start_pos, int ratio) {
    active_kv_source_layer_ = layer_id;
    shared_topk_seqlen_ = 0;
    shared_topk_comp_k_ = 0;
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* comp_wkv = weights_->find(pfx + "compressor.wkv.weight");
    if (!comp_wkv) return;

    auto& kc = kv_caches_[layer_id];
    int new_groups = 0;
    auto* comp_lat = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    if (ratio == 1) {
        kernels::launch_linear(x_norm, *comp_wkv, comp_lat, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        new_groups = seqlen;
    } else if (ratio == 2 && kc.comp_kv_ring_dev.bytes() > 0) {
        auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
        auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
        kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "compressor.wgate.weight"), raw_sc, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        kernels::launch_compressor_pool_r2(raw_kv, raw_sc, kc.comp_kv_ring_dev.as<float>(), kc.comp_score_ring_dev.as<float>(),
                                           comp_lat, seqlen, start_pos, cfg_.head_dim, stream_);
        new_groups = ((start_pos + seqlen) / 2) - (start_pos / 2);
    } else {
        new_groups = attn_pool_compressor_host(kc, x_norm, *comp_wkv, weights_->get(pfx + "compressor.wgate.weight"),
                                               comp_lat, seqlen, start_pos, ratio);
    }
    if (new_groups <= 0) return;

    const int base_g = kc.comp_len;
    const auto* idx_wk = weights_->find(pfx + "indexer.wk.weight");
    check_comp_kv_capacity(kc, cfg_, idx_wk != nullptr, base_g, new_groups, "run_attention_kv_slice");

    auto* lat_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(new_groups) * cfg_.head_dim);
    detail::launch_rmsnorm_tensor(comp_lat, weights_->get(pfx + "compressor.norm.weight"),
                                  lat_norm, new_groups, cfg_.head_dim, cfg_.rms_norm_eps, stream_);

    const int32_t* gpos_dev = pos_dev;
    if (!(ratio == 1 && base_g == start_pos && new_groups == seqlen)) {
        std::vector<int32_t> gpos(new_groups);
        for (int g = 0; g < new_groups; ++g) gpos[g] = (base_g + g) * ratio;
        auto* gp_mut = scratch_.alloc<int32_t>(new_groups);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(gp_mut, gpos.data(), new_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        gpos_dev = gp_mut;
    }

    if (idx_wk) {
        auto* idx_k_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(new_groups) * cfg_.index_head_dim);
        auto* idx_k_dst = kc.index_k.as<__nv_bfloat16>() + static_cast<size_t>(base_g) * cfg_.index_head_dim;
        project_indexer_k(cfg_, *idx_wk, weights_->get(pfx + "indexer.k_norm.weight"), lat_norm,
                          gpos_dev, cos_tbl, sin_tbl, idx_k_raw, idx_k_dst, new_groups, rope_len_, stream_);
    }
    kernels::launch_apply_rope_tail(lat_norm, cos_tbl, sin_tbl, gpos_dev, new_groups, 1,
                                    cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    kernels::launch_pack_fp4_kv(lat_norm, kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(base_g) * (cfg_.head_dim / 2),
                                kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(base_g) * (cfg_.head_dim / 16),
                                new_groups, cfg_.head_dim, stream_);
    kc.comp_len += new_groups;
}

void DeepSeekV41Model::attn_select_sparse_candidates(
    int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm, const int32_t* pos_dev,
    const float* cos_tbl, const float* sin_tbl, int seqlen, int start_pos, int ratio,
    const uint8_t*& comp_fp4_ptr, const uint8_t*& comp_sc_ptr, int& comp_len, int& comp_topk,
    int& merge_mode, const float*& idx_sc_ptr, const uint8_t*& cand_mask_ptr) {
    if (active_kv_source_layer_ < 0) return;
    auto& src_kc = kv_caches_[active_kv_source_layer_];
    comp_len = src_kc.comp_len;
    if (comp_len <= 0) return;

    comp_fp4_ptr = src_kc.comp_kv_fp4.as<uint8_t>();
    comp_sc_ptr  = src_kc.comp_kv_scale.as<uint8_t>();
    comp_topk = std::min(cfg_.index_topk, comp_len);

    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* idx_wqb = weights_->find(pfx + "indexer.wq_b.weight");
    const auto* idx_wp  = weights_->find(pfx + "indexer.weights_proj.weight");
    const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                             ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks) : INT32_MAX;
    if (cfg_.is_index_source(layer_id) && idx_wqb && idx_wp && (comp_len > cfg_.index_topk || comp_len > cand_cap)) {
        const int n_idx_local_h = static_cast<int>(idx_wp->shape[0]);
        auto* idx_q = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_idx_local_h * cfg_.index_head_dim);
        auto* idx_w = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_idx_local_h);
        auto* idx_sc = scratch_.alloc<float>(static_cast<size_t>(seqlen) * comp_len);
        project_indexer_qw(cfg_, *idx_wqb, *idx_wp, x_norm, qr_norm, cos_tbl, sin_tbl, pos_dev,
                           idx_q, idx_w, seqlen, n_idx_local_h, rope_len_, stream_);
        const float hw_scale = 1.0f / (std::sqrt(static_cast<float>(cfg_.index_head_dim)) *
                                       std::sqrt(static_cast<float>(cfg_.index_n_heads)));
        kernels::launch_csa2_indexer_scores(idx_q, src_kc.index_k.as<__nv_bfloat16>(), idx_w, idx_sc,
                                            seqlen, comp_len, n_idx_local_h, cfg_.index_head_dim, hw_scale, stream_);
        if (tp_attn_ && n_idx_local_h < cfg_.index_n_heads) {
            comm_->all_reduce_sum_f32(idx_sc, static_cast<size_t>(seqlen) * comp_len, stream_);
        }
        idx_sc_ptr = idx_sc;
        update_cand_mask_and_merge_mode(cfg_, layer_id, seqlen, start_pos, ratio, comp_len, comp_topk, idx_sc,
                                        shared_cand_mask_dev_, shared_candidates_width_, shared_cand_seqlen_,
                                        shared_topk_seqlen_, shared_topk_comp_k_, cand_mask_ptr, merge_mode, stream_);
    } else if (shared_topk_seqlen_ == seqlen && shared_topk_comp_k_ == comp_topk) {
        merge_mode = 1;
    } else {
        merge_mode = 2;
        shared_topk_seqlen_ = seqlen;
        shared_topk_comp_k_ = comp_topk;
    }
}

void DeepSeekV41Model::run_attention_kv_slice(int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
                                              const __nv_bfloat16* q, const __nv_bfloat16* kv_norm,
                                              const int32_t* pos_dev, __nv_bfloat16* attn_o,
                                              int seqlen, int start_pos, int n_local_heads) {
    if (is_tree_spec_active()) {
        run_tree_attention_kv_slice(layer_id, x_norm, qr_norm, q, kv_norm, pos_dev, attn_o, seqlen, n_local_heads);
        return;
    }
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    auto tp = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const __nv_bfloat16* sw_kv_ptr = nullptr;
    int sw_len = 0, sw_hist_len = -1;
    attn_update_sliding_window(kv_caches_[layer_id], kv_norm, seqlen, start_pos, sw_kv_ptr, sw_len, sw_hist_len);
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_qkv_ms, tp);

    const int win = cfg_.sliding_window;
    const int sw_topk = (sw_hist_len >= 0) ? std::min(sw_len, win) : win;
    const uint8_t *comp_fp4_ptr = nullptr, *comp_sc_ptr = nullptr, *cand_mask_ptr = nullptr;
    const float* idx_sc_ptr = nullptr;
    int comp_len = 0, comp_topk = 0, merge_mode = 2;
    if (ratio > 0) {
        if (cfg_.is_kv_source(layer_id)) {
            attn_update_kv_source_compressor(layer_id, x_norm, pos_dev, cos_tbl, sin_tbl, seqlen, start_pos, ratio);
        }
        attn_select_sparse_candidates(layer_id, x_norm, qr_norm, pos_dev, cos_tbl, sin_tbl,
                                      seqlen, start_pos, ratio, comp_fp4_ptr, comp_sc_ptr,
                                      comp_len, comp_topk, merge_mode, idx_sc_ptr, cand_mask_ptr);
    }
    const int total_topk = sw_topk + comp_topk;
    const size_t need_topk_b = static_cast<size_t>(seqlen) * std::max(1, total_topk) * sizeof(int32_t);
    if (shared_topk_idxs_dev_.bytes() < need_topk_b) shared_topk_idxs_dev_.allocate(need_topk_b);
    kernels::launch_csa2_gpu_topk_merge(idx_sc_ptr, cand_mask_ptr, shared_topk_idxs_dev_.as<int32_t>(),
                                        seqlen, start_pos, win, sw_len, sw_topk, comp_len, comp_topk,
                                        ratio, merge_mode, stream_, sw_hist_len);
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_comp_idx_ms, tp);
    const auto* sink_t = weights_->find(pfx + "attn_sink");
    kernels::launch_csa2_sparse_attn(q, sw_kv_ptr, comp_fp4_ptr, comp_sc_ptr,
                                     sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
                                     shared_topk_idxs_dev_.as<int32_t>(), attn_o, seqlen, n_local_heads,
                                     cfg_.head_dim, sw_len, comp_len, total_topk,
                                     1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_csa2_ms, tp);
}

int DeepSeekV41Model::attn_batch_check_fast_path(int layer_id, int total_tokens,
                                                 const std::vector<BatchSlice>& slices,
                                                 const std::vector<int>& offsets) const {
    const int ratio = cfg_.compress_ratio(layer_id);
    const bool is_kv_src = (ratio > 0 && cfg_.is_kv_source(layer_id));
    bool can_batch = (cfg_.head_dim > 0 && cfg_.head_dim <= 512 &&
                      (ratio == 0 || ratio == 1 || ratio == 2) &&
                      (!is_kv_src || (cfg_.head_dim >= 16 && (cfg_.head_dim % 16 == 0))) &&
                      offsets.size() == slices.size());
    int n_active = 0, check_cursor = 0;
    uint64_t seen_slots_lo = 0ULL;
    for (size_t si = 0; si < slices.size() && can_batch; ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        if (offsets[si] != check_cursor || sl.slot_idx < 0 ||
            sl.slot_idx >= static_cast<int>(batch_slots_.size()) || sl.slot_idx >= 64 ||
            ((seen_slots_lo >> sl.slot_idx) & 1ULL) != 0ULL) {
            return 0;
        }
        seen_slots_lo |= (1ULL << sl.slot_idx);
        if (len >= 16 || (is_kv_src && ratio == 2 && batch_slots_[sl.slot_idx].kv_caches[layer_id].comp_kv_ring_dev.bytes() == 0)) {
            return 0;
        }
        check_cursor += len;
        ++n_active;
    }
    return (can_batch && check_cursor == total_tokens && n_active > 0) ? n_active : 0;
}

__nv_bfloat16* DeepSeekV41Model::attn_batch_compute_comp_latents(
    int layer_id, int total_tokens, int n_active, int ratio, const __nv_bfloat16* x_norm,
    const std::vector<BatchSlice>& slices, const std::vector<int>& offsets, int& out_total_new_groups) {
    out_total_new_groups = 0;
    for (const auto& sl : slices) {
        if (sl.tokens.empty()) continue;
        auto& slot = batch_slots_[sl.slot_idx];
        slot.active_kv_source_layer = layer_id;
        slot.shared_topk_seqlen = 0;
        slot.shared_topk_comp_k = 0;
    }
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* comp_wkv = weights_->find(pfx + "compressor.wkv.weight");
    if (!comp_wkv) return nullptr;

    for (const auto& sl : slices) {
        const int len = static_cast<int>(sl.tokens.size());
        if (len > 0) out_total_new_groups += (ratio == 1) ? len : (((sl.start_pos + len) / 2) - (sl.start_pos / 2));
    }
    if (ratio == 1) {
        auto* comp_lat_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
        kernels::launch_linear(x_norm, *comp_wkv, comp_lat_all, total_tokens, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        return comp_lat_all;
    }

    auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
    auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
    kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, total_tokens, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "compressor.wgate.weight"), raw_sc,
                                   total_tokens, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    __nv_bfloat16* comp_lat_all = (out_total_new_groups > 0)
        ? scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(out_total_new_groups) * cfg_.head_dim)
        : nullptr;
    const size_t pool_bytes = static_cast<size_t>(n_active) * sizeof(kernels::BatchCompPoolR2Desc);
    auto* h_pool = reinterpret_cast<kernels::BatchCompPoolR2Desc*>(alloc_batch_host_staging(pool_bytes));
    auto* d_pool = scratch_.alloc<kernels::BatchCompPoolR2Desc>(n_active);
    int ai = 0, g_off = 0;
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        auto& kc = batch_slots_[sl.slot_idx].kv_caches[layer_id];
        const int ng = ((sl.start_pos + len) / 2) - (sl.start_pos / 2);
        h_pool[ai++] = kernels::BatchCompPoolR2Desc{
            kc.comp_kv_ring_dev.as<float>(), kc.comp_score_ring_dev.as<float>(), offsets[si], len, sl.start_pos, g_off};
        g_off += ng;
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_pool, h_pool, pool_bytes, cudaMemcpyHostToDevice, stream_));
    kernels::launch_csa2_batched_compressor_pool_r2(raw_kv, raw_sc, d_pool, comp_lat_all, n_active, cfg_.head_dim, stream_);
    return comp_lat_all;
}

void DeepSeekV41Model::attn_batch_scatter_comp_groups(
    int layer_id, int total_new_groups, int ratio, const __nv_bfloat16* comp_lat_all,
    const float* cos_tbl, const float* sin_tbl, const std::vector<BatchSlice>& slices) {
    if (total_new_groups <= 0 || !comp_lat_all) return;
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* idx_wk = weights_->find(pfx + "indexer.wk.weight");
    const size_t sdesc_bytes = static_cast<size_t>(total_new_groups) * sizeof(kernels::BatchCompGroupScatterDesc);
    const size_t gpos_bytes = static_cast<size_t>(total_new_groups) * sizeof(int32_t);
    uint8_t* h_cg = alloc_batch_host_staging(sdesc_bytes + gpos_bytes);
    uint8_t* d_cg = scratch_.alloc<uint8_t>(sdesc_bytes + gpos_bytes);
    auto* h_sdesc = reinterpret_cast<kernels::BatchCompGroupScatterDesc*>(h_cg);
    auto* h_gpos = reinterpret_cast<int32_t*>(h_cg + sdesc_bytes);
    auto* d_sdesc = reinterpret_cast<kernels::BatchCompGroupScatterDesc*>(d_cg);
    auto* d_gpos = reinterpret_cast<int32_t*>(d_cg + sdesc_bytes);

    int g_cur = 0;
    for (const auto& sl : slices) {
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        auto& kc = batch_slots_[sl.slot_idx].kv_caches[layer_id];
        const int ng = (ratio == 1) ? len : (((sl.start_pos + len) / 2) - (sl.start_pos / 2));
        const int base_g = kc.comp_len;
        if (ng > 0) check_comp_kv_capacity(kc, cfg_, idx_wk != nullptr, base_g, ng, "run_attention_kv_batch");
        for (int g = 0; g < ng; ++g) {
            const int dst_g = base_g + g;
            h_gpos[g_cur] = dst_g * ratio;
            h_sdesc[g_cur++] = kernels::BatchCompGroupScatterDesc{
                kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(dst_g) * (cfg_.head_dim / 2),
                kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(dst_g) * (cfg_.head_dim / 16),
                idx_wk ? (kc.index_k.as<__nv_bfloat16>() + static_cast<size_t>(dst_g) * cfg_.index_head_dim) : nullptr, 0ULL};
        }
        kc.comp_len += ng;
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_cg, h_cg, sdesc_bytes + gpos_bytes, cudaMemcpyHostToDevice, stream_));

    auto* lat_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.head_dim);
    detail::launch_rmsnorm_tensor(comp_lat_all, weights_->get(pfx + "compressor.norm.weight"),
                                  lat_norm, total_new_groups, cfg_.head_dim, cfg_.rms_norm_eps, stream_);

    __nv_bfloat16* idx_k_norm = nullptr;
    if (idx_wk) {
        auto* idx_k_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.index_head_dim);
        idx_k_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.index_head_dim);
        project_indexer_k(cfg_, *idx_wk, weights_->get(pfx + "indexer.k_norm.weight"), lat_norm,
                          d_gpos, cos_tbl, sin_tbl, idx_k_raw, idx_k_norm, total_new_groups, rope_len_, stream_);
    }
    kernels::launch_apply_rope_tail(lat_norm, cos_tbl, sin_tbl, d_gpos, total_new_groups, 1,
                                    cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    kernels::launch_csa2_batched_pack_scatter_kv(
        lat_norm, idx_k_norm, d_sdesc, total_new_groups, cfg_.head_dim, cfg_.index_head_dim, stream_);
}

float* DeepSeekV41Model::attn_batch_compute_indexer_scores(
    int layer_id, int total_tokens, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
    const int32_t* pos_dev, const float* cos_tbl, const float* sin_tbl,
    const std::vector<BatchSlice>& slices, const std::vector<int>& offsets) {
    const int ratio = cfg_.compress_ratio(layer_id);
    if (ratio <= 0 || !cfg_.is_index_source(layer_id)) return nullptr;
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* idx_wqb = weights_->find(pfx + "indexer.wq_b.weight");
    const auto* idx_wp  = weights_->find(pfx + "indexer.weights_proj.weight");
    if (!idx_wqb || !idx_wp) return nullptr;

    const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                             ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks) : INT32_MAX;
    size_t total_idx_sc_elems = 0;
    for (const auto& sl : slices) {
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        const auto& slot = batch_slots_[sl.slot_idx];
        if (slot.active_kv_source_layer >= 0) {
            const int cl = slot.kv_caches[slot.active_kv_source_layer].comp_len;
            if (cl > cfg_.index_topk || cl > cand_cap) total_idx_sc_elems += static_cast<size_t>(len) * cl;
        }
    }
    if (total_idx_sc_elems == 0) return nullptr;

    const int n_idx_local_h = static_cast<int>(idx_wp->shape[0]);
    auto* idx_q_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * n_idx_local_h * cfg_.index_head_dim);
    auto* idx_w_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * n_idx_local_h);
    auto* idx_sc_cat = scratch_.alloc<float>(total_idx_sc_elems);
    project_indexer_qw(cfg_, *idx_wqb, *idx_wp, x_norm, qr_norm, cos_tbl, sin_tbl, pos_dev,
                       idx_q_all, idx_w_all, total_tokens, n_idx_local_h, rope_len_, stream_);
    const float hw_scale = 1.0f / (std::sqrt(static_cast<float>(cfg_.index_head_dim)) *
                                   std::sqrt(static_cast<float>(cfg_.index_n_heads)));
    size_t sc_off = 0;
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0 || batch_slots_[sl.slot_idx].active_kv_source_layer < 0) continue;
        auto& src_kc = batch_slots_[sl.slot_idx].kv_caches[batch_slots_[sl.slot_idx].active_kv_source_layer];
        const int cl = src_kc.comp_len;
        if (cl > cfg_.index_topk || cl > cand_cap) {
            kernels::launch_csa2_indexer_scores(
                idx_q_all + static_cast<size_t>(offsets[si]) * n_idx_local_h * cfg_.index_head_dim,
                src_kc.index_k.as<__nv_bfloat16>(), idx_w_all + static_cast<size_t>(offsets[si]) * n_idx_local_h,
                idx_sc_cat + sc_off, len, cl, n_idx_local_h, cfg_.index_head_dim, hw_scale, stream_);
            sc_off += static_cast<size_t>(len) * cl;
        }
    }
    if (tp_attn_ && n_idx_local_h < cfg_.index_n_heads) {
        comm_->all_reduce_sum_f32(idx_sc_cat, total_idx_sc_elems, stream_);
    }
    return idx_sc_cat;
}

void DeepSeekV41Model::attn_batch_prepare_slot_comp(
    int layer_id, int len, int start_pos, int ratio, int cand_cap, bool has_idx_weights,
    const float* idx_sc_cat, size_t& sc_off, SeqKVState& slot, const uint8_t*& comp_fp4_ptr,
    const uint8_t*& comp_sc_ptr, int& comp_len, int& comp_topk, int& merge_mode,
    const float*& slice_idx_sc, const uint8_t*& slice_cand_mask) {
    if (ratio <= 0 || slot.active_kv_source_layer < 0) return;
    auto& src_kc = slot.kv_caches[slot.active_kv_source_layer];
    comp_len = src_kc.comp_len;
    if (comp_len <= 0) return;

    comp_fp4_ptr = src_kc.comp_kv_fp4.as<uint8_t>();
    comp_sc_ptr = src_kc.comp_kv_scale.as<uint8_t>();
    comp_topk = std::min(cfg_.index_topk, comp_len);
    if (idx_sc_cat && has_idx_weights && (comp_len > cfg_.index_topk || comp_len > cand_cap)) {
        slice_idx_sc = idx_sc_cat + sc_off;
        sc_off += static_cast<size_t>(len) * comp_len;
        update_cand_mask_and_merge_mode(cfg_, layer_id, len, start_pos, ratio, comp_len, comp_topk, slice_idx_sc,
                                        slot.shared_cand_mask_dev, slot.shared_candidates_width, slot.shared_cand_seqlen,
                                        slot.shared_topk_seqlen, slot.shared_topk_comp_k, slice_cand_mask, merge_mode, stream_);
    } else if (slot.shared_topk_seqlen == len && slot.shared_topk_comp_k == comp_topk) {
        merge_mode = 1;
    } else {
        merge_mode = 2;
        slot.shared_topk_seqlen = len;
        slot.shared_topk_comp_k = comp_topk;
    }
}

void DeepSeekV41Model::attn_batch_dispatch_sparse(
    int layer_id, int total_tokens, int n_active, const __nv_bfloat16* q, const __nv_bfloat16* kv_norm,
    const float* idx_sc_cat, __nv_bfloat16* attn_o, const std::vector<BatchSlice>& slices,
    const std::vector<int>& offsets) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    const bool has_idx_weights = (ratio > 0 && cfg_.is_index_source(layer_id) &&
                                  weights_->find(pfx + "indexer.wq_b.weight") != nullptr &&
                                  weights_->find(pfx + "indexer.weights_proj.weight") != nullptr);
    const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                             ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks) : INT32_MAX;

    const size_t sw_bytes = static_cast<size_t>(n_active) * sizeof(kernels::BatchSwSliceDesc);
    const size_t tok_bytes = static_cast<size_t>(total_tokens) * sizeof(kernels::BatchAttnTokenDesc);
    uint8_t* h_st = alloc_batch_host_staging(sw_bytes + tok_bytes);
    uint8_t* d_st = scratch_.alloc<uint8_t>(sw_bytes + tok_bytes);
    auto* h_sw_descs = reinterpret_cast<kernels::BatchSwSliceDesc*>(h_st);
    auto* h_tok_descs = reinterpret_cast<kernels::BatchAttnTokenDesc*>(h_st + sw_bytes);
    auto* d_sw_descs = reinterpret_cast<kernels::BatchSwSliceDesc*>(d_st);
    auto* d_tok_descs = reinterpret_cast<kernels::BatchAttnTokenDesc*>(d_st + sw_bytes);

    int ai = 0, max_total_topk = 0;
    size_t sc_off = 0;
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        const int off = offsets[si];
        auto& slot = batch_slots_[sl.slot_idx];
        auto& kc = slot.kv_caches[layer_id];

        const __nv_bfloat16* sw_kv_ptr = kc.window_kv.as<__nv_bfloat16>();
        __nv_bfloat16* sw_lin_ptr = nullptr;
        int sw_len = win_cap, sw_hist_len = -1, hist_len = 0;
        if (sl.start_pos == 0) {
            sw_kv_ptr = kv_norm + static_cast<size_t>(off) * cfg_.head_dim;
            sw_len = len;
            sw_hist_len = 0;
        } else if (len > 1) {
            hist_len = std::min(sl.start_pos, win - 1);
            sw_lin_ptr = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(hist_len + len) * cfg_.head_dim);
            sw_kv_ptr = sw_lin_ptr;
            sw_len = hist_len + len;
            sw_hist_len = hist_len;
        }
        h_sw_descs[ai++] = kernels::BatchSwSliceDesc{kc.window_kv.as<__nv_bfloat16>(), sw_lin_ptr, off, len, sl.start_pos, hist_len};

        const int sw_topk = (sw_hist_len >= 0) ? std::min(sw_len, win) : win;
        const uint8_t *comp_fp4_ptr = nullptr, *comp_sc_ptr = nullptr, *slice_cand_mask = nullptr;
        const float* slice_idx_sc = nullptr;
        int comp_len = 0, comp_topk = 0, merge_mode = 2;
        attn_batch_prepare_slot_comp(layer_id, len, sl.start_pos, ratio, cand_cap, has_idx_weights,
                                     idx_sc_cat, sc_off, slot, comp_fp4_ptr, comp_sc_ptr,
                                     comp_len, comp_topk, merge_mode, slice_idx_sc, slice_cand_mask);

        const int slot_total_topk = sw_topk + comp_topk;
        max_total_topk = std::max(max_total_topk, slot_total_topk);
        const size_t need_topk_bytes = static_cast<size_t>(len) * std::max(1, slot_total_topk) * sizeof(int32_t);
        if (slot.shared_topk_idxs_dev.bytes() < need_topk_bytes) slot.shared_topk_idxs_dev.allocate(need_topk_bytes);
        int32_t* slot_topk_base = slot.shared_topk_idxs_dev.as<int32_t>();

        for (int s = 0; s < len; ++s) {
            h_tok_descs[off + s] = kernels::BatchAttnTokenDesc{
                sw_kv_ptr, comp_fp4_ptr, comp_sc_ptr,
                slice_idx_sc ? (slice_idx_sc + static_cast<size_t>(s) * comp_len) : nullptr,
                slice_cand_mask ? (slice_cand_mask + static_cast<size_t>(s) * comp_len) : nullptr,
                slot_topk_base + static_cast<size_t>(s) * slot_total_topk,
                s, sl.start_pos, sw_len, sw_topk, comp_len, comp_topk, sw_hist_len, merge_mode};
        }
    }

    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_st, h_st, sw_bytes + tok_bytes, cudaMemcpyHostToDevice, stream_));
    kernels::launch_csa2_batched_sw_kv(kv_norm, d_sw_descs, n_active, cfg_.head_dim, win, win_cap, stream_);
    kernels::launch_csa2_batched_topk_merge(d_tok_descs, total_tokens, win, ratio, stream_);

    const auto* sink_t = weights_->find(pfx + "attn_sink");
    kernels::launch_csa2_batched_sparse_attn(
        q, d_tok_descs, sink_t ? static_cast<const float*>(sink_t->data) : nullptr, attn_o,
        total_tokens, n_local_heads_, cfg_.head_dim, max_total_topk,
        1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);
}

void DeepSeekV41Model::run_attention_kv_batch(
    int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm, const __nv_bfloat16* q,
    const __nv_bfloat16* kv_norm, const int32_t* pos_dev, __nv_bfloat16* attn_o, int total_tokens,
    int n_local_heads, const std::vector<BatchSlice>& slices, const std::vector<int>& offsets) {
    if (total_tokens <= 0 || slices.empty()) return;
    const int n_active = attn_batch_check_fast_path(layer_id, total_tokens, slices, offsets);
    if (n_active <= 0) {
        for (size_t si = 0; si < slices.size(); ++si) {
            const auto& sl = slices[si];
            const int len = static_cast<int>(sl.tokens.size());
            if (len == 0) continue;
            const int off = offsets[si];
            SlotSwapGuard swap_guard(this, batch_slots_[sl.slot_idx]);
            const size_t kv_slice_mark = scratch_.mark();
            run_attention_kv_slice(
                layer_id, x_norm + static_cast<size_t>(off) * cfg_.hidden_size,
                qr_norm + static_cast<size_t>(off) * cfg_.q_lora_rank,
                q + static_cast<size_t>(off) * n_local_heads * cfg_.head_dim,
                kv_norm + static_cast<size_t>(off) * cfg_.head_dim, pos_dev + off,
                attn_o + static_cast<size_t>(off) * n_local_heads * cfg_.head_dim, len, sl.start_pos, n_local_heads);
            scratch_.restore(kv_slice_mark);
        }
        return;
    }
    const size_t batch_mark = scratch_.mark();
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    if (ratio > 0 && cfg_.is_kv_source(layer_id)) {
        int ng = 0;
        auto* lat = attn_batch_compute_comp_latents(layer_id, total_tokens, n_active, ratio, x_norm, slices, offsets, ng);
        attn_batch_scatter_comp_groups(layer_id, ng, ratio, lat, cos_tbl, sin_tbl, slices);
    }
    float* idx_sc = attn_batch_compute_indexer_scores(layer_id, total_tokens, x_norm, qr_norm, pos_dev, cos_tbl, sin_tbl, slices, offsets);
    attn_batch_dispatch_sparse(layer_id, total_tokens, n_active, q, kv_norm, idx_sc, attn_o, slices, offsets);
    scratch_.restore(batch_mark);
}

void DeepSeekV41Model::run_seg_attn_post_and_allreduce(
    int layer_id, int seqlen, __nv_bfloat16* attn_o, const int32_t* pos_dev,
    const float* cos_tbl, const float* sin_tbl, int n_local_heads, int n_local_groups,
    float* out_tp_partial_f32, __nv_bfloat16* out_tp_partial_bf16) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int group_in_dim = (n_local_heads * cfg_.head_dim) / n_local_groups;
    const auto& wo_a = weights_->get(pfx + "wo_a.weight");
    const auto& wo_b = weights_->get(pfx + "wo_b.weight");
    const int gidx = layer_id * kMaxGraphM + (seqlen - 1);
    auto* wo_mid = seg_wo_mid_.as<__nv_bfloat16>();

    detail::run_or_capture_graph(seg_attn_post_graphs_[gidx], seg_attn_post_warmed_[gidx], stream_, [&]() {
        kernels::launch_apply_rope_tail(attn_o, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads,
                                        cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(attn_o, seqlen * n_local_heads, cfg_.head_dim, stream_);
        kernels::launch_grouped_wo_a_tensor(attn_o, wo_a, wo_mid, seqlen, n_local_groups, cfg_.o_lora_rank, group_in_dim, stream_);
        if (out_tp_partial_bf16) {
            kernels::launch_linear(wo_mid, wo_b, out_tp_partial_bf16, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
        } else {
            kernels::launch_linear_f32_out(wo_mid, wo_b, out_tp_partial_f32, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
        }
    });

    if (out_tp_partial_bf16) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(out_tp_partial_bf16), static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
    } else {
        comm_->all_reduce_sum_f32(out_tp_partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
    }
}

void DeepSeekV41Model::run_attention(int layer_id, const __nv_bfloat16* x_norm, __nv_bfloat16* attn_out,
                                     int seqlen, int start_pos, bool precomputed_qkv,
                                     float* out_tp_partial_f32, bool use_seg_post_graph,
                                     __nv_bfloat16* out_tp_partial_bf16) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    const int32_t* pos_dev = pos_dev_.as<int32_t>();

    auto* qr = precomputed_qkv ? seg_qr_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.q_lora_rank);
    auto* qr_norm = precomputed_qkv ? seg_qr_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.q_lora_rank);
    auto* q = precomputed_qkv ? seg_q_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_heads_ * cfg_.head_dim);
    auto* kv = precomputed_qkv ? seg_kv_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    auto* kv_norm = precomputed_qkv ? seg_kv_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    auto tp = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (!precomputed_qkv) {
        kernels::launch_linear(x_norm, weights_->get(pfx + "wq_a.weight"), qr, seqlen, cfg_.q_lora_rank, cfg_.hidden_size, false, stream_);
        detail::launch_rmsnorm_tensor(qr, weights_->get(pfx + "q_norm.weight"), qr_norm, seqlen, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
        kernels::launch_linear(qr_norm, weights_->get(pfx + "wq_b.weight"), q, seqlen, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
        kernels::launch_apply_rope_tail(q, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);

        kernels::launch_linear(x_norm, weights_->get(pfx + "wkv.weight"), kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        detail::launch_rmsnorm_tensor(kv, weights_->get(pfx + "kv_norm.weight"), kv_norm, seqlen, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
        kernels::launch_apply_rope_tail(kv_norm, cos_tbl, sin_tbl, pos_dev, seqlen, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(kv_norm, seqlen, cfg_.head_dim, stream_);
    }
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_qkv_ms, tp);

    auto* attn_o = use_seg_post_graph ? seg_attn_o_.as<__nv_bfloat16>()
                                      : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_heads_ * cfg_.head_dim);
    const size_t kv_slice_mark = scratch_.mark();
    run_attention_kv_slice(layer_id, x_norm, qr_norm, q, kv_norm, pos_dev, attn_o, seqlen, start_pos, n_local_heads_);
    scratch_.restore(kv_slice_mark);
    if (profile_enabled_) tp = std::chrono::steady_clock::now();

    if (use_seg_post_graph && tp_attn_ && seqlen >= 1 && seqlen <= kMaxGraphM) {
        run_seg_attn_post_and_allreduce(layer_id, seqlen, attn_o, pos_dev, cos_tbl, sin_tbl,
                                        n_local_heads_, n_local_groups_, out_tp_partial_f32, out_tp_partial_bf16);
        return;
    }
    kernels::launch_apply_rope_tail(attn_o, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads_,
                                    cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
    kernels::launch_act_quant_fp8_inplace(attn_o, seqlen * n_local_heads_, cfg_.head_dim, stream_);
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_csa2_ms, tp);

    const int group_in_dim = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
    auto* wo_mid = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_groups_ * cfg_.o_lora_rank);
    kernels::launch_grouped_wo_a_tensor(attn_o, weights_->get(pfx + "wo_a.weight"),
                                        wo_mid, seqlen, n_local_groups_, cfg_.o_lora_rank, group_in_dim, stream_);
    const auto& wo_b = weights_->get(pfx + "wo_b.weight");
    if (tp_attn_) {
        if (use_bf16_rdma_) {
            auto* partial_bf16 = out_tp_partial_bf16 ? out_tp_partial_bf16 : attn_out;
            kernels::launch_linear(wo_mid, wo_b, partial_bf16, seqlen, cfg_.hidden_size, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
            detail::record_profile_span(profile_enabled_, stream_, prof_.attn_wo_ms, tp);
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(partial_bf16), static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
        } else {
            auto* partial_f32 = out_tp_partial_f32 ? out_tp_partial_f32 : scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.hidden_size);
            kernels::launch_linear_f32_out(wo_mid, wo_b, partial_f32, seqlen, cfg_.hidden_size, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
            detail::record_profile_span(profile_enabled_, stream_, prof_.attn_wo_ms, tp);
            comm_->all_reduce_sum_f32(partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            if (!out_tp_partial_f32) kernels::launch_copy_f32_to_bf16(attn_out, partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
        }
        detail::record_profile_span(profile_enabled_, stream_, prof_.attn_rdma_ms, tp);
    } else {
        kernels::launch_linear(wo_mid, wo_b, attn_out, seqlen, cfg_.hidden_size, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
        detail::record_profile_span(profile_enabled_, stream_, prof_.attn_wo_ms, tp);
    }
}

}  // namespace spark
