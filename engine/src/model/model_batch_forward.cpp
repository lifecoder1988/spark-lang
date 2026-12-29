#include "model_internal.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace spark {

uint8_t* DeepSeekV41Model::alloc_batch_host_staging(size_t bytes) {
    size_t aligned = (bytes + 63ULL) & ~63ULL;
    if (aligned == 0) aligned = 64ULL;
    if (!batch_host_ring_ || aligned > batch_host_cap_) {
        if (stream_) SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (batch_host_ring_) {
            cudaFreeHost(batch_host_ring_);
            batch_host_ring_ = nullptr;
        }
        batch_host_cap_ = std::max(aligned * 2, static_cast<size_t>(512ULL * 1024));
        SPARK_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&batch_host_ring_), batch_host_cap_));
        batch_host_off_ = 0;
    } else if (batch_host_off_ + aligned > batch_host_cap_) {
        if (stream_) SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        batch_host_off_ = 0;
    }
    uint8_t* ptr = batch_host_ring_ + batch_host_off_;
    batch_host_off_ += aligned;
    return ptr;
}

void DeepSeekV41Model::ensure_batch_slot(int slot_idx) {
    if (static_cast<int>(batch_slots_.size()) <= slot_idx) {
        batch_slots_.resize(slot_idx + 1);
    }
    SeqKVState& st = batch_slots_[slot_idx];
    if (st.allocated) return;
    const int max_seq = cfg_.runtime_max_seq_len;
    const int eff_rope_len = (rope_len_ > 0) ? rope_len_ : (max_seq + std::max(32, cfg_.dspark_block_size + 8));
    const int max_chunk = std::min(512, max_seq);
    const int win_cap = window_ring_cap();
    st.kv_caches.resize(cfg_.num_hidden_layers);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& kc = st.kv_caches[l];
        kc.window_kv.allocate(static_cast<size_t>(win_cap) * cfg_.head_dim * sizeof(__nv_bfloat16));
        kc.window_kv.zero(stream_);
        if (cfg_.is_kv_source(l)) {
            const int ratio = std::max(1, cfg_.compress_ratio(l));
            const int comp_slots = detail::initial_comp_kv_slots(eff_rope_len, ratio, cfg_.dspark_block_size);
            kc.comp_kv_fp4.allocate(static_cast<size_t>(comp_slots) * (cfg_.head_dim / 2));
            kc.comp_kv_scale.allocate(static_cast<size_t>(comp_slots) * (cfg_.head_dim / 16));
            kc.index_k.allocate(static_cast<size_t>(comp_slots) * cfg_.index_head_dim * sizeof(__nv_bfloat16));
            if (ratio > 1) {
                kc.comp_kv_state.assign(static_cast<size_t>(ratio) * cfg_.head_dim, 0.0f);
                kc.comp_score_state.assign(static_cast<size_t>(ratio) * cfg_.head_dim, -1e30f);
                if (ratio == 2) {
                    kc.comp_kv_ring_dev.allocate(32ULL * cfg_.head_dim * sizeof(float));
                    kc.comp_score_ring_dev.allocate(32ULL * cfg_.head_dim * sizeof(float));
                    kc.comp_kv_ring_dev.zero(stream_);
                    kc.comp_score_ring_dev.zero(stream_);
                }
            }
        }
    }
    if (has_dspark_) {
        st.mtp_window_kv.resize(cfg_.num_nextn_predict_layers);
        for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
            st.mtp_window_kv[m].allocate(static_cast<size_t>(cfg_.sliding_window) * cfg_.head_dim * sizeof(__nv_bfloat16));
            st.mtp_window_kv[m].zero(stream_);
        }
    }
    st.shared_topk_idxs_dev.allocate(static_cast<size_t>(max_chunk) * (cfg_.sliding_window + cfg_.index_topk) * sizeof(int32_t));
    st.allocated = true;
}

void DeepSeekV41Model::swap_in_slot(SeqKVState& st) {
    std::swap(kv_caches_, st.kv_caches);
    std::swap(mtp_window_kv_, st.mtp_window_kv);
    std::swap(token_history_, st.token_history);
    std::swap(image_mask_history_, st.image_mask_history);
    std::swap(active_kv_source_layer_, st.active_kv_source_layer);
    std::swap(shared_topk_idxs_dev_, st.shared_topk_idxs_dev);
    std::swap(shared_topk_seqlen_, st.shared_topk_seqlen);
    std::swap(shared_topk_sw_k_, st.shared_topk_sw_k);
    std::swap(shared_topk_comp_k_, st.shared_topk_comp_k);
    std::swap(shared_topk_sw_len_, st.shared_topk_sw_len);
    std::swap(shared_cand_mask_dev_, st.shared_cand_mask_dev);
    std::swap(shared_cand_seqlen_, st.shared_cand_seqlen);
    std::swap(shared_candidates_width_, st.shared_candidates_width);
}

int DeepSeekV41Model::batch_prepare_flat_inputs(const std::vector<BatchSlice>& slices,
                                                std::vector<int>& offsets,
                                                std::vector<int32_t>& flat_toks,
                                                std::vector<int32_t>& flat_pos) {
    for (const auto& sl : slices) {
        if (sl.slot_idx < 0 || sl.slot_idx >= static_cast<int>(batch_slots_.size()) ||
            !batch_slots_[sl.slot_idx].allocated) {
            throw std::invalid_argument("DeepSeekV41Model::forward_batch_tokens: invalid or unallocated slot_idx");
        }
        if (sl.start_pos < 0 || sl.start_pos > rope_len_ ||
            sl.tokens.size() > 65535ULL ||
            static_cast<int>(sl.tokens.size()) > rope_len_ - sl.start_pos) {
            throw std::invalid_argument("DeepSeekV41Model::forward_batch_tokens: slice start_pos/seqlen out of bounds");
        }
    }
    int M = 0;
    offsets.assign(slices.size(), 0);
    flat_toks.clear();
    flat_pos.clear();
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        offsets[si] = M;
        const int len = static_cast<int>(sl.tokens.size());
        if (M > 65535 - len) {
            throw std::invalid_argument("DeepSeekV41Model::forward_batch_tokens: total batched tokens exceeds 65535");
        }
        auto& slot_st = batch_slots_[sl.slot_idx];
        slot_st.active_kv_source_layer = -1;
        slot_st.shared_topk_seqlen = 0;
        slot_st.shared_topk_sw_k = 0;
        slot_st.shared_topk_comp_k = 0;
        slot_st.shared_topk_sw_len = 0;
        slot_st.shared_cand_seqlen = 0;
        slot_st.shared_candidates_width = 0;
        auto& hist = slot_st.token_history;
        if (static_cast<int>(hist.size()) < sl.start_pos + len) hist.resize(sl.start_pos + len);
        for (int i = 0; i < len; ++i) {
            hist[sl.start_pos + i] = sl.tokens[i];
            flat_toks.push_back(sl.tokens[i]);
            flat_pos.push_back(sl.start_pos + i);
        }
        M += len;
    }
    return M;
}

std::future<void> DeepSeekV41Model::batch_start_engram_prefetch(
    const std::vector<BatchSlice>& slices,
    int total_tokens,
    std::vector<std::future<std::vector<uint16_t>>>& engram_prefetch) {
    std::future<void> eng_driver;
    if (engram_tables_.empty()) return eng_driver;

    auto promises = std::make_shared<std::vector<std::promise<std::vector<uint16_t>>>>(engram_tables_.size());
    engram_prefetch.resize(engram_tables_.size());
    bool any_open = false;
    for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
        if (engram_tables_[ei] && engram_tables_[ei]->is_open()) {
            engram_prefetch[ei] = (*promises)[ei].get_future();
            any_open = true;
        }
    }
    if (!any_open) return eng_driver;

    struct SliceHistSnap {
        std::vector<int32_t> hist;
        std::vector<uint8_t> img_mask;
        int local_start = 0;
        int len = 0;
    };
    std::vector<SliceHistSnap> snaps;
    snaps.reserve(slices.size());
    const int ngram_pad = std::max(0, cfg_.engram_max_ngram_size - 1);
    for (const auto& sl : slices) {
        const int len = static_cast<int>(sl.tokens.size());
        if (len == 0) continue;
        const auto& slot_ref = batch_slots_[sl.slot_idx];
        const auto& hist = slot_ref.token_history;
        const int win_base = std::max(0, sl.start_pos - ngram_pad);
        SliceHistSnap sh;
        sh.hist.assign(hist.begin() + win_base, hist.begin() + sl.start_pos + len);
        if (!slot_ref.image_mask_history.empty()) {
            sh.img_mask.assign(static_cast<size_t>(sl.start_pos + len - win_base), 0);
            const int mask_end = std::min(sl.start_pos + len, static_cast<int>(slot_ref.image_mask_history.size()));
            for (int p = win_base; p < mask_end; ++p) {
                sh.img_mask[static_cast<size_t>(p - win_base)] = slot_ref.image_mask_history[static_cast<size_t>(p)];
            }
        }
        sh.local_start = sl.start_pos - win_base;
        sh.len = len;
        snaps.push_back(std::move(sh));
    }
    eng_driver = submit_engram_task([this, promises, snaps = std::move(snaps), total_tokens]() {
        const int ncols = engram_hasher_.n_hash_cols();
        for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
            if (!engram_tables_[ei] || !engram_tables_[ei]->is_open()) continue;
            try {
                const bool wkv_sharded = (ei < engram_wkv_sharded_.size() && engram_wkv_sharded_[ei] != 0);
                const int local_cols = wkv_sharded ? (ncols / comm_->world_size()) : ncols;
                const int col_start = wkv_sharded ? (comm_->rank() * local_cols) : 0;
                std::vector<int64_t> all_ids(static_cast<size_t>(total_tokens) * local_cols);
                int dst_row = 0;
                std::vector<int64_t> h_slice;
                for (const auto& sh : snaps) {
                    engram_hasher_.compute_hashes(static_cast<int>(ei), sh.hist, sh.local_start, sh.len,
                                                  h_slice, sh.img_mask.empty() ? nullptr : &sh.img_mask);
                    for (int s = 0; s < sh.len; ++s) {
                        for (int c = 0; c < local_cols; ++c) {
                            all_ids[static_cast<size_t>(dst_row + s) * local_cols + c] =
                                h_slice[static_cast<size_t>(s) * ncols + col_start + c];
                        }
                    }
                    dst_row += sh.len;
                }
                std::vector<uint16_t> rows_bf16(all_ids.size() * cfg_.engram_head_dim);
                engram_tables_[ei]->lookup_bf16(all_ids.data(), all_ids.size(), rows_bf16.data());
                (*promises)[ei].set_value(std::move(rows_bf16));
            } catch (...) {
                (*promises)[ei].set_exception(std::current_exception());
            }
        }
    });
    return eng_driver;
}

void DeepSeekV41Model::batch_inject_engram_layer(
    int layer_id,
    int total_tokens,
    __nv_bfloat16* h_stream,
    std::vector<std::future<std::vector<uint16_t>>>& engram_prefetch) {
    const int eng_idx = cfg_.engram_index_for_layer(layer_id);
    if (eng_idx < 0 || eng_idx >= static_cast<int>(engram_prefetch.size()) || !engram_prefetch[eng_idx].valid()) return;

    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const int ncols = engram_hasher_.n_hash_cols();
    const bool wkv_sharded = (eng_idx < static_cast<int>(engram_wkv_sharded_.size()) && engram_wkv_sharded_[eng_idx] != 0);
    const int local_cols = wkv_sharded ? (ncols / comm_->world_size()) : ncols;
    std::vector<uint16_t> rows_bf16 = engram_prefetch[eng_idx].get();
    const auto& wkv_t = weights_->get(lp + "engram.wkv.weight");
    const int out_dim = (hc + 1) * D;
    const int in_dim = local_cols * cfg_.engram_head_dim;
    auto* eng_in = scratch_.alloc<__nv_bfloat16>(rows_bf16.size());
    auto* eng_kv = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * out_dim);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(eng_in, rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
    if (wkv_sharded && comm_->world_size() > 1) {
        if (use_bf16_rdma_) {
            kernels::launch_linear(eng_in, wkv_t, eng_kv, total_tokens, out_dim, in_dim, false, stream_);
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(eng_kv), static_cast<size_t>(total_tokens) * out_dim, stream_);
        } else {
            auto* eng_kv_f32 = scratch_.alloc<float>(static_cast<size_t>(total_tokens) * out_dim);
            kernels::launch_linear_f32_out(eng_in, wkv_t, eng_kv_f32, total_tokens, out_dim, in_dim, false, stream_);
            comm_->all_reduce_sum_f32(eng_kv_f32, static_cast<size_t>(total_tokens) * out_dim, stream_);
            kernels::launch_copy_f32_to_bf16(eng_kv, eng_kv_f32, static_cast<size_t>(total_tokens) * out_dim, stream_);
        }
    } else {
        kernels::launch_linear(eng_in, wkv_t, eng_kv, total_tokens, out_dim, in_dim, false, stream_);
    }
    kernels::launch_engram_gate_inject(
        h_stream, eng_kv,
        static_cast<const __nv_bfloat16*>(weights_->get(lp + "engram.q_weight").data),
        static_cast<const __nv_bfloat16*>(weights_->get(lp + "engram.k_weight").data),
        total_tokens, hc, D, cfg_.rms_norm_eps, stream_);
    scratch_.reset();
}

void DeepSeekV41Model::batch_run_eager_layer(int layer_id,
                                             int M,
                                             __nv_bfloat16* h_stream,
                                             float* pre_mix,
                                             const std::vector<BatchSlice>& slices,
                                             const std::vector<int>& offsets) {
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const std::string ap = lp + "attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    const int32_t* pos_dev = pos_dev_.as<int32_t>();

    auto* attn_pre  = scratch_.alloc<float>(static_cast<size_t>(M) * hc);
    auto* attn_post = scratch_.alloc<float>(static_cast<size_t>(M) * hc);
    auto* attn_comb = scratch_.alloc<float>(static_cast<size_t>(M) * hc * hc);
    auto* x_norm    = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * D);
    auto* sub_out   = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * D);
    auto* h_next    = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * hc * D);

    kernels::launch_hc_mixes_sinkhorn(
        h_stream,
        static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
        static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
        static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
        attn_pre, attn_post, attn_comb, M, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    detail::launch_hc_pre_rmsnorm_tensor(h_stream, pre_mix, weights_->get(lp + "attn_norm.weight"),
                                         x_norm, M, D, hc, cfg_.rms_norm_eps, stream_);

    auto* qr      = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * cfg_.q_lora_rank);
    auto* qr_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * cfg_.q_lora_rank);
    auto* q       = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * n_local_heads_ * cfg_.head_dim);
    auto* kv      = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * cfg_.head_dim);
    auto* kv_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * cfg_.head_dim);
    auto* attn_o  = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * n_local_heads_ * cfg_.head_dim);

    kernels::launch_linear(x_norm, weights_->get(ap + "wq_a.weight"), qr, M, cfg_.q_lora_rank, D, false, stream_);
    detail::launch_rmsnorm_tensor(qr, weights_->get(ap + "q_norm.weight"), qr_norm, M, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
    kernels::launch_linear(qr_norm, weights_->get(ap + "wq_b.weight"), q, M, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
    kernels::launch_apply_rope_tail(q, cos_tbl, sin_tbl, pos_dev, M, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    kernels::launch_linear(x_norm, weights_->get(ap + "wkv.weight"), kv, M, cfg_.head_dim, D, false, stream_);
    detail::launch_rmsnorm_tensor(kv, weights_->get(ap + "kv_norm.weight"), kv_norm, M, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
    kernels::launch_apply_rope_tail(kv_norm, cos_tbl, sin_tbl, pos_dev, M, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    kernels::launch_act_quant_fp8_inplace(kv_norm, M, cfg_.head_dim, stream_);

    run_attention_kv_batch(layer_id, x_norm, qr_norm, q, kv_norm, pos_dev, attn_o, M, n_local_heads_, slices, offsets);

    kernels::launch_apply_rope_tail(attn_o, cos_tbl, sin_tbl, pos_dev, M, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
    kernels::launch_act_quant_fp8_inplace(attn_o, M * n_local_heads_, cfg_.head_dim, stream_);
    const int group_in_dim = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
    auto* wo_mid = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * n_local_groups_ * cfg_.o_lora_rank);
    kernels::launch_grouped_wo_a_tensor(attn_o, weights_->get(ap + "wo_a.weight"), wo_mid, M, n_local_groups_, cfg_.o_lora_rank, group_in_dim, stream_);
    const auto& wo_b = weights_->get(ap + "wo_b.weight");
    if (tp_attn_ && !use_bf16_rdma_) {
        auto* pf32 = scratch_.alloc<float>(static_cast<size_t>(M) * D);
        kernels::launch_linear_f32_out(wo_mid, wo_b, pf32, M, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
        comm_->all_reduce_sum_f32(pf32, static_cast<size_t>(M) * D, stream_);
        kernels::launch_copy_f32_to_bf16(sub_out, pf32, static_cast<size_t>(M) * D, stream_);
    } else {
        kernels::launch_linear(wo_mid, wo_b, sub_out, M, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
        if (tp_attn_) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(sub_out), static_cast<size_t>(M) * D, stream_);
        }
    }
    kernels::launch_hc_post_bf16_update(sub_out, h_stream, attn_post, attn_comb, h_next, nullptr, nullptr, M, D, hc, stream_);

    auto* ffn_pre  = scratch_.alloc<float>(static_cast<size_t>(M) * hc);
    auto* ffn_post = scratch_.alloc<float>(static_cast<size_t>(M) * hc);
    auto* ffn_comb = scratch_.alloc<float>(static_cast<size_t>(M) * hc * hc);
    kernels::launch_hc_mixes_sinkhorn(
        h_next,
        static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
        ffn_pre, ffn_post, ffn_comb, M, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    detail::launch_hc_pre_rmsnorm_tensor(h_next, attn_pre, weights_->get(lp + "ffn_norm.weight"),
                                         x_norm, M, D, hc, cfg_.rms_norm_eps, stream_);
    run_moe(layer_id, x_norm, sub_out, M);
    kernels::launch_hc_post_bf16_update(sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre, M, D, hc, stream_);
}

std::vector<float> DeepSeekV41Model::batch_run_lm_head(int M,
                                                       int v_start,
                                                       bool all_logits,
                                                       const __nv_bfloat16* h_stream,
                                                       const float* pre_mix,
                                                       std::vector<int32_t>* out_greedy_ids,
                                                       int gpu_topk,
                                                       std::vector<kernels::TopKPair>* out_topk_pairs) {
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    scratch_.reset();
    auto* normed = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * D);
    detail::launch_hc_pre_rmsnorm_tensor(h_stream, pre_mix, weights_->get("norm.weight"),
                                         normed, M, D, hc, cfg_.rms_norm_eps, stream_);

    const auto& head_w = weights_->get("head.weight");
    const int local_v = static_cast<int>(head_w.shape[0]);
    const int n_out = all_logits ? M : 1;
    if (logits_local_.bytes() < static_cast<size_t>(n_out) * local_v * sizeof(float)) {
        logits_local_.allocate(static_cast<size_t>(n_out) * local_v * sizeof(float));
    }
    const __nv_bfloat16* head_in = all_logits ? normed : (normed + static_cast<size_t>(M - 1) * D);
    kernels::launch_linear_f32_out(head_in, head_w, logits_local_.as<float>(), n_out, local_v, D, false, stream_);

    if (out_greedy_ids != nullptr) {
        const int hs = (local_v < cfg_.vocab_size) ? v_start : 0;
        *out_greedy_ids = distributed_argmax_f32(logits_local_.as<float>(), n_out, local_v, hs);
        return {};
    }
    if (out_topk_pairs != nullptr && gpu_topk > 0) {
        const int hs = (local_v < cfg_.vocab_size) ? v_start : 0;
        *out_topk_pairs = distributed_topk_f32(logits_local_.as<float>(), n_out, local_v, hs, gpu_topk);
        return {};
    }
    std::vector<float> logits(static_cast<size_t>(n_out) * cfg_.vocab_size);
    if (local_v < cfg_.vocab_size && comm_->world_size() > 1) {
        if (logits_full_.bytes() < static_cast<size_t>(n_out) * cfg_.vocab_size * sizeof(float)) {
            logits_full_.allocate(static_cast<size_t>(n_out) * cfg_.vocab_size * sizeof(float));
        }
        for (int s = 0; s < n_out; ++s) {
            comm_->all_gather_f32(logits_local_.as<float>() + static_cast<size_t>(s) * local_v,
                                  logits_full_.as<float>() + static_cast<size_t>(s) * cfg_.vocab_size,
                                  local_v, stream_);
        }
        SPARK_CUDA_CHECK(cudaMemcpyAsync(logits.data(), logits_full_.data(), logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    } else {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(logits.data(), logits_local_.data(), logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return logits;
}

std::vector<float> DeepSeekV41Model::forward_batch_tokens(const std::vector<BatchSlice>& slices,
                                                          bool all_logits,
                                                          bool capture_main_hidden_dev,
                                                          std::vector<int32_t>* out_greedy_ids,
                                                          int gpu_topk,
                                                          std::vector<kernels::TopKPair>* out_topk_pairs) {
    batch_host_off_ = 0;
    std::vector<int> offsets;
    std::vector<int32_t> flat_toks;
    std::vector<int32_t> flat_pos;
    const int M = batch_prepare_flat_inputs(slices, offsets, flat_toks, flat_pos);
    if (M == 0) {
        if (out_greedy_ids) out_greedy_ids->clear();
        if (out_topk_pairs) out_topk_pairs->clear();
        return {};
    }

    std::vector<std::future<std::vector<uint16_t>>> engram_prefetch;
    std::future<void> eng_driver = batch_start_engram_prefetch(slices, M, engram_prefetch);
    detail::PrefetchFutureGuard prefetch_guard{eng_driver};

    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    if (h_buf_.bytes() < static_cast<size_t>(M) * hc * D * sizeof(__nv_bfloat16) ||
        pre_mix_buf_.bytes() < static_cast<size_t>(M) * hc * sizeof(float)) {
        invalidate_decode_graphs();
        if (h_buf_.bytes() < static_cast<size_t>(M) * hc * D * sizeof(__nv_bfloat16)) {
            h_buf_.allocate(static_cast<size_t>(M) * hc * D * sizeof(__nv_bfloat16));
        }
        if (pre_mix_buf_.bytes() < static_cast<size_t>(M) * hc * sizeof(float)) {
            pre_mix_buf_.allocate(static_cast<size_t>(M) * hc * sizeof(float));
        }
    }
    if (pos_dev_.bytes() < static_cast<size_t>(M) * sizeof(int32_t)) {
        invalidate_decode_graphs();
        pos_dev_.allocate(static_cast<size_t>(M) * sizeof(int32_t));
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(pos_dev_.data(), flat_pos.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    scratch_.reset();
    auto* tok_dev = scratch_.alloc<int32_t>(M);
    auto* emb_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * D);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(tok_dev, flat_toks.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    int v_start = 0, v_count = 0;
    ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), v_start, v_count);
    const auto& emb_w = weights_->get("embed.weight");
    const bool emb_sharded = (emb_w.shape[0] < cfg_.vocab_size);
    kernels::launch_parallel_embedding(
        tok_dev, static_cast<const __nv_bfloat16*>(emb_w.data), emb_dev,
        M, D, emb_sharded ? v_start : 0, emb_sharded ? v_count : cfg_.vocab_size, stream_);
    if (emb_sharded && comm_->world_size() > 1) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(emb_dev), static_cast<size_t>(M) * D, stream_);
    }
    auto* h_stream = h_buf_.as<__nv_bfloat16>();
    auto* pre_mix = pre_mix_buf_.as<float>();
    kernels::launch_broadcast_hc_init(emb_dev, h_stream, pre_mix, M, D, hc, stream_);

    const bool capture_main = (capture_main_hidden_dev && has_dspark_ && !cfg_.dspark_target_layer_ids.empty());
    const int n_targets = static_cast<int>(cfg_.dspark_target_layer_ids.size());
    if (capture_main) {
        const size_t need_mh = static_cast<size_t>(M) * n_targets * D * sizeof(__nv_bfloat16);
        if (main_hidden_dev_.bytes() < need_mh) main_hidden_dev_.allocate(need_mh);
    }

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (capture_main) {
            for (int ti = 0; ti < n_targets; ++ti) {
                if (cfg_.dspark_target_layer_ids[ti] == l) {
                    kernels::launch_hc_mean_capture(h_stream, main_hidden_dev_.as<__nv_bfloat16>(), M, D, hc, n_targets, ti, stream_);
                }
            }
        }
        scratch_.reset();
        batch_inject_engram_layer(l, M, h_stream, engram_prefetch);
        if (try_run_layer_segmented(l, h_stream, pre_mix, M, 0, &slices, &offsets)) continue;
        batch_run_eager_layer(l, M, h_stream, pre_mix, slices, offsets);
    }

    return batch_run_lm_head(M, v_start, all_logits, h_stream, pre_mix,
                             out_greedy_ids, gpu_topk, out_topk_pairs);
}

}  // namespace spark
