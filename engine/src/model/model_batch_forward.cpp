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
            kc.index_k.allocate(static_cast<size_t>(comp_slots) * detail::index_k_row_bytes(cfg_));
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
        const size_t mtp_rows = static_cast<size_t>(cfg_.sliding_window) + static_cast<size_t>(std::max(1, cfg_.dspark_block_size));
        st.mtp_window_kv.resize(cfg_.num_nextn_predict_layers);
        for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
            st.mtp_window_kv[m].allocate(mtp_rows * cfg_.head_dim * sizeof(__nv_bfloat16));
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
    std::vector<std::future<EngramPrefetchResult>>& engram_prefetch) {
    std::future<void> eng_driver;
    if (engram_tables_.empty()) return eng_driver;

    auto promises = std::make_shared<std::vector<std::promise<EngramPrefetchResult>>>(engram_tables_.size());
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
        const int out_dim = (cfg_.hc_mult + 1) * cfg_.hidden_size;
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
                    engram_hasher_.compute_hashes_sharded(static_cast<int>(ei), sh.hist, sh.local_start, sh.len,
                                                          col_start, local_cols, h_slice,
                                                          sh.img_mask.empty() ? nullptr : &sh.img_mask);
                    std::memcpy(all_ids.data() + static_cast<size_t>(dst_row) * local_cols,
                                h_slice.data(), h_slice.size() * sizeof(int64_t));
                    dst_row += sh.len;
                }
                const int in_dim = local_cols * cfg_.engram_head_dim;
                const int lid = (ei < cfg_.engram_layer_ids.size()) ? cfg_.engram_layer_ids[ei] : -1;
                const auto* wkv_ptr = (lid >= 0) ? weights_->find("layers." + std::to_string(lid) + ".engram.wkv.weight") : nullptr;
                const bool use_raw_mxfp8 = (total_tokens >= 32 && wkv_ptr && wkv_ptr->dtype == TensorDType::MXFP8_UE8M0 &&
                                            engram_tables_[ei]->is_mxfp8() && (in_dim % 64) == 0 && out_dim >= 128 &&
                                            (use_bf16_rdma_ || !wkv_sharded || comm_->world_size() == 1));
                EngramPrefetchResult res;
                if (use_raw_mxfp8) {
                    res.is_mxfp8 = true;
                    res.fp8.resize(all_ids.size() * cfg_.engram_head_dim);
                    res.sc.resize(all_ids.size() * (cfg_.engram_head_dim / 32));
                    engram_tables_[ei]->lookup_raw_mxfp8(all_ids.data(), all_ids.size(), res.fp8.data(), res.sc.data());
                } else {
                    res.bf16.resize(all_ids.size() * cfg_.engram_head_dim);
                    engram_tables_[ei]->lookup_bf16(all_ids.data(), all_ids.size(), res.bf16.data());
                }
                (*promises)[ei].set_value(std::move(res));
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
    std::vector<std::future<EngramPrefetchResult>>& engram_prefetch) {
    const int eng_idx = cfg_.engram_index_for_layer(layer_id);
    if (eng_idx < 0 || eng_idx >= static_cast<int>(engram_prefetch.size()) || !engram_prefetch[eng_idx].valid()) return;

    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const int ncols = engram_hasher_.n_hash_cols();
    const bool wkv_sharded = (eng_idx < static_cast<int>(engram_wkv_sharded_.size()) && engram_wkv_sharded_[eng_idx] != 0);
    const int local_cols = wkv_sharded ? (ncols / comm_->world_size()) : ncols;
    EngramPrefetchResult res = engram_prefetch[eng_idx].get();
    const auto& wkv_t = weights_->get(lp + "engram.wkv.weight");
    const int out_dim = (hc + 1) * D;
    const int in_dim = local_cols * cfg_.engram_head_dim;
    auto* eng_kv = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * out_dim);
    auto copy_h2d_staged = [&](void* dst, const void* src, size_t bytes) {
        if (bytes <= (2ULL * 1024ULL * 1024ULL)) {
            uint8_t* pin = alloc_batch_host_staging(bytes);
            std::memcpy(pin, src, bytes);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, pin, bytes, cudaMemcpyHostToDevice, stream_));
        } else {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
        }
    };
    if (res.is_mxfp8) {
        auto* d_fp8 = scratch_.alloc<uint8_t>(res.fp8.size());
        auto* d_sc  = scratch_.alloc<uint8_t>(res.sc.size());
        copy_h2d_staged(d_fp8, res.fp8.data(), res.fp8.size());
        copy_h2d_staged(d_sc, res.sc.data(), res.sc.size());
        if (!kernels::launch_linear_mxfp8_prequant(d_fp8, d_sc, wkv_t, eng_kv, total_tokens, out_dim, in_dim, false, stream_)) {
            throw std::runtime_error("batch_inject_engram_layer: launch_linear_mxfp8_prequant failed");
        }
        if (wkv_sharded && comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(eng_kv), static_cast<size_t>(total_tokens) * out_dim, stream_);
        }
    } else {
        auto* eng_in = scratch_.alloc<__nv_bfloat16>(res.bf16.size());
        copy_h2d_staged(eng_in, res.bf16.data(), res.bf16.size() * sizeof(uint16_t));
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

    const auto& wq_a = weights_->get(ap + "wq_a.weight");
    const auto& wkv = weights_->get(ap + "wkv.weight");
    uint8_t *x_fp8 = nullptr, *x_sc = nullptr;
    if (M >= 64 && wq_a.dtype == TensorDType::MXFP8_UE8M0 && wkv.dtype == TensorDType::MXFP8_UE8M0 && (D % 64) == 0) {
        x_fp8 = scratch_.alloc<uint8_t>(static_cast<size_t>(M) * D);
        x_sc = scratch_.alloc<uint8_t>(static_cast<size_t>(M) * (D / 32));
        kernels::launch_quant_bf16_to_mxfp8_gemm_act(x_norm, x_fp8, x_sc, M, D, stream_);
    }
    if (!x_fp8 || !kernels::launch_linear_mxfp8_prequant(x_fp8, x_sc, wq_a, qr, M, cfg_.q_lora_rank, D, false, stream_)) {
        kernels::launch_linear(x_norm, wq_a, qr, M, cfg_.q_lora_rank, D, false, stream_);
    }
    detail::launch_rmsnorm_tensor(qr, weights_->get(ap + "q_norm.weight"), qr_norm, M, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
    kernels::launch_linear(qr_norm, weights_->get(ap + "wq_b.weight"), q, M, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
    kernels::launch_apply_rope_tail(q, cos_tbl, sin_tbl, pos_dev, M, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    if (!x_fp8 || !kernels::launch_linear_mxfp8_prequant(x_fp8, x_sc, wkv, kv, M, cfg_.head_dim, D, false, stream_)) {
        kernels::launch_linear(x_norm, wkv, kv, M, cfg_.head_dim, D, false, stream_);
    }
    detail::launch_rmsnorm_rope_fp8_tensor(kv, weights_->get(ap + "kv_norm.weight"),
                                           cos_tbl, sin_tbl, pos_dev, kv_norm, M,
                                           cfg_.head_dim, cfg_.qk_rope_head_dim, cfg_.rms_norm_eps,
                                           true, stream_, rope_len_);

    run_attention_kv_batch(layer_id, x_norm, qr_norm, q, kv_norm, pos_dev, attn_o, M, n_local_heads_, slices, offsets);

    kernels::launch_rope_inv_fp8_inplace(attn_o, cos_tbl, sin_tbl, pos_dev, M, n_local_heads_,
                                         cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
    const int group_in_dim = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
    auto* wo_mid = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * n_local_groups_ * cfg_.o_lora_rank);
    kernels::launch_grouped_wo_a_tensor(attn_o, weights_->get(ap + "wo_a.weight"), wo_mid, M, n_local_groups_, cfg_.o_lora_rank, group_in_dim, stream_);
    auto* ffn_pre  = scratch_.alloc<float>(static_cast<size_t>(M) * hc);
    auto* ffn_post = scratch_.alloc<float>(static_cast<size_t>(M) * hc);
    auto* ffn_comb = scratch_.alloc<float>(static_cast<size_t>(M) * hc * hc);
    const bool overlap_strips = (M >= 128 && tp_attn_ && use_bf16_rdma_ && comm_->world_size() > 1 && !profile_enabled_);
    if (overlap_strips) {
        run_attn_mhc_ffn_transition(layer_id, M, wo_mid, sub_out, h_stream, attn_pre, attn_post, attn_comb,
                                    h_next, x_norm, ffn_pre, ffn_post, ffn_comb);
    } else {
        const auto& wo_b = weights_->get(ap + "wo_b.weight");
        const auto& fnw = weights_->get(lp + "ffn_norm.weight");
        if (tp_attn_ && !use_bf16_rdma_) {
            auto* pf32 = scratch_.alloc<float>(static_cast<size_t>(M) * D);
            kernels::launch_linear_f32_out(wo_mid, wo_b, pf32, M, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
            comm_->all_reduce_sum_f32(pf32, static_cast<size_t>(M) * D, stream_);
            kernels::launch_hc_post_f32_pre_rmsnorm(
                pf32, h_stream, attn_post, attn_comb, h_next, nullptr, nullptr, attn_pre,
                detail::as_bf16_weight(fnw), detail::as_f32_weight(fnw), x_norm, M, D, hc, cfg_.rms_norm_eps, stream_);
        } else {
            kernels::launch_linear(wo_mid, wo_b, sub_out, M, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
            if (tp_attn_) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(sub_out), static_cast<size_t>(M) * D, stream_);
            }
            kernels::launch_hc_post_bf16_pre_rmsnorm(
                sub_out, h_stream, attn_post, attn_comb, h_next, nullptr, nullptr, attn_pre,
                detail::as_bf16_weight(fnw), detail::as_f32_weight(fnw), x_norm, M, D, hc, cfg_.rms_norm_eps, stream_);
        }
        kernels::launch_hc_mixes_sinkhorn(
            h_next,
            static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
            static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
            static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
            ffn_pre, ffn_post, ffn_comb, M, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    }

    if (overlap_strips) {
        const int moe_strip = std::max(128, (((M + 3) / 4) + 127) & ~127);
        std::vector<Communicator::AsyncCommHandle> moe_ar_handles;
        run_moe(layer_id, x_norm, sub_out, M, false, 0, nullptr, &moe_ar_handles, moe_strip);
        run_moe_mhc_post_transition(layer_id, M, moe_strip, moe_ar_handles, sub_out, h_next,
                                    ffn_pre, ffn_post, ffn_comb, h_stream, pre_mix, nullptr, false);
    } else {
        run_moe(layer_id, x_norm, sub_out, M);
        kernels::launch_hc_post_bf16_update(sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre, M, D, hc, stream_);
    }
}

std::vector<float> DeepSeekV41Model::batch_run_lm_head(int M,
                                                       int v_start,
                                                       bool all_logits,
                                                       const __nv_bfloat16* h_stream,
                                                       const float* pre_mix,
                                                       std::vector<int32_t>* out_greedy_ids,
                                                       int gpu_topk,
                                                       std::vector<kernels::TopKPair>* out_topk_pairs,
                                                       const std::vector<int>* logit_rows) {
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    scratch_.reset();
    int n_out = all_logits ? M : 1;
    const __nv_bfloat16* head_in = nullptr;
    if (logit_rows != nullptr) {
        n_out = static_cast<int>(logit_rows->size());
        if (n_out <= 0) {
            if (out_greedy_ids) out_greedy_ids->clear();
            if (out_topk_pairs) out_topk_pairs->clear();
            return {};
        }
        auto* gather_h = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(n_out) * hc * D);
        auto* gather_pm = scratch_.alloc<float>(static_cast<size_t>(n_out) * hc);
        auto* ridx_dev = scratch_.alloc<int32_t>(n_out);
        const size_t ridx_b = static_cast<size_t>(n_out) * sizeof(int32_t);
        auto* ridx_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(ridx_b));
        for (int i = 0; i < n_out; ++i) ridx_pin[i] = static_cast<int32_t>((*logit_rows)[static_cast<size_t>(i)]);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(ridx_dev, ridx_pin, ridx_b, cudaMemcpyHostToDevice, stream_));
        kernels::launch_gather_bf16_f32_rows(h_stream, pre_mix, ridx_dev, gather_h, gather_pm, n_out, hc * D, hc, stream_);
        auto* normed = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(n_out) * D);
        detail::launch_hc_pre_rmsnorm_tensor(gather_h, gather_pm, weights_->get("norm.weight"),
                                             normed, n_out, D, hc, cfg_.rms_norm_eps, stream_);
        head_in = normed;
    } else {
        auto* normed = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * D);
        detail::launch_hc_pre_rmsnorm_tensor(h_stream, pre_mix, weights_->get("norm.weight"),
                                             normed, M, D, hc, cfg_.rms_norm_eps, stream_);
        head_in = all_logits ? normed : (normed + static_cast<size_t>(M - 1) * D);
    }

    const auto& head_w = weights_->get("head.weight");
    const int local_v = static_cast<int>(head_w.shape[0]);
    if (logits_local_.bytes() < static_cast<size_t>(n_out) * local_v * sizeof(float)) {
        invalidate_decode_graphs();
        logits_local_.allocate(static_cast<size_t>(n_out) * local_v * sizeof(float));
    }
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
                                                          std::vector<kernels::TopKPair>* out_topk_pairs,
                                                          const std::vector<int>* logit_rows) {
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

    std::vector<std::future<EngramPrefetchResult>> engram_prefetch;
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
    const size_t m_i32_b = static_cast<size_t>(M) * sizeof(int32_t);
    auto* pos_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(m_i32_b));
    std::memcpy(pos_pin, flat_pos.data(), m_i32_b);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(pos_dev_.data(), pos_pin, m_i32_b, cudaMemcpyHostToDevice, stream_));

    scratch_.reset();
    auto* tok_dev = scratch_.alloc<int32_t>(M);
    auto* emb_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * D);
    auto* tok_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(m_i32_b));
    std::memcpy(tok_pin, flat_toks.data(), m_i32_b);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(tok_dev, tok_pin, m_i32_b, cudaMemcpyHostToDevice, stream_));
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
        if (main_hidden_dev_.bytes() < need_mh) {
            invalidate_decode_graphs();
            main_hidden_dev_.allocate(need_mh);
        }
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
                             out_greedy_ids, gpu_topk, out_topk_pairs, logit_rows);
}

int DeepSeekV41Model::batch_match_and_restore_radix(const BatchRequest& req,
                                                    BatchActiveSlot& a,
                                                    bool slot_use_radix) {
    const int block_toks = radix_cache_ ? radix_cache_->block_tokens() : 4;
    int matched_len = 0;
    std::shared_ptr<const RadixKVSnapshot> matched_snap;
    if (slot_use_radix && a.prompt_len > block_toks) {
        auto [mlen, snap] = radix_cache_->match_prefix(req.prompt_tokens, a.use_spec, cfg_.sliding_window);
        if (snap != nullptr && mlen > 0) { matched_len = mlen; matched_snap = std::move(snap); }
    }
    if (comm_->world_size() > 1 && slot_use_radix) {
        std::vector<int32_t> all_mlen(static_cast<size_t>(comm_->world_size()), 0);
        int32_t local_mlen = matched_len;
        comm_->all_gather_bytes_host(&local_mlen, all_mlen.data(), sizeof(int32_t));
        for (int r = 1; r < comm_->world_size(); ++r) {
            if (all_mlen[static_cast<size_t>(r)] != all_mlen[0]) { matched_len = 0; matched_snap.reset(); break; }
        }
    }
    if (matched_len > 0 && matched_snap) {
        a.matched_snap = matched_snap;
        restore_kv_snapshot(*matched_snap, req.prompt_tokens);
        if (a.use_spec && !matched_snap->has_mtp_kv) {
            for (auto& mkv : mtp_window_kv_) mkv.zero(stream_);
        }
        a.cached_prompt_tokens = matched_len;
    } else {
        matched_len = 0;
        reset_kv_cache();
    }
    return matched_len;
}

bool DeepSeekV41Model::batch_prefill_admitted_slot(const BatchRequest& req,
                                                   BatchActiveSlot& a,
                                                   bool slot_use_radix,
                                                   const std::function<bool(int)>& should_stop_slot,
                                                   std::vector<float>& logits,
                                                   std::vector<int32_t>& greedy_ids,
                                                   std::vector<kernels::TopKPair>& topk_pairs,
                                                   bool& prefill_cancelled) {
    const int block_toks = radix_cache_ ? radix_cache_->block_tokens() : 4;
    const size_t mh_stride = static_cast<size_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size;
    const int max_prefill_chunk = std::min(std::max(1, max_prefill_chunk_), cfg_.runtime_max_seq_len);
    const bool is_greedy = (a.params.temperature <= 0.0f);
    const int slot_gpu_topk = (!is_greedy && a.params.top_k >= 1 && a.params.top_k <= kMaxGpuSampleTopK)
                                  ? std::min(cfg_.vocab_size, a.params.top_k) : 0;
    bool aborted_1rank = false;
    SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
    int matched_len = batch_match_and_restore_radix(req, a, slot_use_radix);
    if (a.is_prefilling && (a.prompt_len - matched_len) > 512) {
        a.prefill_pos = matched_len;
        a.prefill_matched_len = matched_len;
        a.prefill_use_radix = slot_use_radix;
        return true;
    }
    a.is_prefilling = false;

    std::vector<int> seg_ends;
    if (slot_use_radix && a.params.prefix_hint_len >= block_toks) {
        const int hint_end = (a.params.prefix_hint_len / block_toks) * block_toks;
        if (hint_end > matched_len && hint_end < a.prompt_len) seg_ends.push_back(hint_end);
    }
    seg_ends.push_back(a.prompt_len);
    const int prompt_aligned = (a.prompt_len / block_toks) * block_toks;
    const int pre_gen_aligned = (a.prompt_len > 3) ? (((a.prompt_len - 3) / block_toks) * block_toks) : 0;
    const int block_pad = std::max(block_toks + 4, 8);

    int ppos = matched_len, last_cap_rows = 0;
    for (int seg_end : seg_ends) {
        if (seg_end <= ppos) continue;
        while (ppos < seg_end) {
            if (comm_->world_size() == 1 && should_stop_slot && should_stop_slot(a.req_idx)) {
                aborted_1rank = true;
                break;
            }
            const int step_end = detail::compute_prefill_step_end(ppos, seg_end, max_prefill_chunk);
            std::vector<int32_t> chunk(req.prompt_tokens.begin() + ppos, req.prompt_tokens.begin() + step_end);
            const int c_len = static_cast<int>(chunk.size());
            const bool is_last = (step_end == a.prompt_len);
            if (is_last && comm_->world_size() > 1 && comm_->rank() == 0 &&
                should_stop_slot && should_stop_slot(a.req_idx)) {
                prefill_cancelled = true;
            }
            const bool need_seed = a.use_spec && mh_stride > 0 &&
                                   (is_last || (slot_use_radix && step_end == seg_end) ||
                                    (prompt_aligned - step_end) < cfg_.sliding_window + block_pad);
            {
                detail::ArgmaxCancelGuard cancel_guard((is_greedy || slot_gpu_topk > 0) && is_last && prefill_cancelled);
                logits = forward_internal(chunk, ppos, false, need_seed,
                                          (is_greedy && is_last) ? &greedy_ids : nullptr, nullptr,
                                          (slot_gpu_topk > 0 && is_last) ? slot_gpu_topk : 0,
                                          (slot_gpu_topk > 0 && is_last) ? &topk_pairs : nullptr,
                                          is_last);
                if (is_last && (is_greedy || slot_gpu_topk > 0) && detail::last_argmax_saw_cancel()) {
                    prefill_cancelled = true;
                }
            }
            last_cap_rows = std::min(c_len, std::max(1, cfg_.sliding_window + block_pad));
            if (!is_last && need_seed) {
                run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(),
                                            ppos + (c_len - last_cap_rows), last_cap_rows);
            } else if (is_last) {
                a.pending_seed_ppos = ppos;
                a.pending_last_cap_rows = last_cap_rows;
                a.pending_slot_use_radix = slot_use_radix;
                if (slot_use_radix && !prefill_cancelled) {
                    const int first_s = (pre_gen_aligned > matched_len) ? pre_gen_aligned : 0;
                    const int second_s = (prompt_aligned > std::max(matched_len, first_s)) ? prompt_aligned : 0;
                    a.pending_radix_pre_len = first_s;
                    a.pending_radix_snap_len = second_s;
                }
            }
            ppos = step_end;
        }
        if (aborted_1rank) break;
        if (seg_end < a.prompt_len && slot_use_radix && !prefill_cancelled &&
            ppos > matched_len && (ppos % block_toks == 0)) {
            const bool has_mtp = (a.use_spec && mh_stride > 0 && last_cap_rows > 0);
            std::vector<uint16_t> mh_snap(has_mtp ? mh_stride : 0u);
            if (has_mtp) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    mh_snap.data(),
                    main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(last_cap_rows - 1) * mh_stride,
                    mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
            }
            auto stored = radix_cache_->insert_prefix(req.prompt_tokens,
                                        capture_kv_snapshot(ppos, mh_snap.empty() ? nullptr : &mh_snap,
                                                            has_mtp, a.matched_snap.get()));
            if (stored) a.matched_snap = std::move(stored);
            matched_len = ppos;
        }
    }
    return !aborted_1rank;
}

void DeepSeekV41Model::batch_commit_prompt_radix(const BatchRequest& req, BatchActiveSlot& a) {
    const size_t mh_stride = static_cast<size_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size;
    const int last_cap_rows = a.pending_last_cap_rows;
    const int pre_len = a.pending_radix_pre_len;
    const int snap_len = a.pending_radix_snap_len;
    a.pending_radix_pre_len = 0;
    a.pending_radix_snap_len = 0;
    a.pending_last_cap_rows = 0;
    if (last_cap_rows <= 0 && pre_len <= 0 && snap_len <= 0) return;

    SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
    const int c_len = a.prompt_len - a.pending_seed_ppos;
    int seed_stop = a.prompt_len;
    if (pre_len > 0 && (a.prompt_len - pre_len) < last_cap_rows) seed_stop = pre_len;
    else if (snap_len > 0 && (a.prompt_len - snap_len) < last_cap_rows) seed_stop = snap_len;

    int seeded_to = a.prompt_len;
    if (a.use_spec && mh_stride > 0 && last_cap_rows > 0) {
        const int diff = a.prompt_len - seed_stop;
        const int seed_n = (diff > 0 && diff < last_cap_rows) ? (last_cap_rows - diff) : last_cap_rows;
        run_dspark_prefill_seed_dev(
            main_hidden_dev_.as<__nv_bfloat16>(), a.pending_seed_ppos + (c_len - last_cap_rows), seed_n);
        seeded_to = (diff > 0 && diff < last_cap_rows) ? seed_stop : a.prompt_len;
    }

    auto commit_one = [&](int target_len) {
        if (target_len <= 0 || !a.pending_slot_use_radix) return;
        const int diff = a.prompt_len - target_len;
        const bool can_mtp = (a.use_spec && mh_stride > 0 && diff >= 0 && diff < last_cap_rows);
        if (can_mtp && target_len > seeded_to) {
            const int adv = target_len - seeded_to;
            const int row_off = last_cap_rows - (a.prompt_len - seeded_to);
            run_dspark_prefill_seed_dev(
                main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(row_off) * mh_stride,
                seeded_to, adv);
            seeded_to = target_len;
        }
        const bool exact_mtp = (can_mtp && seeded_to == target_len);
        std::vector<uint16_t> mh_snap;
        if (exact_mtp) {
            mh_snap.resize(mh_stride);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                mh_snap.data(),
                main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(last_cap_rows - 1 - diff) * mh_stride,
                mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
        }
        auto stored = radix_cache_->insert_prefix(
            req.prompt_tokens, capture_kv_snapshot(target_len, mh_snap.empty() ? nullptr : &mh_snap,
                                                   exact_mtp, a.matched_snap.get()));
        if (stored) a.matched_snap = std::move(stored);
    };

    commit_one(pre_len);
    commit_one(snap_len);

    if (a.use_spec && mh_stride > 0 && seeded_to < a.prompt_len && last_cap_rows > 0) {
        const int rem = a.prompt_len - seeded_to;
        if (rem > 0 && rem <= last_cap_rows) {
            run_dspark_prefill_seed_dev(
                main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(last_cap_rows - rem) * mh_stride,
                seeded_to, rem);
        }
    }
}

}  // namespace spark
