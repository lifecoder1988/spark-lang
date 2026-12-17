#include "spark/model.hpp"
#include "spark/kernels.cuh"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spark {

void DeepSeekV41Model::ensure_batch_slot(int slot_idx) {
    if (static_cast<int>(batch_slots_.size()) <= slot_idx) {
        batch_slots_.resize(slot_idx + 1);
    }
    SeqKVState& st = batch_slots_[slot_idx];
    if (st.allocated) return;
    const int max_seq = cfg_.runtime_max_seq_len;
    const int max_chunk = std::min(512, max_seq);
    const int win_cap = window_ring_cap();
    st.kv_caches.resize(cfg_.num_hidden_layers);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& kc = st.kv_caches[l];
        kc.window_kv.allocate(static_cast<size_t>(win_cap) * cfg_.head_dim * sizeof(__nv_bfloat16));
        kc.window_kv.zero(stream_);
        if (cfg_.is_kv_source(l)) {
            int ratio = std::max(1, cfg_.compress_ratio(l));
            int comp_slots = std::max(1, max_seq / ratio);
            kc.comp_kv_fp4.allocate(static_cast<size_t>(comp_slots) * (cfg_.head_dim / 2));
            kc.comp_kv_scale.allocate(static_cast<size_t>(comp_slots) * (cfg_.head_dim / 16));
            kc.index_k.allocate(static_cast<size_t>(comp_slots) * cfg_.index_head_dim * sizeof(__nv_bfloat16));
            if (ratio > 1) {
                kc.comp_kv_state.assign(static_cast<size_t>(ratio) * cfg_.head_dim, 0.0f);
                kc.comp_score_state.assign(static_cast<size_t>(ratio) * cfg_.head_dim, -1e30f);
                if (ratio == 2) {
                    kc.comp_kv_ring_dev.allocate(8ULL * cfg_.head_dim * sizeof(float));
                    kc.comp_score_ring_dev.allocate(8ULL * cfg_.head_dim * sizeof(float));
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
    std::swap(active_kv_source_layer_, st.active_kv_source_layer);
    std::swap(shared_topk_idxs_dev_, st.shared_topk_idxs_dev);
    std::swap(shared_topk_seqlen_, st.shared_topk_seqlen);
    std::swap(shared_topk_comp_k_, st.shared_topk_comp_k);
    std::swap(shared_cand_mask_dev_, st.shared_cand_mask_dev);
    std::swap(shared_cand_seqlen_, st.shared_cand_seqlen);
    std::swap(shared_candidates_width_, st.shared_candidates_width);
}

std::vector<float> DeepSeekV41Model::forward_batch_tokens(const std::vector<BatchSlice>& slices,
                                                          bool all_logits,
                                                          bool capture_main_hidden_dev,
                                                          std::vector<int32_t>* out_greedy_ids) {
    int M = 0;
    std::vector<int> offsets(slices.size(), 0);
    std::vector<int32_t> flat_toks;
    std::vector<int32_t> flat_pos;
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        offsets[si] = M;
        int len = static_cast<int>(sl.tokens.size());
        auto& slot_st = batch_slots_[sl.slot_idx];
        slot_st.active_kv_source_layer = -1;
        slot_st.shared_topk_seqlen = 0;
        slot_st.shared_topk_comp_k = 0;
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
    if (M == 0) {
        if (out_greedy_ids) out_greedy_ids->clear();
        return {};
    }

    // Sequential L1-first async Engram NVMe prefetch across ALL slices in one concatenated batch!
    // Snapshot each slice's tiny n-gram token window by value before launching std::async so
    // concurrent swap_in_slot() on the main thread can never race with token_history reads!
    std::vector<std::future<std::vector<uint16_t>>> engram_prefetch;
    std::future<void> eng_driver;
    if (!engram_tables_.empty()) {
        auto promises = std::make_shared<std::vector<std::promise<std::vector<uint16_t>>>>(engram_tables_.size());
        engram_prefetch.resize(engram_tables_.size());
        bool any_open = false;
        for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
            if (engram_tables_[ei] && engram_tables_[ei]->is_open()) {
                engram_prefetch[ei] = (*promises)[ei].get_future();
                any_open = true;
            }
        }
        if (any_open) {
            struct SliceHistSnap {
                std::vector<int32_t> hist;
                int local_start = 0;
                int len = 0;
            };
            std::vector<SliceHistSnap> snaps;
            snaps.reserve(slices.size());
            const int ngram_pad = std::max(0, cfg_.engram_max_ngram_size - 1);
            for (const auto& sl : slices) {
                int len = static_cast<int>(sl.tokens.size());
                if (len == 0) continue;
                const auto& hist = batch_slots_[sl.slot_idx].token_history;
                int win_base = std::max(0, sl.start_pos - ngram_pad);
                SliceHistSnap sh;
                sh.hist.assign(hist.begin() + win_base, hist.begin() + sl.start_pos + len);
                sh.local_start = sl.start_pos - win_base;
                sh.len = len;
                snaps.push_back(std::move(sh));
            }
            eng_driver = std::async(std::launch::async, [this, promises, snaps = std::move(snaps), M]() {
                const int ncols = engram_hasher_.n_hash_cols();
                for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
                    if (!engram_tables_[ei] || !engram_tables_[ei]->is_open()) continue;
                    try {
                        const bool wkv_sharded = (ei < engram_wkv_sharded_.size() && engram_wkv_sharded_[ei] != 0);
                        const int local_cols = wkv_sharded ? (ncols / 2) : ncols;
                        const int col_start = wkv_sharded ? (comm_->rank() * local_cols) : 0;
                        std::vector<int64_t> all_ids(static_cast<size_t>(M) * local_cols);
                        int dst_row = 0;
                        std::vector<int64_t> h_slice;
                        for (const auto& sh : snaps) {
                            engram_hasher_.compute_hashes(static_cast<int>(ei), sh.hist,
                                                          sh.local_start, sh.len, h_slice);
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
        }
    }
    struct PrefetchGuard {
        std::future<void>& drv;
        ~PrefetchGuard() { if (drv.valid()) drv.wait(); }
    } prefetch_guard{eng_driver};

    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const bool tp_attn = (weights_->parallel_mode() == ParallelMode::TP_EP_2X && comm_->world_size() > 1);
    const int n_local_heads = tp_attn ? (cfg_.num_attention_heads / comm_->world_size()) : cfg_.num_attention_heads;
    const int n_local_groups = tp_attn ? (cfg_.o_groups / comm_->world_size()) : cfg_.o_groups;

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

    // 1. Batched embedding + broadcast_hc_init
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
        size_t need_mh = static_cast<size_t>(M) * n_targets * D * sizeof(__nv_bfloat16);
        if (main_hidden_dev_.bytes() < need_mh) main_hidden_dev_.allocate(need_mh);
    }

    // 2. Run all 40 CED Transformer layers: shared batched GEMMs/MoE/RDMA, per-slot CSA2 KV attention!
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (capture_main) {
            for (int ti = 0; ti < n_targets; ++ti) {
                if (cfg_.dspark_target_layer_ids[ti] == l) {
                    kernels::launch_hc_mean_capture(h_stream, main_hidden_dev_.as<__nv_bfloat16>(), M, D, hc, n_targets, ti, stream_);
                }
            }
        }
        scratch_.reset();
        const std::string lp = "layers." + std::to_string(l) + ".";
        const std::string ap = lp + "attn.";

        int eng_idx = cfg_.engram_index_for_layer(l);
        if (eng_idx >= 0 && eng_idx < static_cast<int>(engram_prefetch.size()) && engram_prefetch[eng_idx].valid()) {
            const int ncols = engram_hasher_.n_hash_cols();
            const bool wkv_sharded = (eng_idx < static_cast<int>(engram_wkv_sharded_.size()) && engram_wkv_sharded_[eng_idx] != 0);
            const int local_cols = wkv_sharded ? (ncols / 2) : ncols;
            std::vector<uint16_t> rows_bf16 = engram_prefetch[eng_idx].get();
            const auto& wkv_t = weights_->get(lp + "engram.wkv.weight");
            const int out_dim = (hc + 1) * D;
            const int in_dim = local_cols * cfg_.engram_head_dim;
            auto* eng_in = scratch_.alloc<__nv_bfloat16>(rows_bf16.size());
            auto* eng_kv = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * out_dim);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(eng_in, rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
            if (wkv_sharded && comm_->world_size() > 1) {
                if (use_bf16_rdma_) {
                    kernels::launch_linear(eng_in, wkv_t, eng_kv, M, out_dim, in_dim, false, stream_);
                    comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(eng_kv), static_cast<size_t>(M) * out_dim, stream_);
                } else {
                    auto* eng_kv_f32 = scratch_.alloc<float>(static_cast<size_t>(M) * out_dim);
                    kernels::launch_linear_f32_out(eng_in, wkv_t, eng_kv_f32, M, out_dim, in_dim, false, stream_);
                    comm_->all_reduce_sum_f32(eng_kv_f32, static_cast<size_t>(M) * out_dim, stream_);
                    kernels::launch_copy_f32_to_bf16(eng_kv, eng_kv_f32, static_cast<size_t>(M) * out_dim, stream_);
                }
            } else {
                kernels::launch_linear(eng_in, wkv_t, eng_kv, M, out_dim, in_dim, false, stream_);
            }
            kernels::launch_engram_gate_inject(
                h_stream, eng_kv,
                static_cast<const __nv_bfloat16*>(weights_->get(lp + "engram.q_weight").data),
                static_cast<const __nv_bfloat16*>(weights_->get(lp + "engram.k_weight").data),
                M, hc, D, cfg_.rms_norm_eps, stream_);
            scratch_.reset();
        }

        if (try_run_layer_segmented(l, h_stream, pre_mix, M, 0, &slices, &offsets)) continue;

        const int ratio = cfg_.compress_ratio(l);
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
        const auto& anw = weights_->get(lp + "attn_norm.weight");
        kernels::launch_hc_pre_rmsnorm(
            h_stream, pre_mix,
            anw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(anw.data) : nullptr,
            anw.dtype == TensorDType::FP32 ? static_cast<const float*>(anw.data) : nullptr,
            x_norm, M, D, hc, cfg_.rms_norm_eps, stream_);

        auto* qr      = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * cfg_.q_lora_rank);
        auto* qr_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * cfg_.q_lora_rank);
        auto* q       = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * n_local_heads * cfg_.head_dim);
        auto* kv      = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * cfg_.head_dim);
        auto* kv_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * cfg_.head_dim);
        auto* attn_o  = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * n_local_heads * cfg_.head_dim);

        kernels::launch_linear(x_norm, weights_->get(ap + "wq_a.weight"), qr, M, cfg_.q_lora_rank, D, false, stream_);
        const auto& qn_w = weights_->get(ap + "q_norm.weight");
        kernels::launch_rmsnorm(qr,
                                qn_w.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(qn_w.data) : nullptr,
                                qn_w.dtype == TensorDType::FP32 ? static_cast<const float*>(qn_w.data) : nullptr,
                                qr_norm, M, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
        kernels::launch_linear(qr_norm, weights_->get(ap + "wq_b.weight"), q, M, n_local_heads * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
        kernels::launch_apply_rope_tail(q, cos_tbl, sin_tbl, pos_dev, M, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_);
        kernels::launch_linear(x_norm, weights_->get(ap + "wkv.weight"), kv, M, cfg_.head_dim, D, false, stream_);
        const auto& kvn_w = weights_->get(ap + "kv_norm.weight");
        kernels::launch_rmsnorm(kv,
                                kvn_w.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(kvn_w.data) : nullptr,
                                kvn_w.dtype == TensorDType::FP32 ? static_cast<const float*>(kvn_w.data) : nullptr,
                                kv_norm, M, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
        kernels::launch_apply_rope_tail(kv_norm, cos_tbl, sin_tbl, pos_dev, M, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_);
        kernels::launch_act_quant_fp8_inplace(kv_norm, M, cfg_.head_dim, stream_);

        // Per-slot KV update & CSA2 sparse attention
        for (size_t si = 0; si < slices.size(); ++si) {
            const auto& sl = slices[si];
            int len = static_cast<int>(sl.tokens.size());
            if (len == 0) continue;
            int off = offsets[si];
            SlotSwapGuard swap_guard(this, batch_slots_[sl.slot_idx]);
            const size_t kv_slice_mark = scratch_.mark();
            run_attention_kv_slice(
                l,
                x_norm + static_cast<size_t>(off) * D,
                qr_norm + static_cast<size_t>(off) * cfg_.q_lora_rank,
                q + static_cast<size_t>(off) * n_local_heads * cfg_.head_dim,
                kv_norm + static_cast<size_t>(off) * cfg_.head_dim,
                pos_dev + off,
                attn_o + static_cast<size_t>(off) * n_local_heads * cfg_.head_dim,
                len, sl.start_pos, n_local_heads);
            scratch_.restore(kv_slice_mark);
        }

        kernels::launch_apply_rope_tail(attn_o, cos_tbl, sin_tbl, pos_dev, M, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_);
        kernels::launch_act_quant_fp8_inplace(attn_o, M * n_local_heads, cfg_.head_dim, stream_);
        int group_in_dim = (n_local_heads * cfg_.head_dim) / n_local_groups;
        auto* wo_mid = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * n_local_groups * cfg_.o_lora_rank);
        kernels::launch_grouped_wo_a_tensor(attn_o, weights_->get(ap + "wo_a.weight"), wo_mid, M, n_local_groups, cfg_.o_lora_rank, group_in_dim, stream_);
        const auto& wo_b = weights_->get(ap + "wo_b.weight");
        if (tp_attn) {
            if (use_bf16_rdma_) {
                kernels::launch_linear(wo_mid, wo_b, sub_out, M, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(sub_out), static_cast<size_t>(M) * D, stream_);
            } else {
                auto* pf32 = scratch_.alloc<float>(static_cast<size_t>(M) * D);
                kernels::launch_linear_f32_out(wo_mid, wo_b, pf32, M, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
                comm_->all_reduce_sum_f32(pf32, static_cast<size_t>(M) * D, stream_);
                kernels::launch_copy_f32_to_bf16(sub_out, pf32, static_cast<size_t>(M) * D, stream_);
            }
        } else {
            kernels::launch_linear(wo_mid, wo_b, sub_out, M, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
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
        const auto& fnw = weights_->get(lp + "ffn_norm.weight");
        kernels::launch_hc_pre_rmsnorm(
            h_next, attn_pre,
            fnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fnw.data) : nullptr,
            fnw.dtype == TensorDType::FP32 ? static_cast<const float*>(fnw.data) : nullptr,
            x_norm, M, D, hc, cfg_.rms_norm_eps, stream_);
        run_moe(l, x_norm, sub_out, M);
        kernels::launch_hc_post_bf16_update(sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre, M, D, hc, stream_);
    }

    // 3. Final hc_pre_rmsnorm + Parallel LM Head across all M tokens
    scratch_.reset();
    auto* normed = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M) * D);
    const auto& fn = weights_->get("norm.weight");
    kernels::launch_hc_pre_rmsnorm(
        h_stream, pre_mix,
        fn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fn.data) : nullptr,
        fn.dtype == TensorDType::FP32 ? static_cast<const float*>(fn.data) : nullptr,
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
        int hs = (local_v < cfg_.vocab_size) ? v_start : 0;
        *out_greedy_ids = distributed_argmax_f32(logits_local_.as<float>(), n_out, local_v, hs);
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

std::vector<BatchResult> DeepSeekV41Model::generate_batch(const std::vector<BatchRequest>& requests,
                                                          int max_batch,
                                                          BatchStats* batch_stats) {
    const int n_req = static_cast<int>(requests.size());
    std::vector<BatchResult> results(n_req);
    if (n_req == 0) return results;
    // Validate ALL requests upfront before admitting slot 0 (avoids mid-batch throws/cluster aborts).
    for (int i = 0; i < n_req; ++i) {
        const auto& req = requests[i];
        if (req.prompt_tokens.empty()) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: prompt_tokens must not be empty");
        }
        if (!std::isfinite(req.params.temperature) || req.params.temperature < 0.0f) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: temperature must be finite and >= 0");
        }
        if (static_cast<int>(req.prompt_tokens.size()) > cfg_.runtime_max_seq_len) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: prompt_len exceeds runtime_max_seq_len");
        }
    }
    // Synchronize expert_topp with batch request settings (never leave stale lossy topp from prior generate()).
    float req_topp = requests[0].params.expert_topp;
    if (req_topp > 0.0f && req_topp <= 1.0f && std::fabs(req_topp - expert_topp_) > 1e-6f) {
        set_expert_topp(req_topp);
    }
    max_batch = std::clamp(max_batch, 1, std::min(16, n_req));

    struct ActiveSlot {
        int req_idx = 0;
        int slot_idx = 0;
        GenerationParams params;
        int prompt_len = 0;
        int cur_pos = 0;
        int32_t next_tok = 0;
        bool use_spec = false;
        uint64_t rng = 42ULL;
        float ema_accept_rate = 0.65f;
        float eff_conf_thresh = 0.60f;
        int total_drafted = 0;
        int total_accepted = 0;
        int skipped_steps = 0;
        double conf_sum = 0.0;
        int conf_cnt = 0;
        double prefill_ms = 0.0;
        std::chrono::steady_clock::time_point t_prefill_done;
        std::vector<int32_t> output;
        std::vector<int32_t> drafts;
        std::vector<CompressorCheckpoint> comp_ckpts;
        int slice_off = 0;
    };

    const size_t mh_stride = static_cast<size_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size;
    const int max_prefill_chunk = std::min(512, cfg_.runtime_max_seq_len);
    std::vector<int> free_slots;
    for (int s = max_batch - 1; s >= 0; --s) free_slots.push_back(s);
    std::vector<ActiveSlot> active;
    int next_req = 0;
    int max_conc = 0;
    int decode_steps = 0;
    int total_slot_steps = 0;
    double decode_wall_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    auto t_wall0 = std::chrono::steady_clock::now();

    auto finalize_slot = [&](const ActiveSlot& a) {
        auto now = std::chrono::steady_clock::now();
        BatchResult& br = results[a.req_idx];
        br.output_tokens = a.output;
        br.stats.prompt_tokens = a.prompt_len;
        br.stats.generated_tokens = static_cast<int>(a.output.size());
        br.stats.prefill_ms = a.prefill_ms;
        br.stats.decode_ms = std::chrono::duration<double, std::milli>(now - a.t_prefill_done).count();
        br.stats.dspark_drafted = a.total_drafted;
        br.stats.dspark_accepted = a.total_accepted;
        br.stats.dspark_skipped_steps = a.skipped_steps;
        br.stats.dspark_avg_conf = (a.conf_cnt > 0) ? static_cast<float>(a.conf_sum / a.conf_cnt) : 0.0f;
        free_slots.push_back(a.slot_idx);
    };

    while (next_req < n_req || !active.empty()) {
        // 1. Admit waiting requests into free KV slots (iteration-level continuous batching!)
        while (next_req < n_req && !free_slots.empty()) {
            int sidx = free_slots.back();
            free_slots.pop_back();
            ensure_batch_slot(sidx);

            const auto& req = requests[next_req];
            if (req.prompt_tokens.empty()) {
                free_slots.push_back(sidx);
                throw std::invalid_argument("DeepSeekV41Model::generate_batch: prompt_tokens must not be empty");
            }
            if (!std::isfinite(req.params.temperature) || req.params.temperature < 0.0f) {
                free_slots.push_back(sidx);
                throw std::invalid_argument("DeepSeekV41Model::generate_batch: temperature must be finite and >= 0");
            }
            const int req_plen = static_cast<int>(req.prompt_tokens.size());
            if (req_plen > cfg_.runtime_max_seq_len) {
                free_slots.push_back(sidx);
                throw std::invalid_argument("DeepSeekV41Model::generate_batch: prompt_len exceeds runtime_max_seq_len");
            }
            ActiveSlot a;
            a.req_idx = next_req++;
            a.slot_idx = sidx;
            a.params = req.params;
            a.prompt_len = req_plen;
            if (a.params.max_new_tokens <= 0) {
                a.t_prefill_done = std::chrono::steady_clock::now();
                finalize_slot(a);
                continue;
            }
            a.params.max_new_tokens = std::min(a.params.max_new_tokens,
                                               std::max(1, cfg_.runtime_max_seq_len - a.prompt_len + 1));
            a.use_spec = (req.params.enable_dspark && has_dspark_);
            a.rng = req.params.seed ? req.params.seed : 42ULL;
            a.eff_conf_thresh = (req.params.dspark_conf_threshold < 0.0f)
                ? -1.0f
                : std::clamp(req.params.dspark_conf_threshold + 0.10f * std::min(1.0f, std::max(0.0f, req.params.temperature)), 0.15f, 0.96f);

            auto tp0 = std::chrono::steady_clock::now();
            const bool is_greedy = (a.params.temperature <= 0.0f);
            std::vector<float> logits;
            std::vector<int32_t> greedy_ids;
            {
                SlotSwapGuard swap_guard(this, batch_slots_[sidx]);
                reset_kv_cache();
                int ppos = 0;
                while (ppos < a.prompt_len) {
                    int step_end = std::min(a.prompt_len, ppos + max_prefill_chunk);
                    std::vector<int32_t> chunk(req.prompt_tokens.begin() + ppos, req.prompt_tokens.begin() + step_end);
                    bool is_last = (step_end == a.prompt_len);
                    logits = forward_internal(chunk, ppos, false, a.use_spec, (is_greedy && is_last) ? &greedy_ids : nullptr);
                    if (a.use_spec && mh_stride > 0) {
                        run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), ppos, static_cast<int>(chunk.size()));
                    }
                    ppos = step_end;
                }
            }
            a.t_prefill_done = std::chrono::steady_clock::now();
            a.prefill_ms = std::chrono::duration<double, std::milli>(a.t_prefill_done - tp0).count();

            if (is_greedy && !greedy_ids.empty()) {
                a.next_tok = greedy_ids[0];
            } else {
                int32_t tok = cfg_.eos_token_id;
                if (comm_->rank() == 0) {
                    tok = sample_logits(logits.data(), cfg_.vocab_size, a.params, a.rng);
                }
                if (comm_->world_size() > 1) {
                    std::vector<int32_t> all_toks(static_cast<size_t>(comm_->world_size()), cfg_.eos_token_id);
                    comm_->all_gather_bytes_host(&tok, all_toks.data(), sizeof(int32_t));
                    tok = all_toks[0];
                }
                a.next_tok = tok;
            }
            a.output.push_back(a.next_tok);
            a.cur_pos = a.prompt_len;
            if (static_cast<int>(a.output.size()) >= a.params.max_new_tokens ||
                a.cur_pos >= cfg_.runtime_max_seq_len ||
                a.next_tok == cfg_.eos_token_id) {
                finalize_slot(a);
            } else {
                active.push_back(std::move(a));
            }
        }
        if (active.empty()) break;
        max_conc = std::max(max_conc, static_cast<int>(active.size()));

        auto td0 = std::chrono::steady_clock::now();
        // 2. Batched DSpark speculative drafting across all active spec slots (reads MTP weights ONCE!)
        const int kEnvBatchMaxDraft = RuntimeConfig::global().batch_max_draft;
        const int n_act = static_cast<int>(active.size());
        const int conc_draft_cap = (kEnvBatchMaxDraft >= 0) ? kEnvBatchMaxDraft
                                 : (n_act <= 1 ? cfg_.dspark_block_size
                                 : (n_act == 2 ? 4
                                 : (n_act <= 4 ? 3 : 2)));
        int budget_rem = 42 - n_act;  // Keep M*topk <= 252 for deterministic w2!
        bool any_spec = false;
        bool all_greedy = true;
        std::vector<int> spec_idxs;
        std::vector<DraftSlotReq> dreqs;
        for (int ai = 0; ai < n_act; ++ai) {
            auto& a = active[ai];
            a.drafts.clear();
            a.comp_ckpts.clear();
            if (a.params.temperature > 0.0f) all_greedy = false;
            if (a.use_spec) {
                any_spec = true;
                int allow_k = std::min({cfg_.dspark_block_size, conc_draft_cap,
                                        cfg_.runtime_max_seq_len - 1 - a.cur_pos,
                                        a.params.max_new_tokens - static_cast<int>(a.output.size()) - 1});
                if (allow_k > 0) {
                    spec_idxs.push_back(ai);
                    dreqs.push_back(DraftSlotReq{a.slot_idx, a.next_tok, a.cur_pos - 1, a.eff_conf_thresh, allow_k});
                }
            }
        }
        std::vector<std::vector<int32_t>> b_drafts;
        std::vector<std::vector<float>> b_confs;
        bool used_batched_draft = (dreqs.size() >= 2 && run_dspark_draft_batch_dev(dreqs, b_drafts, b_confs));
        for (size_t di = 0; di < spec_idxs.size(); ++di) {
            auto& a = active[spec_idxs[di]];
            int allow_k = std::min(dreqs[di].max_draft, budget_rem);
            if (allow_k <= 0) continue;
            std::vector<float> step_confs;
            if (used_batched_draft) {
                a.drafts = std::move(b_drafts[di]);
                step_confs = std::move(b_confs[di]);
            } else {
                SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
                a.drafts = run_dspark_draft_dev(a.next_tok, nullptr, a.cur_pos - 1, a.eff_conf_thresh, &step_confs, true);
            }
            if (static_cast<int>(a.drafts.size()) > allow_k) a.drafts.resize(allow_k);
            for (float c : step_confs) { a.conf_sum += c; ++a.conf_cnt; }
            if (a.drafts.empty()) {
                ++a.skipped_steps;
                if (a.params.dspark_adaptive && a.eff_conf_thresh >= 0.0f) {
                    a.eff_conf_thresh = std::max(0.15f, a.eff_conf_thresh - 0.03f);
                }
            } else {
                a.total_drafted += static_cast<int>(a.drafts.size());
                budget_rem -= static_cast<int>(a.drafts.size());
            }
        }

        // 3. Single shared batched forward pass across ALL active slots' tokens!
        std::vector<BatchSlice> slices;
        slices.reserve(active.size());
        int off = 0;
        for (auto& a : active) {
            if (!a.drafts.empty()) {
                SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
                a.comp_ckpts = save_compressor_checkpoints();
            }
            BatchSlice sl;
            sl.slot_idx = a.slot_idx;
            sl.start_pos = a.cur_pos;
            sl.tokens.reserve(1 + a.drafts.size());
            sl.tokens.push_back(a.next_tok);
            sl.tokens.insert(sl.tokens.end(), a.drafts.begin(), a.drafts.end());
            a.slice_off = off;
            off += static_cast<int>(sl.tokens.size());
            slices.push_back(std::move(sl));
        }

        auto td_v0 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td_v0 - td0).count();
        std::vector<int32_t> greedy_ids;
        std::vector<float> all_l;
        if (active.size() == 1) {
            // Fast path: reuse segmented CUDA Graphs when only 1 slot remains in the tail!
            SlotSwapGuard swap_guard(this, batch_slots_[active[0].slot_idx]);
            all_l = forward_internal(slices[0].tokens, slices[0].start_pos, true, any_spec, all_greedy ? &greedy_ids : nullptr);
        } else {
            all_l = forward_batch_tokens(slices, true, any_spec, all_greedy ? &greedy_ids : nullptr);
        }
        verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td_v0).count();
        ++decode_steps;
        total_slot_steps += static_cast<int>(active.size());

        // Pre-sample non-greedy tokens on rank 0 and broadcast across ranks in one RDMA gather
        // so all ranks stay in exact lockstep on accepted/bonus/EOS transitions.
        std::vector<int32_t> batch_picked;
        if (!all_greedy) {
            batch_picked.assign(static_cast<size_t>(off), cfg_.eos_token_id);
            if (comm_->rank() == 0) {
                for (auto& a : active) {
                    int n_toks = 1 + static_cast<int>(a.drafts.size());
                    for (int rel = 0; rel < n_toks; ++rel) {
                        int idx = a.slice_off + rel;
                        batch_picked[static_cast<size_t>(idx)] = sample_logits(
                            all_l.data() + static_cast<size_t>(idx) * cfg_.vocab_size,
                            cfg_.vocab_size, a.params, a.rng);
                    }
                }
            }
            if (comm_->world_size() > 1 && off > 0) {
                std::vector<int32_t> all_bp(static_cast<size_t>(comm_->world_size()) * off, cfg_.eos_token_id);
                comm_->all_gather_bytes_host(batch_picked.data(), all_bp.data(), static_cast<size_t>(off) * sizeof(int32_t));
                std::memcpy(batch_picked.data(), all_bp.data(), static_cast<size_t>(off) * sizeof(int32_t));
            }
        }

        // 4. Verify drafts, roll back rejected compressed KV, seed MTP KV, and retire finished slots
        std::vector<ActiveSlot> next_active;
        next_active.reserve(active.size());
        std::vector<SeedSlotReq> seed_reqs;
        seed_reqs.reserve(active.size());
        for (auto& a : active) {
            auto pick_tok = [&](int rel) -> int32_t {
                int idx = a.slice_off + rel;
                return all_greedy ? greedy_ids[idx] : batch_picked[static_cast<size_t>(idx)];
            };
            int accepted = 0;
            int32_t bonus_tok = cfg_.eos_token_id;
            if (!a.drafts.empty()) {
                for (size_t i = 0; i < a.drafts.size(); ++i) {
                    int32_t target_tok = pick_tok(static_cast<int>(i));
                    if (target_tok == a.drafts[i]) {
                        a.output.push_back(target_tok);
                        ++accepted;
                        if (target_tok == cfg_.eos_token_id || static_cast<int>(a.output.size()) >= a.params.max_new_tokens) {
                            bonus_tok = target_tok;
                            break;
                        }
                    } else {
                        bonus_tok = target_tok;
                        break;
                    }
                }
                a.total_accepted += accepted;
                if (accepted < static_cast<int>(a.drafts.size())) {
                    SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
                    rollback_compressor_after_verify(a.comp_ckpts, a.cur_pos, 1 + accepted);
                }
                if (a.params.dspark_adaptive && a.eff_conf_thresh >= 0.0f) {
                    float step_acc = static_cast<float>(accepted) / static_cast<float>(a.drafts.size());
                    a.ema_accept_rate = 0.70f * a.ema_accept_rate + 0.30f * step_acc;
                    if (a.ema_accept_rate > 0.75f) a.eff_conf_thresh = std::max(0.15f, a.eff_conf_thresh - 0.05f);
                    else if (a.ema_accept_rate < 0.35f) a.eff_conf_thresh = std::min(0.95f, a.eff_conf_thresh + 0.07f);
                }
                if (accepted == static_cast<int>(a.drafts.size()) &&
                    static_cast<int>(a.output.size()) < a.params.max_new_tokens &&
                    a.output.back() != cfg_.eos_token_id) {
                    bonus_tok = pick_tok(static_cast<int>(a.drafts.size()));
                }
                if (static_cast<int>(a.output.size()) < a.params.max_new_tokens && a.output.back() != cfg_.eos_token_id) {
                    a.output.push_back(bonus_tok);
                }
            } else {
                a.output.push_back(pick_tok(0));
            }
            a.next_tok = a.output.back();
            int old_pos = a.cur_pos;
            int advance = 1 + accepted;
            a.cur_pos += advance;
            const bool done = (static_cast<int>(a.output.size()) >= a.params.max_new_tokens ||
                               a.cur_pos >= cfg_.runtime_max_seq_len ||
                               a.next_tok == cfg_.eos_token_id);
            if (!done && a.use_spec && mh_stride > 0) {
                seed_reqs.push_back(SeedSlotReq{
                    a.slot_idx,
                    main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(a.slice_off) * mh_stride,
                    old_pos, advance});
                if (static_cast<int>(batch_slots_[a.slot_idx].token_history.size()) > a.cur_pos) {
                    batch_slots_[a.slot_idx].token_history.resize(a.cur_pos);
                }
            }
            if (done) finalize_slot(a);
            else next_active.push_back(std::move(a));
        }
        if (!seed_reqs.empty()) {
            run_dspark_prefill_seed_batch_dev(seed_reqs);
        }
        active = std::move(next_active);
        decode_wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    auto t_wall1 = std::chrono::steady_clock::now();
    if (batch_stats) {
        BatchStats bs{};
        bs.num_requests = n_req;
        bs.max_concurrency = max_conc;
        bs.wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
        bs.decode_wall_ms = decode_wall_ms;
        bs.draft_ms = draft_ms;
        bs.verify_ms = verify_ms;
        bs.decode_steps = decode_steps;
        bs.total_slot_steps = total_slot_steps;
        for (const auto& r : results) {
            bs.total_prompt_tokens += r.stats.prompt_tokens;
            bs.total_generated_tokens += r.stats.generated_tokens;
            bs.dspark_drafted += r.stats.dspark_drafted;
            bs.dspark_accepted += r.stats.dspark_accepted;
        }
        *batch_stats = bs;
    }
    return results;
}

}  // namespace spark
