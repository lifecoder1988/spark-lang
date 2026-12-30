#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace spark {

void DeepSeekV41Model::invalidate_dspark_attn_graphs() {
    bool any_live = false;
    for (auto g : dspark_attn_graphs_) {
        if (g != nullptr) { any_live = true; break; }
    }
    if (any_live && stream_) {
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    for (auto& g : dspark_attn_graphs_) {
        if (g != nullptr) {
            cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    std::fill(dspark_attn_warmed_.begin(), dspark_attn_warmed_.end(), 0);
}

void DeepSeekV41Model::run_dspark_prefill_seed_dev(const __nv_bfloat16* mh_dev,
                                                   int start_pos,
                                                   int seqlen) {
    if (!has_dspark_ || seqlen <= 0 || mh_dev == nullptr) return;
    scratch_.reset();
    const int D = cfg_.hidden_size;
    const int in_d = static_cast<int>(cfg_.dspark_target_layer_ids.size()) * D;
    const int win = cfg_.sliding_window;
    if (seqlen > win) {
        const int drop = seqlen - win;
        mh_dev += static_cast<size_t>(drop) * in_d;
        start_pos += drop;
        seqlen = win;
    }

    auto* mx_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * D);
    auto* mx_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * D);
    auto* kv_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    auto* kv_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    auto* pos_dev = scratch_.alloc<int32_t>(seqlen);

    std::vector<int32_t> pos_h(seqlen);
    for (int s = 0; s < seqlen; ++s) pos_h[s] = start_pos + s;
    SPARK_CUDA_CHECK(cudaMemcpyAsync(pos_dev, pos_h.data(), seqlen * 4, cudaMemcpyHostToDevice, stream_));

    kernels::launch_linear(mh_dev, weights_->get("mtp.0.main_proj.weight"), mx_raw, seqlen, D, in_d, false, stream_);
    detail::launch_rmsnorm_tensor(mx_raw, weights_->get("mtp.0.main_norm.weight"), mx_norm, seqlen, D, cfg_.rms_norm_eps, stream_);

    const size_t row_b = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);
    for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
        const std::string ap = "mtp." + std::to_string(m) + ".attn.";
        kernels::launch_linear(mx_norm, weights_->get(ap + "wkv.weight"), kv_raw, seqlen, cfg_.head_dim, D, false, stream_);
        detail::launch_rmsnorm_rope_fp8_tensor(kv_raw, weights_->get(ap + "kv_norm.weight"),
                                               rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                               pos_dev, kv_norm, seqlen, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                               cfg_.rms_norm_eps, true, stream_, rope_len_);

        const int write_start = std::max(0, seqlen - win);
        const int write_n = seqlen - write_start;
        const int w_slot = (start_pos + write_start) % win;
        const int w_first = std::min(write_n, win - w_slot);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            mtp_window_kv_[m].as<__nv_bfloat16>() + static_cast<size_t>(w_slot) * cfg_.head_dim,
            kv_norm + static_cast<size_t>(write_start) * cfg_.head_dim,
            static_cast<size_t>(w_first) * row_b, cudaMemcpyDeviceToDevice, stream_));
        if (write_n > w_first) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                mtp_window_kv_[m].as<__nv_bfloat16>(),
                kv_norm + static_cast<size_t>(write_start + w_first) * cfg_.head_dim,
                static_cast<size_t>(write_n - w_first) * row_b, cudaMemcpyDeviceToDevice, stream_));
        }
    }
}

void DeepSeekV41Model::dspark_prepare_draft_workspace(int32_t last_tok,
                                                      const __nv_bfloat16* mh_last_dev,
                                                      int cur_pos,
                                                      bool main_kv_already_seeded,
                                                      DSparkDraftWorkspace& ws) {
    ws.B = cfg_.dspark_block_size;
    ws.D = cfg_.hidden_size;
    ws.hc = cfg_.hc_mult;
    ws.win = cfg_.sliding_window;
    const int in_d = static_cast<int>(cfg_.dspark_target_layer_ids.size()) * ws.D;

    if (!main_kv_already_seeded) {
        auto* mx_raw = scratch_.alloc<__nv_bfloat16>(ws.D);
        ws.mx_norm = scratch_.alloc<__nv_bfloat16>(ws.D);
        kernels::launch_linear(mh_last_dev, weights_->get("mtp.0.main_proj.weight"), mx_raw, 1, ws.D, in_d, false, stream_);
        detail::launch_rmsnorm_tensor(mx_raw, weights_->get("mtp.0.main_norm.weight"), ws.mx_norm, 1, ws.D, cfg_.rms_norm_eps, stream_);
    }

    ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), ws.v_start, ws.v_count);
    const auto& emb_w = weights_->get("embed.weight");
    const bool emb_sharded = (emb_w.shape[0] < cfg_.vocab_size);
    const auto& head_w = weights_->get("head.weight");
    ws.local_v = static_cast<int>(head_w.shape[0]);
    ws.hs = (ws.local_v < cfg_.vocab_size) ? ws.v_start : 0;
    if (logits_local_.bytes() < static_cast<size_t>(ws.B) * static_cast<size_t>(ws.local_v) * sizeof(float)) {
        invalidate_decode_graphs();
        logits_local_.allocate(static_cast<size_t>(ws.B) * static_cast<size_t>(ws.local_v) * sizeof(float));
    }

    if (!noise_emb_ready_ && ws.B > 1) {
        kernels::launch_parallel_embedding_scalar(
            cfg_.dspark_noise_token_id, static_cast<const __nv_bfloat16*>(emb_w.data),
            noise_emb_dev_.as<__nv_bfloat16>(),
            ws.D, emb_sharded ? ws.v_start : 0, emb_sharded ? ws.v_count : cfg_.vocab_size, stream_);
        if (emb_sharded && comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(noise_emb_dev_.data()), ws.D, stream_);
        }
        noise_emb_ready_ = true;
    }

    const bool fixed_bufs_ok = (ws.B >= 1 && ws.B <= kMaxGraphM &&
                                dspark_emb0_.bytes() >= static_cast<size_t>(ws.D) * sizeof(__nv_bfloat16) &&
                                dspark_h_d_.bytes() >= static_cast<size_t>(ws.B) * ws.hc * ws.D * sizeof(__nv_bfloat16) &&
                                dspark_pre_d_.bytes() >= static_cast<size_t>(ws.B) * ws.hc * sizeof(float) &&
                                dspark_dpos_.bytes() >= static_cast<size_t>(ws.B) * sizeof(int32_t) &&
                                dspark_kv_cat_.bytes() >= static_cast<size_t>(ws.win + ws.B) * cfg_.head_dim * sizeof(__nv_bfloat16));
    ws.emb0_dev = fixed_bufs_ok ? dspark_emb0_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(ws.D);
    ws.emb_sharded = emb_sharded;
    ws.deferred_embed = (fixed_bufs_ok && main_kv_already_seeded && use_decode_graph_ && !profile_enabled_ &&
                         dspark_last_tok_dev_.bytes() >= sizeof(int32_t));
    if (ws.deferred_embed) {
        auto* tok_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(sizeof(int32_t)));
        *tok_pin = last_tok;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(dspark_last_tok_dev_.data(), tok_pin, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream_));
    } else {
        kernels::launch_parallel_embedding_scalar(
            last_tok, static_cast<const __nv_bfloat16*>(emb_w.data), ws.emb0_dev,
            ws.D, emb_sharded ? ws.v_start : 0, emb_sharded ? ws.v_count : cfg_.vocab_size, stream_);
        if (emb_sharded && comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(ws.emb0_dev), ws.D, stream_);
        }
    }

    ws.h_d = fixed_bufs_ok ? dspark_h_d_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * ws.hc * ws.D);
    ws.pre_d = fixed_bufs_ok ? dspark_pre_d_.as<float>() : scratch_.alloc<float>(static_cast<size_t>(ws.B) * ws.hc);

    const int rope_max_pos = std::max(0, rope_len_ - 1);
    const size_t dpos_b = static_cast<size_t>(ws.B) * sizeof(int32_t);
    auto* dpos_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(dpos_b));
    for (int s = 0; s < ws.B; ++s) dpos_pin[s] = std::min(cur_pos + 1 + s, rope_max_pos);
    if (!main_kv_already_seeded) {
        ws.mpos_dev = scratch_.alloc<int32_t>(1);
        auto* mpos_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(sizeof(int32_t)));
        *mpos_pin = cur_pos;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(ws.mpos_dev, mpos_pin, 4, cudaMemcpyHostToDevice, stream_));
    }
    ws.dpos_dev = fixed_bufs_ok ? dspark_dpos_.as<int32_t>() : scratch_.alloc<int32_t>(ws.B);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(ws.dpos_dev, dpos_pin, dpos_b, cudaMemcpyHostToDevice, stream_));

    ws.valid_w = std::min(ws.win, cur_pos + 1);
    const int fixed_total_k = ws.win + ws.B;
    if (fixed_bufs_ok &&
        dspark_idxs_win_.bytes() >= static_cast<size_t>(ws.B) * fixed_total_k * sizeof(int32_t)) {
        ws.total_k = fixed_total_k;
        if (dspark_idxs_valid_w_ != ws.valid_w) {
            std::vector<int32_t> d_idxs(static_cast<size_t>(ws.B) * fixed_total_k, -1);
            for (int s = 0; s < ws.B; ++s) {
                int32_t* row = d_idxs.data() + static_cast<size_t>(s) * fixed_total_k;
                for (int j = 0; j < ws.valid_w; ++j) row[j] = j;
                for (int j = 0; j < ws.B; ++j) row[ws.win + j] = ws.win + j;
            }
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dspark_idxs_win_.data(), d_idxs.data(),
                                             d_idxs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            dspark_idxs_valid_w_ = ws.valid_w;
        }
        ws.d_idxs_dev = dspark_idxs_win_.as<int32_t>();
    } else {
        ws.total_k = ws.valid_w + ws.B;
        std::vector<int32_t> d_idxs(static_cast<size_t>(ws.B) * ws.total_k);
        for (int s = 0; s < ws.B; ++s) {
            for (int j = 0; j < ws.valid_w; ++j) d_idxs[static_cast<size_t>(s) * ws.total_k + j] = j;
            for (int j = 0; j < ws.B; ++j) d_idxs[static_cast<size_t>(s) * ws.total_k + ws.valid_w + j] = ws.win + j;
        }
        ws.d_idxs_dev = scratch_.alloc<int32_t>(d_idxs.size());
        SPARK_CUDA_CHECK(cudaMemcpyAsync(ws.d_idxs_dev, d_idxs.data(), d_idxs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
    dspark_assign_draft_buffers(fixed_bufs_ok, main_kv_already_seeded, ws);
}

void DeepSeekV41Model::dspark_assign_draft_buffers(bool fixed_bufs_ok,
                                                   bool main_kv_already_seeded,
                                                   DSparkDraftWorkspace& ws) {
    const int mtp_topk = cfg_.dspark_num_experts_per_tok;
    ws.all_mtp_seg_ok = (fixed_bufs_ok && comm_->world_size() > 1 && ws.B * mtp_topk <= 256 &&
                         static_cast<int>(mtp_moe_part_.size()) == cfg_.num_nextn_predict_layers &&
                         static_cast<int>(mtp_expert_descs_.size()) == cfg_.num_nextn_predict_layers);
    for (int m = 0; m < cfg_.num_nextn_predict_layers && ws.all_mtp_seg_ok; ++m) {
        const std::string fp_chk = "mtp." + std::to_string(m) + ".ffn.";
        const MoEPartition& mp_chk = mtp_moe_part_[m];
        const auto* sh_chk = weights_->find(fp_chk + "shared_experts.w1.weight");
        const auto* fe_chk = weights_->find(fp_chk + "experts." + std::to_string(mp_chk.exp_start) + ".w1.weight");
        const int shi = sh_chk ? static_cast<int>(sh_chk->shape[0]) : 0;
        if (!sh_chk || shi >= cfg_.moe_intermediate_size ||
            !fe_chk || fe_chk->dtype != TensorDType::MXFP4_UE8M0 || mtp_expert_descs_[m].bytes() == 0 ||
            decode_act_buf_.bytes() < static_cast<size_t>(ws.B) * mtp_topk * mp_chk.inter_dim * sizeof(__nv_bfloat16) ||
            shared_act_buf_.bytes() < static_cast<size_t>(ws.B) * shi * sizeof(__nv_bfloat16) ||
            shared_out_f32_.bytes() < static_cast<size_t>(ws.B) * ws.D * sizeof(float)) {
            ws.all_mtp_seg_ok = false;
        }
    }
    if (ws.all_mtp_seg_ok && use_decode_graph_ && !profile_enabled_ &&
        main_kv_already_seeded && !mtp_window_kv_.empty() &&
        mtp_window_kv_[0].data() != dspark_captured_kv0_ptr_) {
        invalidate_dspark_attn_graphs();
        dspark_captured_kv0_ptr_ = mtp_window_kv_[0].data();
    }
    ws.can_graph = (ws.all_mtp_seg_ok && use_decode_graph_ && !profile_enabled_ &&
                    main_kv_already_seeded && ws.total_k == (ws.win + ws.B) &&
                    !mtp_window_kv_.empty() && mtp_window_kv_[0].data() == dspark_captured_kv0_ptr_ &&
                    static_cast<int>(dspark_attn_graphs_.size()) == cfg_.num_nextn_predict_layers &&
                    static_cast<int>(dspark_ffn_graphs_.size()) == cfg_.num_nextn_predict_layers);
    ws.use_fused_mtp_post = ws.can_graph;

    ws.attn_pre  = fixed_bufs_ok ? decode_attn_pre_.as<float>()  : scratch_.alloc<float>(static_cast<size_t>(ws.B) * ws.hc);
    ws.attn_post = fixed_bufs_ok ? decode_attn_post_.as<float>() : scratch_.alloc<float>(static_cast<size_t>(ws.B) * ws.hc);
    ws.attn_comb = fixed_bufs_ok ? decode_attn_comb_.as<float>() : scratch_.alloc<float>(static_cast<size_t>(ws.B) * ws.hc * ws.hc);
    ws.ffn_pre   = fixed_bufs_ok ? decode_ffn_pre_.as<float>()   : scratch_.alloc<float>(static_cast<size_t>(ws.B) * ws.hc);
    ws.ffn_post  = fixed_bufs_ok ? decode_ffn_post_.as<float>()  : scratch_.alloc<float>(static_cast<size_t>(ws.B) * ws.hc);
    ws.ffn_comb  = fixed_bufs_ok ? decode_ffn_comb_.as<float>()  : scratch_.alloc<float>(static_cast<size_t>(ws.B) * ws.hc * ws.hc);
    ws.x_col     = fixed_bufs_ok ? decode_x_col_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * ws.D);
    ws.x_norm    = fixed_bufs_ok ? decode_x_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * ws.D);
    ws.sub_out   = fixed_bufs_ok ? decode_sub_out_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * ws.D);
    ws.h_next    = fixed_bufs_ok ? decode_h_next_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * ws.hc * ws.D);
    ws.y_acc_f32 = fixed_bufs_ok ? decode_y_acc_f32_.as<float>() : scratch_.alloc<float>(static_cast<size_t>(ws.B) * ws.D);
    ws.kv_cat    = fixed_bufs_ok ? dspark_kv_cat_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.win + ws.B) * cfg_.head_dim);
    ws.qr        = fixed_bufs_ok ? seg_qr_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * cfg_.q_lora_rank);
    ws.qrn       = fixed_bufs_ok ? seg_qr_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * cfg_.q_lora_rank);
    ws.q         = fixed_bufs_ok ? seg_q_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * n_local_heads_ * cfg_.head_dim);
    ws.dkv       = fixed_bufs_ok ? seg_kv_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * cfg_.head_dim);
    ws.dkvn      = fixed_bufs_ok ? seg_kv_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * cfg_.head_dim);
    ws.ao        = fixed_bufs_ok ? seg_attn_o_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * n_local_heads_ * cfg_.head_dim);
    ws.wom       = fixed_bufs_ok ? seg_wo_mid_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.B) * n_local_groups_ * cfg_.o_lora_rank);

    if (!ws.can_graph) {
        kernels::launch_dspark_broadcast_hc_init(ws.emb0_dev, noise_emb_dev_.as<__nv_bfloat16>(), ws.h_d, ws.pre_d, ws.B, ws.D, ws.hc, stream_);
    }
}

void DeepSeekV41Model::dspark_run_mtp_attn_stage(int m,
                                                 int cur_pos,
                                                 bool main_kv_already_seeded,
                                                 DSparkDraftWorkspace& ws) {
    const std::string lp = "mtp." + std::to_string(m) + ".";
    const std::string ap = lp + "attn.";
    auto attn_body = [&]() {
        const auto& anw = weights_->get(lp + "attn_norm.weight");
        const auto* anw_bf16 = detail::as_bf16_weight(anw);
        const auto* anw_f32  = detail::as_f32_weight(anw);
        if (ws.can_graph && m == 0) {
            kernels::launch_dspark_broadcast_hc_init(ws.emb0_dev, noise_emb_dev_.as<__nv_bfloat16>(), ws.h_d, ws.pre_d, ws.B, ws.D, ws.hc, stream_);
        }
        if (ws.use_fused_mtp_post && m > 0) {
            if (use_bf16_rdma_ || comm_->world_size() == 1) {
                kernels::launch_hc_post_bf16_pre_rmsnorm(
                    ws.sub_out, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre,
                    ws.ffn_pre, anw_bf16, anw_f32, ws.x_norm, ws.B, ws.D, ws.hc, cfg_.rms_norm_eps, stream_);
            } else {
                kernels::launch_hc_post_f32_pre_rmsnorm(
                    ws.y_acc_f32, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre,
                    ws.ffn_pre, anw_bf16, anw_f32, ws.x_norm, ws.B, ws.D, ws.hc, cfg_.rms_norm_eps, stream_);
            }
            kernels::launch_hc_mixes_sinkhorn(
                ws.h_d,
                static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
                static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
                static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
                ws.attn_pre, ws.attn_post, ws.attn_comb, ws.B, ws.D, ws.hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
        } else {
            kernels::launch_hc_mixes_sinkhorn(
                ws.h_d,
                static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
                static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
                static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
                ws.attn_pre, ws.attn_post, ws.attn_comb, ws.B, ws.D, ws.hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
            kernels::launch_hc_pre_rmsnorm(ws.h_d, ws.pre_d, anw_bf16, anw_f32, ws.x_norm, ws.B, ws.D, ws.hc, cfg_.rms_norm_eps, stream_);
        }

        const auto& kvnw = weights_->get(ap + "kv_norm.weight");
        if (!main_kv_already_seeded) {
            auto* mkv = scratch_.alloc<__nv_bfloat16>(cfg_.head_dim);
            auto* mkvn = scratch_.alloc<__nv_bfloat16>(cfg_.head_dim);
            kernels::launch_linear(ws.mx_norm, weights_->get(ap + "wkv.weight"), mkv, 1, cfg_.head_dim, ws.D, false, stream_);
            detail::launch_rmsnorm_rope_fp8_tensor(mkv, kvnw, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                                   ws.mpos_dev, mkvn, 1, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                                   cfg_.rms_norm_eps, true, stream_, rope_len_);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                mtp_window_kv_[m].as<__nv_bfloat16>() + static_cast<size_t>(cur_pos % ws.win) * cfg_.head_dim,
                mkvn, static_cast<size_t>(cfg_.head_dim) * 2, cudaMemcpyDeviceToDevice, stream_));
        }

        kernels::launch_linear(ws.x_norm, weights_->get(ap + "wq_a.weight"), ws.qr, ws.B, cfg_.q_lora_rank, ws.D, false, stream_);
        detail::launch_rmsnorm_tensor(ws.qr, weights_->get(ap + "q_norm.weight"), ws.qrn, ws.B, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
        kernels::launch_linear(ws.qrn, weights_->get(ap + "wq_b.weight"), ws.q, ws.B, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
        kernels::launch_apply_rope_tail(ws.q, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                        ws.dpos_dev, ws.B, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);

        kernels::launch_linear(ws.x_norm, weights_->get(ap + "wkv.weight"), ws.dkv, ws.B, cfg_.head_dim, ws.D, false, stream_);
        // Write draft kv_norm directly into mtp_window_kv_[m][win .. win + B - 1], eliminating 393 KiB/step dspark_kv_cat copy!
        const bool direct_kv = (mtp_window_kv_[m].bytes() >= static_cast<size_t>(ws.win + ws.B) * cfg_.head_dim * sizeof(__nv_bfloat16));
        __nv_bfloat16* dkvn_dst = direct_kv
                                      ? (mtp_window_kv_[m].as<__nv_bfloat16>() + static_cast<size_t>(ws.win) * cfg_.head_dim)
                                      : ws.dkvn;
        detail::launch_rmsnorm_rope_fp8_tensor(ws.dkv, kvnw, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                               ws.dpos_dev, dkvn_dst, ws.B, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                               cfg_.rms_norm_eps, true, stream_, rope_len_);
        const __nv_bfloat16* attn_kv_src = mtp_window_kv_[m].as<__nv_bfloat16>();
        if (!direct_kv) {
            kernels::launch_concat_bf16_rows(mtp_window_kv_[m].as<__nv_bfloat16>(), ws.win * cfg_.head_dim,
                                             ws.dkvn, ws.B * cfg_.head_dim, ws.kv_cat, stream_);
            attn_kv_src = ws.kv_cat;
        }

        const auto* sink_t = weights_->find(ap + "attn_sink");
        kernels::launch_csa2_sparse_attn(ws.q, attn_kv_src, nullptr, nullptr,
                                         sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
                                         ws.d_idxs_dev, ws.ao, ws.B, n_local_heads_, cfg_.head_dim, ws.win + ws.B, 0, ws.total_k,
                                         1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);
        kernels::launch_rope_inv_fp8_inplace(ws.ao, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                             ws.dpos_dev, ws.B, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                             true, stream_, rope_len_);

        const int gid = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
        kernels::launch_grouped_wo_a_tensor(ws.ao, weights_->get(ap + "wo_a.weight"),
                                            ws.wom, ws.B, n_local_groups_, cfg_.o_lora_rank, gid, stream_);
        const auto& wob = weights_->get(ap + "wo_b.weight");
        if (tp_attn_ && !use_bf16_rdma_) {
            kernels::launch_linear_f32_out(ws.wom, wob, ws.y_acc_f32, ws.B, ws.D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
        } else {
            kernels::launch_linear(ws.wom, wob, ws.sub_out, ws.B, ws.D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
        }
    };

    if (ws.can_graph) {
        detail::run_or_capture_graph(dspark_attn_graphs_[m], dspark_attn_warmed_[m], stream_, attn_body);
    } else {
        attn_body();
    }
    if (tp_attn_) {
        if (use_bf16_rdma_) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(ws.sub_out), static_cast<size_t>(ws.B) * ws.D, stream_);
        } else {
            comm_->all_reduce_sum_f32(ws.y_acc_f32, static_cast<size_t>(ws.B) * ws.D, stream_);
        }
    }
}

void DeepSeekV41Model::dspark_run_mtp_ffn_stage(int m, DSparkDraftWorkspace& ws) {
    const std::string lp = "mtp." + std::to_string(m) + ".";
    const std::string fp = lp + "ffn.";
    const int mtp_topk = cfg_.dspark_num_experts_per_tok;

    auto launch_ffn_mhc_pre = [&]() {
        const auto& fnw = weights_->get(lp + "ffn_norm.weight");
        const auto* fnw_bf16 = detail::as_bf16_weight(fnw);
        const auto* fnw_f32  = detail::as_f32_weight(fnw);
        if (tp_attn_ && !use_bf16_rdma_) {
            kernels::launch_hc_post_f32_pre_rmsnorm(
                ws.y_acc_f32, ws.h_d, ws.attn_post, ws.attn_comb, ws.h_next, nullptr, nullptr,
                ws.attn_pre, fnw_bf16, fnw_f32, ws.x_norm, ws.B, ws.D, ws.hc, cfg_.rms_norm_eps, stream_);
        } else {
            kernels::launch_hc_post_bf16_pre_rmsnorm(
                ws.sub_out, ws.h_d, ws.attn_post, ws.attn_comb, ws.h_next, nullptr, nullptr,
                ws.attn_pre, fnw_bf16, fnw_f32, ws.x_norm, ws.B, ws.D, ws.hc, cfg_.rms_norm_eps, stream_);
        }
        kernels::launch_hc_mixes_sinkhorn(
            ws.h_next,
            static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
            static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
            static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
            ws.ffn_pre, ws.ffn_post, ws.ffn_comb, ws.B, ws.D, ws.hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    };

    if (ws.all_mtp_seg_ok) {
        const MoEPartition& mp = mtp_moe_part_[m];
        const auto& sh_w1 = weights_->get(fp + "shared_experts.w1.weight");
        const int sh_inter = static_cast<int>(sh_w1.shape[0]);
        auto ffn_body = [&]() {
            launch_ffn_mhc_pre();
            const auto& sh_w3 = weights_->get(fp + "shared_experts.w3.weight");
            const auto& sh_w2 = weights_->get(fp + "shared_experts.w2.weight");
            SPARK_CUDA_CHECK(cudaEventRecord(ev_xnorm_ready_, stream_));
            SPARK_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, ev_xnorm_ready_, 0));
            kernels::launch_shared_w13_swiglu(ws.x_norm, sh_w1, sh_w3,
                                              decode_g_buf_.as<__nv_bfloat16>(), decode_u_buf_.as<__nv_bfloat16>(),
                                              shared_act_buf_.as<__nv_bfloat16>(), ws.B, sh_inter, ws.D,
                                              cfg_.swiglu_limit, shared_stream_);
            kernels::launch_linear_f32_out(shared_act_buf_.as<__nv_bfloat16>(), sh_w2,
                                           shared_out_f32_.as<float>(), ws.B, ws.D, sh_inter, false, shared_stream_);
            SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, shared_stream_));

            auto* rlog = decode_router_logits_.as<float>();
            auto* tw = decode_topk_w_.as<float>();
            auto* ti = decode_topk_i_.as<int32_t>();
            kernels::launch_linear_f32_out(ws.x_norm, weights_->get(fp + "gate.weight"),
                                           rlog, ws.B, cfg_.dspark_n_routed_experts, ws.D, false, stream_);
            const auto* gbias = weights_->find(fp + "gate.bias");
            kernels::launch_moe_gate(rlog, gbias ? static_cast<const float*>(gbias->data) : nullptr,
                                     tw, ti, ws.B, cfg_.dspark_n_routed_experts, mtp_topk,
                                     cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_, 1.0f);

            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                ws.x_norm, mtp_expert_descs_[m].as<kernels::ExpertWeightDesc>(),
                ti, tw, decode_act_buf_.as<__nv_bfloat16>(),
                mp.exp_start, mp.exp_count, mtp_topk, ws.D, mp.inter_dim,
                cfg_.swiglu_limit, stream_, ws.B,
                (ws.B == 1 && mtp_topk <= 16) ? nullptr : ws.y_acc_f32);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                decode_act_buf_.as<__nv_bfloat16>(), mtp_expert_descs_[m].as<kernels::ExpertWeightDesc>(),
                ti, ws.y_acc_f32, mp.exp_start, mp.exp_count, mtp_topk, ws.D, mp.inter_dim,
                stream_, ws.B, /*reuse_groups=*/true, shared_out_f32_.as<float>(),
                use_bf16_rdma_ ? ws.sub_out : nullptr, ev_shared_done_);
        };
        if (ws.can_graph) {
            detail::run_or_capture_graph(dspark_ffn_graphs_[m], dspark_ffn_warmed_[m], stream_, ffn_body);
        } else {
            ffn_body();
        }
        if (use_bf16_rdma_) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(ws.sub_out), static_cast<size_t>(ws.B) * ws.D, stream_);
            if (!ws.use_fused_mtp_post) {
                kernels::launch_hc_post_bf16_update(
                    ws.sub_out, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre, ws.B, ws.D, ws.hc, stream_);
            }
        } else {
            comm_->all_reduce_sum_f32(ws.y_acc_f32, static_cast<size_t>(ws.B) * ws.D, stream_);
            if (!ws.use_fused_mtp_post) {
                kernels::launch_hc_post_f32_update(
                    ws.y_acc_f32, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre, ws.B, ws.D, ws.hc, stream_);
            }
        }
        return;
    }

    launch_ffn_mhc_pre();
    const size_t moe_mark = scratch_.mark();
    run_moe(cfg_.num_hidden_layers + m, ws.x_norm, ws.sub_out, ws.B, true, m);
    scratch_.restore(moe_mark);
    if (!ws.use_fused_mtp_post) {
        kernels::launch_hc_post_bf16_update(
            ws.sub_out, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre, ws.B, ws.D, ws.hc, stream_);
    }
}

std::vector<int32_t> DeepSeekV41Model::dspark_sample_markov_gpu(int32_t last_tok,
                                                                float conf_threshold,
                                                                std::vector<float>* out_conf,
                                                                const DSparkDraftWorkspace& ws,
                                                                int32_t* out_step0_alt_tok) {
    if (out_step0_alt_tok) *out_step0_alt_tok = -1;
    const std::string last_p = "mtp." + std::to_string(cfg_.num_nextn_predict_layers - 1) + ".";
    const auto* mk_emb = weights_->find(last_p + "markov_head.embed.weight");
    const auto* mk_head = weights_->find(last_p + "markov_head.head.weight");
    const auto* conf_proj = weights_->find(last_p + "confidence_head.proj.weight");
    const int mr = cfg_.dspark_markov_rank;
    auto* mk_e_dev = (dspark_mk_e_.bytes() >= static_cast<size_t>(std::max(1, mr)) * sizeof(__nv_bfloat16))
                         ? dspark_mk_e_.as<__nv_bfloat16>()
                         : scratch_.alloc<__nv_bfloat16>(std::max(1, mr));

    const bool use_opt_stop = (conf_threshold < 0.0f) || RuntimeConfig::optimal_stop_fast();
    float step_ms = 25.0f, dt_moe = 3.5f;
    get_dspark_optimal_stop_params(step_ms, dt_moe);
    step_ms += 8.0f;  // Include sunk DSpark 3-layer MTP draft + Markov + seed fixed cost per step.
    float p_cum = 1.0f;
    float exp_toks = 1.0f;
    const bool use_repl_mk = (dspark_mk_emb_full_.bytes() >= static_cast<size_t>(cfg_.vocab_size) * std::max(1, mr) * sizeof(__nv_bfloat16));

    std::vector<int32_t> drafted;
    int32_t prev_id = last_tok;
    for (int i = 0; i < ws.B; ++i) {
        float* row_local = logits_local_.as<float>() + static_cast<size_t>(i) * ws.local_v;
        bool has_mke = false;
        if (mk_emb && mk_head) {
            const bool ms = !use_repl_mk && (mk_emb->shape[0] < cfg_.vocab_size);
            const auto* mk_ptr = use_repl_mk ? dspark_mk_emb_full_.as<__nv_bfloat16>()
                                             : static_cast<const __nv_bfloat16*>(mk_emb->data);
            kernels::launch_parallel_embedding_scalar(
                prev_id, mk_ptr, mk_e_dev, mr, ms ? ws.v_start : 0, ms ? ws.v_count : cfg_.vocab_size, stream_);
            if (ms && comm_->world_size() > 1) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(mk_e_dev), mr, stream_);
            }
            kernels::launch_linear_f32_out(mk_e_dev, *mk_head, row_local, 1, ws.local_v, mr, true, stream_);
            has_mke = true;
        }
        const bool has_conf = (conf_proj != nullptr && has_mke);
        const uint64_t target_seq = ++dspark_step_seq_;
        kernels::launch_dspark_conf_argmax_f32(
            row_local, ws.local_v, ws.hs,
            ws.x_col + static_cast<size_t>(i) * ws.D, mk_e_dev, ws.D, mr,
            has_conf ? conf_proj : nullptr, dspark_step_dev_, stream_, target_seq);
        detail::wait_c2c_doorbell_u64(&dspark_step_host_->seq, target_seq, stream_);
        float best_val = dspark_step_host_->best_val;
        int32_t tok = dspark_step_host_->best_idx;
        float sec_val = dspark_step_host_->second_val;
        int32_t sec_tok = dspark_step_host_->second_idx;
        float clogit = has_conf ? dspark_step_host_->clogit : 0.0f;
        if (comm_->world_size() > 1) {
            struct DraftArgConf { float val; int32_t idx; float sval; int32_t sidx; float clogit; float b_ms; float s_ms; };
            DraftArgConf my_ac{best_val, tok, sec_val, sec_tok, clogit, step_ms, dt_moe};
            DraftArgConf all_ac[16];
            std::vector<DraftArgConf> all_ac_vec;
            DraftArgConf* ac_ptr = (comm_->world_size() <= 16)
                                       ? all_ac
                                       : (all_ac_vec.resize(static_cast<size_t>(comm_->world_size())), all_ac_vec.data());
            comm_->all_gather_bytes_host(&my_ac, ac_ptr, sizeof(DraftArgConf));
            if (i == 0) { step_ms = ac_ptr[0].b_ms; dt_moe = ac_ptr[0].s_ms; }
            if (ws.local_v < cfg_.vocab_size) {
                float bv = -INFINITY, sv = -INFINITY;
                int32_t bi = 0, si = -1;
                auto push_cand = [&](float v, int32_t id) {
                    if (id < 0) return;
                    if (v > bv || (v == bv && id < bi)) {
                        if (id != bi) { sv = bv; si = bi; }
                        bv = v; bi = id;
                    } else if (id != bi && (v > sv || (v == sv && id < si))) {
                        sv = v; si = id;
                    }
                };
                for (int w = 0; w < comm_->world_size(); ++w) {
                    push_cand(ac_ptr[w].val, ac_ptr[w].idx);
                    push_cand(ac_ptr[w].sval, ac_ptr[w].sidx);
                }
                best_val = bv; tok = bi; sec_val = sv; sec_tok = si;
            } else {
                best_val = ac_ptr[0].val; tok = ac_ptr[0].idx; sec_val = ac_ptr[0].sval; sec_tok = ac_ptr[0].sidx;
            }
            if (has_conf) clogit = ac_ptr[0].clogit;
        }
        if (i == 0 && out_step0_alt_tok && sec_tok >= 0 && sec_tok != tok &&
            sec_tok != cfg_.eos_token_id && std::isfinite(sec_val) &&
            (!std::isfinite(best_val) || (best_val - sec_val) <= 2.5f)) {
            *out_step0_alt_tok = sec_tok;
        }
        const float conf_prob = has_conf ? (1.0f / (1.0f + std::exp(-clogit))) : 1.0f;
        if (out_conf) out_conf->push_back(conf_prob);
        if (use_opt_stop) {
            p_cum *= conf_prob;
            // Concave marginal MoE cost: later draft tokens reuse hot experts already loaded by earlier tokens.
            const float dt_i = dt_moe * std::max(0.50f, 1.0f - 0.12f * static_cast<float>(i));
            if (i == 0) {
                if (conf_prob < 0.12f) break;  // Sunk-cost guard: draft forward already paid!
            } else if (p_cum < (dt_i * exp_toks / step_ms)) {
                break;
            }
            exp_toks += p_cum;
            step_ms += dt_i;
        } else if (conf_prob < conf_threshold) {
            break;
        }
        drafted.push_back(tok);
        prev_id = tok;
        if (tok == cfg_.eos_token_id) break;
    }
    return drafted;
}

std::vector<int32_t> DeepSeekV41Model::dspark_sample_markov_fallback(int32_t last_tok,
                                                                     float conf_threshold,
                                                                     std::vector<float>* out_conf,
                                                                     const DSparkDraftWorkspace& ws,
                                                                     int32_t* out_step0_alt_tok) {
    if (out_step0_alt_tok) *out_step0_alt_tok = -1;
    const std::string last_p = "mtp." + std::to_string(cfg_.num_nextn_predict_layers - 1) + ".";
    const auto* mk_emb = weights_->find(last_p + "markov_head.embed.weight");
    const auto* mk_head = weights_->find(last_p + "markov_head.head.weight");
    const auto* conf_proj = weights_->find(last_p + "confidence_head.proj.weight");

    std::vector<float> draft_logits(static_cast<size_t>(ws.B) * cfg_.vocab_size);
    if (ws.local_v < cfg_.vocab_size && comm_->world_size() > 1) {
        if (logits_full_.bytes() < static_cast<size_t>(ws.B) * static_cast<size_t>(cfg_.vocab_size) * sizeof(float)) {
            logits_full_.allocate(static_cast<size_t>(ws.B) * static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        }
        for (int s = 0; s < ws.B; ++s) {
            comm_->all_gather_f32(logits_local_.as<float>() + static_cast<size_t>(s) * ws.local_v,
                                  logits_full_.as<float>() + static_cast<size_t>(s) * cfg_.vocab_size,
                                  ws.local_v, stream_);
        }
        SPARK_CUDA_CHECK(cudaMemcpyAsync(draft_logits.data(), logits_full_.data(), draft_logits.size() * 4, cudaMemcpyDeviceToHost, stream_));
    } else {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(draft_logits.data(), logits_local_.data(), draft_logits.size() * 4, cudaMemcpyDeviceToHost, stream_));
    }
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<int32_t> drafted;
    int32_t prev_id = last_tok;
    for (int i = 0; i < ws.B; ++i) {
        float* row_l = draft_logits.data() + static_cast<size_t>(i) * cfg_.vocab_size;
        __nv_bfloat16* mk_e_dev = nullptr;
        if (mk_emb && mk_head) {
            const int mr = cfg_.dspark_markov_rank;
            auto* pid_dev = scratch_.alloc<int32_t>(1);
            mk_e_dev = scratch_.alloc<__nv_bfloat16>(mr);
            auto* mk_l_dev = scratch_.alloc<float>(cfg_.vocab_size);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(pid_dev, &prev_id, 4, cudaMemcpyHostToDevice, stream_));
            const bool ms = (mk_emb->shape[0] < cfg_.vocab_size);
            kernels::launch_parallel_embedding(pid_dev, static_cast<const __nv_bfloat16*>(mk_emb->data),
                                               mk_e_dev, 1, mr, ms ? ws.v_start : 0, ms ? ws.v_count : cfg_.vocab_size, stream_);
            if (ms && comm_->world_size() > 1) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(mk_e_dev), mr, stream_);
            }
            const int mlv = static_cast<int>(mk_head->shape[0]);
            if (logits_local_.bytes() < static_cast<size_t>(mlv) * sizeof(float)) {
                invalidate_decode_graphs();
                logits_local_.allocate(static_cast<size_t>(mlv) * sizeof(float));
            }
            kernels::launch_linear_f32_out(mk_e_dev, *mk_head, logits_local_.as<float>(), 1, mlv, mr, false, stream_);
            std::vector<float> mk_bias(cfg_.vocab_size);
            if (mlv < cfg_.vocab_size && comm_->world_size() > 1) {
                comm_->all_gather_f32(logits_local_.as<float>(), mk_l_dev, mlv, stream_);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(mk_bias.data(), mk_l_dev, cfg_.vocab_size * 4, cudaMemcpyDeviceToHost, stream_));
            } else {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(mk_bias.data(), logits_local_.data(), cfg_.vocab_size * 4, cudaMemcpyDeviceToHost, stream_));
            }
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (int v = 0; v < cfg_.vocab_size; ++v) row_l[v] += mk_bias[v];
        }

        int32_t tok = static_cast<int32_t>(std::max_element(row_l, row_l + cfg_.vocab_size) - row_l);
        if (i == 0 && out_step0_alt_tok && cfg_.vocab_size >= 2) {
            float bv = row_l[tok], sv = -INFINITY;
            int32_t si = -1;
            for (int v = 0; v < cfg_.vocab_size; ++v) {
                if (v != tok && row_l[v] > sv) { sv = row_l[v]; si = v; }
            }
            if (si >= 0 && si != cfg_.eos_token_id && (bv - sv) <= 2.5f) *out_step0_alt_tok = si;
        }
        float conf_prob = 1.0f;
        if (conf_proj && mk_e_dev) {
            const int mr = cfg_.dspark_markov_rank;
            auto* cat_dev = scratch_.alloc<__nv_bfloat16>(ws.D + mr);
            auto* c_out = scratch_.alloc<float>(1);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(cat_dev, ws.x_col + static_cast<size_t>(i) * ws.D, ws.D * 2, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(cat_dev + ws.D, mk_e_dev, mr * 2, cudaMemcpyDeviceToDevice, stream_));
            kernels::launch_linear_f32_out(cat_dev, *conf_proj, c_out, 1, 1, ws.D + mr, false, stream_);
            float clogit = 0.0f;
            SPARK_CUDA_CHECK(cudaMemcpyAsync(&clogit, c_out, 4, cudaMemcpyDeviceToHost, stream_));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            conf_prob = 1.0f / (1.0f + std::exp(-clogit));
        }
        if (comm_->world_size() > 1) {
            const int32_t cur_alt = (i == 0 && out_step0_alt_tok) ? *out_step0_alt_tok : -1;
            struct DraftStepSync { int32_t tok; int32_t alt_tok; float conf_prob; } local_sync{tok, cur_alt, conf_prob};
            std::vector<DraftStepSync> all_sync(static_cast<size_t>(comm_->world_size()));
            comm_->all_gather_bytes_host(&local_sync, all_sync.data(), sizeof(DraftStepSync));
            tok = all_sync[0].tok;
            if (i == 0 && out_step0_alt_tok) *out_step0_alt_tok = all_sync[0].alt_tok;
            conf_prob = all_sync[0].conf_prob;
        }
        if (out_conf) out_conf->push_back(conf_prob);
        if (conf_prob < conf_threshold) break;
        drafted.push_back(tok);
        prev_id = tok;
        if (tok == cfg_.eos_token_id) break;
    }
    return drafted;
}

std::vector<int32_t> DeepSeekV41Model::run_dspark_draft_dev(int32_t last_tok,
                                                            const __nv_bfloat16* mh_last_dev,
                                                            int cur_pos,
                                                            float conf_threshold,
                                                            std::vector<float>* out_conf,
                                                            bool main_kv_already_seeded,
                                                            int32_t* out_step0_alt_tok,
                                                            const GenerationParams* sample_params,
                                                            uint64_t* draft_rng,
                                                            std::vector<SparseTokenDist>* out_draft_dists) {
    if (out_step0_alt_tok) *out_step0_alt_tok = -1;
    if (out_draft_dists) out_draft_dists->clear();
    if (!has_dspark_ || (!main_kv_already_seeded && mh_last_dev == nullptr)) return {};
    scratch_.reset();

    DSparkDraftWorkspace ws;
    dspark_prepare_draft_workspace(last_tok, mh_last_dev, cur_pos, main_kv_already_seeded, ws);

    const std::string last_p = "mtp." + std::to_string(cfg_.num_nextn_predict_layers - 1) + ".";
    const auto& head_w = weights_->get("head.weight");
    const auto& emb_w = weights_->get("embed.weight");
    auto emit_deferred_emb = [&]() {
        if (!ws.deferred_embed) return;
        kernels::launch_parallel_embedding_scalar_dev(
            dspark_last_tok_dev_.as<int32_t>(), static_cast<const __nv_bfloat16*>(emb_w.data),
            ws.emb0_dev, ws.D, ws.emb_sharded ? ws.v_start : 0,
            ws.emb_sharded ? ws.v_count : cfg_.vocab_size, stream_);
        if (ws.emb_sharded && comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(ws.emb0_dev), ws.D, stream_);
        }
    };
    const bool ran_whole = ws.can_graph && main_kv_already_seeded && !mtp_window_kv_.empty() &&
                           run_or_capture_dspark_whole_graph(
                               mtp_window_kv_[0].data(), logits_local_.data(), [&]() {
                                   const bool saved_cg = ws.can_graph;
                                   ws.can_graph = false;
                                   emit_deferred_emb();
                                   kernels::launch_dspark_broadcast_hc_init(
                                       ws.emb0_dev, noise_emb_dev_.as<__nv_bfloat16>(), ws.h_d, ws.pre_d,
                                       ws.B, ws.D, ws.hc, stream_);
                                   for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
                                       dspark_run_mtp_attn_stage(m, cur_pos, true, ws);
                                       dspark_run_mtp_ffn_stage(m, ws);
                                   }
                                   if (ws.use_fused_mtp_post && cfg_.num_nextn_predict_layers > 0) {
                                       if (use_bf16_rdma_ || comm_->world_size() == 1) {
                                           kernels::launch_hc_post_bf16_update(
                                               ws.sub_out, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre, ws.B, ws.D, ws.hc, stream_);
                                       } else {
                                           kernels::launch_hc_post_f32_update(
                                               ws.y_acc_f32, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre, ws.B, ws.D, ws.hc, stream_);
                                       }
                                   }
                                   kernels::launch_hc_pre(ws.h_d, ws.pre_d, ws.x_col, ws.B, ws.D, ws.hc, stream_);
                                   detail::launch_rmsnorm_tensor(ws.x_col, weights_->get(last_p + "norm.weight"),
                                                                 ws.x_norm, ws.B, ws.D, cfg_.rms_norm_eps, stream_);
                                   kernels::launch_linear_f32_out(ws.x_norm, head_w, logits_local_.as<float>(),
                                                                  ws.B, ws.local_v, ws.D, false, stream_);
                                   ws.can_graph = saved_cg;
                               });
    if (!ran_whole) {
        emit_deferred_emb();
        if (!ws.can_graph && ws.deferred_embed) {
            kernels::launch_dspark_broadcast_hc_init(
                ws.emb0_dev, noise_emb_dev_.as<__nv_bfloat16>(), ws.h_d, ws.pre_d, ws.B, ws.D, ws.hc, stream_);
        }
        for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
            dspark_run_mtp_attn_stage(m, cur_pos, main_kv_already_seeded, ws);
            dspark_run_mtp_ffn_stage(m, ws);
        }
        auto head_body = [&]() {
            if (ws.can_graph && cfg_.num_nextn_predict_layers > 0) {
                if (use_bf16_rdma_ || comm_->world_size() == 1) {
                    kernels::launch_hc_post_bf16_update(
                        ws.sub_out, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre, ws.B, ws.D, ws.hc, stream_);
                } else {
                    kernels::launch_hc_post_f32_update(
                        ws.y_acc_f32, ws.h_next, ws.ffn_post, ws.ffn_comb, ws.h_d, ws.pre_d, ws.ffn_pre, ws.B, ws.D, ws.hc, stream_);
                }
            }
            kernels::launch_hc_pre(ws.h_d, ws.pre_d, ws.x_col, ws.B, ws.D, ws.hc, stream_);
            detail::launch_rmsnorm_tensor(ws.x_col, weights_->get(last_p + "norm.weight"), ws.x_norm, ws.B, ws.D, cfg_.rms_norm_eps, stream_);
            kernels::launch_linear_f32_out(ws.x_norm, head_w, logits_local_.as<float>(), ws.B, ws.local_v, ws.D, false, stream_);
        };
        if (ws.can_graph) {
            detail::run_or_capture_graph(dspark_head_graph_, dspark_head_warmed_, stream_, head_body);
        } else {
            head_body();
        }
    }

    const auto* mk_head = weights_->find(last_p + "markov_head.head.weight");
    const bool gpu_markov_fast = (!mk_head || static_cast<int>(mk_head->shape[0]) == ws.local_v);
    if (gpu_markov_fast && dspark_step_host_ != nullptr && dspark_step_dev_ != nullptr) {
        if (sample_params != nullptr && sample_params->temperature > 0.0f &&
            draft_rng != nullptr && out_draft_dists != nullptr &&
            topk_doorbell_pairs_host_ != nullptr && topk_doorbell_pairs_dev_ != nullptr &&
            topk_doorbell_seq_host_ != nullptr && topk_doorbell_seq_dev_ != nullptr) {
            return dspark_sample_markov_stochastic_gpu(
                last_tok, conf_threshold, out_conf, ws, *sample_params, *draft_rng, *out_draft_dists);
        }
        return dspark_sample_markov_gpu(last_tok, conf_threshold, out_conf, ws, out_step0_alt_tok);
    }
    return dspark_sample_markov_fallback(last_tok, conf_threshold, out_conf, ws, out_step0_alt_tok);
}

}  // namespace spark
