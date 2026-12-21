#include "spark/model.hpp"
#include "spark/kernels.cuh"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace spark {

void DeepSeekV41Model::run_dspark_prefill_seed_dev(const __nv_bfloat16* mh_dev,
                                                   int start_pos,
                                                   int seqlen) {
    if (!has_dspark_ || seqlen <= 0 || mh_dev == nullptr) return;
    scratch_.reset();
    const int D = cfg_.hidden_size;
    const int in_d = static_cast<int>(cfg_.dspark_target_layer_ids.size()) * D;
    const int win = cfg_.sliding_window;
    // Only the trailing `win` rows can reside in mtp_window_kv_ (saves 16x work on 2048-tok prefill!)
    if (seqlen > win) {
        int drop = seqlen - win;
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
    const auto& mn = weights_->get("mtp.0.main_norm.weight");
    kernels::launch_rmsnorm(mx_raw,
                            mn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(mn.data) : nullptr,
                            mn.dtype == TensorDType::FP32 ? static_cast<const float*>(mn.data) : nullptr,
                            mx_norm, seqlen, D, cfg_.rms_norm_eps, stream_);

    for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
        std::string ap = "mtp." + std::to_string(m) + ".attn.";
        kernels::launch_linear(mx_norm, weights_->get(ap + "wkv.weight"), kv_raw, seqlen, cfg_.head_dim, D, false, stream_);
        const auto& kvn = weights_->get(ap + "kv_norm.weight");
        kernels::launch_rmsnorm(kv_raw,
                                kvn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(kvn.data) : nullptr,
                                kvn.dtype == TensorDType::FP32 ? static_cast<const float*>(kvn.data) : nullptr,
                                kv_norm, seqlen, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
        kernels::launch_apply_rope_tail(kv_norm, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                        pos_dev, seqlen, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(kv_norm, seqlen, cfg_.head_dim, stream_);

        size_t row_b = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);
        int write_start = std::max(0, seqlen - win);
        int write_n = seqlen - write_start;
        int w_slot = (start_pos + write_start) % win;
        int w_first = std::min(write_n, win - w_slot);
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

std::vector<int32_t> DeepSeekV41Model::run_dspark_draft_dev(int32_t last_tok,
                                                            const __nv_bfloat16* mh_last_dev,
                                                            int cur_pos,
                                                            float conf_threshold,
                                                            std::vector<float>* out_conf,
                                                            bool main_kv_already_seeded) {
    if (!has_dspark_ || (!main_kv_already_seeded && mh_last_dev == nullptr)) return {};
    scratch_.reset();
    const int B = cfg_.dspark_block_size;
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int win = cfg_.sliding_window;
    const int in_d = static_cast<int>(cfg_.dspark_target_layer_ids.size()) * D;
    const bool tp_attn = tp_attn_;
    const int n_local_heads = n_local_heads_;
    const int n_local_groups = n_local_groups_;

    // 1. Project main_x only if not already seeded into mtp_window_kv_ (saves 78 MB main_proj + 3x wkv!)
    __nv_bfloat16* mx_norm = nullptr;
    if (!main_kv_already_seeded) {
        auto* mx_raw = scratch_.alloc<__nv_bfloat16>(D);
        mx_norm = scratch_.alloc<__nv_bfloat16>(D);
        kernels::launch_linear(mh_last_dev, weights_->get("mtp.0.main_proj.weight"), mx_raw, 1, D, in_d, false, stream_);
        const auto& mn = weights_->get("mtp.0.main_norm.weight");
        kernels::launch_rmsnorm(mx_raw,
                                mn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(mn.data) : nullptr,
                                mn.dtype == TensorDType::FP32 ? static_cast<const float*>(mn.data) : nullptr,
                                mx_norm, 1, D, cfg_.rms_norm_eps, stream_);
    }

    int v_start = 0, v_count = 0;
    ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), v_start, v_count);
    const auto& emb_w = weights_->get("embed.weight");
    const bool emb_sharded = (emb_w.shape[0] < cfg_.vocab_size);
    const auto& head_w = weights_->get("head.weight");
    const int local_v = static_cast<int>(head_w.shape[0]);
    const int hs = (local_v < cfg_.vocab_size) ? v_start : 0;
    if (logits_local_.bytes() < static_cast<size_t>(B) * static_cast<size_t>(local_v) * sizeof(float)) {
        invalidate_decode_graphs();
        logits_local_.allocate(static_cast<size_t>(B) * static_cast<size_t>(local_v) * sizeof(float));
    }

    // Cache constant dspark_noise_token_id embedding once -> only embed + AllReduce 1 token (last_tok) instead of 5!
    if (!noise_emb_ready_ && B > 1) {
        kernels::launch_parallel_embedding_scalar(
            cfg_.dspark_noise_token_id, static_cast<const __nv_bfloat16*>(emb_w.data),
            noise_emb_dev_.as<__nv_bfloat16>(),
            D, emb_sharded ? v_start : 0, emb_sharded ? v_count : cfg_.vocab_size, stream_);
        if (emb_sharded && comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(noise_emb_dev_.data()), D, stream_);
        }
        noise_emb_ready_ = true;
    }

    const bool fixed_bufs_ok = (B >= 1 && B <= kMaxGraphM &&
                                dspark_emb0_.bytes() >= static_cast<size_t>(D) * sizeof(__nv_bfloat16) &&
                                dspark_h_d_.bytes() >= static_cast<size_t>(B) * hc * D * sizeof(__nv_bfloat16) &&
                                dspark_pre_d_.bytes() >= static_cast<size_t>(B) * hc * sizeof(float) &&
                                dspark_dpos_.bytes() >= static_cast<size_t>(B) * sizeof(int32_t) &&
                                dspark_kv_cat_.bytes() >= static_cast<size_t>(win + B) * cfg_.head_dim * sizeof(__nv_bfloat16));
    auto* emb0_dev = fixed_bufs_ok ? dspark_emb0_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(D);
    kernels::launch_parallel_embedding_scalar(
        last_tok, static_cast<const __nv_bfloat16*>(emb_w.data), emb0_dev,
        D, emb_sharded ? v_start : 0, emb_sharded ? v_count : cfg_.vocab_size, stream_);
    if (emb_sharded && comm_->world_size() > 1) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(emb0_dev), D, stream_);
    }

    auto* h_d = fixed_bufs_ok ? dspark_h_d_.as<__nv_bfloat16>()
                              : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * hc * D);
    auto* pre_d = fixed_bufs_ok ? dspark_pre_d_.as<float>()
                                : scratch_.alloc<float>(static_cast<size_t>(B) * hc);

    // Positions: main token at cur_pos, draft tokens at cur_pos + 1 .. cur_pos + B
    const int rope_max_pos = std::max(0, rope_len_ - 1);
    int32_t dpos_stack[32];
    std::vector<int32_t> dpos_vec;
    int32_t* dpos_h = (B <= 32) ? dpos_stack : (dpos_vec.resize(B), dpos_vec.data());
    for (int s = 0; s < B; ++s) dpos_h[s] = std::min(cur_pos + 1 + s, rope_max_pos);
    int32_t* mpos_dev = nullptr;
    if (!main_kv_already_seeded) {
        mpos_dev = scratch_.alloc<int32_t>(1);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(mpos_dev, &cur_pos, 4, cudaMemcpyHostToDevice, stream_));
    }
    auto* dpos_dev = fixed_bufs_ok ? dspark_dpos_.as<int32_t>() : scratch_.alloc<int32_t>(B);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(dpos_dev, dpos_h, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    // Build DSpark attention indices: [0..min(win, cur_pos+1)-1, win..win+B-1]
    const int valid_w = std::min(win, cur_pos + 1);
    const int total_k = valid_w + B;
    int32_t* d_idxs_dev = nullptr;
    if (valid_w == win && fixed_bufs_ok &&
        dspark_idxs_win_.bytes() >= static_cast<size_t>(B) * total_k * sizeof(int32_t)) {
        if (!dspark_idxs_win_ready_) {
            std::vector<int32_t> d_idxs(static_cast<size_t>(B) * total_k);
            for (int s = 0; s < B; ++s) {
                for (int j = 0; j < win + B; ++j) d_idxs[static_cast<size_t>(s) * total_k + j] = j;
            }
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dspark_idxs_win_.data(), d_idxs.data(),
                                             d_idxs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            dspark_idxs_win_ready_ = true;
        }
        d_idxs_dev = dspark_idxs_win_.as<int32_t>();
    } else {
        std::vector<int32_t> d_idxs(static_cast<size_t>(B) * total_k);
        for (int s = 0; s < B; ++s) {
            for (int j = 0; j < valid_w; ++j) d_idxs[static_cast<size_t>(s) * total_k + j] = j;
            for (int j = 0; j < B; ++j) d_idxs[static_cast<size_t>(s) * total_k + valid_w + j] = win + j;
        }
        d_idxs_dev = scratch_.alloc<int32_t>(d_idxs.size());
        SPARK_CUDA_CHECK(cudaMemcpyAsync(d_idxs_dev, d_idxs.data(), d_idxs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }

    // 2. Run 3 DSparkBlock stages (mtp.0 .. mtp.2) — Segmented CUDA-Graphed in steady state!
    const int mtp_topk = cfg_.dspark_num_experts_per_tok;
    bool all_mtp_seg_ok = (fixed_bufs_ok && comm_->world_size() > 1 && B * mtp_topk <= 256 &&
                           static_cast<int>(mtp_moe_part_.size()) == cfg_.num_nextn_predict_layers &&
                           static_cast<int>(mtp_expert_descs_.size()) == cfg_.num_nextn_predict_layers);
    for (int m = 0; m < cfg_.num_nextn_predict_layers && all_mtp_seg_ok; ++m) {
        const std::string fp_chk = "mtp." + std::to_string(m) + ".ffn.";
        const MoEPartition& mp_chk = mtp_moe_part_[m];
        const auto* sh_chk = weights_->find(fp_chk + "shared_experts.w1.weight");
        const auto* fe_chk = weights_->find(fp_chk + "experts." + std::to_string(mp_chk.exp_start) + ".w1.weight");
        const int shi = sh_chk ? static_cast<int>(sh_chk->shape[0]) : 0;
        if (!sh_chk || shi >= cfg_.moe_intermediate_size ||
            !fe_chk || fe_chk->dtype != TensorDType::MXFP4_UE8M0 ||
            mtp_expert_descs_[m].bytes() == 0 ||
            decode_act_buf_.bytes() < static_cast<size_t>(B) * mtp_topk * mp_chk.inter_dim * sizeof(__nv_bfloat16) ||
            shared_act_buf_.bytes() < static_cast<size_t>(B) * shi * sizeof(__nv_bfloat16) ||
            shared_out_f32_.bytes() < static_cast<size_t>(B) * D * sizeof(float)) {
            all_mtp_seg_ok = false;
        }
    }
    const bool can_graph_dspark =
        (all_mtp_seg_ok && use_decode_graph_ && !profile_enabled_ &&
         main_kv_already_seeded && valid_w == win &&
         !mtp_window_kv_.empty() && mtp_window_kv_[0].data() == dspark_primary_kv0_ptr_ &&
         static_cast<int>(dspark_attn_graphs_.size()) == cfg_.num_nextn_predict_layers &&
         static_cast<int>(dspark_ffn_graphs_.size()) == cfg_.num_nextn_predict_layers);

    auto* attn_pre  = fixed_bufs_ok ? decode_attn_pre_.as<float>()  : scratch_.alloc<float>(static_cast<size_t>(B) * hc);
    auto* attn_post = fixed_bufs_ok ? decode_attn_post_.as<float>() : scratch_.alloc<float>(static_cast<size_t>(B) * hc);
    auto* attn_comb = fixed_bufs_ok ? decode_attn_comb_.as<float>() : scratch_.alloc<float>(static_cast<size_t>(B) * hc * hc);
    auto* ffn_pre   = fixed_bufs_ok ? decode_ffn_pre_.as<float>()   : scratch_.alloc<float>(static_cast<size_t>(B) * hc);
    auto* ffn_post  = fixed_bufs_ok ? decode_ffn_post_.as<float>()  : scratch_.alloc<float>(static_cast<size_t>(B) * hc);
    auto* ffn_comb  = fixed_bufs_ok ? decode_ffn_comb_.as<float>()  : scratch_.alloc<float>(static_cast<size_t>(B) * hc * hc);
    auto* x_col     = fixed_bufs_ok ? decode_x_col_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * D);
    auto* x_norm    = fixed_bufs_ok ? decode_x_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * D);
    auto* sub_out   = fixed_bufs_ok ? decode_sub_out_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * D);
    auto* h_next    = fixed_bufs_ok ? decode_h_next_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * hc * D);
    auto* y_acc_f32 = fixed_bufs_ok ? decode_y_acc_f32_.as<float>() : scratch_.alloc<float>(static_cast<size_t>(B) * D);
    auto* kv_cat    = fixed_bufs_ok ? dspark_kv_cat_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(win + B) * cfg_.head_dim);
    auto* qr        = fixed_bufs_ok ? seg_qr_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * cfg_.q_lora_rank);
    auto* qrn       = fixed_bufs_ok ? seg_qr_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * cfg_.q_lora_rank);
    auto* q         = fixed_bufs_ok ? seg_q_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * n_local_heads * cfg_.head_dim);
    auto* dkv       = fixed_bufs_ok ? seg_kv_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * cfg_.head_dim);
    auto* dkvn      = fixed_bufs_ok ? seg_kv_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * cfg_.head_dim);
    auto* ao        = fixed_bufs_ok ? seg_attn_o_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * n_local_heads * cfg_.head_dim);
    auto* wom       = fixed_bufs_ok ? seg_wo_mid_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(B) * n_local_groups * cfg_.o_lora_rank);

    auto run_or_cap_mtp = [&](cudaGraphExec_t& gexec, uint8_t& warmed, auto&& body) {
        if (!can_graph_dspark) {
            body();
            return;
        }
        if (gexec != nullptr) {
            SPARK_CUDA_CHECK(cudaGraphLaunch(gexec, stream_));
            return;
        }
        if (!warmed) {
            warmed = 1;
            body();
            return;
        }
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        cudaGraph_t graph = nullptr;
        SPARK_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed));
        bool captured = false;
        struct CaptureAbortGuard {
            cudaStream_t s;
            bool& done;
            ~CaptureAbortGuard() {
                if (!done) {
                    cudaGraph_t tmp = nullptr;
                    cudaStreamEndCapture(s, &tmp);
                    if (tmp) cudaGraphDestroy(tmp);
                }
            }
        } cap_guard{stream_, captured};
        body();
        SPARK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        captured = true;
        SPARK_CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, 0));
        SPARK_CUDA_CHECK(cudaGraphDestroy(graph));
        SPARK_CUDA_CHECK(cudaGraphLaunch(gexec, stream_));
    };

    if (!can_graph_dspark) {
        kernels::launch_dspark_broadcast_hc_init(emb0_dev, noise_emb_dev_.as<__nv_bfloat16>(), h_d, pre_d, B, D, hc, stream_);
    }

    cudaGraphExec_t dummy_g = nullptr;
    uint8_t dummy_w = 0;
    for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
        const std::string lp = "mtp." + std::to_string(m) + ".";
        const std::string ap = lp + "attn.";
        const std::string fp = lp + "ffn.";
        cudaGraphExec_t& ga = can_graph_dspark ? dspark_attn_graphs_[m] : dummy_g;
        uint8_t& wa = can_graph_dspark ? dspark_attn_warmed_[m] : dummy_w;
        cudaGraphExec_t& gf = can_graph_dspark ? dspark_ffn_graphs_[m] : dummy_g;
        uint8_t& wf = can_graph_dspark ? dspark_ffn_warmed_[m] : dummy_w;

        run_or_cap_mtp(ga, wa, [&]() {
            const auto& anw = weights_->get(lp + "attn_norm.weight");
            const auto* anw_bf16 = anw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(anw.data) : nullptr;
            const auto* anw_f32  = anw.dtype == TensorDType::FP32 ? static_cast<const float*>(anw.data) : nullptr;
            if (can_graph_dspark && m == 0) {
                kernels::launch_dspark_broadcast_hc_init(emb0_dev, noise_emb_dev_.as<__nv_bfloat16>(), h_d, pre_d, B, D, hc, stream_);
            }
            if (can_graph_dspark && m > 0) {
                if (use_bf16_rdma_ || comm_->world_size() == 1) {
                    kernels::launch_hc_post_bf16_pre_rmsnorm(
                        sub_out, h_next, ffn_post, ffn_comb, h_d, pre_d, ffn_pre,
                        ffn_pre, anw_bf16, anw_f32, x_norm, B, D, hc, cfg_.rms_norm_eps, stream_);
                } else {
                    kernels::launch_hc_post_f32_pre_rmsnorm(
                        y_acc_f32, h_next, ffn_post, ffn_comb, h_d, pre_d, ffn_pre,
                        ffn_pre, anw_bf16, anw_f32, x_norm, B, D, hc, cfg_.rms_norm_eps, stream_);
                }
                kernels::launch_hc_mixes_sinkhorn(
                    h_d,
                    static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
                    static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
                    static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
                    attn_pre, attn_post, attn_comb, B, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
            } else {
                kernels::launch_hc_mixes_sinkhorn(
                    h_d,
                    static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
                    static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
                    static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
                    attn_pre, attn_post, attn_comb, B, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
                kernels::launch_hc_pre_rmsnorm(h_d, pre_d, anw_bf16, anw_f32, x_norm, B, D, hc, cfg_.rms_norm_eps, stream_);
            }

            const auto& kvnw = weights_->get(ap + "kv_norm.weight");
            if (!main_kv_already_seeded) {
                auto* mkv = scratch_.alloc<__nv_bfloat16>(cfg_.head_dim);
                auto* mkvn = scratch_.alloc<__nv_bfloat16>(cfg_.head_dim);
                kernels::launch_linear(mx_norm, weights_->get(ap + "wkv.weight"), mkv, 1, cfg_.head_dim, D, false, stream_);
                kernels::launch_rmsnorm(mkv,
                                        kvnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(kvnw.data) : nullptr,
                                        kvnw.dtype == TensorDType::FP32 ? static_cast<const float*>(kvnw.data) : nullptr,
                                        mkvn, 1, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
                kernels::launch_apply_rope_tail(mkvn, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                                mpos_dev, 1, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
                kernels::launch_act_quant_fp8_inplace(mkvn, 1, cfg_.head_dim, stream_);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    mtp_window_kv_[m].as<__nv_bfloat16>() + static_cast<size_t>(cur_pos % win) * cfg_.head_dim,
                    mkvn, static_cast<size_t>(cfg_.head_dim) * 2, cudaMemcpyDeviceToDevice, stream_));
            }

            kernels::launch_linear(x_norm, weights_->get(ap + "wq_a.weight"), qr, B, cfg_.q_lora_rank, D, false, stream_);
            const auto& qnw = weights_->get(ap + "q_norm.weight");
            kernels::launch_rmsnorm(qr,
                                    qnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(qnw.data) : nullptr,
                                    qnw.dtype == TensorDType::FP32 ? static_cast<const float*>(qnw.data) : nullptr,
                                    qrn, B, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
            kernels::launch_linear(qrn, weights_->get(ap + "wq_b.weight"), q, B, n_local_heads * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
            kernels::launch_apply_rope_tail(q, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                            dpos_dev, B, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);

            kernels::launch_linear(x_norm, weights_->get(ap + "wkv.weight"), dkv, B, cfg_.head_dim, D, false, stream_);
            kernels::launch_rmsnorm(dkv,
                                    kvnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(kvnw.data) : nullptr,
                                    kvnw.dtype == TensorDType::FP32 ? static_cast<const float*>(kvnw.data) : nullptr,
                                    dkvn, B, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
            kernels::launch_apply_rope_tail(dkvn, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                            dpos_dev, B, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
            kernels::launch_act_quant_fp8_inplace(dkvn, B, cfg_.head_dim, stream_);

            kernels::launch_concat_bf16_rows(mtp_window_kv_[m].as<__nv_bfloat16>(), win * cfg_.head_dim,
                                             dkvn, B * cfg_.head_dim, kv_cat, stream_);

            const auto* sink_t = weights_->find(ap + "attn_sink");
            kernels::launch_csa2_sparse_attn(q, kv_cat, nullptr, nullptr,
                                             sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
                                             d_idxs_dev, ao, B, n_local_heads, cfg_.head_dim, win + B, 0, total_k,
                                             1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);
            kernels::launch_apply_rope_tail(ao, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                            dpos_dev, B, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
            kernels::launch_act_quant_fp8_inplace(ao, B * n_local_heads, cfg_.head_dim, stream_);

            int gid = (n_local_heads * cfg_.head_dim) / n_local_groups;
            kernels::launch_grouped_wo_a_tensor(ao, weights_->get(ap + "wo_a.weight"),
                                                wom, B, n_local_groups, cfg_.o_lora_rank, gid, stream_);
            const auto& wob = weights_->get(ap + "wo_b.weight");
            if (tp_attn && !use_bf16_rdma_) {
                kernels::launch_linear_f32_out(wom, wob, y_acc_f32, B, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
            } else {
                kernels::launch_linear(wom, wob, sub_out, B, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
            }
        });

        if (tp_attn) {
            if (use_bf16_rdma_) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(sub_out), static_cast<size_t>(B) * D, stream_);
            } else {
                comm_->all_reduce_sum_f32(y_acc_f32, static_cast<size_t>(B) * D, stream_);
            }
        }

        // MTP MoE sub-block (segmented CUDA Graph when can_graph_dspark, else fused eager run_moe!)
        const MoEPartition& mp = mtp_moe_part_[m];
        const auto* sh_w1_p = weights_->find(fp + "shared_experts.w1.weight");
        const int sh_inter = sh_w1_p ? static_cast<int>(sh_w1_p->shape[0]) : 0;
        const bool can_seg_mtp_moe = all_mtp_seg_ok;

        if (can_seg_mtp_moe) {
            run_or_cap_mtp(gf, wf, [&]() {
                const auto& fnw = weights_->get(lp + "ffn_norm.weight");
                const auto* fnw_bf16 = fnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fnw.data) : nullptr;
                const auto* fnw_f32  = fnw.dtype == TensorDType::FP32 ? static_cast<const float*>(fnw.data) : nullptr;
                if (tp_attn && !use_bf16_rdma_) {
                    kernels::launch_hc_post_f32_pre_rmsnorm(
                        y_acc_f32, h_d, attn_post, attn_comb, h_next, nullptr, nullptr,
                        attn_pre, fnw_bf16, fnw_f32, x_norm, B, D, hc, cfg_.rms_norm_eps, stream_);
                } else {
                    kernels::launch_hc_post_bf16_pre_rmsnorm(
                        sub_out, h_d, attn_post, attn_comb, h_next, nullptr, nullptr,
                        attn_pre, fnw_bf16, fnw_f32, x_norm, B, D, hc, cfg_.rms_norm_eps, stream_);
                }
                kernels::launch_hc_mixes_sinkhorn(
                    h_next,
                    static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
                    static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
                    static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
                    ffn_pre, ffn_post, ffn_comb, B, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);

                const auto& sh_w1 = *sh_w1_p;
                const auto& sh_w3 = weights_->get(fp + "shared_experts.w3.weight");
                const auto& sh_w2 = weights_->get(fp + "shared_experts.w2.weight");
                SPARK_CUDA_CHECK(cudaEventRecord(ev_xnorm_ready_, stream_));
                SPARK_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, ev_xnorm_ready_, 0));
                kernels::launch_shared_w13_swiglu(x_norm, sh_w1, sh_w3,
                                                  decode_g_buf_.as<__nv_bfloat16>(), decode_u_buf_.as<__nv_bfloat16>(),
                                                  shared_act_buf_.as<__nv_bfloat16>(), B, sh_inter, D,
                                                  cfg_.swiglu_limit, shared_stream_);
                kernels::launch_linear_f32_out(shared_act_buf_.as<__nv_bfloat16>(), sh_w2,
                                               shared_out_f32_.as<float>(), B, D, sh_inter, false, shared_stream_);
                SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, shared_stream_));

                auto* rlog = decode_router_logits_.as<float>();
                auto* tw = decode_topk_w_.as<float>();
                auto* ti = decode_topk_i_.as<int32_t>();
                kernels::launch_linear_f32_out(x_norm, weights_->get(fp + "gate.weight"),
                                               rlog, B, cfg_.dspark_n_routed_experts, D, false, stream_);
                const auto* gbias = weights_->find(fp + "gate.bias");
                kernels::launch_moe_gate(rlog, gbias ? static_cast<const float*>(gbias->data) : nullptr,
                                         tw, ti, B, cfg_.dspark_n_routed_experts, mtp_topk,
                                         cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_, 1.0f);

                SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(B) * D * sizeof(float), stream_));
                kernels::launch_moe_decode_w13_swiglu_mxfp4(
                    x_norm, mtp_expert_descs_[m].as<kernels::ExpertWeightDesc>(),
                    ti, tw, decode_act_buf_.as<__nv_bfloat16>(),
                    mp.exp_start, mp.exp_count, mtp_topk, D, mp.inter_dim,
                    cfg_.swiglu_limit, stream_, B);
                kernels::launch_moe_decode_w2_reduce_mxfp4(
                    decode_act_buf_.as<__nv_bfloat16>(), mtp_expert_descs_[m].as<kernels::ExpertWeightDesc>(),
                    ti, y_acc_f32, mp.exp_start, mp.exp_count, mtp_topk, D, mp.inter_dim,
                    stream_, B, /*reuse_groups=*/true, shared_out_f32_.as<float>(),
                    use_bf16_rdma_ ? sub_out : nullptr, ev_shared_done_);
            });

            if (use_bf16_rdma_) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(sub_out), static_cast<size_t>(B) * D, stream_);
                if (!can_graph_dspark) {
                    kernels::launch_hc_post_bf16_update(
                        sub_out, h_next, ffn_post, ffn_comb, h_d, pre_d, ffn_pre, B, D, hc, stream_);
                }
            } else {
                comm_->all_reduce_sum_f32(y_acc_f32, static_cast<size_t>(B) * D, stream_);
                if (!can_graph_dspark) {
                    kernels::launch_hc_post_f32_update(
                        y_acc_f32, h_next, ffn_post, ffn_comb, h_d, pre_d, ffn_pre, B, D, hc, stream_);
                }
            }
        } else {
            const auto& fnw = weights_->get(lp + "ffn_norm.weight");
            const auto* fnw_bf16 = fnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fnw.data) : nullptr;
            const auto* fnw_f32  = fnw.dtype == TensorDType::FP32 ? static_cast<const float*>(fnw.data) : nullptr;
            if (tp_attn && !use_bf16_rdma_) {
                kernels::launch_hc_post_f32_pre_rmsnorm(
                    y_acc_f32, h_d, attn_post, attn_comb, h_next, nullptr, nullptr,
                    attn_pre, fnw_bf16, fnw_f32, x_norm, B, D, hc, cfg_.rms_norm_eps, stream_);
            } else {
                kernels::launch_hc_post_bf16_pre_rmsnorm(
                    sub_out, h_d, attn_post, attn_comb, h_next, nullptr, nullptr,
                    attn_pre, fnw_bf16, fnw_f32, x_norm, B, D, hc, cfg_.rms_norm_eps, stream_);
            }
            kernels::launch_hc_mixes_sinkhorn(
                h_next,
                static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
                static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
                static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
                ffn_pre, ffn_post, ffn_comb, B, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
            const size_t moe_mark = scratch_.mark();
            run_moe(cfg_.num_hidden_layers + m, x_norm, sub_out, B, true, m);
            scratch_.restore(moe_mark);
            if (!can_graph_dspark) {
                kernels::launch_hc_post_bf16_update(
                    sub_out, h_next, ffn_post, ffn_comb, h_d, pre_d, ffn_pre, B, D, hc, stream_);
            }
        }
    }

    // 3. Final DSpark Head + Markov Head + Confidence Head (preserving BF16->FP32 precision!)
    std::string last_p = "mtp." + std::to_string(cfg_.num_nextn_predict_layers - 1) + ".";
    run_or_cap_mtp(dspark_head_graph_, dspark_head_warmed_, [&]() {
        if (can_graph_dspark && cfg_.num_nextn_predict_layers > 0) {
            if (use_bf16_rdma_ || comm_->world_size() == 1) {
                kernels::launch_hc_post_bf16_update(
                    sub_out, h_next, ffn_post, ffn_comb, h_d, pre_d, ffn_pre, B, D, hc, stream_);
            } else {
                kernels::launch_hc_post_f32_update(
                    y_acc_f32, h_next, ffn_post, ffn_comb, h_d, pre_d, ffn_pre, B, D, hc, stream_);
            }
        }
        kernels::launch_hc_pre(h_d, pre_d, x_col, B, D, hc, stream_);
        const auto& lnorm = weights_->get(last_p + "norm.weight");
        kernels::launch_rmsnorm(x_col,
                                lnorm.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(lnorm.data) : nullptr,
                                lnorm.dtype == TensorDType::FP32 ? static_cast<const float*>(lnorm.data) : nullptr,
                                x_norm, B, D, cfg_.rms_norm_eps, stream_);
        kernels::launch_linear_f32_out(x_norm, head_w, logits_local_.as<float>(), B, local_v, D, false, stream_);
    });

    // Autoregressive Markov bias + Confidence gate + GPU Argmax (zero D2D/H2D/D2H copies per draft token!)
    const auto* mk_emb = weights_->find(last_p + "markov_head.embed.weight");
    const auto* mk_head = weights_->find(last_p + "markov_head.head.weight");
    const auto* conf_proj = weights_->find(last_p + "confidence_head.proj.weight");
    const bool gpu_markov_fast = (!mk_head || static_cast<int>(mk_head->shape[0]) == local_v);

    std::vector<int32_t> drafted;
    int32_t prev_id = last_tok;
    if (gpu_markov_fast && dspark_step_host_ != nullptr && dspark_step_dev_ != nullptr) {
        int mr = cfg_.dspark_markov_rank;
        auto* mk_e_dev = (dspark_mk_e_.bytes() >= static_cast<size_t>(std::max(1, mr)) * sizeof(__nv_bfloat16))
                             ? dspark_mk_e_.as<__nv_bfloat16>()
                             : scratch_.alloc<__nv_bfloat16>(std::max(1, mr));

        const bool use_opt_stop = (conf_threshold < 0.0f) || RuntimeConfig::global().optimal_stop;
        float p_cum = 1.0f;
        float exp_toks = 1.0f;
        float step_ms = 36.0f;
        constexpr float kDtMoe = 7.5f;

        for (int i = 0; i < B; ++i) {
            float* row_local = logits_local_.as<float>() + static_cast<size_t>(i) * local_v;
            bool has_mke = false;
            if (mk_emb && mk_head) {
                bool ms = (mk_emb->shape[0] < cfg_.vocab_size);
                kernels::launch_parallel_embedding_scalar(
                    prev_id, static_cast<const __nv_bfloat16*>(mk_emb->data),
                    mk_e_dev, mr, ms ? v_start : 0, ms ? v_count : cfg_.vocab_size, stream_);
                if (ms && comm_->world_size() > 1) {
                    comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(mk_e_dev), mr, stream_);
                }
                kernels::launch_linear_f32_out(mk_e_dev, *mk_head, row_local, 1, local_v, mr, true, stream_);
                has_mke = true;
            }
            const bool has_conf = (conf_proj != nullptr && has_mke);
            kernels::launch_dspark_conf_argmax_f32(
                row_local, local_v, hs,
                x_col + static_cast<size_t>(i) * D, mk_e_dev, D, mr,
                has_conf ? conf_proj : nullptr, dspark_step_dev_, stream_);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            float local_val = dspark_step_host_->best_val;
            int32_t tok = dspark_step_host_->best_idx;
            float clogit = has_conf ? dspark_step_host_->clogit : 0.0f;
            if (comm_->world_size() > 1 && (local_v < cfg_.vocab_size || has_conf)) {
                struct DraftArgConf { float val; int32_t idx; float clogit; };
                DraftArgConf my_ac{local_val, tok, clogit};
                DraftArgConf all_ac[16];
                std::vector<DraftArgConf> all_ac_vec;
                DraftArgConf* ac_ptr = (comm_->world_size() <= 16)
                                           ? all_ac
                                           : (all_ac_vec.resize(static_cast<size_t>(comm_->world_size())), all_ac_vec.data());
                comm_->all_gather_bytes_host(&my_ac, ac_ptr, sizeof(DraftArgConf));
                if (local_v < cfg_.vocab_size) {
                    float bv = ac_ptr[0].val;
                    int32_t bi = ac_ptr[0].idx;
                    for (int w = 1; w < comm_->world_size(); ++w) {
                        const auto& cand = ac_ptr[w];
                        if (cand.val > bv || (cand.val == bv && cand.idx < bi)) {
                            bv = cand.val;
                            bi = cand.idx;
                        }
                    }
                    tok = bi;
                }
                if (has_conf) clogit = ac_ptr[0].clogit;
            }
            float conf_prob = has_conf ? (1.0f / (1.0f + std::exp(-clogit))) : 1.0f;
            if (out_conf) out_conf->push_back(conf_prob);
            if (use_opt_stop) {
                p_cum *= conf_prob;
                if (p_cum < (kDtMoe * exp_toks / step_ms)) break;
                exp_toks += p_cum;
                step_ms += kDtMoe;
            } else {
                if (conf_prob < conf_threshold) break;
            }
            drafted.push_back(tok);
            prev_id = tok;
        }
        return drafted;
    }

    // Generic fallback when markov_head sharding differs from head.weight
    std::vector<float> draft_logits(static_cast<size_t>(B) * cfg_.vocab_size);
    if (local_v < cfg_.vocab_size && comm_->world_size() > 1) {
        if (logits_full_.bytes() < static_cast<size_t>(B) * static_cast<size_t>(cfg_.vocab_size) * sizeof(float)) {
            logits_full_.allocate(static_cast<size_t>(B) * static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        }
        for (int s = 0; s < B; ++s) {
            comm_->all_gather_f32(logits_local_.as<float>() + static_cast<size_t>(s) * local_v,
                                  logits_full_.as<float>() + static_cast<size_t>(s) * cfg_.vocab_size,
                                  local_v, stream_);
        }
        SPARK_CUDA_CHECK(cudaMemcpyAsync(draft_logits.data(), logits_full_.data(), draft_logits.size() * 4, cudaMemcpyDeviceToHost, stream_));
    } else {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(draft_logits.data(), logits_local_.data(), draft_logits.size() * 4, cudaMemcpyDeviceToHost, stream_));
    }
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (int i = 0; i < B; ++i) {
        float* row_l = draft_logits.data() + static_cast<size_t>(i) * cfg_.vocab_size;
        __nv_bfloat16* mk_e_dev = nullptr;
        if (mk_emb && mk_head) {
            int mr = cfg_.dspark_markov_rank;
            auto* pid_dev = scratch_.alloc<int32_t>(1);
            mk_e_dev = scratch_.alloc<__nv_bfloat16>(mr);
            auto* mk_l_dev = scratch_.alloc<float>(cfg_.vocab_size);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(pid_dev, &prev_id, 4, cudaMemcpyHostToDevice, stream_));
            bool ms = (mk_emb->shape[0] < cfg_.vocab_size);
            kernels::launch_parallel_embedding(pid_dev, static_cast<const __nv_bfloat16*>(mk_emb->data),
                                               mk_e_dev, 1, mr, ms ? v_start : 0, ms ? v_count : cfg_.vocab_size, stream_);
            if (ms && comm_->world_size() > 1) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(mk_e_dev), mr, stream_);
            }
            int mlv = static_cast<int>(mk_head->shape[0]);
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

        float conf_prob = 1.0f;
        if (conf_proj && mk_e_dev) {
            int mr = cfg_.dspark_markov_rank;
            auto* cat_dev = scratch_.alloc<__nv_bfloat16>(D + mr);
            auto* c_out = scratch_.alloc<float>(1);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(cat_dev, x_col + static_cast<size_t>(i) * D, D * 2, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(cat_dev + D, mk_e_dev, mr * 2, cudaMemcpyDeviceToDevice, stream_));
            kernels::launch_linear_f32_out(cat_dev, *conf_proj, c_out, 1, 1, D + mr, false, stream_);
            float clogit = 0.0f;
            SPARK_CUDA_CHECK(cudaMemcpyAsync(&clogit, c_out, 4, cudaMemcpyDeviceToHost, stream_));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            conf_prob = 1.0f / (1.0f + std::exp(-clogit));
        }
        if (comm_->world_size() > 1) {
            struct DraftStepSync { int32_t tok; float conf_prob; } local_sync{tok, conf_prob};
            std::vector<DraftStepSync> all_sync(static_cast<size_t>(comm_->world_size()));
            comm_->all_gather_bytes_host(&local_sync, all_sync.data(), sizeof(DraftStepSync));
            tok = all_sync[0].tok;
            conf_prob = all_sync[0].conf_prob;
        }
        if (out_conf) out_conf->push_back(conf_prob);
        if (conf_prob < conf_threshold) break;
        drafted.push_back(tok);
        prev_id = tok;
    }
    return drafted;
}

void DeepSeekV41Model::run_dspark_prefill_seed_batch_dev(const std::vector<SeedSlotReq>& reqs) {
    if (!has_dspark_ || reqs.empty()) return;
    if (reqs.size() == 1) {
        const auto& r = reqs[0];
        if (r.seqlen <= 0 || r.mh_dev == nullptr) return;
        SlotSwapGuard swap_guard(this, batch_slots_[r.slot_idx]);
        run_dspark_prefill_seed_dev(r.mh_dev, r.start_pos, r.seqlen);
        return;
    }
    const int D = cfg_.hidden_size;
    const int in_d = static_cast<int>(cfg_.dspark_target_layer_ids.size()) * D;
    const int win = cfg_.sliding_window;
    struct Trimmed { int slot_idx; const __nv_bfloat16* mh; int start_pos; int len; int off; };
    std::vector<Trimmed> items;
    items.reserve(reqs.size());
    int total = 0;
    for (const auto& r : reqs) {
        if (r.seqlen <= 0 || r.mh_dev == nullptr) continue;
        int drop = std::max(0, r.seqlen - win);
        int len = r.seqlen - drop;
        items.push_back(Trimmed{r.slot_idx, r.mh_dev + static_cast<size_t>(drop) * in_d, r.start_pos + drop, len, total});
        total += len;
    }
    if (total == 0) return;

    scratch_.reset();
    auto* mh_cat = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total) * in_d);
    auto* mx_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total) * D);
    auto* mx_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total) * D);
    auto* kv_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total) * cfg_.head_dim);
    auto* kv_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total) * cfg_.head_dim);
    auto* pos_dev = scratch_.alloc<int32_t>(total);

    std::vector<int32_t> pos_h(total);
    for (const auto& it : items) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            mh_cat + static_cast<size_t>(it.off) * in_d, it.mh,
            static_cast<size_t>(it.len) * in_d * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        for (int s = 0; s < it.len; ++s) pos_h[it.off + s] = it.start_pos + s;
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(pos_dev, pos_h.data(), static_cast<size_t>(total) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    kernels::launch_linear(mh_cat, weights_->get("mtp.0.main_proj.weight"), mx_raw, total, D, in_d, false, stream_);
    const auto& mn = weights_->get("mtp.0.main_norm.weight");
    kernels::launch_rmsnorm(mx_raw,
                            mn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(mn.data) : nullptr,
                            mn.dtype == TensorDType::FP32 ? static_cast<const float*>(mn.data) : nullptr,
                            mx_norm, total, D, cfg_.rms_norm_eps, stream_);

    const size_t row_b = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);
    for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
        std::string ap = "mtp." + std::to_string(m) + ".attn.";
        kernels::launch_linear(mx_norm, weights_->get(ap + "wkv.weight"), kv_raw, total, cfg_.head_dim, D, false, stream_);
        const auto& kvn = weights_->get(ap + "kv_norm.weight");
        kernels::launch_rmsnorm(kv_raw,
                                kvn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(kvn.data) : nullptr,
                                kvn.dtype == TensorDType::FP32 ? static_cast<const float*>(kvn.data) : nullptr,
                                kv_norm, total, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
        kernels::launch_apply_rope_tail(kv_norm, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                        pos_dev, total, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(kv_norm, total, cfg_.head_dim, stream_);
        for (const auto& it : items) {
            auto* dst = batch_slots_[it.slot_idx].mtp_window_kv[m].as<__nv_bfloat16>();
            const auto* src = kv_norm + static_cast<size_t>(it.off) * cfg_.head_dim;
            int w_slot = it.start_pos % win;
            int w_first = std::min(it.len, win - w_slot);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(w_slot) * cfg_.head_dim, src,
                                             static_cast<size_t>(w_first) * row_b, cudaMemcpyDeviceToDevice, stream_));
            if (it.len > w_first) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, src + static_cast<size_t>(w_first) * cfg_.head_dim,
                                                 static_cast<size_t>(it.len - w_first) * row_b, cudaMemcpyDeviceToDevice, stream_));
            }
        }
    }
}

bool DeepSeekV41Model::run_dspark_draft_batch_dev(const std::vector<DraftSlotReq>& reqs,
                                                  std::vector<std::vector<int32_t>>& out_drafts,
                                                  std::vector<std::vector<float>>& out_confs) {
    const int C = static_cast<int>(reqs.size());
    if (!has_dspark_ || C < 2) return false;
    const int B = cfg_.dspark_block_size;
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const int win = cfg_.sliding_window;
    const int M_d = C * B;
    const bool tp_attn = tp_attn_;
    const int n_local_heads = n_local_heads_;
    const int n_local_groups = n_local_groups_;

    int v_start = 0, v_count = 0;
    ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), v_start, v_count);
    const auto& head_w = weights_->get("head.weight");
    const int local_v = static_cast<int>(head_w.shape[0]);
    const int hs = (local_v < cfg_.vocab_size) ? v_start : 0;
    std::string last_p = "mtp." + std::to_string(cfg_.num_nextn_predict_layers - 1) + ".";
    const auto* mk_emb = weights_->find(last_p + "markov_head.embed.weight");
    const auto* mk_head = weights_->find(last_p + "markov_head.head.weight");
    const auto* conf_proj = weights_->find(last_p + "confidence_head.proj.weight");
    if (mk_head && static_cast<int>(mk_head->shape[0]) != local_v) return false;

    scratch_.reset();
    const auto& emb_w = weights_->get("embed.weight");
    const bool emb_sharded = (emb_w.shape[0] < cfg_.vocab_size);
    if (!noise_emb_ready_ && B > 1) {
        auto* nid_dev = scratch_.alloc<int32_t>(1);
        int32_t nid = cfg_.dspark_noise_token_id;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(nid_dev, &nid, 4, cudaMemcpyHostToDevice, stream_));
        kernels::launch_parallel_embedding(
            nid_dev, static_cast<const __nv_bfloat16*>(emb_w.data), noise_emb_dev_.as<__nv_bfloat16>(),
            1, D, emb_sharded ? v_start : 0, emb_sharded ? v_count : cfg_.vocab_size, stream_);
        if (emb_sharded && comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(noise_emb_dev_.data()), D, stream_);
        }
        noise_emb_ready_ = true;
    }

    // 1. Batched embed of all C anchor tokens (1 embedding launch + 1 AllReduce instead of C!)
    std::vector<int32_t> c_ids(C);
    for (int si = 0; si < C; ++si) c_ids[si] = reqs[si].last_tok;
    auto* c_ids_dev = scratch_.alloc<int32_t>(C);
    auto* c_emb_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(C) * D);
    auto* emb_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * D);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(c_ids_dev, c_ids.data(), static_cast<size_t>(C) * 4, cudaMemcpyHostToDevice, stream_));
    kernels::launch_parallel_embedding(
        c_ids_dev, static_cast<const __nv_bfloat16*>(emb_w.data), c_emb_dev,
        C, D, emb_sharded ? v_start : 0, emb_sharded ? v_count : cfg_.vocab_size, stream_);
    if (emb_sharded && comm_->world_size() > 1) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(c_emb_dev), static_cast<size_t>(C) * D, stream_);
    }
    for (int si = 0; si < C; ++si) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            emb_dev + static_cast<size_t>(si * B) * D, c_emb_dev + static_cast<size_t>(si) * D,
            static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        for (int s = 1; s < B; ++s) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                emb_dev + static_cast<size_t>(si * B + s) * D, noise_emb_dev_.data(),
                static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }
    }

    auto* h_d = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * hc * D);
    auto* pre_d = scratch_.alloc<float>(static_cast<size_t>(M_d) * hc);
    kernels::launch_broadcast_hc_init(emb_dev, h_d, pre_d, M_d, D, hc, stream_);

    std::vector<int32_t> dpos_h(M_d);
    std::vector<int> total_ks(C);
    std::vector<int> idx_offs(C);
    std::vector<int32_t> all_d_idxs;
    all_d_idxs.reserve(static_cast<size_t>(C) * B * (win + B));
    const int rope_max_pos = std::max(0, rope_len_ - 1);
    for (int si = 0; si < C; ++si) {
        for (int s = 0; s < B; ++s) dpos_h[si * B + s] = std::min(reqs[si].cur_pos + 1 + s, rope_max_pos);
        int valid_w = std::min(win, reqs[si].cur_pos + 1);
        int tk = valid_w + B;
        total_ks[si] = tk;
        idx_offs[si] = static_cast<int>(all_d_idxs.size());
        for (int s = 0; s < B; ++s) {
            for (int j = 0; j < valid_w; ++j) all_d_idxs.push_back(j);
            for (int j = 0; j < B; ++j) all_d_idxs.push_back(win + j);
        }
    }
    auto* dpos_dev = scratch_.alloc<int32_t>(M_d);
    auto* d_idxs_dev = scratch_.alloc<int32_t>(all_d_idxs.size());
    SPARK_CUDA_CHECK(cudaMemcpyAsync(dpos_dev, dpos_h.data(), static_cast<size_t>(M_d) * 4, cudaMemcpyHostToDevice, stream_));
    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_idxs_dev, all_d_idxs.data(), all_d_idxs.size() * 4, cudaMemcpyHostToDevice, stream_));

    // 2. Run 3 DSparkBlock stages batched across M_d = C * B (reads MTP weights ONCE instead of C times!)
    auto* attn_pre = scratch_.alloc<float>(static_cast<size_t>(M_d) * hc);
    auto* attn_post = scratch_.alloc<float>(static_cast<size_t>(M_d) * hc);
    auto* attn_comb = scratch_.alloc<float>(static_cast<size_t>(M_d) * hc * hc);
    auto* x_col = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * D);
    auto* x_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * D);
    auto* sub_out = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * D);
    auto* h_next = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * hc * D);
    auto* kv_cat = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(win + B) * cfg_.head_dim);
    const size_t loop_mark = scratch_.mark();

    for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
        scratch_.restore(loop_mark);
        std::string lp = "mtp." + std::to_string(m) + ".";
        std::string ap = lp + "attn.";

        kernels::launch_hc_mixes_sinkhorn(
            h_d,
            static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
            static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
            static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
            attn_pre, attn_post, attn_comb, M_d, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
        const auto& anw = weights_->get(lp + "attn_norm.weight");
        kernels::launch_hc_pre_rmsnorm(h_d, pre_d,
                                       anw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(anw.data) : nullptr,
                                       anw.dtype == TensorDType::FP32 ? static_cast<const float*>(anw.data) : nullptr,
                                       x_norm, M_d, D, hc, cfg_.rms_norm_eps, stream_);

        auto* qr = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * cfg_.q_lora_rank);
        auto* qrn = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * cfg_.q_lora_rank);
        auto* q = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * n_local_heads * cfg_.head_dim);
        auto* dkv = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * cfg_.head_dim);
        auto* dkvn = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * cfg_.head_dim);
        auto* ao = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * n_local_heads * cfg_.head_dim);

        kernels::launch_linear(x_norm, weights_->get(ap + "wq_a.weight"), qr, M_d, cfg_.q_lora_rank, D, false, stream_);
        const auto& qnw = weights_->get(ap + "q_norm.weight");
        kernels::launch_rmsnorm(qr,
                                qnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(qnw.data) : nullptr,
                                qnw.dtype == TensorDType::FP32 ? static_cast<const float*>(qnw.data) : nullptr,
                                qrn, M_d, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
        kernels::launch_linear(qrn, weights_->get(ap + "wq_b.weight"), q, M_d, n_local_heads * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
        kernels::launch_apply_rope_tail(q, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                        dpos_dev, M_d, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);

        kernels::launch_linear(x_norm, weights_->get(ap + "wkv.weight"), dkv, M_d, cfg_.head_dim, D, false, stream_);
        const auto& kvnw = weights_->get(ap + "kv_norm.weight");
        kernels::launch_rmsnorm(dkv,
                                kvnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(kvnw.data) : nullptr,
                                kvnw.dtype == TensorDType::FP32 ? static_cast<const float*>(kvnw.data) : nullptr,
                                dkvn, M_d, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
        kernels::launch_apply_rope_tail(dkvn, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                        dpos_dev, M_d, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(dkvn, M_d, cfg_.head_dim, stream_);

        const auto* sink_t = weights_->find(ap + "attn_sink");
        const float* sink_p = sink_t ? static_cast<const float*>(sink_t->data) : nullptr;
        const float inv_sq = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
        for (int si = 0; si < C; ++si) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kv_cat, batch_slots_[reqs[si].slot_idx].mtp_window_kv[m].data(),
                                             static_cast<size_t>(win) * cfg_.head_dim * 2, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kv_cat + static_cast<size_t>(win) * cfg_.head_dim,
                                             dkvn + static_cast<size_t>(si * B) * cfg_.head_dim,
                                             static_cast<size_t>(B) * cfg_.head_dim * 2, cudaMemcpyDeviceToDevice, stream_));
            kernels::launch_csa2_sparse_attn(
                q + static_cast<size_t>(si * B) * n_local_heads * cfg_.head_dim,
                kv_cat, nullptr, nullptr, sink_p, d_idxs_dev + idx_offs[si],
                ao + static_cast<size_t>(si * B) * n_local_heads * cfg_.head_dim,
                B, n_local_heads, cfg_.head_dim, win + B, 0, total_ks[si], inv_sq, stream_);
        }

        kernels::launch_apply_rope_tail(ao, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                        dpos_dev, M_d, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(ao, M_d * n_local_heads, cfg_.head_dim, stream_);
        int gid = (n_local_heads * cfg_.head_dim) / n_local_groups;
        auto* wom = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * n_local_groups * cfg_.o_lora_rank);
        kernels::launch_grouped_wo_a_tensor(ao, weights_->get(ap + "wo_a.weight"),
                                            wom, M_d, n_local_groups, cfg_.o_lora_rank, gid, stream_);
        const auto& wob = weights_->get(ap + "wo_b.weight");
        const auto& fnw = weights_->get(lp + "ffn_norm.weight");
        const auto* fnw_bf16 = fnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fnw.data) : nullptr;
        const auto* fnw_f32  = fnw.dtype == TensorDType::FP32 ? static_cast<const float*>(fnw.data) : nullptr;
        if (tp_attn) {
            if (use_bf16_rdma_) {
                kernels::launch_linear(wom, wob, sub_out, M_d, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(sub_out), static_cast<size_t>(M_d) * D, stream_);
                kernels::launch_hc_post_bf16_pre_rmsnorm(
                    sub_out, h_d, attn_post, attn_comb, h_next, nullptr, nullptr,
                    attn_pre, fnw_bf16, fnw_f32, x_norm, M_d, D, hc, cfg_.rms_norm_eps, stream_);
            } else {
                auto* pf32 = scratch_.alloc<float>(static_cast<size_t>(M_d) * D);
                kernels::launch_linear_f32_out(wom, wob, pf32, M_d, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
                comm_->all_reduce_sum_f32(pf32, static_cast<size_t>(M_d) * D, stream_);
                kernels::launch_hc_post_f32_pre_rmsnorm(
                    pf32, h_d, attn_post, attn_comb, h_next, nullptr, nullptr,
                    attn_pre, fnw_bf16, fnw_f32, x_norm, M_d, D, hc, cfg_.rms_norm_eps, stream_);
            }
        } else {
            kernels::launch_linear(wom, wob, sub_out, M_d, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
            kernels::launch_hc_post_bf16_pre_rmsnorm(
                sub_out, h_d, attn_post, attn_comb, h_next, nullptr, nullptr,
                attn_pre, fnw_bf16, fnw_f32, x_norm, M_d, D, hc, cfg_.rms_norm_eps, stream_);
        }

        auto* ffn_pre = scratch_.alloc<float>(static_cast<size_t>(M_d) * hc);
        auto* ffn_post = scratch_.alloc<float>(static_cast<size_t>(M_d) * hc);
        auto* ffn_comb = scratch_.alloc<float>(static_cast<size_t>(M_d) * hc * hc);
        kernels::launch_hc_mixes_sinkhorn(
            h_next,
            static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
            static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
            static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
            ffn_pre, ffn_post, ffn_comb, M_d, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
        run_moe(cfg_.num_hidden_layers + m, x_norm, sub_out, M_d, true, m);
        kernels::launch_hc_post_bf16_update(
            sub_out, h_next, ffn_post, ffn_comb, h_d, pre_d, ffn_pre, M_d, D, hc, stream_);
    }

    // 3. Final Head (transpose [C, B, D] -> [B, C, D] so logits_local_[i * C ..] is contiguous per draft step!)
    scratch_.restore(loop_mark);
    kernels::launch_hc_pre(h_d, pre_d, x_col, M_d, D, hc, stream_);
    const auto& lnorm = weights_->get(last_p + "norm.weight");
    kernels::launch_rmsnorm(x_col,
                            lnorm.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(lnorm.data) : nullptr,
                            lnorm.dtype == TensorDType::FP32 ? static_cast<const float*>(lnorm.data) : nullptr,
                            x_norm, M_d, D, cfg_.rms_norm_eps, stream_);
    auto* x_norm_t = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(M_d) * D);
    for (int i = 0; i < B; ++i) {
        for (int si = 0; si < C; ++si) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                x_norm_t + static_cast<size_t>(i * C + si) * D,
                x_norm + static_cast<size_t>(si * B + i) * D,
                static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }
    }
    if (logits_local_.bytes() < static_cast<size_t>(M_d) * local_v * sizeof(float)) {
        invalidate_decode_graphs();
        logits_local_.allocate(static_cast<size_t>(M_d) * local_v * sizeof(float));
    }
    kernels::launch_linear_f32_out(x_norm_t, head_w, logits_local_.as<float>(), M_d, local_v, D, false, stream_);

    // 4. Batched autoregressive Markov bias + Confidence gate + GPU Argmax (B RDMA round-trips instead of B*C!)
    const int mr = cfg_.dspark_markov_rank;
    auto* pid_dev = scratch_.alloc<int32_t>(C);
    auto* mk_e_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(C) * std::max(1, mr));
    auto* cat_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(C) * (D + std::max(1, mr)));
    auto* c_out = scratch_.alloc<float>(C);

    out_drafts.assign(C, {});
    out_confs.assign(C, {});
    std::vector<int32_t> prev_ids(C);
    std::vector<uint8_t> alive(C, 0);
    std::vector<float> p_cum(C, 1.0f), exp_toks(C, 1.0f), step_ms(C, 36.0f);
    const bool env_opt_stop = RuntimeConfig::global().optimal_stop;
    constexpr float kDtMoe = 7.5f;
    for (int si = 0; si < C; ++si) {
        prev_ids[si] = reqs[si].last_tok;
        alive[si] = (reqs[si].max_draft > 0) ? 1 : 0;
    }

    int max_b = 0;
    for (int si = 0; si < C; ++si) max_b = std::max(max_b, std::min(B, reqs[si].max_draft));
    std::vector<float> h_clogits(C, 0.0f);
    for (int i = 0; i < max_b; ++i) {
        bool any_alive = false;
        for (int si = 0; si < C; ++si) if (alive[si]) any_alive = true;
        if (!any_alive) break;
        float* row_step = logits_local_.as<float>() + static_cast<size_t>(i * C) * local_v;
        bool has_mke = false;
        if (mk_emb && mk_head) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(pid_dev, prev_ids.data(), static_cast<size_t>(C) * 4, cudaMemcpyHostToDevice, stream_));
            bool ms = (mk_emb->shape[0] < cfg_.vocab_size);
            kernels::launch_parallel_embedding(pid_dev, static_cast<const __nv_bfloat16*>(mk_emb->data),
                                               mk_e_dev, C, mr, ms ? v_start : 0, ms ? v_count : cfg_.vocab_size, stream_);
            if (ms && comm_->world_size() > 1) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(mk_e_dev), static_cast<size_t>(C) * mr, stream_);
            }
            kernels::launch_linear_f32_out(mk_e_dev, *mk_head, row_step, C, local_v, mr, true, stream_);
            has_mke = true;
        }
        bool has_conf = (conf_proj && has_mke);
        if (has_conf) {
            for (int si = 0; si < C; ++si) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    cat_dev + static_cast<size_t>(si) * (D + mr),
                    x_col + static_cast<size_t>(si * B + i) * D,
                    static_cast<size_t>(D) * 2, cudaMemcpyDeviceToDevice, stream_));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    cat_dev + static_cast<size_t>(si) * (D + mr) + D,
                    mk_e_dev + static_cast<size_t>(si) * mr,
                    static_cast<size_t>(mr) * 2, cudaMemcpyDeviceToDevice, stream_));
            }
            kernels::launch_linear_f32_out(cat_dev, *conf_proj, c_out, C, 1, D + mr, false, stream_);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(h_clogits.data(), c_out, static_cast<size_t>(C) * 4, cudaMemcpyDeviceToHost, stream_));
        }
        auto toks = distributed_argmax_f32(row_step, C, local_v, hs);
        if (has_conf && comm_->world_size() > 1) {
            // Sync rank-0 confidence logits across all ranks so alive[] / break never diverge.
            std::vector<float> all_c(static_cast<size_t>(comm_->world_size()) * C, 0.0f);
            comm_->all_gather_bytes_host(h_clogits.data(), all_c.data(), static_cast<size_t>(C) * sizeof(float));
            std::memcpy(h_clogits.data(), all_c.data(), static_cast<size_t>(C) * sizeof(float));
        }
        for (int si = 0; si < C; ++si) {
            if (!alive[si]) continue;
            float conf_prob = has_conf ? (1.0f / (1.0f + std::exp(-h_clogits[si]))) : 1.0f;
            out_confs[si].push_back(conf_prob);
            bool use_opt = (reqs[si].conf_threshold < 0.0f) || env_opt_stop;
            if (use_opt) {
                p_cum[si] *= conf_prob;
                if (p_cum[si] < (kDtMoe * exp_toks[si] / step_ms[si])) { alive[si] = 0; continue; }
                exp_toks[si] += p_cum[si];
                step_ms[si] += kDtMoe;
            } else if (conf_prob < reqs[si].conf_threshold) {
                alive[si] = 0;
                continue;
            }
            out_drafts[si].push_back(toks[si]);
            prev_ids[si] = toks[si];
            if (static_cast<int>(out_drafts[si].size()) >= reqs[si].max_draft) alive[si] = 0;
        }
    }
    return true;
}


}  // namespace spark
