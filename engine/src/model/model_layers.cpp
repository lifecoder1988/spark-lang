#include "model_internal.hpp"

#include <algorithm>
#include <chrono>

namespace spark {

void DeepSeekV41Model::launch_decode_ffn_body(int layer_id,
                                              __nv_bfloat16* h_stream,
                                              float* pre_mix,
                                              const __nv_bfloat16* h_next,
                                              const float* attn_pre) {
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const std::string pfx = lp + "ffn.";
    const int hc = cfg_.hc_mult;
    const int D = cfg_.hidden_size;
    const int n_experts = cfg_.n_routed_experts;
    const int topk = cfg_.num_experts_per_tok;

    const MoEPartition& mp = layer_moe_part_[layer_id];
    const int exp_start = mp.exp_start;
    const int exp_count = mp.exp_count;
    const int local_inter = mp.inter_dim;

    auto* ffn_pre  = decode_ffn_pre_.as<float>();
    auto* ffn_post = decode_ffn_post_.as<float>();
    auto* ffn_comb = decode_ffn_comb_.as<float>();
    auto* x_norm   = decode_x_norm_.as<__nv_bfloat16>();
    auto* moe_out  = decode_sub_out_.as<__nv_bfloat16>();

    kernels::launch_hc_mixes_sinkhorn(
        h_next,
        static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
        ffn_pre, ffn_post, ffn_comb, 1, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    detail::launch_hc_pre_rmsnorm_tensor(h_next, attn_pre, weights_->get(lp + "ffn_norm.weight"),
                                         x_norm, 1, D, hc, cfg_.rms_norm_eps, stream_);

    auto* router_logits = decode_router_logits_.as<float>();
    auto* topk_w = decode_topk_w_.as<float>();
    auto* topk_i = decode_topk_i_.as<int32_t>();
    auto* y_acc_f32 = decode_y_acc_f32_.as<float>();
    auto* g_buf = decode_g_buf_.as<__nv_bfloat16>();
    auto* u_buf = decode_u_buf_.as<__nv_bfloat16>();
    auto* act_buf = decode_act_buf_.as<__nv_bfloat16>();

    kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "gate.weight"), router_logits, 1, n_experts, D, false, stream_);
    const auto* gate_bias = weights_->find(pfx + "gate.bias");
    kernels::launch_moe_gate(router_logits, gate_bias ? static_cast<const float*>(gate_bias->data) : nullptr,
                             topk_w, topk_i, 1, n_experts, topk,
                             cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_,
                             expert_topp(), nullptr, nullptr, expert_topp_dev_.as<float>());

    SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(D) * sizeof(float), stream_));

    const GpuBuffer& desc_buf = layer_expert_descs_[layer_id];
    const auto* first_e = weights_->find(pfx + "experts." + std::to_string(exp_start) + ".w1.weight");
    const bool is_pure_mxfp4 = (first_e && first_e->dtype == TensorDType::MXFP4_UE8M0 &&
                                weights_->parallel_mode() != ParallelMode::TP_EP_2X);
    if (is_pure_mxfp4) {
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
            topk_i, topk_w, act_buf, exp_start, exp_count, topk, D, local_inter, cfg_.swiglu_limit, stream_, 1);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            act_buf, desc_buf.as<kernels::ExpertWeightDesc>(),
            topk_i, y_acc_f32, exp_start, exp_count, topk, D, local_inter, stream_, 1);
    } else {
        const int uniform_bpw = (layer_id < static_cast<int>(layer_uniform_exl3_bpw_.size()))
                                    ? layer_uniform_exl3_bpw_[layer_id]
                                    : 0;
        kernels::launch_moe_decode_w13_swiglu(
            x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
            topk_i, topk_w, act_buf, exp_start, exp_count, topk, D, local_inter,
            cfg_.swiglu_limit, stream_, 1, uniform_bpw);
        kernels::launch_moe_decode_w2_reduce(
            act_buf, desc_buf.as<kernels::ExpertWeightDesc>(),
            topk_i, y_acc_f32, exp_start, exp_count, topk, D, local_inter, stream_, 1, uniform_bpw);
    }

    const auto& sh_w1 = weights_->get(pfx + "shared_experts.w1.weight");
    const auto& sh_w3 = weights_->get(pfx + "shared_experts.w3.weight");
    const auto& sh_w2 = weights_->get(pfx + "shared_experts.w2.weight");
    const int sh_inter = static_cast<int>(sh_w1.shape[0]);
    kernels::launch_linear(x_norm, sh_w1, g_buf, 1, sh_inter, D, false, stream_);
    kernels::launch_linear(x_norm, sh_w3, u_buf, 1, sh_inter, D, false, stream_);
    kernels::launch_swiglu_clamped(g_buf, u_buf, nullptr, act_buf, 1, sh_inter, cfg_.swiglu_limit, stream_);
    kernels::launch_linear_f32_out(act_buf, sh_w2, y_acc_f32, 1, D, sh_inter, true, stream_);
    kernels::launch_copy_f32_to_bf16(moe_out, y_acc_f32, static_cast<size_t>(D), stream_);

    kernels::launch_hc_post(moe_out, h_next, ffn_post, ffn_comb, h_stream, 1, D, hc, stream_);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(pre_mix, ffn_pre, static_cast<size_t>(hc) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
}

void DeepSeekV41Model::run_decode_ffn_block(int layer_id,
                                            __nv_bfloat16* h_stream,
                                            float* pre_mix,
                                            const __nv_bfloat16* h_next,
                                            const float* attn_pre) {
    detail::run_or_capture_graph(decode_ffn_graphs_[layer_id], decode_ffn_warmed_[layer_id], stream_, [&]() {
        launch_decode_ffn_body(layer_id, h_stream, pre_mix, h_next, attn_pre);
    });
}

void DeepSeekV41Model::launch_seg_attn_pre_body(int layer_id,
                                                int seqlen,
                                                bool fold_prev_post,
                                                __nv_bfloat16* h_stream,
                                                float* pre_mix) {
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const std::string ap = lp + "attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    const int32_t* pos_dev = pos_dev_.as<int32_t>();

    auto* attn_pre  = decode_attn_pre_.as<float>();
    auto* attn_post = decode_attn_post_.as<float>();
    auto* attn_comb = decode_attn_comb_.as<float>();
    auto* ffn_pre   = decode_ffn_pre_.as<float>();
    auto* ffn_post  = decode_ffn_post_.as<float>();
    auto* ffn_comb  = decode_ffn_comb_.as<float>();
    auto* x_norm    = decode_x_norm_.as<__nv_bfloat16>();
    auto* h_next    = decode_h_next_.as<__nv_bfloat16>();
    auto* y_acc_f32 = decode_y_acc_f32_.as<float>();
    auto* sub_out   = decode_sub_out_.as<__nv_bfloat16>();

    const auto& anw = weights_->get(lp + "attn_norm.weight");
    const auto* anw_bf16 = detail::as_bf16_weight(anw);
    const auto* anw_f32  = detail::as_f32_weight(anw);
    if (fold_prev_post) {
        if (use_bf16_rdma_) {
            kernels::launch_hc_post_bf16_pre_rmsnorm(
                sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre,
                ffn_pre, anw_bf16, anw_f32, x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
        } else {
            kernels::launch_hc_post_f32_pre_rmsnorm(
                y_acc_f32, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre,
                ffn_pre, anw_bf16, anw_f32, x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
        }
        kernels::launch_hc_mixes_sinkhorn(
            h_stream,
            static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
            static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
            static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
            attn_pre, attn_post, attn_comb, seqlen, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    } else {
        kernels::launch_hc_mixes_sinkhorn(
            h_stream,
            static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
            static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
            static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
            attn_pre, attn_post, attn_comb, seqlen, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
        kernels::launch_hc_pre_rmsnorm(
            h_stream, pre_mix, anw_bf16, anw_f32, x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    }
    kernels::launch_linear(x_norm, weights_->get(ap + "wq_a.weight"), seg_qr_.as<__nv_bfloat16>(),
                           seqlen, cfg_.q_lora_rank, D, false, stream_);
    detail::launch_rmsnorm_tensor(seg_qr_.as<__nv_bfloat16>(), weights_->get(ap + "q_norm.weight"),
                                  seg_qr_norm_.as<__nv_bfloat16>(), seqlen, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
    kernels::launch_linear(seg_qr_norm_.as<__nv_bfloat16>(), weights_->get(ap + "wq_b.weight"), seg_q_.as<__nv_bfloat16>(),
                           seqlen, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
    kernels::launch_apply_rope_tail(seg_q_.as<__nv_bfloat16>(), cos_tbl, sin_tbl, pos_dev,
                                    seqlen, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    kernels::launch_linear(x_norm, weights_->get(ap + "wkv.weight"), seg_kv_.as<__nv_bfloat16>(),
                           seqlen, cfg_.head_dim, D, false, stream_);
    detail::launch_rmsnorm_rope_fp8_tensor(seg_kv_.as<__nv_bfloat16>(), weights_->get(ap + "kv_norm.weight"),
                                           cos_tbl, sin_tbl, pos_dev, seg_kv_norm_.as<__nv_bfloat16>(),
                                           seqlen, cfg_.head_dim, cfg_.qk_rope_head_dim, cfg_.rms_norm_eps,
                                           true, stream_, rope_len_);
}

void DeepSeekV41Model::launch_seg_ffn_pre_and_gate(int layer_id,
                                                   int seqlen,
                                                   __nv_bfloat16* h_stream,
                                                   bool& overlap_shared,
                                                   bool& overlap_shared_w2) {
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const std::string ap = lp + "attn.";
    const std::string ffx = lp + "ffn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    const int32_t* pos_dev = pos_dev_.as<int32_t>();

    auto* attn_pre  = decode_attn_pre_.as<float>();
    auto* attn_post = decode_attn_post_.as<float>();
    auto* attn_comb = decode_attn_comb_.as<float>();
    auto* ffn_pre   = decode_ffn_pre_.as<float>();
    auto* ffn_post  = decode_ffn_post_.as<float>();
    auto* ffn_comb  = decode_ffn_comb_.as<float>();
    auto* x_norm    = decode_x_norm_.as<__nv_bfloat16>();
    auto* h_next    = decode_h_next_.as<__nv_bfloat16>();
    auto* y_acc_f32 = decode_y_acc_f32_.as<float>();
    auto* sub_out   = decode_sub_out_.as<__nv_bfloat16>();
    auto* attn_o    = seg_attn_o_.as<__nv_bfloat16>();

    const auto& fnw = weights_->get(lp + "ffn_norm.weight");
    const auto* fnw_bf16 = detail::as_bf16_weight(fnw);
    const auto* fnw_f32  = detail::as_f32_weight(fnw);
    if (!tp_attn_) {
        const int group_in_dim = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
        auto* wo_mid = seg_wo_mid_.as<__nv_bfloat16>();
        kernels::launch_rope_inv_fp8_inplace(attn_o, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads_,
                                             cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
        kernels::launch_grouped_wo_a_tensor(attn_o, weights_->get(ap + "wo_a.weight"),
                                            wo_mid, seqlen, n_local_groups_, cfg_.o_lora_rank, group_in_dim, stream_);
        kernels::launch_linear(wo_mid, weights_->get(ap + "wo_b.weight"), sub_out,
                               seqlen, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
        kernels::launch_hc_post_bf16_pre_rmsnorm(
            sub_out, h_stream, attn_post, attn_comb, h_next, nullptr, nullptr,
            attn_pre, fnw_bf16, fnw_f32, x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    } else if (use_bf16_rdma_) {
        kernels::launch_hc_post_bf16_pre_rmsnorm(
            sub_out, h_stream, attn_post, attn_comb, h_next, nullptr, nullptr,
            attn_pre, fnw_bf16, fnw_f32, x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    } else {
        kernels::launch_hc_post_f32_pre_rmsnorm(
            y_acc_f32, h_stream, attn_post, attn_comb, h_next, nullptr, nullptr,
            attn_pre, fnw_bf16, fnw_f32, x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    }
    kernels::launch_hc_mixes_sinkhorn(
        h_next,
        static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
        ffn_pre, ffn_post, ffn_comb, seqlen, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);

    const auto& sh_w1 = weights_->get(ffx + "shared_experts.w1.weight");
    const auto& sh_w3 = weights_->get(ffx + "shared_experts.w3.weight");
    const auto& sh_w2 = weights_->get(ffx + "shared_experts.w2.weight");
    const int sh_inter = static_cast<int>(sh_w1.shape[0]);
    const MoEPartition& mp = layer_moe_part_[layer_id];
    const auto* first_e = weights_->find(ffx + "experts." + std::to_string(mp.exp_start) + ".w1.weight");
    const bool is_pure_mxfp4 = (first_e && first_e->dtype == TensorDType::MXFP4_UE8M0);
    const int ubpw = (layer_id < static_cast<int>(layer_uniform_exl3_bpw_.size())) ? layer_uniform_exl3_bpw_[layer_id] : 0;
    const bool is_exl3_det = (!is_pure_mxfp4 && (ubpw == 250 || ubpw == 275 || ubpw == 300) &&
                              (D % 128 == 0) && (mp.inter_dim % 128 == 0) &&
                              seqlen * cfg_.num_experts_per_tok <= 256);
    const bool is_mxfp4_fused = (is_pure_mxfp4 && seqlen * cfg_.num_experts_per_tok <= 256);
    overlap_shared = (seqlen >= 1 &&
                      shared_act_buf_.bytes() >= static_cast<size_t>(seqlen) * sh_inter * sizeof(__nv_bfloat16) &&
                      shared_out_f32_.bytes() >= static_cast<size_t>(seqlen) * D * sizeof(float));
    overlap_shared_w2 = (overlap_shared && (is_exl3_det || is_mxfp4_fused));

    if (overlap_shared) {
        SPARK_CUDA_CHECK(cudaEventRecord(ev_xnorm_ready_, stream_));
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, ev_xnorm_ready_, 0));
        kernels::launch_shared_w13_swiglu(x_norm, sh_w1, sh_w3,
                                          decode_g_buf_.as<__nv_bfloat16>(), decode_u_buf_.as<__nv_bfloat16>(),
                                          shared_act_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, D,
                                          cfg_.swiglu_limit, shared_stream_);
        if (overlap_shared_w2) {
            kernels::launch_linear_f32_out(shared_act_buf_.as<__nv_bfloat16>(), sh_w2,
                                           shared_out_f32_.as<float>(), seqlen, D, sh_inter, false, shared_stream_);
        }
        SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, shared_stream_));
    }

    auto* rlog = decode_router_logits_.as<float>();
    kernels::launch_linear_f32_out(x_norm, weights_->get(ffx + "gate.weight"), rlog, seqlen, cfg_.n_routed_experts, D, false, stream_);
    const auto* gbias = weights_->find(ffx + "gate.bias");
    kernels::launch_moe_gate(rlog, gbias ? static_cast<const float*>(gbias->data) : nullptr,
                             decode_topk_w_.as<float>(), decode_topk_i_.as<int32_t>(),
                             seqlen, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
                             cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_,
                             expert_topp(), nullptr, nullptr, expert_topp_dev_.as<float>());
}

void DeepSeekV41Model::launch_seg_ffn_routed_and_shared_tail(int layer_id,
                                                             int seqlen,
                                                             bool overlap_shared,
                                                             bool overlap_shared_w2) {
    const int D = cfg_.hidden_size;
    const std::string ffx = "layers." + std::to_string(layer_id) + ".ffn.";
    const MoEPartition& mp = layer_moe_part_[layer_id];
    const auto* first_e = weights_->find(ffx + "experts." + std::to_string(mp.exp_start) + ".w1.weight");
    const bool is_pure_mxfp4 = (first_e && first_e->dtype == TensorDType::MXFP4_UE8M0);
    const int ubpw = (layer_id < static_cast<int>(layer_uniform_exl3_bpw_.size())) ? layer_uniform_exl3_bpw_[layer_id] : 0;
    const bool is_exl3_det = (!is_pure_mxfp4 && (ubpw == 250 || ubpw == 275 || ubpw == 300) &&
                              (D % 128 == 0) && (mp.inter_dim % 128 == 0) &&
                              seqlen * cfg_.num_experts_per_tok <= 256);
    const bool is_mxfp4_det_m1 = (is_pure_mxfp4 && seqlen == 1 && cfg_.num_experts_per_tok <= 16);

    auto* x_norm    = decode_x_norm_.as<__nv_bfloat16>();
    auto* y_acc_f32 = decode_y_acc_f32_.as<float>();
    auto* sub_out   = decode_sub_out_.as<__nv_bfloat16>();
    auto* tw        = decode_topk_w_.as<float>();
    auto* ti        = decode_topk_i_.as<int32_t>();

    if (!is_exl3_det && !is_pure_mxfp4) {
        SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(seqlen) * D * sizeof(float), stream_));
    }
    const float* sh_ptr = overlap_shared_w2 ? shared_out_f32_.as<float>() : nullptr;
    __nv_bfloat16* bf16_ptr = (overlap_shared_w2 && use_bf16_rdma_) ? sub_out : nullptr;
    cudaEvent_t wait_ev = overlap_shared_w2 ? ev_shared_done_ : nullptr;
    bool fused_done = false;
    if (is_pure_mxfp4) {
        kernels::launch_moe_decode_w13_swiglu_mxfp4(
            x_norm, layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
            ti, tw, decode_act_buf_.as<__nv_bfloat16>(),
            mp.exp_start, mp.exp_count, cfg_.num_experts_per_tok, D, mp.inter_dim,
            cfg_.swiglu_limit, stream_, seqlen, is_mxfp4_det_m1 ? nullptr : y_acc_f32);
        kernels::launch_moe_decode_w2_reduce_mxfp4(
            decode_act_buf_.as<__nv_bfloat16>(), layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
            ti, y_acc_f32, mp.exp_start, mp.exp_count, cfg_.num_experts_per_tok, D, mp.inter_dim,
            stream_, seqlen, /*reuse_groups=*/true, sh_ptr, bf16_ptr, wait_ev);
        fused_done = overlap_shared_w2;
    } else if (kernels::launch_moe_decode_exl3_paired(
                   x_norm, layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
                   ti, tw, decode_act_buf_.as<__nv_bfloat16>(), y_acc_f32,
                   mp.exp_start, mp.exp_count, cfg_.num_experts_per_tok, D, mp.inter_dim,
                   cfg_.swiglu_limit, seqlen, ubpw, stream_, sh_ptr, bf16_ptr, wait_ev)) {
        fused_done = overlap_shared_w2;
    } else {
        kernels::launch_moe_decode_w13_swiglu(
            x_norm, layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
            ti, tw, decode_act_buf_.as<__nv_bfloat16>(),
            mp.exp_start, mp.exp_count, cfg_.num_experts_per_tok, D, mp.inter_dim,
            cfg_.swiglu_limit, stream_, seqlen, ubpw);
        kernels::launch_moe_decode_w2_reduce(
            decode_act_buf_.as<__nv_bfloat16>(), layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
            ti, y_acc_f32, mp.exp_start, mp.exp_count, cfg_.num_experts_per_tok, D, mp.inter_dim,
            stream_, seqlen, ubpw, true, sh_ptr, bf16_ptr, wait_ev);
        fused_done = overlap_shared_w2;
    }

    if (!fused_done) {
        const auto& sh_w1 = weights_->get(ffx + "shared_experts.w1.weight");
        const auto& sh_w3 = weights_->get(ffx + "shared_experts.w3.weight");
        const auto& sh_w2 = weights_->get(ffx + "shared_experts.w2.weight");
        const int sh_inter = static_cast<int>(sh_w1.shape[0]);
        if (overlap_shared) {
            SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_shared_done_, 0));
            kernels::launch_linear_f32_out(shared_act_buf_.as<__nv_bfloat16>(), sh_w2, y_acc_f32, seqlen, D, sh_inter, true, stream_);
        } else {
            kernels::launch_linear(x_norm, sh_w1, decode_g_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, D, false, stream_);
            kernels::launch_linear(x_norm, sh_w3, decode_u_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, D, false, stream_);
            kernels::launch_swiglu_clamped(decode_g_buf_.as<__nv_bfloat16>(), decode_u_buf_.as<__nv_bfloat16>(),
                                           nullptr, decode_act_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, cfg_.swiglu_limit, stream_);
            kernels::launch_linear_f32_out(decode_act_buf_.as<__nv_bfloat16>(), sh_w2, y_acc_f32, seqlen, D, sh_inter, true, stream_);
        }
        if (use_bf16_rdma_) {
            kernels::launch_copy_f32_to_bf16(sub_out, y_acc_f32, static_cast<size_t>(seqlen) * D, stream_);
        }
    }
}

bool DeepSeekV41Model::try_run_layer_segmented(int layer_id,
                                               __nv_bfloat16* h_stream,
                                               float* pre_mix,
                                               int seqlen,
                                               int start_pos,
                                               const std::vector<BatchSlice>* batch_slices,
                                               const std::vector<int>* batch_offsets) {
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const std::string ffx = "layers." + std::to_string(layer_id) + ".ffn.";
    const auto* sh_w1_chk = weights_->find(ffx + "shared_experts.w1.weight");
    const bool sharded_shared = (sh_w1_chk != nullptr &&
                                 static_cast<int>(sh_w1_chk->shape[0]) < cfg_.moe_intermediate_size);
    const bool can_seg_graph = (use_decode_graph_ && !profile_enabled_ &&
                                comm_->world_size() > 1 && sharded_shared &&
                                seqlen >= 1 && seqlen <= kMaxGraphM &&
                                layer_expert_descs_[layer_id].bytes() > 0 &&
                                h_stream == h_buf_.as<__nv_bfloat16>() &&
                                pre_mix == pre_mix_buf_.as<float>());
    if (!can_seg_graph) return false;

    const int gidx = layer_id * kMaxGraphM + (seqlen - 1);
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    const int32_t* pos_dev = pos_dev_.as<int32_t>();

    auto is_dspark_target = [&](int l) {
        for (int tid : cfg_.dspark_target_layer_ids) if (tid == l) return true;
        return false;
    };
    auto layer_has_seg = [&](int l) {
        if (l < 0 || l >= cfg_.num_hidden_layers || layer_expert_descs_[l].bytes() == 0) return false;
        const auto* sw = weights_->find("layers." + std::to_string(l) + ".ffn.shared_experts.w1.weight");
        return (sw != nullptr && static_cast<int>(sw->shape[0]) < cfg_.moe_intermediate_size);
    };
    const bool fold_prev_post = (layer_id > 0 && cfg_.engram_index_for_layer(layer_id) < 0 &&
                                 !is_dspark_target(layer_id) && layer_has_seg(layer_id - 1));
    const bool defer_my_post  = (layer_id + 1 < cfg_.num_hidden_layers && cfg_.engram_index_for_layer(layer_id + 1) < 0 &&
                                 !is_dspark_target(layer_id + 1) && layer_has_seg(layer_id + 1));

    detail::run_or_capture_graph(seg_attn_pre_graphs_[gidx], seg_attn_pre_warmed_[gidx], stream_, [&]() {
        launch_seg_attn_pre_body(layer_id, seqlen, fold_prev_post, h_stream, pre_mix);
    });

    auto* x_norm    = decode_x_norm_.as<__nv_bfloat16>();
    auto* attn_o    = seg_attn_o_.as<__nv_bfloat16>();
    auto* sub_out   = decode_sub_out_.as<__nv_bfloat16>();
    auto* y_acc_f32 = decode_y_acc_f32_.as<float>();
    if (batch_slices == nullptr) {
        run_attention_kv_slice(layer_id, x_norm, seg_qr_norm_.as<__nv_bfloat16>(),
                               seg_q_.as<__nv_bfloat16>(), seg_kv_norm_.as<__nv_bfloat16>(),
                               pos_dev, attn_o, seqlen, start_pos, n_local_heads_);
    } else {
        run_attention_kv_batch(layer_id, x_norm, seg_qr_norm_.as<__nv_bfloat16>(),
                               seg_q_.as<__nv_bfloat16>(), seg_kv_norm_.as<__nv_bfloat16>(),
                               pos_dev, attn_o, seqlen, n_local_heads_, *batch_slices, *batch_offsets);
    }

    if (tp_attn_) {
        run_seg_attn_post_and_allreduce(layer_id, seqlen, attn_o, pos_dev, cos_tbl, sin_tbl,
                                        n_local_heads_, n_local_groups_, y_acc_f32,
                                        use_bf16_rdma_ ? sub_out : nullptr);
    }

    detail::run_or_capture_graph(seg_ffn_graphs_[gidx], seg_ffn_warmed_[gidx], stream_, [&]() {
        bool overlap_shared = false, overlap_shared_w2 = false;
        launch_seg_ffn_pre_and_gate(layer_id, seqlen, h_stream, overlap_shared, overlap_shared_w2);
        launch_seg_ffn_routed_and_shared_tail(layer_id, seqlen, overlap_shared, overlap_shared_w2);
    });

    if (use_bf16_rdma_) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(sub_out), static_cast<size_t>(seqlen) * D, stream_);
        if (!defer_my_post) {
            kernels::launch_hc_post_bf16_update(
                sub_out, decode_h_next_.as<__nv_bfloat16>(), decode_ffn_post_.as<float>(),
                decode_ffn_comb_.as<float>(), h_stream, pre_mix, decode_ffn_pre_.as<float>(), seqlen, D, hc, stream_);
        }
    } else {
        comm_->all_reduce_sum_f32(y_acc_f32, static_cast<size_t>(seqlen) * D, stream_);
        if (!defer_my_post) {
            kernels::launch_hc_post_f32_update(
                y_acc_f32, decode_h_next_.as<__nv_bfloat16>(), decode_ffn_post_.as<float>(),
                decode_ffn_comb_.as<float>(), h_stream, pre_mix, decode_ffn_pre_.as<float>(), seqlen, D, hc, stream_);
        }
    }
    return true;
}

void DeepSeekV41Model::run_layer_engram(int layer_id,
                                        int seqlen,
                                        int start_pos,
                                        __nv_bfloat16* h_stream,
                                        const std::vector<int32_t>& token_history,
                                        std::vector<std::future<EngramPrefetchResult>>* engram_prefetch,
                                        const uint8_t* image_mask_dev,
                                        bool restore_to_mark,
                                        size_t scratch_base_mark) {
    const int eng_idx = cfg_.engram_index_for_layer(layer_id);
    if (eng_idx < 0 || eng_idx >= static_cast<int>(engram_tables_.size()) || !engram_tables_[eng_idx]->is_open()) return;

    auto tpl = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int hc = cfg_.hc_mult;
    const int D = cfg_.hidden_size;
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const int ncols = engram_hasher_.n_hash_cols();
    const bool wkv_sharded = (eng_idx < static_cast<int>(engram_wkv_sharded_.size()) && engram_wkv_sharded_[eng_idx] != 0);
    const int local_cols = wkv_sharded ? (ncols / comm_->world_size()) : ncols;
    const int col_start = wkv_sharded ? (comm_->rank() * local_cols) : 0;
    const auto& wkv_t = weights_->get(lp + "engram.wkv.weight");
    const auto* q_w = static_cast<const __nv_bfloat16*>(weights_->get(lp + "engram.q_weight").data);
    const auto* k_w = static_cast<const __nv_bfloat16*>(weights_->get(lp + "engram.k_weight").data);
    const int out_dim = (hc + 1) * D;
    const int in_dim = local_cols * cfg_.engram_head_dim;

    EngramPrefetchResult res = fetch_layer_engram_rows(
        eng_idx, seqlen, start_pos, token_history, engram_prefetch,
        wkv_sharded, ncols, col_start, local_cols, wkv_t, out_dim, in_dim);

    auto* eng_kv = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * out_dim);
    auto copy_h2d_staged = [&](void* dst, const void* src, size_t bytes) {
        if (bytes <= (2ULL * 1024ULL * 1024ULL)) {
            uint8_t* pin = alloc_batch_host_staging(bytes);
            std::memcpy(pin, src, bytes);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, pin, bytes, cudaMemcpyHostToDevice, stream_));
        } else {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_));
        }
    };
    auto run_eng_gemm_slice = [&](int s0, int cs, __nv_bfloat16* dst_kv) {
        if (res.is_mxfp8) {
            const size_t in_off = static_cast<size_t>(s0) * in_dim;
            const size_t sc_off = static_cast<size_t>(s0) * (in_dim / 32);
            auto* d_fp8 = scratch_.alloc<uint8_t>(static_cast<size_t>(cs) * in_dim);
            auto* d_sc  = scratch_.alloc<uint8_t>(static_cast<size_t>(cs) * (in_dim / 32));
            copy_h2d_staged(d_fp8, res.fp8.data() + in_off, static_cast<size_t>(cs) * in_dim);
            copy_h2d_staged(d_sc, res.sc.data() + sc_off, static_cast<size_t>(cs) * (in_dim / 32));
            if (!kernels::launch_linear_mxfp8_prequant(d_fp8, d_sc, wkv_t, dst_kv, cs, out_dim, in_dim, false, stream_)) {
                throw std::runtime_error("run_layer_engram: launch_linear_mxfp8_prequant failed");
            }
            return;
        }
        const size_t in_off = static_cast<size_t>(s0) * in_dim;
        auto* eng_in = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(cs) * in_dim);
        copy_h2d_staged(eng_in, res.bf16.data() + in_off, static_cast<size_t>(cs) * in_dim * sizeof(uint16_t));
        kernels::launch_linear(eng_in, wkv_t, dst_kv, cs, out_dim, in_dim, false, stream_);
    };

    if (wkv_sharded && comm_->world_size() > 1 && use_bf16_rdma_ && seqlen >= 1024 && !profile_enabled_) {
        const int strip_rows = std::max(128, (((seqlen + 3) / 4) + 127) & ~127);
        std::vector<Communicator::AsyncCommHandle> handles;
        handles.reserve(4);
        for (int s0 = 0; s0 < seqlen; s0 += strip_rows) {
            const int cs = std::min(strip_rows, seqlen - s0);
            const size_t kv_off = static_cast<size_t>(s0) * out_dim;
            run_eng_gemm_slice(s0, cs, eng_kv + kv_off);
            handles.push_back(comm_->all_reduce_sum_bf16_async(
                reinterpret_cast<uint16_t*>(eng_kv + kv_off), static_cast<size_t>(cs) * out_dim, stream_));
        }
        size_t h_idx = 0;
        for (int s0 = 0; s0 < seqlen; s0 += strip_rows, ++h_idx) {
            const int cs = std::min(strip_rows, seqlen - s0);
            comm_->wait_all_reduce_async(handles[h_idx], stream_);
            kernels::launch_engram_gate_inject(
                h_stream + static_cast<size_t>(s0) * hc * D, eng_kv + static_cast<size_t>(s0) * out_dim,
                q_w, k_w, cs, hc, D, cfg_.rms_norm_eps, stream_,
                image_mask_dev ? (image_mask_dev + s0) : nullptr);
        }
    } else if (wkv_sharded && comm_->world_size() > 1 && !use_bf16_rdma_) {
        auto* eng_in = scratch_.alloc<__nv_bfloat16>(res.bf16.size());
        auto* eng_kv_f32 = scratch_.alloc<float>(static_cast<size_t>(seqlen) * out_dim);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(eng_in, res.bf16.data(), res.bf16.size() * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice, stream_));
        kernels::launch_linear_f32_out(eng_in, wkv_t, eng_kv_f32, seqlen, out_dim, in_dim, false, stream_);
        comm_->all_reduce_sum_f32(eng_kv_f32, static_cast<size_t>(seqlen) * out_dim, stream_);
        kernels::launch_copy_f32_to_bf16(eng_kv, eng_kv_f32, static_cast<size_t>(seqlen) * out_dim, stream_);
        kernels::launch_engram_gate_inject(h_stream, eng_kv, q_w, k_w, seqlen, hc, D, cfg_.rms_norm_eps, stream_, image_mask_dev);
    } else {
        run_eng_gemm_slice(0, seqlen, eng_kv);
        if (wkv_sharded && comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(eng_kv), static_cast<size_t>(seqlen) * out_dim, stream_);
        }
        kernels::launch_engram_gate_inject(h_stream, eng_kv, q_w, k_w, seqlen, hc, D, cfg_.rms_norm_eps, stream_, image_mask_dev);
    }
    if (restore_to_mark) scratch_.restore(scratch_base_mark);
    else scratch_.reset();
    detail::record_profile_span(profile_enabled_, stream_, prof_.engram_ms, tpl);
}

DeepSeekV41Model::EngramPrefetchResult DeepSeekV41Model::fetch_layer_engram_rows(
    int eng_idx, int seqlen, int start_pos, const std::vector<int32_t>& token_history,
    std::vector<std::future<EngramPrefetchResult>>* engram_prefetch,
    bool wkv_sharded, int ncols, int col_start, int local_cols,
    const MappedTensor& wkv_t, int out_dim, int in_dim) {
    if (engram_prefetch && eng_idx < static_cast<int>(engram_prefetch->size()) && (*engram_prefetch)[eng_idx].valid()) {
        return (*engram_prefetch)[eng_idx].get();
    }
    std::vector<int64_t> local_ids;
    if (!is_tree_spec_active()) {
        engram_hasher_.compute_hashes_sharded(
            eng_idx, token_history, start_pos, seqlen, col_start, local_cols,
            local_ids, image_mask_history_.empty() ? nullptr : &image_mask_history_);
    } else {
        std::vector<int64_t> hash_ids;
        compute_active_engram_hashes(eng_idx, token_history, start_pos, seqlen,
                                     image_mask_history_.empty() ? nullptr : &image_mask_history_, hash_ids);
        if (wkv_sharded) {
            local_ids.resize(static_cast<size_t>(seqlen) * local_cols);
            for (int s = 0; s < seqlen; ++s) {
                for (int c = 0; c < local_cols; ++c) {
                    local_ids[static_cast<size_t>(s) * local_cols + c] =
                        hash_ids[static_cast<size_t>(s) * ncols + col_start + c];
                }
            }
        } else {
            local_ids = std::move(hash_ids);
        }
    }
    EngramPrefetchResult res;
    const bool use_raw_mxfp8 = (seqlen >= 32 && wkv_t.dtype == TensorDType::MXFP8_UE8M0 &&
                                engram_tables_[eng_idx]->is_mxfp8() && (in_dim % 64) == 0 && out_dim >= 128 &&
                                (use_bf16_rdma_ || !wkv_sharded || comm_->world_size() == 1));
    if (use_raw_mxfp8) {
        res.is_mxfp8 = true;
        res.fp8.resize(local_ids.size() * cfg_.engram_head_dim);
        res.sc.resize(local_ids.size() * (cfg_.engram_head_dim / 32));
        engram_tables_[eng_idx]->lookup_raw_mxfp8(local_ids.data(), local_ids.size(), res.fp8.data(), res.sc.data());
    } else {
        res.bf16.resize(local_ids.size() * cfg_.engram_head_dim);
        engram_tables_[eng_idx]->lookup_bf16(local_ids.data(), local_ids.size(), res.bf16.data());
    }
    return res;
}

void DeepSeekV41Model::run_attn_mhc_ffn_transition(
    int layer_id, int seqlen, const __nv_bfloat16* overlap_wo_mid, __nv_bfloat16* sub_out,
    const __nv_bfloat16* h_stream, const float* attn_pre, const float* attn_post, const float* attn_comb,
    __nv_bfloat16* h_next, __nv_bfloat16* x_norm, float* ffn_pre, float* ffn_post, float* ffn_comb) {
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const int hc = cfg_.hc_mult;
    const int D = cfg_.hidden_size;
    const auto& fnw = weights_->get(lp + "ffn_norm.weight");
    const auto* fnw_bf16 = detail::as_bf16_weight(fnw);
    const auto* fnw_f32 = detail::as_f32_weight(fnw);
    const auto* hc_fn = static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data);
    const auto* hc_sc = static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data);
    const auto* hc_bs = static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data);

    if (overlap_wo_mid != nullptr) {
        const int strip_rows = std::max(128, (((seqlen + 3) / 4) + 127) & ~127);
        const int wo_k = n_local_groups_ * cfg_.o_lora_rank;
        const auto& wo_b = weights_->get(lp + "attn.wo_b.weight");
        std::vector<Communicator::AsyncCommHandle> handles;
        handles.reserve(4);
        for (int s0 = 0; s0 < seqlen; s0 += strip_rows) {
            const int cs = std::min(strip_rows, seqlen - s0);
            kernels::launch_linear(overlap_wo_mid + static_cast<size_t>(s0) * wo_k, wo_b,
                                   sub_out + static_cast<size_t>(s0) * D, cs, D, wo_k, false, stream_);
            handles.push_back(comm_->all_reduce_sum_bf16_async(
                reinterpret_cast<uint16_t*>(sub_out + static_cast<size_t>(s0) * D),
                static_cast<size_t>(cs) * D, stream_));
        }
        size_t h_idx = 0;
        for (int s0 = 0; s0 < seqlen; s0 += strip_rows, ++h_idx) {
            const int cs = std::min(strip_rows, seqlen - s0);
            comm_->wait_all_reduce_async(handles[h_idx], stream_);
            kernels::launch_hc_post_bf16_pre_rmsnorm(
                sub_out + static_cast<size_t>(s0) * D, h_stream + static_cast<size_t>(s0) * hc * D,
                attn_post + static_cast<size_t>(s0) * hc, attn_comb + static_cast<size_t>(s0) * hc * hc,
                h_next + static_cast<size_t>(s0) * hc * D, nullptr, nullptr, attn_pre + static_cast<size_t>(s0) * hc,
                fnw_bf16, fnw_f32, x_norm + static_cast<size_t>(s0) * D, cs, D, hc, cfg_.rms_norm_eps, stream_);
            kernels::launch_hc_mixes_sinkhorn(
                h_next + static_cast<size_t>(s0) * hc * D, hc_fn, hc_sc, hc_bs,
                ffn_pre + static_cast<size_t>(s0) * hc, ffn_post + static_cast<size_t>(s0) * hc,
                ffn_comb + static_cast<size_t>(s0) * hc * hc, cs, D, hc,
                cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
        }
        return;
    }

    kernels::launch_hc_post_bf16_pre_rmsnorm(
        sub_out, h_stream, attn_post, attn_comb, h_next, nullptr, nullptr, attn_pre,
        fnw_bf16, fnw_f32, x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    kernels::launch_hc_mixes_sinkhorn(
        h_next, hc_fn, hc_sc, hc_bs, ffn_pre, ffn_post, ffn_comb, seqlen, D, hc,
        cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
}

void DeepSeekV41Model::run_moe_mhc_post_transition(
    int layer_id, int seqlen, int strip_rows, const std::vector<Communicator::AsyncCommHandle>& ar_handles,
    const __nv_bfloat16* sub_out, const __nv_bfloat16* h_next,
    const float* ffn_pre, const float* ffn_post, const float* ffn_comb,
    __nv_bfloat16* h_stream, float* pre_mix, __nv_bfloat16* shared_x_norm_buf, bool fuse_next_attn_norm) {
    const int hc = cfg_.hc_mult;
    const int D = cfg_.hidden_size;
    const __nv_bfloat16* next_anw_bf16 = nullptr;
    const float* next_anw_f32 = nullptr;
    if (fuse_next_attn_norm) {
        const auto& next_anw = weights_->get("layers." + std::to_string(layer_id + 1) + ".attn_norm.weight");
        next_anw_bf16 = detail::as_bf16_weight(next_anw);
        next_anw_f32 = detail::as_f32_weight(next_anw);
    }

    if (!ar_handles.empty() && strip_rows > 0) {
        size_t h_idx = 0;
        for (int s0 = 0; s0 < seqlen; s0 += strip_rows, ++h_idx) {
            const int cs = std::min(strip_rows, seqlen - s0);
            comm_->wait_all_reduce_async(ar_handles[h_idx], stream_);
            if (fuse_next_attn_norm) {
                kernels::launch_hc_post_bf16_pre_rmsnorm(
                    sub_out + static_cast<size_t>(s0) * D, h_next + static_cast<size_t>(s0) * hc * D,
                    ffn_post + static_cast<size_t>(s0) * hc, ffn_comb + static_cast<size_t>(s0) * hc * hc,
                    h_stream + static_cast<size_t>(s0) * hc * D, pre_mix + static_cast<size_t>(s0) * hc,
                    ffn_pre + static_cast<size_t>(s0) * hc, ffn_pre + static_cast<size_t>(s0) * hc,
                    next_anw_bf16, next_anw_f32, shared_x_norm_buf + static_cast<size_t>(s0) * D,
                    cs, D, hc, cfg_.rms_norm_eps, stream_);
            } else {
                kernels::launch_hc_post_bf16_update(
                    sub_out + static_cast<size_t>(s0) * D, h_next + static_cast<size_t>(s0) * hc * D,
                    ffn_post + static_cast<size_t>(s0) * hc, ffn_comb + static_cast<size_t>(s0) * hc * hc,
                    h_stream + static_cast<size_t>(s0) * hc * D, pre_mix + static_cast<size_t>(s0) * hc,
                    ffn_pre + static_cast<size_t>(s0) * hc, cs, D, hc, stream_);
            }
        }
        return;
    }

    if (fuse_next_attn_norm) {
        kernels::launch_hc_post_bf16_pre_rmsnorm(
            sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre, ffn_pre,
            next_anw_bf16, next_anw_f32, shared_x_norm_buf, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    } else {
        kernels::launch_hc_post_bf16_update(
            sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre, seqlen, D, hc, stream_);
    }
}

void DeepSeekV41Model::run_layer(int layer_id,
                                 __nv_bfloat16* h_stream,
                                 float* pre_mix,
                                 int seqlen,
                                 int start_pos,
                                 const std::vector<int32_t>& token_history,
                                 std::vector<std::future<EngramPrefetchResult>>* engram_prefetch,
                                 const uint8_t* image_mask_dev,
                                 __nv_bfloat16* shared_x_norm_buf,
                                 bool* inout_x_norm_ready,
                                 size_t scratch_base_mark,
                                 int row_off) {
    if (shared_x_norm_buf != nullptr) scratch_.restore(scratch_base_mark);
    else scratch_.reset();
    const bool precomputed_attn_xnorm = (shared_x_norm_buf != nullptr && inout_x_norm_ready != nullptr && *inout_x_norm_ready);
    if (inout_x_norm_ready != nullptr) *inout_x_norm_ready = false;

    run_layer_engram(layer_id, seqlen, start_pos, h_stream, token_history, engram_prefetch,
                     image_mask_dev, shared_x_norm_buf != nullptr, scratch_base_mark);

    if (!image_mask_dev && !precomputed_attn_xnorm && try_run_layer_segmented(layer_id, h_stream, pre_mix, seqlen, start_pos)) return;

    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const int hc = cfg_.hc_mult;
    const int D = cfg_.hidden_size;
    auto tpl = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const bool can_graph_ffn = (!image_mask_dev && seqlen == 1 && use_decode_graph_ && comm_->world_size() == 1 &&
                                layer_expert_descs_[layer_id].bytes() > 0 &&
                                h_stream == h_buf_.as<__nv_bfloat16>() &&
                                pre_mix == pre_mix_buf_.as<float>());

    auto* attn_pre = can_graph_ffn ? decode_attn_pre_.as<float>()
                                   : scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc);
    auto* attn_post = scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc);
    auto* attn_comb = scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc * hc);
    auto* x_norm = (shared_x_norm_buf != nullptr)
                       ? shared_x_norm_buf
                       : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * D);
    auto* sub_out = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * D);
    auto* h_next = can_graph_ffn ? decode_h_next_.as<__nv_bfloat16>()
                                 : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * hc * D);

    kernels::launch_hc_mixes_sinkhorn(
        h_stream,
        static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
        static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
        static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
        attn_pre, attn_post, attn_comb, seqlen, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    if (!precomputed_attn_xnorm) {
        detail::launch_hc_pre_rmsnorm_tensor(h_stream, pre_mix, weights_->get(lp + "attn_norm.weight"),
                                             x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    }
    detail::record_profile_span(profile_enabled_, stream_, prof_.mhc_ms, tpl);
    auto* ffn_pre = can_graph_ffn ? nullptr : scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc);
    auto* ffn_post = can_graph_ffn ? nullptr : scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc);
    auto* ffn_comb = can_graph_ffn ? nullptr : scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc * hc);
    const bool overlap_rdma = (seqlen >= 1024 && use_bf16_rdma_ && comm_->world_size() > 1 && !profile_enabled_);
    const int strip_rows = overlap_rdma ? std::max(128, (((seqlen + 3) / 4) + 127) & ~127) : 0;

    const size_t attn_mark = scratch_.mark();
    __nv_bfloat16* overlap_wo_mid = (overlap_rdma && tp_attn_)
        ? scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_groups_ * cfg_.o_lora_rank)
        : nullptr;
    run_attention(layer_id, x_norm, sub_out, seqlen, start_pos, false, nullptr, false, nullptr, row_off, overlap_wo_mid);
    if (profile_enabled_) tpl = std::chrono::steady_clock::now();

    if (can_graph_ffn) {
        scratch_.restore(attn_mark);
        kernels::launch_hc_post(sub_out, h_stream, attn_post, attn_comb, h_next, seqlen, D, hc, stream_);
        detail::record_profile_span(profile_enabled_, stream_, prof_.mhc_ms, tpl);
        run_decode_ffn_block(layer_id, h_stream, pre_mix, h_next, attn_pre);
        return;
    }

    run_attn_mhc_ffn_transition(layer_id, seqlen, overlap_wo_mid, sub_out, h_stream,
                                attn_pre, attn_post, attn_comb, h_next, x_norm, ffn_pre, ffn_post, ffn_comb);
    scratch_.restore(attn_mark);
    detail::record_profile_span(profile_enabled_, stream_, prof_.mhc_ms, tpl);

    const size_t ffn_mark = scratch_.mark();
    std::vector<Communicator::AsyncCommHandle> moe_ar_handles;
    run_moe(layer_id, x_norm, sub_out, seqlen, false, 0, image_mask_dev,
            overlap_rdma ? &moe_ar_handles : nullptr, strip_rows);
    scratch_.restore(ffn_mark);
    if (profile_enabled_) tpl = std::chrono::steady_clock::now();

    const bool fuse_next_attn_norm =
        (shared_x_norm_buf != nullptr && inout_x_norm_ready != nullptr &&
         layer_id + 1 < cfg_.num_hidden_layers && cfg_.engram_index_for_layer(layer_id + 1) < 0 &&
         (seqlen > kMaxGraphM || !use_decode_graph_ || profile_enabled_ || image_mask_dev != nullptr));
    run_moe_mhc_post_transition(layer_id, seqlen, strip_rows, moe_ar_handles, sub_out, h_next,
                                ffn_pre, ffn_post, ffn_comb, h_stream, pre_mix, shared_x_norm_buf, fuse_next_attn_norm);
    if (fuse_next_attn_norm) *inout_x_norm_ready = true;
    detail::record_profile_span(profile_enabled_, stream_, prof_.mhc_ms, tpl);
}

}  // namespace spark
