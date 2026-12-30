#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace spark {

struct DeepSeekV41Model::DSparkBatchWorkspace {
    int C = 0;
    int B = 0;
    int D = 0;
    int hc = 0;
    int win = 0;
    int M_d = 0;
    int v_start = 0;
    int v_count = 0;
    int local_v = 0;
    int hs = 0;
    size_t loop_mark = 0;

    std::vector<int> total_ks;
    std::vector<int> idx_offs;

    __nv_bfloat16* h_d = nullptr;
    float* pre_d = nullptr;
    int32_t* dpos_dev = nullptr;
    int32_t* d_idxs_dev = nullptr;
    float* attn_pre = nullptr;
    float* attn_post = nullptr;
    float* attn_comb = nullptr;
    __nv_bfloat16* x_col = nullptr;
    __nv_bfloat16* x_norm = nullptr;
    __nv_bfloat16* sub_out = nullptr;
    __nv_bfloat16* h_next = nullptr;
    __nv_bfloat16* kv_cat = nullptr;

    const MappedTensor* mk_emb = nullptr;
    const MappedTensor* mk_head = nullptr;
    const MappedTensor* conf_proj = nullptr;
};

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
        const int drop = std::max(0, r.seqlen - win);
        const int len = r.seqlen - drop;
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
    detail::launch_rmsnorm_tensor(mx_raw, weights_->get("mtp.0.main_norm.weight"), mx_norm, total, D, cfg_.rms_norm_eps, stream_);

    const size_t row_b = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);
    for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
        const std::string ap = "mtp." + std::to_string(m) + ".attn.";
        kernels::launch_linear(mx_norm, weights_->get(ap + "wkv.weight"), kv_raw, total, cfg_.head_dim, D, false, stream_);
        detail::launch_rmsnorm_rope_fp8_tensor(kv_raw, weights_->get(ap + "kv_norm.weight"),
                                               rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                               pos_dev, kv_norm, total, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                               cfg_.rms_norm_eps, true, stream_, rope_len_);
        for (const auto& it : items) {
            auto* dst = batch_slots_[it.slot_idx].mtp_window_kv[m].as<__nv_bfloat16>();
            const auto* src = kv_norm + static_cast<size_t>(it.off) * cfg_.head_dim;
            const int w_slot = it.start_pos % win;
            const int w_first = std::min(it.len, win - w_slot);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(w_slot) * cfg_.head_dim, src,
                                             static_cast<size_t>(w_first) * row_b, cudaMemcpyDeviceToDevice, stream_));
            if (it.len > w_first) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(dst, src + static_cast<size_t>(w_first) * cfg_.head_dim,
                                                 static_cast<size_t>(it.len - w_first) * row_b, cudaMemcpyDeviceToDevice, stream_));
            }
        }
    }
}

void DeepSeekV41Model::dspark_batch_init_inputs(const std::vector<DraftSlotReq>& reqs,
                                                DSparkBatchWorkspace& ws) {
    scratch_.reset();
    const auto& emb_w = weights_->get("embed.weight");
    const bool emb_sharded = (emb_w.shape[0] < cfg_.vocab_size);
    if (!noise_emb_ready_ && ws.B > 1) {
        auto* nid_dev = scratch_.alloc<int32_t>(1);
        const int32_t nid = cfg_.dspark_noise_token_id;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(nid_dev, &nid, 4, cudaMemcpyHostToDevice, stream_));
        kernels::launch_parallel_embedding(
            nid_dev, static_cast<const __nv_bfloat16*>(emb_w.data), noise_emb_dev_.as<__nv_bfloat16>(),
            1, ws.D, emb_sharded ? ws.v_start : 0, emb_sharded ? ws.v_count : cfg_.vocab_size, stream_);
        if (emb_sharded && comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(noise_emb_dev_.data()), ws.D, stream_);
        }
        noise_emb_ready_ = true;
    }

    const size_t c_ids_b = static_cast<size_t>(ws.C) * sizeof(int32_t);
    auto* c_ids_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(c_ids_b));
    for (int si = 0; si < ws.C; ++si) c_ids_pin[si] = reqs[si].last_tok;
    auto* c_ids_dev = scratch_.alloc<int32_t>(ws.C);
    auto* c_emb_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.C) * ws.D);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(c_ids_dev, c_ids_pin, c_ids_b, cudaMemcpyHostToDevice, stream_));
    kernels::launch_parallel_embedding(
        c_ids_dev, static_cast<const __nv_bfloat16*>(emb_w.data), c_emb_dev,
        ws.C, ws.D, emb_sharded ? ws.v_start : 0, emb_sharded ? ws.v_count : cfg_.vocab_size, stream_);
    if (emb_sharded && comm_->world_size() > 1) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(c_emb_dev), static_cast<size_t>(ws.C) * ws.D, stream_);
    }

    ws.h_d = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * ws.hc * ws.D);
    ws.pre_d = scratch_.alloc<float>(static_cast<size_t>(ws.M_d) * ws.hc);
    kernels::launch_dspark_batch_broadcast_hc_init(
        c_emb_dev, noise_emb_dev_.as<__nv_bfloat16>(), ws.h_d, ws.pre_d, ws.C, ws.B, ws.D, ws.hc, stream_);

    const size_t dpos_b = static_cast<size_t>(ws.M_d) * sizeof(int32_t);
    auto* dpos_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(dpos_b));
    ws.total_ks.resize(ws.C);
    ws.idx_offs.resize(ws.C);
    size_t total_idx_cnt = 0;
    const int rope_max_pos = std::max(0, rope_len_ - 1);
    for (int si = 0; si < ws.C; ++si) {
        for (int s = 0; s < ws.B; ++s) dpos_pin[si * ws.B + s] = std::min(reqs[si].cur_pos + 1 + s, rope_max_pos);
        const int valid_w = std::min(ws.win, reqs[si].cur_pos + 1);
        ws.total_ks[si] = valid_w + ws.B;
        ws.idx_offs[si] = static_cast<int>(total_idx_cnt);
        total_idx_cnt += static_cast<size_t>(ws.B) * static_cast<size_t>(valid_w + ws.B);
    }
    const size_t idx_b = total_idx_cnt * sizeof(int32_t);
    auto* idx_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(idx_b));
    size_t cur_idx = 0;
    for (int si = 0; si < ws.C; ++si) {
        const int valid_w = std::min(ws.win, reqs[si].cur_pos + 1);
        for (int s = 0; s < ws.B; ++s) {
            for (int j = 0; j < valid_w; ++j) idx_pin[cur_idx++] = j;
            for (int j = 0; j < ws.B; ++j) idx_pin[cur_idx++] = ws.win + j;
        }
    }
    ws.dpos_dev = scratch_.alloc<int32_t>(ws.M_d);
    ws.d_idxs_dev = scratch_.alloc<int32_t>(total_idx_cnt);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(ws.dpos_dev, dpos_pin, dpos_b, cudaMemcpyHostToDevice, stream_));
    SPARK_CUDA_CHECK(cudaMemcpyAsync(ws.d_idxs_dev, idx_pin, idx_b, cudaMemcpyHostToDevice, stream_));

    ws.attn_pre = scratch_.alloc<float>(static_cast<size_t>(ws.M_d) * ws.hc);
    ws.attn_post = scratch_.alloc<float>(static_cast<size_t>(ws.M_d) * ws.hc);
    ws.attn_comb = scratch_.alloc<float>(static_cast<size_t>(ws.M_d) * ws.hc * ws.hc);
    ws.x_col = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * ws.D);
    ws.x_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * ws.D);
    ws.sub_out = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * ws.D);
    ws.h_next = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * ws.hc * ws.D);
    ws.kv_cat = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.win + ws.B) * cfg_.head_dim);
    ws.loop_mark = scratch_.mark();
}

void DeepSeekV41Model::dspark_batch_run_stage(int m,
                                              const std::vector<DraftSlotReq>& reqs,
                                              DSparkBatchWorkspace& ws) {
    scratch_.restore(ws.loop_mark);
    const std::string lp = "mtp." + std::to_string(m) + ".";
    const std::string ap = lp + "attn.";

    kernels::launch_hc_mixes_sinkhorn(
        ws.h_d,
        static_cast<const float*>(weights_->get(lp + "hc_attn_fn").data),
        static_cast<const float*>(weights_->get(lp + "hc_attn_scale").data),
        static_cast<const float*>(weights_->get(lp + "hc_attn_base").data),
        ws.attn_pre, ws.attn_post, ws.attn_comb, ws.M_d, ws.D, ws.hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    detail::launch_hc_pre_rmsnorm_tensor(ws.h_d, ws.pre_d, weights_->get(lp + "attn_norm.weight"),
                                         ws.x_norm, ws.M_d, ws.D, ws.hc, cfg_.rms_norm_eps, stream_);

    auto* qr = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * cfg_.q_lora_rank);
    auto* qrn = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * cfg_.q_lora_rank);
    auto* q = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * n_local_heads_ * cfg_.head_dim);
    auto* dkv = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * cfg_.head_dim);
    auto* dkvn = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * cfg_.head_dim);
    auto* ao = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * n_local_heads_ * cfg_.head_dim);

    kernels::launch_linear(ws.x_norm, weights_->get(ap + "wq_a.weight"), qr, ws.M_d, cfg_.q_lora_rank, ws.D, false, stream_);
    detail::launch_rmsnorm_tensor(qr, weights_->get(ap + "q_norm.weight"), qrn, ws.M_d, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
    kernels::launch_linear(qrn, weights_->get(ap + "wq_b.weight"), q, ws.M_d, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
    kernels::launch_apply_rope_tail(q, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                    ws.dpos_dev, ws.M_d, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);

    kernels::launch_linear(ws.x_norm, weights_->get(ap + "wkv.weight"), dkv, ws.M_d, cfg_.head_dim, ws.D, false, stream_);
    detail::launch_rmsnorm_rope_fp8_tensor(dkv, weights_->get(ap + "kv_norm.weight"),
                                           rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                           ws.dpos_dev, dkvn, ws.M_d, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                           cfg_.rms_norm_eps, true, stream_, rope_len_);

    const auto* sink_t = weights_->find(ap + "attn_sink");
    const float* sink_p = sink_t ? static_cast<const float*>(sink_t->data) : nullptr;
    const float inv_sq = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const size_t need_direct_b = static_cast<size_t>(ws.win + ws.B) * cfg_.head_dim * sizeof(__nv_bfloat16);
    bool all_direct = true;
    for (int si = 0; si < ws.C && all_direct; ++si)
        all_direct = (batch_slots_[reqs[si].slot_idx].mtp_window_kv[m].bytes() >= need_direct_b);
    if (all_direct) {
        const size_t desc_b = static_cast<size_t>(ws.M_d) * sizeof(kernels::BatchAttnTokenDesc);
        auto* h_desc = reinterpret_cast<kernels::BatchAttnTokenDesc*>(alloc_batch_host_staging(desc_b));
        auto* d_desc = scratch_.alloc<kernels::BatchAttnTokenDesc>(ws.M_d);
        int max_tk = 0;
        for (int si = 0; si < ws.C; ++si) {
            auto& mkv = batch_slots_[reqs[si].slot_idx].mtp_window_kv[m];
            SPARK_CUDA_CHECK(cudaMemcpyAsync(mkv.as<__nv_bfloat16>() + static_cast<size_t>(ws.win) * cfg_.head_dim,
                                             dkvn + static_cast<size_t>(si * ws.B) * cfg_.head_dim,
                                             static_cast<size_t>(ws.B) * cfg_.head_dim * 2, cudaMemcpyDeviceToDevice, stream_));
            const int tk = ws.total_ks[si];
            max_tk = std::max(max_tk, tk);
            for (int s = 0; s < ws.B; ++s) {
                h_desc[si * ws.B + s] = kernels::BatchAttnTokenDesc{
                    mkv.as<__nv_bfloat16>(), nullptr, nullptr, nullptr, nullptr,
                    ws.d_idxs_dev + ws.idx_offs[si] + static_cast<size_t>(s) * tk,
                    s, 0, ws.win + ws.B, tk, 0, 0, 0, 2};
            }
        }
        SPARK_CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc, desc_b, cudaMemcpyHostToDevice, stream_));
        kernels::launch_csa2_batched_sparse_attn(q, d_desc, sink_p, ao, ws.M_d, n_local_heads_,
                                                 cfg_.head_dim, max_tk, inv_sq, stream_);
    } else {
        for (int si = 0; si < ws.C; ++si) {
            auto& mkv = batch_slots_[reqs[si].slot_idx].mtp_window_kv[m];
            SPARK_CUDA_CHECK(cudaMemcpyAsync(ws.kv_cat, mkv.data(), static_cast<size_t>(ws.win) * cfg_.head_dim * 2, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(ws.kv_cat + static_cast<size_t>(ws.win) * cfg_.head_dim,
                                             dkvn + static_cast<size_t>(si * ws.B) * cfg_.head_dim,
                                             static_cast<size_t>(ws.B) * cfg_.head_dim * 2, cudaMemcpyDeviceToDevice, stream_));
            kernels::launch_csa2_sparse_attn(
                q + static_cast<size_t>(si * ws.B) * n_local_heads_ * cfg_.head_dim, ws.kv_cat, nullptr, nullptr,
                sink_p, ws.d_idxs_dev + ws.idx_offs[si], ao + static_cast<size_t>(si * ws.B) * n_local_heads_ * cfg_.head_dim,
                ws.B, n_local_heads_, cfg_.head_dim, ws.win + ws.B, 0, ws.total_ks[si], inv_sq, stream_);
        }
    }

    kernels::launch_rope_inv_fp8_inplace(ao, rope_cos_sw_.as<float>(), rope_sin_sw_.as<float>(),
                                         ws.dpos_dev, ws.M_d, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                         true, stream_, rope_len_);
    const int gid = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
    auto* wom = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.M_d) * n_local_groups_ * cfg_.o_lora_rank);
    kernels::launch_grouped_wo_a_tensor(ao, weights_->get(ap + "wo_a.weight"),
                                        wom, ws.M_d, n_local_groups_, cfg_.o_lora_rank, gid, stream_);
    const auto& wob = weights_->get(ap + "wo_b.weight");
    const auto& fnw = weights_->get(lp + "ffn_norm.weight");
    const auto* fnw_bf16 = detail::as_bf16_weight(fnw);
    const auto* fnw_f32  = detail::as_f32_weight(fnw);
    if (tp_attn_ && !use_bf16_rdma_) {
        auto* pf32 = scratch_.alloc<float>(static_cast<size_t>(ws.M_d) * ws.D);
        kernels::launch_linear_f32_out(wom, wob, pf32, ws.M_d, ws.D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
        comm_->all_reduce_sum_f32(pf32, static_cast<size_t>(ws.M_d) * ws.D, stream_);
        kernels::launch_hc_post_f32_pre_rmsnorm(
            pf32, ws.h_d, ws.attn_post, ws.attn_comb, ws.h_next, nullptr, nullptr,
            ws.attn_pre, fnw_bf16, fnw_f32, ws.x_norm, ws.M_d, ws.D, ws.hc, cfg_.rms_norm_eps, stream_);
    } else {
        kernels::launch_linear(wom, wob, ws.sub_out, ws.M_d, ws.D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
        if (tp_attn_) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(ws.sub_out), static_cast<size_t>(ws.M_d) * ws.D, stream_);
        }
        kernels::launch_hc_post_bf16_pre_rmsnorm(
            ws.sub_out, ws.h_d, ws.attn_post, ws.attn_comb, ws.h_next, nullptr, nullptr,
            ws.attn_pre, fnw_bf16, fnw_f32, ws.x_norm, ws.M_d, ws.D, ws.hc, cfg_.rms_norm_eps, stream_);
    }

    auto* ffn_pre = scratch_.alloc<float>(static_cast<size_t>(ws.M_d) * ws.hc);
    auto* ffn_post = scratch_.alloc<float>(static_cast<size_t>(ws.M_d) * ws.hc);
    auto* ffn_comb = scratch_.alloc<float>(static_cast<size_t>(ws.M_d) * ws.hc * ws.hc);
    kernels::launch_hc_mixes_sinkhorn(
        ws.h_next, static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
        ffn_pre, ffn_post, ffn_comb, ws.M_d, ws.D, ws.hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    run_moe(cfg_.num_hidden_layers + m, ws.x_norm, ws.sub_out, ws.M_d, true, m);
    kernels::launch_hc_post_bf16_update(
        ws.sub_out, ws.h_next, ffn_post, ffn_comb, ws.h_d, ws.pre_d, ffn_pre, ws.M_d, ws.D, ws.hc, stream_);
}

namespace {

void gather_dspark_batch_step_fused(Communicator& comm,
                                    const kernels::DSparkBatchStepOut& step_out,
                                    int C, int local_v, int vocab_size, bool sync_meta,
                                    float& batch_step_ms, float& dt_moe,
                                    std::vector<int32_t>& toks, float* h_clogits_pin) {
    if (comm.world_size() <= 1) {
        for (int si = 0; si < C; ++si) {
            toks[si] = step_out.best_idxs[si];
            h_clogits_pin[si] = step_out.clogits[si];
        }
        return;
    }
    struct BatchStepMsg {
        float vals[kernels::DSparkBatchStepOut::kMaxBatch];
        int32_t idxs[kernels::DSparkBatchStepOut::kMaxBatch];
        float clogits[kernels::DSparkBatchStepOut::kMaxBatch];
        float b_ms;
        float s_ms;
    } my_msg{};
    std::memcpy(my_msg.vals, step_out.best_vals, static_cast<size_t>(C) * sizeof(float));
    std::memcpy(my_msg.idxs, step_out.best_idxs, static_cast<size_t>(C) * sizeof(int32_t));
    std::memcpy(my_msg.clogits, step_out.clogits, static_cast<size_t>(C) * sizeof(float));
    my_msg.b_ms = batch_step_ms;
    my_msg.s_ms = dt_moe;
    std::vector<BatchStepMsg> all_m(static_cast<size_t>(comm.world_size()));
    comm.all_gather_bytes_host(&my_msg, all_m.data(), sizeof(BatchStepMsg));
    if (sync_meta) { batch_step_ms = all_m[0].b_ms; dt_moe = all_m[0].s_ms; }
    for (int si = 0; si < C; ++si) {
        float bv = all_m[0].vals[si];
        int32_t bi = all_m[0].idxs[si];
        if (local_v < vocab_size) {
            for (int w = 1; w < comm.world_size(); ++w) {
                if (all_m[w].vals[si] > bv || (all_m[w].vals[si] == bv && all_m[w].idxs[si] < bi)) {
                    bv = all_m[w].vals[si]; bi = all_m[w].idxs[si];
                }
            }
        }
        toks[si] = bi;
        h_clogits_pin[si] = all_m[0].clogits[si];
    }
}

}  // namespace

void DeepSeekV41Model::dspark_batch_autoreg_steps(const std::vector<DraftSlotReq>& reqs,
                                                  DSparkBatchWorkspace& ws,
                                                  std::vector<std::vector<int32_t>>& out_drafts,
                                                  std::vector<std::vector<float>>& out_confs) {
    const int mr = cfg_.dspark_markov_rank;
    auto* pid_dev = scratch_.alloc<int32_t>(ws.C);
    auto* mk_e_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.C) * std::max(1, mr));
    const bool use_fused_db = (dspark_batch_step_host_ != nullptr && dspark_batch_step_dev_ != nullptr &&
                               ws.C <= kernels::DSparkBatchStepOut::kMaxBatch);
    auto* cat_dev = use_fused_db ? nullptr : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(ws.C) * (ws.D + std::max(1, mr)));
    auto* c_out = use_fused_db ? nullptr : scratch_.alloc<float>(ws.C);

    out_drafts.assign(ws.C, {});
    out_confs.assign(ws.C, {});
    std::vector<int32_t> prev_ids(ws.C);
    std::vector<uint8_t> alive(ws.C, 0);
    float base_ms = 25.0f, dt_moe = 3.5f;
    get_dspark_optimal_stop_params(base_ms, dt_moe);
    // Load-aware batch optimal stopping (arXiv:2607.05147): each extra token adds dt_moe to ALL C slots' step time!
    float batch_step_ms = base_ms + 8.0f + dt_moe * static_cast<float>(ws.C - 1) * 0.70f;
    std::vector<float> p_cum(ws.C, 1.0f), exp_toks(ws.C, 1.0f);
    const bool env_opt_stop = RuntimeConfig::optimal_stop_fast();
    int max_b = 0;
    for (int si = 0; si < ws.C; ++si) {
        prev_ids[si] = reqs[si].last_tok;
        alive[si] = (reqs[si].max_draft > 0) ? 1 : 0;
        max_b = std::max(max_b, std::min(ws.B, reqs[si].max_draft));
    }

    auto* h_clogits_pin = reinterpret_cast<float*>(alloc_batch_host_staging(static_cast<size_t>(ws.C) * sizeof(float)));
    auto* pid_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(static_cast<size_t>(ws.C) * sizeof(int32_t)));
    const bool use_repl_mk = (dspark_mk_emb_full_.bytes() >= static_cast<size_t>(cfg_.vocab_size) * std::max(1, mr) * sizeof(__nv_bfloat16));
    std::vector<int32_t> toks(ws.C, cfg_.eos_token_id);
    for (int i = 0; i < max_b; ++i) {
        bool any_alive = false;
        for (int si = 0; si < ws.C; ++si) if (alive[si]) any_alive = true;
        if (!any_alive) break;

        float* row_step = logits_local_.as<float>() + static_cast<size_t>(i * ws.C) * ws.local_v;
        bool has_mke = false;
        if (ws.mk_emb && ws.mk_head) {
            std::memcpy(pid_pin, prev_ids.data(), static_cast<size_t>(ws.C) * sizeof(int32_t));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(pid_dev, pid_pin, static_cast<size_t>(ws.C) * 4, cudaMemcpyHostToDevice, stream_));
            const bool ms = !use_repl_mk && (ws.mk_emb->shape[0] < cfg_.vocab_size);
            const auto* mk_ptr = use_repl_mk ? dspark_mk_emb_full_.as<__nv_bfloat16>()
                                             : static_cast<const __nv_bfloat16*>(ws.mk_emb->data);
            kernels::launch_parallel_embedding(pid_dev, mk_ptr, mk_e_dev, ws.C, mr,
                                               ms ? ws.v_start : 0, ms ? ws.v_count : cfg_.vocab_size, stream_);
            if (ms && comm_->world_size() > 1) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(mk_e_dev), static_cast<size_t>(ws.C) * mr, stream_);
            }
            kernels::launch_linear_f32_out(mk_e_dev, *ws.mk_head, row_step, ws.C, ws.local_v, mr, true, stream_);
            has_mke = true;
        }
        const bool has_conf = (ws.conf_proj && has_mke);
        if (use_fused_db) {
            const uint64_t target_seq = ++dspark_batch_step_seq_;
            kernels::launch_dspark_batch_conf_argmax_f32(
                row_step, ws.C, ws.local_v, ws.hs, ws.x_col, ws.B, i, mk_e_dev, ws.D, mr,
                has_conf ? ws.conf_proj : nullptr, dspark_batch_step_dev_, target_seq, stream_);
            detail::wait_c2c_doorbell_u64(&dspark_batch_step_host_->seq, target_seq, stream_);
            gather_dspark_batch_step_fused(*comm_, *dspark_batch_step_host_, ws.C, ws.local_v,
                                           cfg_.vocab_size, i == 0, batch_step_ms, dt_moe, toks, h_clogits_pin);
        } else {
            if (has_conf) {
                for (int si = 0; si < ws.C; ++si) {
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(cat_dev + static_cast<size_t>(si) * (ws.D + mr),
                        ws.x_col + static_cast<size_t>(si * ws.B + i) * ws.D, static_cast<size_t>(ws.D) * 2, cudaMemcpyDeviceToDevice, stream_));
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(cat_dev + static_cast<size_t>(si) * (ws.D + mr) + ws.D,
                        mk_e_dev + static_cast<size_t>(si) * mr, static_cast<size_t>(mr) * 2, cudaMemcpyDeviceToDevice, stream_));
                }
                kernels::launch_linear_f32_out(cat_dev, *ws.conf_proj, c_out, ws.C, 1, ws.D + mr, false, stream_);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(h_clogits_pin, c_out, static_cast<size_t>(ws.C) * 4, cudaMemcpyDeviceToHost, stream_));
            }
            toks = distributed_argmax_f32(row_step, ws.C, ws.local_v, ws.hs);
            if (has_conf && comm_->world_size() > 1) {
                std::vector<float> all_c(static_cast<size_t>(comm_->world_size()) * ws.C, 0.0f);
                comm_->all_gather_bytes_host(h_clogits_pin, all_c.data(), static_cast<size_t>(ws.C) * sizeof(float));
                std::memcpy(h_clogits_pin, all_c.data(), static_cast<size_t>(ws.C) * sizeof(float));
            }
        }
        float sum_exp = 0.0f;
        for (int si = 0; si < ws.C; ++si) sum_exp += exp_toks[si];
        const float dt_i = dt_moe * std::max(0.45f, 0.80f - 0.10f * static_cast<float>(i));
        for (int si = 0; si < ws.C; ++si) {
            if (!alive[si]) continue;
            const float conf_prob = has_conf ? (1.0f / (1.0f + std::exp(-h_clogits_pin[si]))) : 1.0f;
            out_confs[si].push_back(conf_prob);
            const bool use_opt = (reqs[si].conf_threshold < 0.0f) || env_opt_stop;
            if (use_opt) {
                p_cum[si] *= conf_prob;
                if (p_cum[si] < (dt_i * sum_exp / batch_step_ms)) { alive[si] = 0; continue; }
                exp_toks[si] += p_cum[si];
                sum_exp += p_cum[si];
                batch_step_ms += dt_i;
            } else if (conf_prob < reqs[si].conf_threshold) {
                alive[si] = 0;
                continue;
            }
            out_drafts[si].push_back(toks[si]);
            prev_ids[si] = toks[si];
            if (toks[si] == cfg_.eos_token_id || static_cast<int>(out_drafts[si].size()) >= reqs[si].max_draft) {
                alive[si] = 0;
            }
        }
    }
}

bool DeepSeekV41Model::run_dspark_draft_batch_dev(const std::vector<DraftSlotReq>& reqs,
                                                  std::vector<std::vector<int32_t>>& out_drafts,
                                                  std::vector<std::vector<float>>& out_confs) {
    const int C = static_cast<int>(reqs.size());
    if (!has_dspark_ || C < 2) return false;

    DSparkBatchWorkspace ws;
    ws.C = C;
    ws.B = cfg_.dspark_block_size;
    ws.D = cfg_.hidden_size;
    ws.hc = cfg_.hc_mult;
    ws.win = cfg_.sliding_window;
    ws.M_d = ws.C * ws.B;

    ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), ws.v_start, ws.v_count);
    const auto& head_w = weights_->get("head.weight");
    ws.local_v = static_cast<int>(head_w.shape[0]);
    ws.hs = (ws.local_v < cfg_.vocab_size) ? ws.v_start : 0;
    const std::string last_p = "mtp." + std::to_string(cfg_.num_nextn_predict_layers - 1) + ".";
    ws.mk_emb = weights_->find(last_p + "markov_head.embed.weight");
    ws.mk_head = weights_->find(last_p + "markov_head.head.weight");
    ws.conf_proj = weights_->find(last_p + "confidence_head.proj.weight");
    if (ws.mk_head && static_cast<int>(ws.mk_head->shape[0]) != ws.local_v) return false;

    dspark_batch_init_inputs(reqs, ws);
    for (int m = 0; m < cfg_.num_nextn_predict_layers; ++m) {
        dspark_batch_run_stage(m, reqs, ws);
    }

    scratch_.restore(ws.loop_mark);
    kernels::launch_hc_pre(ws.h_d, ws.pre_d, ws.x_col, ws.M_d, ws.D, ws.hc, stream_);
    detail::launch_rmsnorm_tensor(ws.x_col, weights_->get(last_p + "norm.weight"),
                                  ws.x_norm, ws.M_d, ws.D, cfg_.rms_norm_eps, stream_);
    int max_b = 0;
    for (int si = 0; si < ws.C; ++si) max_b = std::max(max_b, std::min(ws.B, reqs[si].max_draft));
    if (max_b <= 0) {
        out_drafts.assign(ws.C, {});
        out_confs.assign(ws.C, {});
        return true;
    }
    const int head_rows = ws.C * max_b;
    auto* x_norm_t = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(head_rows) * ws.D);
    kernels::launch_transpose_bf16_rows(ws.x_norm, x_norm_t, ws.C, ws.B, max_b, ws.D, stream_);
    if (logits_local_.bytes() < static_cast<size_t>(head_rows) * ws.local_v * sizeof(float)) {
        invalidate_decode_graphs();
        logits_local_.allocate(static_cast<size_t>(head_rows) * ws.local_v * sizeof(float));
    }
    kernels::launch_linear_f32_out(x_norm_t, head_w, logits_local_.as<float>(), head_rows, ws.local_v, ws.D, false, stream_);

    dspark_batch_autoreg_steps(reqs, ws, out_drafts, out_confs);
    return true;
}

namespace {

constexpr int kDSparkStochMaxK = 32;

struct DraftTopKMsg {
    kernels::TopKPair pairs[kDSparkStochMaxK];
    float clogit;
    float b_ms;
    float s_ms;
    uint32_t pad;
    uint64_t step_seed;
};

void gather_merge_dspark_topk(Communicator& comm,
                              const kernels::TopKPair* local_pairs,
                              int draft_k,
                              bool rank_active,
                              bool has_conf,
                              bool sync_meta,
                              float& clogit,
                              float& step_ms,
                              float& dt_moe,
                              uint64_t& step_rng,
                              kernels::TopKPair* merged) {
    const int ws = comm.world_size();
    if (ws <= 1) {
        std::memcpy(merged, local_pairs, static_cast<size_t>(draft_k) * sizeof(kernels::TopKPair));
        return;
    }
    DraftTopKMsg my_msg{};
    for (int j = 0; j < draft_k; ++j) {
        my_msg.pairs[j] = rank_active ? local_pairs[j] : kernels::TopKPair{-INFINITY, -1};
    }
    my_msg.clogit = clogit;
    my_msg.b_ms = step_ms;
    my_msg.s_ms = dt_moe;
    my_msg.step_seed = step_rng;

    DraftTopKMsg all_stack[16];
    std::vector<DraftTopKMsg> all_vec;
    DraftTopKMsg* all_ptr = (ws <= 16) ? all_stack : (all_vec.resize(static_cast<size_t>(ws)), all_vec.data());
    comm.all_gather_bytes_host(&my_msg, all_ptr, sizeof(DraftTopKMsg));
    if (sync_meta) {
        step_ms = all_ptr[0].b_ms;
        dt_moe = all_ptr[0].s_ms;
        step_rng = all_ptr[0].step_seed;
    }
    if (has_conf) clogit = all_ptr[0].clogit;

    int cursors[16]{};
    std::vector<int> cur_vec;
    int* cur_ptr = (ws <= 16) ? cursors : (cur_vec.assign(static_cast<size_t>(ws), 0), cur_vec.data());
    for (int j = 0; j < draft_k; ++j) {
        int best_w = -1;
        kernels::TopKPair best{-INFINITY, -1};
        for (int w = 0; w < ws; ++w) {
            const int c = cur_ptr[w];
            if (c >= draft_k) continue;
            const auto& cand = all_ptr[w].pairs[c];
            if (cand.idx < 0) continue;
            if (best_w < 0 || cand.val > best.val || (cand.val == best.val && cand.idx < best.idx)) {
                best = cand;
                best_w = w;
            }
        }
        merged[j] = best;
        if (best_w >= 0) ++cur_ptr[best_w];
    }
}

}  // namespace

// Wave 10: Temperature-matched stochastic DSpark autoregressive drafting with global Top-K (<= 32)
// and lockstep multi-rank seed sync, emitting exact SparseTokenDist for lossless Leviathan verification.
std::vector<int32_t> DeepSeekV41Model::dspark_sample_markov_stochastic_gpu(
    int32_t last_tok,
    float conf_threshold,
    std::vector<float>* out_conf,
    const DSparkDraftWorkspace& ws,
    const GenerationParams& sample_params,
    uint64_t& draft_rng,
    std::vector<SparseTokenDist>& out_draft_dists) {
    out_draft_dists.clear();
    if (ws.B <= 0 || ws.local_v <= 0) return {};

    const int draft_k = std::min({cfg_.vocab_size, std::max(1, sample_params.top_k), kDSparkStochMaxK});
    const std::string last_p = "mtp." + std::to_string(cfg_.num_nextn_predict_layers - 1) + ".";
    const auto* mk_emb = weights_->find(last_p + "markov_head.embed.weight");
    const auto* mk_head = weights_->find(last_p + "markov_head.head.weight");
    const auto* conf_proj = weights_->find(last_p + "confidence_head.proj.weight");
    const int mr = cfg_.dspark_markov_rank;
    auto* mk_e_dev = (dspark_mk_e_.bytes() >= static_cast<size_t>(std::max(1, mr)) * sizeof(__nv_bfloat16))
                         ? dspark_mk_e_.as<__nv_bfloat16>()
                         : scratch_.alloc<__nv_bfloat16>(std::max(1, mr));

    if (topk_pairs_dev_.requested_bytes() < static_cast<size_t>(draft_k) * sizeof(kernels::TopKPair)) {
        topk_pairs_dev_.allocate(static_cast<size_t>(draft_k) * sizeof(kernels::TopKPair));
    }
    const int num_chunks = (ws.local_v + 4095) / 4096;
    kernels::TopKPair* s1_scratch = (num_chunks > 1)
        ? scratch_.alloc<kernels::TopKPair>(static_cast<size_t>(draft_k) * static_cast<size_t>(num_chunks))
        : nullptr;

    const bool use_opt_stop = (conf_threshold < 0.0f) || RuntimeConfig::optimal_stop_fast();
    float step_ms = 25.0f, dt_moe = 3.5f;
    get_dspark_optimal_stop_params(step_ms, dt_moe);
    step_ms += 8.0f;
    float p_cum = 1.0f, exp_toks = 1.0f;
    uint64_t step_rng = draft_rng ? draft_rng : 0xD1B54A32D192ED03ULL;
    const bool use_repl_mk = (dspark_mk_emb_full_.bytes() >= static_cast<size_t>(cfg_.vocab_size) * std::max(1, mr) * sizeof(__nv_bfloat16));
    const bool rank_active = (ws.local_v < cfg_.vocab_size || comm_->rank() == 0);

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
        kernels::launch_topk_f32(row_local, topk_pairs_dev_.as<kernels::TopKPair>(),
                                 s1_scratch, 1, ws.local_v, ws.hs, draft_k, stream_);
        if (has_conf && (comm_->rank() == 0 || comm_->world_size() == 1)) {
            kernels::launch_dspark_conf_scalar_f32(
                ws.x_col + static_cast<size_t>(i) * ws.D, mk_e_dev, ws.D, mr, conf_proj, dspark_step_dev_, stream_);
        }
        const uint64_t target_seq = ++topk_doorbell_seq_;
        kernels::launch_stage_and_signal_sys(
            topk_pairs_dev_.data(), topk_doorbell_pairs_dev_, static_cast<size_t>(draft_k) * sizeof(kernels::TopKPair),
            nullptr, nullptr, 0, topk_doorbell_seq_dev_, target_seq, stream_);
        detail::wait_c2c_doorbell_u64(topk_doorbell_seq_host_, target_seq, stream_);

        kernels::TopKPair merged[kDSparkStochMaxK];
        float clogit = has_conf ? dspark_step_host_->clogit : 0.0f;
        gather_merge_dspark_topk(*comm_, topk_doorbell_pairs_host_, draft_k, rank_active, has_conf,
                                 i == 0, clogit, step_ms, dt_moe, step_rng, merged);

        const SparseTokenDist q_dist = build_sparse_dist_from_sorted_pairs(
            merged, draft_k, sample_params.temperature, sample_params.top_p, draft_k);
        const int32_t tok = sample_sparse_dist(q_dist, step_rng, cfg_.eos_token_id);
        const float conf_prob = has_conf ? (1.0f / (1.0f + std::exp(-clogit))) : 1.0f;
        if (out_conf) out_conf->push_back(conf_prob);
        if (use_opt_stop) {
            p_cum *= conf_prob;
            const float dt_i = dt_moe * std::max(0.50f, 1.0f - 0.12f * static_cast<float>(i));
            if (i == 0) {
                if (conf_prob < 0.12f) break;
            } else if (p_cum < (dt_i * exp_toks / step_ms)) {
                break;
            }
            exp_toks += p_cum;
            step_ms += dt_i;
        } else if (conf_prob < conf_threshold) {
            break;
        }
        drafted.push_back(tok);
        out_draft_dists.push_back(q_dist);
        prev_id = tok;
        if (tok == cfg_.eos_token_id) break;
    }
    draft_rng = step_rng;
    return drafted;
}

}  // namespace spark
