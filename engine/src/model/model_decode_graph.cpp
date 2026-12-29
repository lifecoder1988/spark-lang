#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace spark {

namespace {

struct C2cGraphEntry {
    cudaGraphExec_t gexec = nullptr;
    uint64_t c2c_plan_id = 0;
    uint8_t warmed = 0;
};

struct SuperGraphKey {
    int l_start = 0;
    int l_end = 0;
    int seqlen = 0;
    int comp_topk = 0;
    int comp_mode = 0;
    int active_src = -1;
    uint8_t capture_main = 0;
    const void* kv0_ptr = nullptr;
    const void* comp_fp4_ptr = nullptr;
    const void* comp_sc_ptr = nullptr;
    const void* h_ptr = nullptr;
    const void* mh_ptr = nullptr;
    const void* topk_ptr = nullptr;
    const void* pos_ptr = nullptr;

    bool operator==(const SuperGraphKey& o) const noexcept {
        return l_start == o.l_start && l_end == o.l_end && seqlen == o.seqlen &&
               comp_topk == o.comp_topk && comp_mode == o.comp_mode &&
               active_src == o.active_src && capture_main == o.capture_main &&
               kv0_ptr == o.kv0_ptr && comp_fp4_ptr == o.comp_fp4_ptr &&
               comp_sc_ptr == o.comp_sc_ptr && h_ptr == o.h_ptr &&
               mh_ptr == o.mh_ptr && topk_ptr == o.topk_ptr && pos_ptr == o.pos_ptr;
    }
};

struct SuperGraphKeyHash {
    size_t operator()(const SuperGraphKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.l_start) * 1315423911ULL;
        h ^= static_cast<size_t>(k.l_end) * 2654435761ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.seqlen) * 97ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.comp_topk) * 193ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.comp_mode) * 389ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.active_src + 2) * 769ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.capture_main) * 1543ULL + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.kv0_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.comp_fp4_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.comp_sc_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.h_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.mh_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.topk_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.pos_ptr) + (h << 6) + (h >> 2);
        return h;
    }
};

struct C2cCaptureGuard {
    Communicator& comm;
    uint64_t plan_id = 0;
    bool committed = false;
    ~C2cCaptureGuard() {
        if (!committed && plan_id != 0) {
            comm.destroy_c2c_graph_plan(plan_id);
        }
    }
};

template <typename BodyFn>
void run_or_capture_c2c_graph(C2cGraphEntry& entry,
                              Communicator& comm,
                              cudaStream_t stream,
                              BodyFn&& body) {
    if (entry.gexec != nullptr) {
        if (entry.c2c_plan_id != 0) comm.prepare_c2c_graph_replay(entry.c2c_plan_id, stream);
        SPARK_CUDA_CHECK(cudaGraphLaunch(entry.gexec, stream));
        return;
    }
    if (!entry.warmed) {
        entry.warmed = 1;
        body();
        return;
    }
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    const uint64_t plan_id = (comm.world_size() > 1 && comm.has_c2c_graph_capture())
                                 ? comm.begin_c2c_graph_capture(stream)
                                 : 0;
    C2cCaptureGuard c2c_guard{comm, plan_id, false};
    cudaGraph_t graph = nullptr;
    SPARK_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    bool captured = false;
    detail::CaptureAbortGuard cap_guard{stream, captured};
    body();
    SPARK_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    captured = true;
    if (plan_id != 0) (void)comm.end_c2c_graph_capture(plan_id);
    SPARK_CUDA_CHECK(cudaGraphInstantiate(&entry.gexec, graph, 0));
    SPARK_CUDA_CHECK(cudaGraphDestroy(graph));
    entry.c2c_plan_id = plan_id;
    c2c_guard.committed = true;
    if (entry.c2c_plan_id != 0) comm.prepare_c2c_graph_replay(entry.c2c_plan_id, stream);
    SPARK_CUDA_CHECK(cudaGraphLaunch(entry.gexec, stream));
}

int bucket_comp_topk(int comp_len, int index_topk) noexcept {
    if (comp_len <= 0) return 0;
    if (comp_len >= index_topk) return index_topk;
    if (comp_len <= 64) return std::min(64, index_topk);
    if (comp_len <= 256) return std::min(256, index_topk);
    if (comp_len <= 512) return std::min(512, index_topk);
    if (comp_len <= 1024) return std::min(1024, index_topk);
    return index_topk;
}

}  // namespace

struct DeepSeekV41Model::SuperGraphCache {
    static constexpr size_t kMaxSpanEntries = 512;
    std::unordered_map<SuperGraphKey, C2cGraphEntry, SuperGraphKeyHash> spans;
    C2cGraphEntry dspark_whole;
    const void* dspark_kv0_ptr = nullptr;
    const void* dspark_logits_ptr = nullptr;

    void release_spans(Communicator* comm) noexcept {
        for (auto& kv : spans) {
            if (kv.second.gexec) { cudaGraphExecDestroy(kv.second.gexec); kv.second.gexec = nullptr; }
            if (comm && kv.second.c2c_plan_id != 0) comm->destroy_c2c_graph_plan(kv.second.c2c_plan_id);
            kv.second.c2c_plan_id = 0;
        }
        spans.clear();
    }

    void release_all(Communicator* comm) noexcept {
        release_spans(comm);
        if (dspark_whole.gexec) { cudaGraphExecDestroy(dspark_whole.gexec); dspark_whole.gexec = nullptr; }
        if (comm && dspark_whole.c2c_plan_id != 0) comm->destroy_c2c_graph_plan(dspark_whole.c2c_plan_id);
        dspark_whole.c2c_plan_id = 0;
        dspark_whole.warmed = 0;
        dspark_kv0_ptr = nullptr;
        dspark_logits_ptr = nullptr;
    }
};

void DeepSeekV41Model::SuperGraphCacheDeleter::operator()(SuperGraphCache* p) const noexcept {
    delete p;
}

void DeepSeekV41Model::init_super_graphs_and_replicated_mk_emb() {
    if (!super_graphs_) {
        super_graphs_.reset(new SuperGraphCache());
    }
    if (topk_doorbell_pairs_host_) { cudaFreeHost(topk_doorbell_pairs_host_); topk_doorbell_pairs_host_ = nullptr; topk_doorbell_pairs_dev_ = nullptr; }
    if (topk_doorbell_seq_host_) { cudaFreeHost(topk_doorbell_seq_host_); topk_doorbell_seq_host_ = nullptr; topk_doorbell_seq_dev_ = nullptr; }
    const size_t max_topk_elems = static_cast<size_t>(kMaxGraphM) * static_cast<size_t>(kMaxGpuSampleTopK);
    SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&topk_doorbell_pairs_host_),
                                   max_topk_elems * sizeof(kernels::TopKPair), cudaHostAllocMapped));
    SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&topk_doorbell_pairs_dev_),
                                              topk_doorbell_pairs_host_, 0));
    SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&topk_doorbell_seq_host_),
                                   64, cudaHostAllocMapped));
    std::memset(topk_doorbell_seq_host_, 0, 64);
    SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&topk_doorbell_seq_dev_),
                                              topk_doorbell_seq_host_, 0));
    topk_doorbell_seq_ = 0;

    // Auto-replicate tiny sharded Markov head embedding (~31.5 MiB) once at startup to eliminate 5 RDMA calls/draft step.
    if (has_dspark_ && comm_->world_size() > 1 && cfg_.num_nextn_predict_layers > 0 && cfg_.dspark_markov_rank > 0) {
        const std::string last_p = "mtp." + std::to_string(cfg_.num_nextn_predict_layers - 1) + ".";
        const auto* mk_emb = weights_->find(last_p + "markov_head.embed.weight");
        if (mk_emb && mk_emb->dtype == TensorDType::BF16 &&
            static_cast<int>(mk_emb->shape[0]) < cfg_.vocab_size &&
            static_cast<int>(mk_emb->shape[1]) == cfg_.dspark_markov_rank) {
            int v_start = 0, v_count = 0;
            ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), v_start, v_count);
            if (static_cast<int>(mk_emb->shape[0]) == v_count) {
                const size_t mr = static_cast<size_t>(cfg_.dspark_markov_rank);
                const size_t total_elems = static_cast<size_t>(cfg_.vocab_size) * mr;
                dspark_mk_emb_full_.allocate(total_elems * sizeof(__nv_bfloat16));
                dspark_mk_emb_full_.zero(stream_);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    dspark_mk_emb_full_.as<__nv_bfloat16>() + static_cast<size_t>(v_start) * mr,
                    mk_emb->data, static_cast<size_t>(v_count) * mr * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream_));
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(dspark_mk_emb_full_.data()), total_elems, stream_);
            }
        }
    }
}

void DeepSeekV41Model::invalidate_super_graphs() {
    if (super_graphs_) super_graphs_->release_all(comm_.get());
}

void DeepSeekV41Model::destroy_super_graphs() {
    if (super_graphs_) {
        super_graphs_->release_all(comm_.get());
        super_graphs_.reset();
    }
    if (topk_doorbell_pairs_host_) { cudaFreeHost(topk_doorbell_pairs_host_); topk_doorbell_pairs_host_ = nullptr; topk_doorbell_pairs_dev_ = nullptr; }
    if (topk_doorbell_seq_host_) { cudaFreeHost(topk_doorbell_seq_host_); topk_doorbell_seq_host_ = nullptr; topk_doorbell_seq_dev_ = nullptr; }
    dspark_mk_emb_full_.release();
}

void DeepSeekV41Model::update_dspark_timing_ema(int verify_m, double elapsed_ms) noexcept {
    if (comm_->rank() != 0 || !(elapsed_ms > 0.1 && elapsed_ms < 2000.0)) return;
    const float ms = static_cast<float>(elapsed_ms);
    if (verify_m <= 1) {
        if (!dspark_ema_has_base_ || ms < 80.0f) {
            dspark_ema_base_ms_ = dspark_ema_has_base_ ? (0.85f * dspark_ema_base_ms_ + 0.15f * ms) : ms;
            dspark_ema_has_base_ = true;
        }
    } else if (verify_m >= 2 && verify_m <= 6) {
        const bool is_tp_moe = (!layer_moe_part_.empty() && layer_moe_part_[0].is_tp);
        const float base_ref = dspark_ema_has_base_ ? dspark_ema_base_ms_ : (is_tp_moe ? 25.0f : 30.0f);
        const float max_slope = is_tp_moe ? 4.5f : 7.0f;
        const float slope = std::clamp((ms - base_ref) / static_cast<float>(verify_m - 1), 1.5f, max_slope);
        dspark_ema_slope_ms_ = dspark_ema_has_slope_ ? (0.85f * dspark_ema_slope_ms_ + 0.15f * slope) : slope;
        dspark_ema_has_slope_ = true;
    }
}

void DeepSeekV41Model::get_dspark_optimal_stop_params(float& out_base_ms, float& out_slope_ms) const noexcept {
    const bool is_tp_moe = (!layer_moe_part_.empty() && layer_moe_part_[0].is_tp);
    out_base_ms = dspark_ema_has_base_ ? std::clamp(dspark_ema_base_ms_, 10.0f, 120.0f)
                                       : (is_tp_moe ? 25.0f : 30.0f);
    out_slope_ms = dspark_ema_has_slope_ ? std::clamp(dspark_ema_slope_ms_, 1.5f, is_tp_moe ? 4.5f : 7.0f)
                                         : (is_tp_moe ? 3.5f : 5.5f);
}

void DeepSeekV41Model::emit_super_graph_layer(int l, int l_start, int l_end, int seqlen, int win, int win_cap,
                                              int comp_topk, int comp_cap, int comp_mode,
                                              const uint8_t* comp_fp4_ptr, const uint8_t* comp_sc_ptr,
                                              bool capture_main, int n_targets) {
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    auto* h_stream = h_buf_.as<__nv_bfloat16>();
    auto* pre_mix = pre_mix_buf_.as<float>();
    const int32_t* pos_dev = pos_dev_.as<int32_t>();
    int32_t* topk_base = shared_topk_idxs_dev_.as<int32_t>();
    auto layer_has_seg = [&](int id) {
        if (id < 0 || id >= cfg_.num_hidden_layers || layer_expert_descs_[id].bytes() == 0) return false;
        const auto* sw = weights_->find("layers." + std::to_string(id) + ".ffn.shared_experts.w1.weight");
        return sw != nullptr && (comm_->world_size() == 1 || static_cast<int>(sw->shape[0]) < cfg_.moe_intermediate_size);
    };
    auto is_dspark_target = [&](int id) {
        for (int tid : cfg_.dspark_target_layer_ids) if (tid == id) return true;
        return false;
    };

    if (capture_main) {
        for (int ti = 0; ti < n_targets; ++ti) {
            if (cfg_.dspark_target_layer_ids[ti] == l) {
                kernels::launch_hc_mean_capture(
                    h_stream, main_hidden_dev_.as<__nv_bfloat16>(), seqlen, D, hc, n_targets, ti, stream_);
            }
        }
    }
    const bool fold_prev = (comm_->world_size() > 1)
                               ? (l > 0 && cfg_.engram_index_for_layer(l) < 0 && !is_dspark_target(l) && layer_has_seg(l - 1))
                               : (l > l_start && !is_dspark_target(l));
    const bool defer_post = (comm_->world_size() > 1)
                                ? (l + 1 < cfg_.num_hidden_layers && cfg_.engram_index_for_layer(l + 1) < 0 &&
                                   !is_dspark_target(l + 1) && layer_has_seg(l + 1))
                                : (l < l_end && !is_dspark_target(l + 1));

    launch_seg_attn_pre_body(l, seqlen, fold_prev, h_stream, pre_mix);
    const int ratio = cfg_.compress_ratio(l);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    kernels::launch_write_sw_kv_ring(seg_kv_norm_.as<__nv_bfloat16>(), kv_caches_[l].window_kv.as<__nv_bfloat16>(),
                                     pos_dev, seqlen, win_cap, cfg_.head_dim, stream_);
    const int l_comp_topk = (ratio > 0 && comp_fp4_ptr) ? comp_topk : 0;
    const int l_comp_cap = (l_comp_topk > 0) ? comp_cap : 0;
    kernels::launch_csa2_gpu_topk_merge_posdev(
        pos_dev, topk_base, seqlen, win, win_cap, win, l_comp_cap, l_comp_topk,
        ratio, (l_comp_topk > 0) ? comp_mode : 2, stream_);

    const std::string ap = "layers." + std::to_string(l) + ".attn.";
    const auto* sink_t = weights_->find(ap + "attn_sink");
    kernels::launch_csa2_sparse_attn(
        seg_q_.as<__nv_bfloat16>(), kv_caches_[l].window_kv.as<__nv_bfloat16>(),
        l_comp_topk > 0 ? comp_fp4_ptr : nullptr, l_comp_topk > 0 ? comp_sc_ptr : nullptr,
        sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
        topk_base, seg_attn_o_.as<__nv_bfloat16>(), seqlen, n_local_heads_, cfg_.head_dim,
        win_cap, l_comp_cap, win + l_comp_topk, 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);

    if (tp_attn_) {
        const int group_in_dim = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
        auto* wo_mid = seg_wo_mid_.as<__nv_bfloat16>();
        kernels::launch_rope_inv_fp8_inplace(seg_attn_o_.as<__nv_bfloat16>(), cos_tbl, sin_tbl, pos_dev,
                                             seqlen, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                             true, stream_, rope_len_);
        kernels::launch_grouped_wo_a_tensor(seg_attn_o_.as<__nv_bfloat16>(), weights_->get(ap + "wo_a.weight"),
                                            wo_mid, seqlen, n_local_groups_, cfg_.o_lora_rank, group_in_dim, stream_);
        const auto& wo_b = weights_->get(ap + "wo_b.weight");
        if (use_bf16_rdma_) {
            kernels::launch_linear(wo_mid, wo_b, decode_sub_out_.as<__nv_bfloat16>(),
                                   seqlen, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(decode_sub_out_.data()),
                                       static_cast<size_t>(seqlen) * D, stream_);
        } else {
            kernels::launch_linear_f32_out(wo_mid, wo_b, decode_y_acc_f32_.as<float>(),
                                           seqlen, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
            comm_->all_reduce_sum_f32(decode_y_acc_f32_.as<float>(), static_cast<size_t>(seqlen) * D, stream_);
        }
    }

    bool overlap_sh = false, overlap_sh_w2 = false;
    launch_seg_ffn_pre_and_gate(l, seqlen, h_stream, overlap_sh, overlap_sh_w2);
    launch_seg_ffn_routed_and_shared_tail(l, seqlen, overlap_sh, overlap_sh_w2);
    if (use_bf16_rdma_) {
        if (comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(decode_sub_out_.data()),
                                       static_cast<size_t>(seqlen) * D, stream_);
        }
        if (!defer_post) {
            kernels::launch_hc_post_bf16_update(
                decode_sub_out_.as<__nv_bfloat16>(), decode_h_next_.as<__nv_bfloat16>(),
                decode_ffn_post_.as<float>(), decode_ffn_comb_.as<float>(),
                h_stream, pre_mix, decode_ffn_pre_.as<float>(), seqlen, D, hc, stream_);
        }
    } else {
        if (comm_->world_size() > 1) {
            comm_->all_reduce_sum_f32(decode_y_acc_f32_.as<float>(), static_cast<size_t>(seqlen) * D, stream_);
        }
        if (!defer_post) {
            kernels::launch_hc_post_f32_update(
                decode_y_acc_f32_.as<float>(), decode_h_next_.as<__nv_bfloat16>(),
                decode_ffn_post_.as<float>(), decode_ffn_comb_.as<float>(),
                h_stream, pre_mix, decode_ffn_pre_.as<float>(), seqlen, D, hc, stream_);
        }
    }
}

int DeepSeekV41Model::try_run_decode_super_graph_span(int l_start,
                                                      int seqlen,
                                                      int start_pos,
                                                      bool capture_main,
                                                      int n_targets) {
    if (!super_graphs_ || !use_decode_graph_ || profile_enabled_ || is_tree_spec_active()) return 0;
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    if (seqlen < 1 || seqlen > std::min(8, std::max(1, win_cap - win + 1)) || start_pos <= 0) return 0;
    if (comm_->world_size() > 1 && !comm_->has_c2c_graph_capture()) return 0;

    auto layer_has_seg = [&](int l) {
        if (l < 0 || l >= cfg_.num_hidden_layers || layer_expert_descs_[l].bytes() == 0) return false;
        const auto* sw = weights_->find("layers." + std::to_string(l) + ".ffn.shared_experts.w1.weight");
        return sw != nullptr && (comm_->world_size() == 1 || static_cast<int>(sw->shape[0]) < cfg_.moe_intermediate_size);
    };

    const int src_l = active_kv_source_layer_;
    const int comp_len = (src_l >= 0) ? kv_caches_[src_l].comp_len : 0;
    const size_t fp4_rb = static_cast<size_t>(cfg_.head_dim / 2);
    const int comp_cap = (src_l >= 0 && fp4_rb > 0)
                             ? static_cast<int>(kv_caches_[src_l].comp_kv_fp4.requested_bytes() / fp4_rb)
                             : 0;
    int comp_mode = 2;
    int comp_topk = 0;
    const uint8_t* comp_fp4_ptr = nullptr;
    const uint8_t* comp_sc_ptr = nullptr;
    if (src_l >= 0 && comp_len > 0) {
        comp_fp4_ptr = kv_caches_[src_l].comp_kv_fp4.as<uint8_t>();
        comp_sc_ptr = kv_caches_[src_l].comp_kv_scale.as<uint8_t>();
        if (comp_len > cfg_.index_topk) {
            if (shared_topk_seqlen_ != seqlen || shared_topk_sw_k_ != win ||
                shared_topk_comp_k_ != cfg_.index_topk || shared_topk_sw_len_ != win_cap) {
                return 0;
            }
            comp_mode = 1;
            comp_topk = cfg_.index_topk;
        } else {
            comp_mode = 2;
            comp_topk = bucket_comp_topk(comp_len, cfg_.index_topk);
        }
    }

    int l_end = l_start - 1;
    for (int l = l_start; l < cfg_.num_hidden_layers; ++l) {
        if (!layer_has_seg(l) || cfg_.engram_index_for_layer(l) >= 0 || cfg_.is_kv_source(l)) break;
        const int r = cfg_.compress_ratio(l);
        if (r > 0) {
            if (cfg_.is_index_source(l) && comp_len > cfg_.index_topk) break;
            if (src_l >= 0 && comp_len > 0 && comp_mode == 2 && comp_len != (start_pos + seqlen) / r) break;
        }
        l_end = l;
    }
    const int span_len = l_end - l_start + 1;
    if (span_len <= 0 || (comm_->world_size() == 1 && span_len < 2)) return 0;

    const size_t need_topk_b = static_cast<size_t>(seqlen) * std::max(1, win + comp_topk) * sizeof(int32_t);
    if (shared_topk_idxs_dev_.bytes() < need_topk_b) {
        invalidate_decode_graphs();
        shared_topk_idxs_dev_.allocate(need_topk_b);
    }

    SuperGraphKey key{
        l_start, l_end, seqlen, comp_topk, comp_mode, src_l,
        static_cast<uint8_t>(capture_main ? 1 : 0),
        kv_caches_[0].window_kv.data(), comp_fp4_ptr, comp_sc_ptr, h_buf_.data(),
        capture_main ? main_hidden_dev_.data() : nullptr, shared_topk_idxs_dev_.data(), pos_dev_.data()
    };
    if (super_graphs_->spans.size() >= SuperGraphCache::kMaxSpanEntries &&
        super_graphs_->spans.find(key) == super_graphs_->spans.end()) {
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        super_graphs_->release_spans(comm_.get());
    }
    auto& entry = super_graphs_->spans[key];

    run_or_capture_c2c_graph(entry, *comm_, stream_, [&]() {
        for (int l = l_start; l <= l_end; ++l) {
            emit_super_graph_layer(l, l_start, l_end, seqlen, win, win_cap, comp_topk, comp_cap,
                                   comp_mode, comp_fp4_ptr, comp_sc_ptr, capture_main, n_targets);
        }
    });

    if (comp_mode == 2 && comp_topk > 0) {
        shared_topk_seqlen_ = seqlen;
        shared_topk_sw_k_ = win;
        shared_topk_comp_k_ = comp_topk;
        shared_topk_sw_len_ = win_cap;
    }
    return span_len;
}

bool DeepSeekV41Model::run_or_capture_dspark_whole_graph(const void* kv0_ptr,
                                                         const void* logits_ptr,
                                                         const std::function<void()>& body) {
    if (!super_graphs_ || (comm_->world_size() > 1 && !comm_->has_c2c_graph_capture())) return false;
    if (super_graphs_->dspark_kv0_ptr != kv0_ptr || super_graphs_->dspark_logits_ptr != logits_ptr) {
        if (super_graphs_->dspark_whole.gexec) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraphExecDestroy(super_graphs_->dspark_whole.gexec);
            super_graphs_->dspark_whole.gexec = nullptr;
        }
        if (super_graphs_->dspark_whole.c2c_plan_id != 0) {
            comm_->destroy_c2c_graph_plan(super_graphs_->dspark_whole.c2c_plan_id);
            super_graphs_->dspark_whole.c2c_plan_id = 0;
        }
        super_graphs_->dspark_whole.warmed = 0;
        super_graphs_->dspark_kv0_ptr = kv0_ptr;
        super_graphs_->dspark_logits_ptr = logits_ptr;
    }
    run_or_capture_c2c_graph(super_graphs_->dspark_whole, *comm_, stream_, body);
    return true;
}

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

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& kc = kv_caches_[l];
        auto& dst = snap.layers[l];
        dst.window_rows = win_rows;
        dst.window_kv_bytes.resize(static_cast<size_t>(win_rows) * row_bytes);
        if (win_rows > 0) {
            const int h_start = (prefix_len - win_rows) % win_cap;
            const int first_chunk = std::min(win_rows, win_cap - h_start);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                dst.window_kv_bytes.data(),
                kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                static_cast<size_t>(first_chunk) * row_bytes, cudaMemcpyDeviceToHost, stream_));
            const int rem = win_rows - first_chunk;
            if (rem > 0) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    dst.window_kv_bytes.data() + static_cast<size_t>(first_chunk) * row_bytes,
                    kc.window_kv.data(), static_cast<size_t>(rem) * row_bytes, cudaMemcpyDeviceToHost, stream_));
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
                SPARK_CUDA_CHECK(cudaMemcpyAsync(blk->comp_kv_fp4.data(), kc.comp_kv_fp4.as<uint8_t>() + r0 * fp4_rb,
                                                 blk->comp_kv_fp4.size(), cudaMemcpyDeviceToHost, stream_));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(blk->comp_kv_scale.data(), kc.comp_kv_scale.as<uint8_t>() + r0 * sc_rb,
                                                 blk->comp_kv_scale.size(), cudaMemcpyDeviceToHost, stream_));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(blk->index_k.data(), kc.index_k.as<uint8_t>() + r0 * idx_rb,
                                                 blk->index_k.size(), cudaMemcpyDeviceToHost, stream_));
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
                SPARK_CUDA_CHECK(cudaMemcpyAsync(snap.mtp_window_kv_bytes[m].data(), mtp_window_kv_[m].data(),
                                                 snap.mtp_window_kv_bytes[m].size(), cudaMemcpyDeviceToHost, stream_));
            }
        }
    }
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (last_main_hidden) snap.last_main_hidden_bf16 = *last_main_hidden;
    return snap;
}

void DeepSeekV41Model::restore_kv_snapshot(const RadixKVSnapshot& snap,
                                           const std::vector<int32_t>& prefix_tokens) {
    token_history_.assign(prefix_tokens.begin(), prefix_tokens.begin() + snap.prefix_len);
    image_mask_history_.clear();
    active_kv_source_layer_ = snap.active_kv_source_layer;
    shared_topk_seqlen_ = 0;
    shared_topk_sw_k_ = 0;
    shared_topk_comp_k_ = 0;
    shared_topk_sw_len_ = 0;
    shared_cand_seqlen_ = 0;
    shared_candidates_width_ = 0;

    const int win_cap = window_ring_cap();
    const size_t row_bytes = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& kc = kv_caches_[l];
        const auto& src = snap.layers[l];
        if (!src.window_kv_bytes.empty() && src.window_rows > 0) {
            const int win_rows = src.window_rows;
            const int h_start = (snap.prefix_len - win_rows) % win_cap;
            const int first_chunk = std::min(win_rows, win_cap - h_start);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                src.window_kv_bytes.data(), static_cast<size_t>(first_chunk) * row_bytes,
                cudaMemcpyHostToDevice, stream_));
            const int rem = win_rows - first_chunk;
            if (rem > 0) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    kc.window_kv.data(), src.window_kv_bytes.data() + static_cast<size_t>(first_chunk) * row_bytes,
                    static_cast<size_t>(rem) * row_bytes, cudaMemcpyHostToDevice, stream_));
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
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_fp4.as<uint8_t>() + fp4_off, blk->comp_kv_fp4.data(),
                                                     blk->comp_kv_fp4.size(), cudaMemcpyHostToDevice, stream_));
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_scale.as<uint8_t>() + sc_off, blk->comp_kv_scale.data(),
                                                     blk->comp_kv_scale.size(), cudaMemcpyHostToDevice, stream_));
                    if (!blk->index_k.empty()) {
                        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.index_k.as<uint8_t>() + idx_off, blk->index_k.data(),
                                                         blk->index_k.size(), cudaMemcpyHostToDevice, stream_));
                    }
                    fp4_off += blk->comp_kv_fp4.size();
                    sc_off += blk->comp_kv_scale.size();
                    idx_off += blk->index_k.size();
                }
            } else {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_fp4.data(), src.comp_kv_fp4.data(),
                                                 src.comp_kv_fp4.size(), cudaMemcpyHostToDevice, stream_));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_scale.data(), src.comp_kv_scale.data(),
                                                 src.comp_kv_scale.size(), cudaMemcpyHostToDevice, stream_));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.index_k.data(), src.index_k.data(),
                                                 src.index_k.size(), cudaMemcpyHostToDevice, stream_));
            }
        }
    }
    if (has_dspark_ && snap.has_mtp_kv && snap.mtp_window_kv_bytes.size() == mtp_window_kv_.size()) {
        for (size_t m = 0; m < mtp_window_kv_.size(); ++m) {
            if (!snap.mtp_window_kv_bytes[m].empty()) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(mtp_window_kv_[m].data(), snap.mtp_window_kv_bytes[m].data(),
                                                 snap.mtp_window_kv_bytes[m].size(), cudaMemcpyHostToDevice, stream_));
            }
        }
    } else if (has_dspark_) {
        for (auto& mkv : mtp_window_kv_) mkv.zero(stream_);
    }
}

}  // namespace spark
