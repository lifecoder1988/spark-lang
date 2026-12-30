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
    int comp_stride = 0;
    uint8_t capture_main = 0;
    uint8_t cand_active = 0;
    size_t cand_row_bytes = 0;
    const void* kv0_ptr = nullptr;
    const void* comp_fp4_ptr = nullptr;
    const void* comp_sc_ptr = nullptr;
    const void* index_k_ptr = nullptr;
    const void* idx_sc_ptr = nullptr;
    const void* cand_mask_ptr = nullptr;
    const void* h_ptr = nullptr;
    const void* mh_ptr = nullptr;
    const void* topk_ptr = nullptr;
    const void* pos_ptr = nullptr;

    bool operator==(const SuperGraphKey& o) const noexcept {
        return l_start == o.l_start && l_end == o.l_end && seqlen == o.seqlen &&
               comp_topk == o.comp_topk && comp_mode == o.comp_mode &&
               active_src == o.active_src && comp_stride == o.comp_stride &&
               capture_main == o.capture_main && cand_active == o.cand_active &&
               cand_row_bytes == o.cand_row_bytes &&
               kv0_ptr == o.kv0_ptr && comp_fp4_ptr == o.comp_fp4_ptr &&
               comp_sc_ptr == o.comp_sc_ptr && index_k_ptr == o.index_k_ptr &&
               idx_sc_ptr == o.idx_sc_ptr && cand_mask_ptr == o.cand_mask_ptr &&
               h_ptr == o.h_ptr && mh_ptr == o.mh_ptr && topk_ptr == o.topk_ptr &&
               pos_ptr == o.pos_ptr;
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
        h ^= static_cast<size_t>(k.comp_stride) * 3079ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.capture_main | (k.cand_active << 1)) * 1543ULL + (h << 6) + (h >> 2);
        h ^= k.cand_row_bytes * 6151ULL + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.kv0_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.comp_fp4_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.comp_sc_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.index_k_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.idx_sc_ptr) + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.cand_mask_ptr) + (h << 6) + (h >> 2);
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
    if (dspark_batch_step_host_) { cudaFreeHost(dspark_batch_step_host_); dspark_batch_step_host_ = nullptr; dspark_batch_step_dev_ = nullptr; }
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
    SPARK_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dspark_batch_step_host_),
                                   sizeof(kernels::DSparkBatchStepOut), cudaHostAllocMapped));
    std::memset(dspark_batch_step_host_, 0, sizeof(kernels::DSparkBatchStepOut));
    SPARK_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dspark_batch_step_dev_),
                                              dspark_batch_step_host_, 0));
    dspark_batch_step_seq_ = 0;
    dspark_last_tok_dev_.allocate(sizeof(int32_t));
    super_comp_len_dev_.allocate(sizeof(int32_t));
    if (cfg_.index_n_heads > 0 && cfg_.index_head_dim > 0) {
        const size_t max_ih = static_cast<size_t>(8) * static_cast<size_t>(cfg_.index_n_heads);
        super_idx_q_.allocate(max_ih * static_cast<size_t>(cfg_.index_head_dim) * sizeof(__nv_bfloat16));
        super_idx_w_.allocate(max_ih * sizeof(__nv_bfloat16));
        super_idx_q80_.allocate(max_ih * static_cast<size_t>(kernels::kIndexMxf4RowBytes));
    }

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
    if (dspark_batch_step_host_) { cudaFreeHost(dspark_batch_step_host_); dspark_batch_step_host_ = nullptr; dspark_batch_step_dev_ = nullptr; }
    dspark_mk_emb_full_.release();
    dspark_last_tok_dev_.release();
    super_comp_len_dev_.release();
    super_idx_q_.release();
    super_idx_w_.release();
    super_idx_q80_.release();
    super_idx_sc_.release();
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

struct DeepSeekV41Model::SuperGraphSpanCfg {
    int l_start = 0;
    int l_end = 0;
    int seqlen = 0;
    int win = 0;
    int win_cap = 0;
    int comp_topk = 0;
    int comp_cap = 0;
    int comp_mode = 2;
    int comp_stride = 0;
    bool can_super_index = false;
    bool need_cand = false;
    size_t cand_row_bytes = 0;
    const uint8_t* comp_fp4_ptr = nullptr;
    const uint8_t* comp_sc_ptr = nullptr;
    const uint8_t* index_k_ptr = nullptr;
    bool capture_main = false;
    int n_targets = 0;
};

void DeepSeekV41Model::emit_super_graph_index_source(int l,
                                                     const SuperGraphSpanCfg& sc,
                                                     const float* cos_tbl,
                                                     const float* sin_tbl,
                                                     int ratio) {
    const std::string ap = "layers." + std::to_string(l) + ".attn.";
    const auto& idx_wqb = weights_->get(ap + "indexer.wq_b.weight");
    const auto& idx_wp = weights_->get(ap + "indexer.weights_proj.weight");
    const int n_idx_local_h = static_cast<int>(idx_wp.shape[0]);
    const int32_t* pos_dev = pos_dev_.as<int32_t>();
    const int32_t* comp_len_dev = super_comp_len_dev_.as<int32_t>();
    auto* idx_q = super_idx_q_.as<__nv_bfloat16>();
    auto* idx_w = super_idx_w_.as<__nv_bfloat16>();
    auto* idx_q80 = super_idx_q80_.as<uint8_t>();
    auto* idx_sc = super_idx_sc_.as<float>();
    detail::project_indexer_qw(cfg_, idx_wqb, idx_wp, decode_x_norm_.as<__nv_bfloat16>(),
                               seg_qr_norm_.as<__nv_bfloat16>(), cos_tbl, sin_tbl, pos_dev,
                               idx_q, idx_w, sc.seqlen, n_idx_local_h, rope_len_, stream_,
                               nullptr, nullptr, /*skip_fp4_inplace=*/true);
    kernels::launch_pack_mxfp4_index_128(idx_q, idx_q80, sc.seqlen * n_idx_local_h, stream_);

    const bool build_cand = (sc.need_cand && l == cfg_.candidate_source_layer_id);
    const bool reuse_cand = (!build_cand && sc.need_cand && cfg_.candidate_source_layer_id >= 0 &&
                             l > cfg_.candidate_source_layer_id);
    uint8_t* cm_ptr = (build_cand || reuse_cand) ? shared_cand_mask_dev_.as<uint8_t>() : nullptr;
    const uint8_t* skip_cm = reuse_cand ? cm_ptr : nullptr;
    const bool need_sc_ar = (tp_attn_ && n_idx_local_h < cfg_.index_n_heads);
    const float hw_scale = 1.0f / (std::sqrt(static_cast<float>(cfg_.index_head_dim)) *
                                   std::sqrt(static_cast<float>(cfg_.index_n_heads)));
    kernels::launch_csa2_indexer_scores_mxf4(
        idx_q80, sc.index_k_ptr, idx_w, idx_sc, sc.seqlen, sc.comp_stride,
        n_idx_local_h, hw_scale, stream_, -1, ratio,
        skip_cm, skip_cm ? cfg_.candidate_block_size : 0, skip_cm ? sc.cand_row_bytes : 0,
        need_sc_ar, comp_len_dev, sc.comp_stride);
    if (need_sc_ar) {
        const size_t total_elems = static_cast<size_t>(sc.seqlen) * static_cast<size_t>(sc.comp_stride);
        if (total_elems * sizeof(float) <= 256ULL * 1024ULL) {
            comm_->all_reduce_sum_f32(idx_sc, total_elems, stream_);
        } else {
            for (int s = 0; s < sc.seqlen; ++s) {
                comm_->all_reduce_sum_f32(idx_sc + static_cast<size_t>(s) * sc.comp_stride,
                                          static_cast<size_t>(sc.comp_stride), stream_);
            }
        }
    }
    if (build_cand) {
        kernels::launch_csa2_gpu_cand_blocks(
            idx_sc, cm_ptr, sc.seqlen, sc.comp_stride, 0, ratio,
            cfg_.candidate_block_size, cfg_.candidate_topk_blocks, stream_,
            pos_dev, comp_len_dev, sc.comp_stride, sc.cand_row_bytes);
    }
    kernels::launch_csa2_gpu_topk_merge(
        idx_sc, cm_ptr, shared_topk_idxs_dev_.as<int32_t>(), sc.seqlen, 0,
        sc.win, sc.win_cap, sc.win, sc.comp_stride, sc.comp_topk, ratio, 0, stream_,
        -1, 0, cfg_.candidate_block_size, pos_dev, comp_len_dev, sc.comp_stride, sc.cand_row_bytes);
}

void DeepSeekV41Model::emit_super_graph_layer(int l, const SuperGraphSpanCfg& sc) {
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

    if (sc.capture_main) {
        for (int ti = 0; ti < sc.n_targets; ++ti) {
            if (cfg_.dspark_target_layer_ids[ti] == l) {
                kernels::launch_hc_mean_capture(
                    h_stream, main_hidden_dev_.as<__nv_bfloat16>(), sc.seqlen, D, hc, sc.n_targets, ti, stream_);
            }
        }
    }
    const bool fold_prev = (comm_->world_size() > 1)
                               ? (l > 0 && cfg_.engram_index_for_layer(l) < 0 && !is_dspark_target(l) && layer_has_seg(l - 1))
                               : (l > sc.l_start && !is_dspark_target(l));
    const bool defer_post = (comm_->world_size() > 1)
                                ? (l + 1 < cfg_.num_hidden_layers && cfg_.engram_index_for_layer(l + 1) < 0 &&
                                   !is_dspark_target(l + 1) && layer_has_seg(l + 1))
                                : (l < sc.l_end && !is_dspark_target(l + 1));

    launch_seg_attn_pre_body(l, sc.seqlen, fold_prev, h_stream, pre_mix);
    const int ratio = cfg_.compress_ratio(l);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    kernels::launch_write_sw_kv_ring(seg_kv_norm_.as<__nv_bfloat16>(), kv_caches_[l].window_kv.as<__nv_bfloat16>(),
                                     pos_dev, sc.seqlen, sc.win_cap, cfg_.head_dim, stream_);
    const int l_comp_topk = (ratio > 0 && sc.comp_fp4_ptr) ? sc.comp_topk : 0;
    const int l_comp_cap = (l_comp_topk > 0) ? sc.comp_cap : 0;
    if (l_comp_topk > 0 && sc.can_super_index && cfg_.is_index_source(l)) {
        emit_super_graph_index_source(l, sc, cos_tbl, sin_tbl, ratio);
    } else {
        kernels::launch_csa2_gpu_topk_merge_posdev(
            pos_dev, topk_base, sc.seqlen, sc.win, sc.win_cap, sc.win, l_comp_cap, l_comp_topk,
            ratio, (l_comp_topk > 0) ? sc.comp_mode : 2, stream_);
    }

    const std::string ap = "layers." + std::to_string(l) + ".attn.";
    const auto* sink_t = weights_->find(ap + "attn_sink");
    kernels::launch_csa2_sparse_attn(
        seg_q_.as<__nv_bfloat16>(), kv_caches_[l].window_kv.as<__nv_bfloat16>(),
        l_comp_topk > 0 ? sc.comp_fp4_ptr : nullptr, l_comp_topk > 0 ? sc.comp_sc_ptr : nullptr,
        sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
        topk_base, seg_attn_o_.as<__nv_bfloat16>(), sc.seqlen, n_local_heads_, cfg_.head_dim,
        sc.win_cap, l_comp_cap, sc.win + l_comp_topk, 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);

    if (tp_attn_) {
        const int group_in_dim = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
        auto* wo_mid = seg_wo_mid_.as<__nv_bfloat16>();
        kernels::launch_rope_inv_fp8_inplace(seg_attn_o_.as<__nv_bfloat16>(), cos_tbl, sin_tbl, pos_dev,
                                             sc.seqlen, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim,
                                             true, stream_, rope_len_);
        kernels::launch_grouped_wo_a_tensor(seg_attn_o_.as<__nv_bfloat16>(), weights_->get(ap + "wo_a.weight"),
                                            wo_mid, sc.seqlen, n_local_groups_, cfg_.o_lora_rank, group_in_dim, stream_);
        const auto& wo_b = weights_->get(ap + "wo_b.weight");
        if (use_bf16_rdma_) {
            kernels::launch_linear(wo_mid, wo_b, decode_sub_out_.as<__nv_bfloat16>(),
                                   sc.seqlen, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(decode_sub_out_.data()),
                                       static_cast<size_t>(sc.seqlen) * D, stream_);
        } else {
            kernels::launch_linear_f32_out(wo_mid, wo_b, decode_y_acc_f32_.as<float>(),
                                           sc.seqlen, D, n_local_groups_ * cfg_.o_lora_rank, false, stream_);
            comm_->all_reduce_sum_f32(decode_y_acc_f32_.as<float>(), static_cast<size_t>(sc.seqlen) * D, stream_);
        }
    }

    bool overlap_sh = false, overlap_sh_w2 = false;
    launch_seg_ffn_pre_and_gate(l, sc.seqlen, h_stream, overlap_sh, overlap_sh_w2);
    launch_seg_ffn_routed_and_shared_tail(l, sc.seqlen, overlap_sh, overlap_sh_w2);
    if (use_bf16_rdma_) {
        if (comm_->world_size() > 1) {
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(decode_sub_out_.data()),
                                       static_cast<size_t>(sc.seqlen) * D, stream_);
        }
        if (!defer_post) {
            kernels::launch_hc_post_bf16_update(
                decode_sub_out_.as<__nv_bfloat16>(), decode_h_next_.as<__nv_bfloat16>(),
                decode_ffn_post_.as<float>(), decode_ffn_comb_.as<float>(),
                h_stream, pre_mix, decode_ffn_pre_.as<float>(), sc.seqlen, D, hc, stream_);
        }
    } else {
        if (comm_->world_size() > 1) {
            comm_->all_reduce_sum_f32(decode_y_acc_f32_.as<float>(), static_cast<size_t>(sc.seqlen) * D, stream_);
        }
        if (!defer_post) {
            kernels::launch_hc_post_f32_update(
                decode_y_acc_f32_.as<float>(), decode_h_next_.as<__nv_bfloat16>(),
                decode_ffn_post_.as<float>(), decode_ffn_comb_.as<float>(),
                h_stream, pre_mix, decode_ffn_pre_.as<float>(), sc.seqlen, D, hc, stream_);
        }
    }
}

bool DeepSeekV41Model::build_super_graph_span_cfg(int l_start, int seqlen, int start_pos,
                                                  bool capture_main, int n_targets,
                                                  SuperGraphSpanCfg& sc, int& out_src_l,
                                                  int& out_comp_len, bool& out_has_idx_src,
                                                  bool& out_builds_cand) {
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    if (seqlen < 1 || seqlen > std::min(8, std::max(1, win_cap - win + 1)) || start_pos <= 0) return false;
    if (comm_->world_size() > 1 && !comm_->has_c2c_graph_capture()) return false;

    auto layer_has_seg = [&](int l) {
        if (l < 0 || l >= cfg_.num_hidden_layers || layer_expert_descs_[l].bytes() == 0) return false;
        const auto* sw = weights_->find("layers." + std::to_string(l) + ".ffn.shared_experts.w1.weight");
        return sw != nullptr && (comm_->world_size() == 1 || static_cast<int>(sw->shape[0]) < cfg_.moe_intermediate_size);
    };

    const int src_l = active_kv_source_layer_;
    const int comp_len = (src_l >= 0) ? kv_caches_[src_l].comp_len : 0;
    const size_t fp4_rb = static_cast<size_t>(cfg_.head_dim / 2);
    const int comp_cap = (src_l >= 0 && fp4_rb > 0)
                             ? static_cast<int>(kv_caches_[src_l].comp_kv_fp4.requested_bytes() / fp4_rb) : 0;
    sc = SuperGraphSpanCfg{};
    sc.l_start = l_start; sc.seqlen = seqlen; sc.win = win; sc.win_cap = win_cap;
    sc.comp_cap = comp_cap; sc.capture_main = capture_main; sc.n_targets = n_targets;
    out_src_l = src_l; out_comp_len = comp_len;
    out_has_idx_src = false; out_builds_cand = false;

    if (src_l >= 0 && comp_len > 0) {
        sc.comp_fp4_ptr = kv_caches_[src_l].comp_kv_fp4.as<uint8_t>();
        sc.comp_sc_ptr = kv_caches_[src_l].comp_kv_scale.as<uint8_t>();
        sc.index_k_ptr = kv_caches_[src_l].index_k.as<uint8_t>();
        if (comp_len > cfg_.index_topk) {
            const int stride = detail::super_graph_comp_stride(comp_len);
            const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                                     ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks) : INT32_MAX;
            const bool need_cand = (comp_len > cand_cap && cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0);
            const size_t cand_rb = need_cand ? detail::cand_mask_row_bytes(stride, cfg_.candidate_block_size) : 0;
            const bool cand_ok = !need_cand || (cfg_.candidate_source_layer_id >= l_start) ||
                                 (cfg_.candidate_source_layer_id >= 0 && shared_candidates_width_ == comp_len &&
                                  shared_cand_seqlen_ == seqlen && shared_candidates_row_bytes_ == cand_rb);
            const bool c2c_row_ok = (comm_->world_size() == 1 ||
                                     static_cast<size_t>(stride) * sizeof(float) <= 256ULL * 1024ULL);
            const bool can_idx = detail::use_mxf4_index_k(cfg_) && sc.index_k_ptr != nullptr &&
                                 super_comp_len_dev_.bytes() >= sizeof(int32_t) &&
                                 super_idx_q80_.bytes() > 0 && cand_ok && c2c_row_ok;
            const bool topk_ready = (shared_topk_seqlen_ == seqlen && shared_topk_sw_k_ == win &&
                                     shared_topk_comp_k_ == cfg_.index_topk && shared_topk_sw_len_ == win_cap);
            if (!topk_ready && !(can_idx && cfg_.is_index_source(l_start) && cfg_.compress_ratio(l_start) > 0)) return false;
            sc.comp_mode = 1; sc.comp_topk = cfg_.index_topk;
            sc.comp_stride = can_idx ? stride : 0;
            sc.can_super_index = can_idx;
            sc.need_cand = can_idx && need_cand;
            sc.cand_row_bytes = sc.need_cand ? cand_rb : 0;
        } else {
            sc.comp_mode = 2;
            sc.comp_topk = bucket_comp_topk(comp_len, cfg_.index_topk);
        }
    }

    int l_end = l_start - 1;
    for (int l = l_start; l < cfg_.num_hidden_layers; ++l) {
        if (!layer_has_seg(l) || cfg_.engram_index_for_layer(l) >= 0 || cfg_.is_kv_source(l)) break;
        const int r = cfg_.compress_ratio(l);
        if (r > 0) {
            if (cfg_.is_index_source(l) && comp_len > cfg_.index_topk) {
                const std::string ap = "layers." + std::to_string(l) + ".attn.";
                if (!sc.can_super_index || !weights_->find(ap + "indexer.wq_b.weight") ||
                    !weights_->find(ap + "indexer.weights_proj.weight")) break;
                out_has_idx_src = true;
                if (sc.need_cand && l == cfg_.candidate_source_layer_id) out_builds_cand = true;
            }
            if (src_l >= 0 && comp_len > 0 && sc.comp_mode == 2 && comp_len != (start_pos + seqlen) / r) break;
        }
        l_end = l;
    }
    const int span_len = l_end - l_start + 1;
    if (span_len <= 0 || (comm_->world_size() == 1 && span_len < 2)) return false;
    sc.l_end = l_end;
    if (!out_has_idx_src) {
        sc.can_super_index = false; sc.comp_stride = 0; sc.need_cand = false; sc.cand_row_bytes = 0;
    }
    return true;
}

int DeepSeekV41Model::try_run_decode_super_graph_span(int l_start,
                                                      int seqlen,
                                                      int start_pos,
                                                      bool capture_main,
                                                      int n_targets) {
    if (!super_graphs_ || !use_decode_graph_ || profile_enabled_ || is_tree_spec_active()) return 0;
    SuperGraphSpanCfg sc;
    int src_l = -1, comp_len = 0;
    bool span_has_idx_src = false, span_builds_cand = false;
    if (!build_super_graph_span_cfg(l_start, seqlen, start_pos, capture_main, n_targets,
                                    sc, src_l, comp_len, span_has_idx_src, span_builds_cand)) {
        return 0;
    }

    const size_t need_topk_b = static_cast<size_t>(seqlen) * std::max(1, sc.win + sc.comp_topk) * sizeof(int32_t);
    if (shared_topk_idxs_dev_.bytes() < need_topk_b) {
        invalidate_decode_graphs();
        shared_topk_idxs_dev_.allocate(need_topk_b);
    }
    if (span_has_idx_src) {
        const size_t need_sc_b = static_cast<size_t>(seqlen) * static_cast<size_t>(sc.comp_stride) * sizeof(float);
        if (super_idx_sc_.bytes() < need_sc_b) {
            invalidate_super_graphs();
            super_idx_sc_.allocate(need_sc_b);
            super_idx_sc_.zero(stream_);
        }
        if (sc.need_cand) {
            const size_t need_cm_b = static_cast<size_t>(seqlen) * sc.cand_row_bytes;
            if (shared_cand_mask_dev_.bytes() < need_cm_b) {
                invalidate_super_graphs();
                shared_cand_mask_dev_.allocate(need_cm_b);
            }
        }
        auto* cl_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(sizeof(int32_t)));
        *cl_pin = comp_len;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(super_comp_len_dev_.data(), cl_pin, sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream_));
    }

    SuperGraphKey key{
        sc.l_start, sc.l_end, seqlen, sc.comp_topk, sc.comp_mode, src_l, sc.comp_stride,
        static_cast<uint8_t>(capture_main ? 1 : 0), static_cast<uint8_t>(sc.need_cand ? 1 : 0),
        sc.cand_row_bytes, kv_caches_[0].window_kv.data(), sc.comp_fp4_ptr, sc.comp_sc_ptr,
        span_has_idx_src ? sc.index_k_ptr : nullptr,
        span_has_idx_src ? super_idx_sc_.data() : nullptr,
        sc.need_cand ? shared_cand_mask_dev_.data() : nullptr,
        h_buf_.data(), capture_main ? main_hidden_dev_.data() : nullptr,
        shared_topk_idxs_dev_.data(), pos_dev_.data()
    };
    if (super_graphs_->spans.size() >= SuperGraphCache::kMaxSpanEntries &&
        super_graphs_->spans.find(key) == super_graphs_->spans.end()) {
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        super_graphs_->release_spans(comm_.get());
    }
    auto& entry = super_graphs_->spans[key];

    run_or_capture_c2c_graph(entry, *comm_, stream_, [&]() {
        for (int l = sc.l_start; l <= sc.l_end; ++l) emit_super_graph_layer(l, sc);
    });

    if ((sc.comp_mode == 2 && sc.comp_topk > 0) || span_has_idx_src) {
        shared_topk_seqlen_ = seqlen;
        shared_topk_sw_k_ = sc.win;
        shared_topk_comp_k_ = sc.comp_topk;
        shared_topk_sw_len_ = sc.win_cap;
    }
    if (span_builds_cand) {
        shared_candidates_width_ = comp_len;
        shared_cand_seqlen_ = seqlen;
        shared_candidates_row_bytes_ = sc.cand_row_bytes;
    }
    return sc.l_end - sc.l_start + 1;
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

}  // namespace spark
