#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace spark {

namespace {
// Keep single-sequence speculative & 2-branch tree verification strictly within the M <= 8
// bit-exact GEMV + Warp-mHC + Segmented CUDA Graph envelope (M >= 9 switches to Tensor Core MMA).
constexpr int kMaxBitExactSpecM = 8;
constexpr int kMaxBitExactDraft = kMaxBitExactSpecM - 1;
}  // namespace

struct DeepSeekV41Model::TreeSpecPlan {
    bool active = false;
    int start_pos = 0;
    int len_a = 0;      // 1 + k_A (root + Branch A)
    int shared_p = 0;   // shared draft prefix length p (0 <= p < k_A)
    int len_b = 0;      // divergent Branch B tail length (k_B - p >= 1)
    std::vector<int32_t> node_pos;
    std::vector<int32_t> hist_b;
    std::vector<int> comp_base_g;
    std::vector<int> comp_ng_a;
    std::vector<int> comp_ng_b;
    std::vector<GpuBuffer> b_kv_norm;
    std::vector<GpuBuffer> b_raw_kv;
    std::vector<GpuBuffer> b_raw_sc;
};

void DeepSeekV41Model::TreeSpecPlanDeleter::operator()(TreeSpecPlan* p) const noexcept {
    delete p;
}

void DeepSeekV41Model::init_suffix_and_tree_spec() {
    suffix_cache_ = std::make_unique<SuffixCorpusCache>(65536);
    tree_spec_.reset(std::make_unique<TreeSpecPlan>().release());
    const size_t nl = static_cast<size_t>(std::max(0, cfg_.num_hidden_layers));
    tree_spec_->comp_base_g.assign(nl, 0);
    tree_spec_->comp_ng_a.assign(nl, 0);
    tree_spec_->comp_ng_b.assign(nl, 0);
    tree_spec_->b_kv_norm.resize(nl);
    tree_spec_->b_raw_kv.resize(nl);
    tree_spec_->b_raw_sc.resize(nl);
}

bool DeepSeekV41Model::is_tree_spec_active() const noexcept {
    return tree_spec_ != nullptr && tree_spec_->active;
}

void DeepSeekV41Model::ingest_suffix_corpus(const std::vector<int32_t>& tokens, int valid_len) {
    if (!suffix_cache_ || valid_len <= 0) return;
    const size_t n = static_cast<size_t>(std::min<int>(valid_len, static_cast<int>(tokens.size())));
    if (n >= 4) suffix_cache_->ingest_sequence(tokens.data(), n);
}

SuffixCacheStats DeepSeekV41Model::suffix_cache_stats() const {
    return suffix_cache_ ? suffix_cache_->stats() : SuffixCacheStats{};
}

void DeepSeekV41Model::clear_suffix_cache() {
    if (suffix_cache_) suffix_cache_->clear();
}

std::vector<int32_t> DeepSeekV41Model::try_copy_draft_suffix_hist(const std::vector<int32_t>& hist,
                                                                  int cur_pos,
                                                                  int32_t next_tok,
                                                                  int max_draft_fit) const {
    const int cap_k = std::min(kMaxBitExactDraft, max_draft_fit);
    if (cap_k < 2 || cur_pos < 2 || static_cast<int>(hist.size()) < cur_pos) return {};
    if (suffix_cache_) {
        auto m = suffix_cache_->query(hist, cur_pos, next_tok, cap_k, cfg_.eos_token_id);
        return m.tokens;
    }
    SuffixCorpusCache tmp_cache(256);
    return tmp_cache.match_history(hist.data(), cur_pos, next_tok, cap_k, cfg_.eos_token_id).tokens;
}

std::vector<int32_t> DeepSeekV41Model::try_copy_draft_suffix(int cur_pos,
                                                             int32_t next_tok,
                                                             int max_draft_fit) const {
    return try_copy_draft_suffix_hist(token_history_, cur_pos, next_tok, max_draft_fit);
}

void DeepSeekV41Model::fill_active_positions(int start_pos, int seqlen, std::vector<int32_t>& out_pos) const {
    out_pos.resize(static_cast<size_t>(seqlen));
    if (is_tree_spec_active() && static_cast<int>(tree_spec_->node_pos.size()) == seqlen) {
        std::memcpy(out_pos.data(), tree_spec_->node_pos.data(), static_cast<size_t>(seqlen) * sizeof(int32_t));
        return;
    }
    for (int s = 0; s < seqlen; ++s) out_pos[static_cast<size_t>(s)] = start_pos + s;
}

void DeepSeekV41Model::compute_active_engram_hashes(int eng_idx,
                                                    const std::vector<int32_t>& hist_snap,
                                                    int local_start,
                                                    int seqlen,
                                                    const std::vector<uint8_t>* img_mask_snap,
                                                    std::vector<int64_t>& out_hash_ids) const {
    if (!is_tree_spec_active() || seqlen != (tree_spec_->len_a + tree_spec_->len_b)) {
        engram_hasher_.compute_hashes(eng_idx, hist_snap, local_start, seqlen, out_hash_ids, img_mask_snap);
        return;
    }
    const int len_a = tree_spec_->len_a;
    const int len_b = tree_spec_->len_b;
    const int p = tree_spec_->shared_p;
    std::vector<int64_t> ids_a;
    engram_hasher_.compute_hashes(eng_idx, hist_snap, local_start, len_a, ids_a, nullptr);

    std::vector<int32_t> b_seq(hist_snap.begin(), hist_snap.begin() + local_start + 1 + p);
    b_seq.insert(b_seq.end(),
                 tree_spec_->hist_b.begin(),
                 tree_spec_->hist_b.begin() + len_b);
    std::vector<int64_t> ids_b;
    engram_hasher_.compute_hashes(eng_idx, b_seq, local_start + 1 + p, len_b, ids_b, nullptr);

    out_hash_ids.clear();
    out_hash_ids.reserve(ids_a.size() + ids_b.size());
    out_hash_ids.insert(out_hash_ids.end(), ids_a.begin(), ids_a.end());
    out_hash_ids.insert(out_hash_ids.end(), ids_b.begin(), ids_b.end());
}

void DeepSeekV41Model::tree_update_kv_source_compressor(int layer_id,
                                                        const __nv_bfloat16* x_norm,
                                                        const float* cos_tbl,
                                                        const float* sin_tbl,
                                                        int total_seqlen,
                                                        int ratio) {
    active_kv_source_layer_ = layer_id;
    shared_topk_seqlen_ = 0;
    shared_topk_sw_k_ = 0;
    shared_topk_comp_k_ = 0;
    shared_topk_sw_len_ = 0;
    auto& ts = *tree_spec_;
    auto& kc = kv_caches_[layer_id];
    ts.comp_base_g[layer_id] = kc.comp_len;
    ts.comp_ng_a[layer_id] = 0;
    ts.comp_ng_b[layer_id] = 0;

    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* comp_wkv = weights_->find(pfx + "compressor.wkv.weight");
    if (!comp_wkv) return;

    const int len_a = ts.len_a;
    const int len_b = ts.len_b;
    const int fork_pos = ts.start_pos + 1 + ts.shared_p;
    const int ng_a = (ratio == 1) ? len_a : (((ts.start_pos + len_a) / 2) - (ts.start_pos / 2));
    const int ng_b = (ratio == 1) ? len_b : (((fork_pos + len_b) / 2) - (fork_pos / 2));
    const int total_ng = ng_a + ng_b;
    ts.comp_ng_a[layer_id] = ng_a;
    ts.comp_ng_b[layer_id] = ng_b;

    auto* comp_lat = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(std::max(1, total_ng)) * cfg_.head_dim);
    if (ratio == 1) {
        kernels::launch_linear(x_norm, *comp_wkv, comp_lat, total_seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    } else {
        auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(total_seqlen) * cfg_.head_dim);
        auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(total_seqlen) * cfg_.head_dim);
        kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, total_seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "compressor.wgate.weight"),
                                       raw_sc, total_seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        const size_t save_b = static_cast<size_t>(len_b) * cfg_.head_dim * sizeof(float);
        if (ts.b_raw_kv[layer_id].requested_bytes() < save_b) ts.b_raw_kv[layer_id].allocate(save_b);
        if (ts.b_raw_sc[layer_id].requested_bytes() < save_b) ts.b_raw_sc[layer_id].allocate(save_b);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(ts.b_raw_kv[layer_id].data(),
                                         raw_kv + static_cast<size_t>(len_a) * cfg_.head_dim,
                                         save_b, cudaMemcpyDeviceToDevice, stream_));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(ts.b_raw_sc[layer_id].data(),
                                         raw_sc + static_cast<size_t>(len_a) * cfg_.head_dim,
                                         save_b, cudaMemcpyDeviceToDevice, stream_));
        kernels::launch_compressor_pool_r2(raw_kv, raw_sc, kc.comp_kv_ring_dev.as<float>(),
                                           kc.comp_score_ring_dev.as<float>(), comp_lat,
                                           len_a, ts.start_pos, cfg_.head_dim, stream_);
        if (ng_b > 0) {
            kernels::launch_compressor_pool_r2_branch(
                raw_kv, raw_sc, comp_lat + static_cast<size_t>(ng_a) * cfg_.head_dim,
                ts.shared_p, len_a, len_b, fork_pos, cfg_.head_dim, stream_);
        }
    }
    if (total_ng <= 0) return;

    const int base_g = kc.comp_len;
    const auto* idx_wk = weights_->find(pfx + "indexer.wk.weight");
    const size_t fp4_rb = static_cast<size_t>(cfg_.head_dim / 2);
    const size_t sc_rb = static_cast<size_t>(cfg_.head_dim / 16);
    if (detail::ensure_comp_kv_capacity(kc, cfg_, ratio, rope_len_, idx_wk != nullptr,
                                        base_g, total_ng, stream_, "tree_update_kv_source_compressor")) {
        invalidate_decode_graphs();
    }

    auto* lat_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_ng) * cfg_.head_dim);
    detail::launch_rmsnorm_tensor(comp_lat, weights_->get(pfx + "compressor.norm.weight"),
                                  lat_norm, total_ng, cfg_.head_dim, cfg_.rms_norm_eps, stream_);

    std::vector<int32_t> gpos(static_cast<size_t>(total_ng));
    for (int g = 0; g < ng_a; ++g) gpos[static_cast<size_t>(g)] = (base_g + g) * ratio;
    const int fork_g = fork_pos / ratio;
    for (int g = 0; g < ng_b; ++g) gpos[static_cast<size_t>(ng_a + g)] = (fork_g + g) * ratio;
    auto* gpos_dev = scratch_.alloc<int32_t>(total_ng);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(gpos_dev, gpos.data(), static_cast<size_t>(total_ng) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream_));

    if (idx_wk) {
        auto* idx_k_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_ng) * cfg_.index_head_dim);
        uint8_t* idx_k_dst = kc.index_k.as<uint8_t>() + static_cast<size_t>(base_g) * detail::index_k_row_bytes(cfg_);
        __nv_bfloat16* idx_k_norm = detail::use_mxf4_index_k(cfg_)
            ? scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_ng) * cfg_.index_head_dim)
            : reinterpret_cast<__nv_bfloat16*>(idx_k_dst);
        detail::project_indexer_k(cfg_, *idx_wk, weights_->get(pfx + "indexer.k_norm.weight"), lat_norm,
                                  gpos_dev, cos_tbl, sin_tbl, idx_k_raw, idx_k_norm, idx_k_dst,
                                  total_ng, rope_len_, stream_);
    }
    kernels::launch_apply_rope_tail(lat_norm, cos_tbl, sin_tbl, gpos_dev, total_ng, 1,
                                    cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    kernels::launch_pack_fp4_kv(lat_norm, kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(base_g) * fp4_rb,
                                kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(base_g) * sc_rb,
                                total_ng, cfg_.head_dim, stream_);
    kc.comp_len += total_ng;
}

namespace {

void stage_tree_sliding_window(LayerKVCache& kc,
                               GpuBuffer& b_kv_norm_slot,
                               int start_pos,
                               int len_a,
                               int len_b,
                               const __nv_bfloat16* kv_norm,
                               __nv_bfloat16* sw_lin,
                               int seqlen,
                               int hist_len,
                               int win,
                               int win_cap,
                               int head_dim,
                               cudaStream_t stream) {
    const size_t row_b = static_cast<size_t>(head_dim) * sizeof(__nv_bfloat16);
    if (hist_len > 0) {
        const int h_start = (start_pos - hist_len) % win_cap;
        const int first_c = std::min(hist_len, win_cap - h_start);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin, kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * head_dim,
                                         static_cast<size_t>(first_c) * row_b, cudaMemcpyDeviceToDevice, stream));
        if (hist_len > first_c) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin + static_cast<size_t>(first_c) * head_dim, kc.window_kv.as<__nv_bfloat16>(),
                                             static_cast<size_t>(hist_len - first_c) * row_b, cudaMemcpyDeviceToDevice, stream));
        }
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin + static_cast<size_t>(hist_len) * head_dim,
                                     kv_norm, static_cast<size_t>(seqlen) * row_b, cudaMemcpyDeviceToDevice, stream));

    // Write Trunk + Branch A into window_kv ring; save Branch B's kv_norm in case Branch B wins verification.
    const int max_safe_a = std::max(win, win_cap - hist_len);
    const int w_start_a = std::max(0, len_a - max_safe_a);
    const int w_cnt_a = len_a - w_start_a;
    const int w_slot_a = (start_pos + w_start_a) % win_cap;
    const int w_first_a = std::min(w_cnt_a, win_cap - w_slot_a);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(w_slot_a) * head_dim,
                                     kv_norm + static_cast<size_t>(w_start_a) * head_dim,
                                     static_cast<size_t>(w_first_a) * row_b, cudaMemcpyDeviceToDevice, stream));
    if (w_cnt_a > w_first_a) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.as<__nv_bfloat16>(),
                                         kv_norm + static_cast<size_t>(w_start_a + w_first_a) * head_dim,
                                         static_cast<size_t>(w_cnt_a - w_first_a) * row_b, cudaMemcpyDeviceToDevice, stream));
    }
    const size_t save_kv_b = static_cast<size_t>(len_b) * row_b;
    if (b_kv_norm_slot.requested_bytes() < save_kv_b) b_kv_norm_slot.allocate(save_kv_b);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(b_kv_norm_slot.data(),
                                     kv_norm + static_cast<size_t>(len_a) * head_dim,
                                     save_kv_b, cudaMemcpyDeviceToDevice, stream));
}

float* score_tree_indexer_candidates(const ModelConfig& cfg,
                                     const MappedTensor& idx_wqb,
                                     const MappedTensor& idx_wp,
                                     const LayerKVCache& src_kc,
                                     ScratchArena& scratch,
                                     Communicator& comm,
                                     bool tp_attn,
                                     int layer_id,
                                     const __nv_bfloat16* x_norm,
                                     const __nv_bfloat16* qr_norm,
                                     const float* cos_tbl,
                                     const float* sin_tbl,
                                     const int32_t* pos_dev,
                                     int seqlen,
                                     int total_comp_len,
                                     int start_pos,
                                     int len_a,
                                     int len_b,
                                     int shared_p,
                                     int ratio,
                                     int rope_len,
                                     bool need_cand,
                                     GpuBuffer& shared_cand_mask_dev,
                                     int& shared_candidates_width,
                                     int& shared_cand_seqlen,
                                     const uint8_t*& cand_mask_ptr,
                                     int& cand_blk_sz,
                                     size_t& cand_row_b,
                                     cudaStream_t stream) {
    const int n_idx_h = static_cast<int>(idx_wp.shape[0]);
    const bool use_mxf4_idx = detail::use_mxf4_index_k(cfg);
    auto* idx_q = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_idx_h * cfg.index_head_dim);
    auto* idx_w = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_idx_h);
    auto* idx_sc = scratch.alloc<float>(static_cast<size_t>(seqlen) * total_comp_len);
    detail::project_indexer_qw(cfg, idx_wqb, idx_wp, x_norm, qr_norm, cos_tbl, sin_tbl, pos_dev,
                               idx_q, idx_w, seqlen, n_idx_h, rope_len, stream,
                               nullptr, nullptr, /*skip_fp4_inplace=*/use_mxf4_idx);
    const float hw_sc = 1.0f / (std::sqrt(static_cast<float>(cfg.index_head_dim)) *
                                std::sqrt(static_cast<float>(cfg.index_n_heads)));
    const bool build_cand = (need_cand && layer_id == cfg.candidate_source_layer_id);
    const size_t cm_rb = detail::cand_mask_row_bytes(total_comp_len, cfg.candidate_block_size);
    const bool reuse_cand = (!build_cand && need_cand && cfg.candidate_source_layer_id >= 0 &&
                             layer_id > cfg.candidate_source_layer_id &&
                             shared_candidates_width == total_comp_len && shared_cand_seqlen == seqlen);
    const uint8_t* skip_cm = reuse_cand ? shared_cand_mask_dev.as<uint8_t>() : nullptr;
    const bool need_ar = (tp_attn && n_idx_h < cfg.index_n_heads);
    if (use_mxf4_idx) {
        auto* idx_q80 = scratch.alloc<uint8_t>(static_cast<size_t>(seqlen) * n_idx_h * kernels::kIndexMxf4RowBytes);
        kernels::launch_pack_mxfp4_index_128(idx_q, idx_q80, seqlen * n_idx_h, stream);
        kernels::launch_csa2_indexer_scores_mxf4(
            idx_q80, src_kc.index_k.as<uint8_t>(), idx_w, idx_sc, seqlen, total_comp_len,
            n_idx_h, hw_sc, stream, -1, 0, skip_cm, skip_cm ? cfg.candidate_block_size : 0,
            skip_cm ? cm_rb : 0, need_ar);
    } else {
        kernels::launch_csa2_indexer_scores(idx_q, src_kc.index_k.as<__nv_bfloat16>(), idx_w, idx_sc,
                                            seqlen, total_comp_len, n_idx_h, cfg.index_head_dim, hw_sc, stream);
    }
    if (need_ar) comm.all_reduce_sum_f32(idx_sc, static_cast<size_t>(seqlen) * total_comp_len, stream);
    if (build_cand) {
        const size_t need_cm = static_cast<size_t>(seqlen) * cm_rb;
        if (shared_cand_mask_dev.bytes() < need_cm) shared_cand_mask_dev.allocate(need_cm);
        shared_candidates_width = total_comp_len;
        shared_cand_seqlen = seqlen;
        auto* cm_dev = shared_cand_mask_dev.as<uint8_t>();
        kernels::launch_csa2_gpu_cand_blocks(idx_sc, cm_dev, len_a, total_comp_len, start_pos, ratio,
                                             cfg.candidate_block_size, cfg.candidate_topk_blocks, stream);
        if (len_b > 0) {
            kernels::launch_csa2_gpu_cand_blocks(
                idx_sc + static_cast<size_t>(len_a) * total_comp_len, cm_dev + static_cast<size_t>(len_a) * cm_rb,
                len_b, total_comp_len, start_pos + 1 + shared_p, ratio,
                cfg.candidate_block_size, cfg.candidate_topk_blocks, stream);
        }
        cand_mask_ptr = cm_dev; cand_blk_sz = cfg.candidate_block_size; cand_row_b = cm_rb;
    } else if (reuse_cand) {
        cand_mask_ptr = shared_cand_mask_dev.as<uint8_t>(); cand_blk_sz = cfg.candidate_block_size; cand_row_b = cm_rb;
    }
    return idx_sc;
}

}  // namespace

void DeepSeekV41Model::run_tree_attention_kv_slice(int layer_id,
                                                   const __nv_bfloat16* x_norm,
                                                   const __nv_bfloat16* qr_norm,
                                                   const __nv_bfloat16* q,
                                                   const __nv_bfloat16* kv_norm,
                                                   const int32_t* pos_dev,
                                                   __nv_bfloat16* attn_o,
                                                   int seqlen,
                                                   int n_local_heads) {
    auto& ts = *tree_spec_;
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    const int win = cfg_.sliding_window;
    const int hist_len = std::min(ts.start_pos, win - 1);
    auto* sw_lin = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(hist_len + seqlen) * cfg_.head_dim);
    stage_tree_sliding_window(kv_caches_[layer_id], ts.b_kv_norm[layer_id], ts.start_pos, ts.len_a, ts.len_b,
                              kv_norm, sw_lin, seqlen, hist_len, win, window_ring_cap(), cfg_.head_dim, stream_);

    const int sw_len = hist_len + seqlen;
    const int sw_topk = std::min(hist_len + std::max(ts.len_a, 1 + ts.shared_p + ts.len_b), win);
    const uint8_t *comp_fp4_ptr = nullptr, *comp_sc_ptr = nullptr;
    const uint8_t* cand_mask_ptr = nullptr;
    int cand_blk_sz = 0;
    size_t cand_row_b = 0;
    const float* idx_sc_ptr = nullptr;
    int total_comp_len = 0, comp_topk = 0, merge_mode = 2;
    int comp_a_end = 0, fork_g = 0;
    if (ratio > 0) {
        if (cfg_.is_kv_source(layer_id)) {
            tree_update_kv_source_compressor(layer_id, x_norm, cos_tbl, sin_tbl, seqlen, ratio);
        }
        const int src_l = active_kv_source_layer_;
        if (src_l >= 0 && kv_caches_[src_l].comp_len > 0) {
            auto& src_kc = kv_caches_[src_l];
            total_comp_len = src_kc.comp_len;
            comp_fp4_ptr = src_kc.comp_kv_fp4.as<uint8_t>();
            comp_sc_ptr = src_kc.comp_kv_scale.as<uint8_t>();
            comp_topk = std::min(cfg_.index_topk, total_comp_len);
            const std::string ap = "layers." + std::to_string(layer_id) + ".attn.";
            const auto* idx_wqb = weights_->find(ap + "indexer.wq_b.weight");
            const auto* idx_wp = weights_->find(ap + "indexer.weights_proj.weight");
            const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                                     ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks) : INT32_MAX;
            const bool need_cand = (total_comp_len > cand_cap &&
                                    cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0);
            if (cfg_.is_index_source(layer_id) && idx_wqb && idx_wp && (total_comp_len > cfg_.index_topk || need_cand)) {
                idx_sc_ptr = score_tree_indexer_candidates(
                    cfg_, *idx_wqb, *idx_wp, src_kc, scratch_, *comm_, tp_attn_, layer_id,
                    x_norm, qr_norm, cos_tbl, sin_tbl, pos_dev, seqlen, total_comp_len,
                    ts.start_pos, ts.len_a, ts.len_b, ts.shared_p, ratio, rope_len_, need_cand,
                    shared_cand_mask_dev_, shared_candidates_width_, shared_cand_seqlen_,
                    cand_mask_ptr, cand_blk_sz, cand_row_b, stream_);
                merge_mode = 0;
                shared_topk_seqlen_ = seqlen; shared_topk_sw_k_ = sw_topk;
                shared_topk_comp_k_ = comp_topk; shared_topk_sw_len_ = sw_len;
            } else if (shared_topk_seqlen_ == seqlen && shared_topk_sw_k_ == sw_topk && shared_topk_comp_k_ == comp_topk) {
                merge_mode = 1;
            } else {
                merge_mode = 2;
                shared_topk_seqlen_ = seqlen; shared_topk_sw_k_ = sw_topk;
                shared_topk_comp_k_ = comp_topk; shared_topk_sw_len_ = sw_len;
            }
            comp_a_end = ts.comp_base_g[src_l] + ts.comp_ng_a[src_l];
            fork_g = (ts.start_pos + 1 + ts.shared_p) / ratio;
        }
    }
    const int total_topk = sw_topk + comp_topk;
    const size_t need_topk_b = static_cast<size_t>(seqlen) * std::max(1, total_topk) * sizeof(int32_t);
    if (shared_topk_idxs_dev_.bytes() < need_topk_b) {
        invalidate_decode_graphs();
        shared_topk_idxs_dev_.allocate(need_topk_b);
    }
    kernels::launch_csa2_tree_2branch_topk_merge(
        idx_sc_ptr, shared_topk_idxs_dev_.as<int32_t>(), seqlen, ts.start_pos, ts.len_a, ts.shared_p,
        win, sw_len, sw_topk, hist_len, total_comp_len, comp_a_end, fork_g, comp_topk, ratio, merge_mode, stream_,
        cand_mask_ptr, cand_blk_sz, cand_row_b);

    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* sink_t = weights_->find(pfx + "attn_sink");
    kernels::launch_csa2_sparse_attn(q, sw_lin, comp_fp4_ptr, comp_sc_ptr,
                                     sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
                                     shared_topk_idxs_dev_.as<int32_t>(), attn_o, seqlen, n_local_heads,
                                     cfg_.head_dim, sw_len, total_comp_len, total_topk,
                                     1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);
}

void DeepSeekV41Model::commit_tree_branch_b_kv(int acc_b, bool capture_mh, size_t mh_stride) {
    auto& ts = *tree_spec_;
    const int p = ts.shared_p;
    const int acc_tail = acc_b - p;
    const int fork_pos = ts.start_pos + 1 + p;
    const int win_cap = window_ring_cap();
    const size_t row_b = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);

    scratch_.reset();
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& kc = kv_caches_[l];
        if (acc_tail > 0) {
            const int w_slot = fork_pos % win_cap;
            const int w_first = std::min(acc_tail, win_cap - w_slot);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(w_slot) * cfg_.head_dim,
                ts.b_kv_norm[l].as<__nv_bfloat16>(),
                static_cast<size_t>(w_first) * row_b, cudaMemcpyDeviceToDevice, stream_));
            if (acc_tail > w_first) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    kc.window_kv.as<__nv_bfloat16>(),
                    ts.b_kv_norm[l].as<__nv_bfloat16>() + static_cast<size_t>(w_first) * cfg_.head_dim,
                    static_cast<size_t>(acc_tail - w_first) * row_b, cudaMemcpyDeviceToDevice, stream_));
            }
        }
        const int ratio = cfg_.compress_ratio(l);
        if (ratio <= 0 || !cfg_.is_kv_source(l)) continue;

        const int fork_g = fork_pos / ratio;
        const int end_pos = ts.start_pos + 1 + acc_b;
        const int end_g = end_pos / ratio;
        const int keep_b_g = std::max(0, end_g - fork_g);
        const int src_g = ts.comp_base_g[l] + ts.comp_ng_a[l];
        if (keep_b_g > 0 && src_g != fork_g) {
            const size_t fp4_b = static_cast<size_t>(keep_b_g) * (cfg_.head_dim / 2);
            const size_t sc_b = static_cast<size_t>(keep_b_g) * (cfg_.head_dim / 16);
            auto* tmp_fp4 = scratch_.alloc<uint8_t>(fp4_b);
            auto* tmp_sc = scratch_.alloc<uint8_t>(sc_b);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(tmp_fp4, kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(src_g) * (cfg_.head_dim / 2),
                                             fp4_b, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(fork_g) * (cfg_.head_dim / 2),
                                             tmp_fp4, fp4_b, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(tmp_sc, kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(src_g) * (cfg_.head_dim / 16),
                                             sc_b, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(fork_g) * (cfg_.head_dim / 16),
                                             tmp_sc, sc_b, cudaMemcpyDeviceToDevice, stream_));
            if (kc.index_k.bytes() > 0) {
                const size_t ik_rb = detail::index_k_row_bytes(cfg_);
                const size_t ik_b = static_cast<size_t>(keep_b_g) * ik_rb;
                auto* tmp_ik = scratch_.alloc<uint8_t>(ik_b);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(tmp_ik, kc.index_k.as<uint8_t>() + static_cast<size_t>(src_g) * ik_rb,
                                                 ik_b, cudaMemcpyDeviceToDevice, stream_));
                SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.index_k.as<uint8_t>() + static_cast<size_t>(fork_g) * ik_rb,
                                                 tmp_ik, ik_b, cudaMemcpyDeviceToDevice, stream_));
            }
        }
        if (ratio == 2 && (end_pos & 1) == 1 && acc_tail > 0 && kc.comp_kv_ring_dev.bytes() > 0) {
            const size_t r_slot = static_cast<size_t>((end_pos - 1) & 31) * cfg_.head_dim;
            const size_t s_off = static_cast<size_t>(acc_tail - 1) * cfg_.head_dim;
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_ring_dev.as<float>() + r_slot,
                                             ts.b_raw_kv[l].as<float>() + s_off,
                                             static_cast<size_t>(cfg_.head_dim) * sizeof(float),
                                             cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_score_ring_dev.as<float>() + r_slot,
                                             ts.b_raw_sc[l].as<float>() + s_off,
                                             static_cast<size_t>(cfg_.head_dim) * sizeof(float),
                                             cudaMemcpyDeviceToDevice, stream_));
        }
        kc.comp_len = end_g;
    }
    if (capture_mh && mh_stride > 0 && acc_tail > 0) {
        const size_t mh_b = static_cast<size_t>(acc_tail) * mh_stride * sizeof(__nv_bfloat16);
        auto* tmp_mh = scratch_.alloc<uint8_t>(mh_b);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            tmp_mh, main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(ts.len_a) * mh_stride,
            mh_b, cudaMemcpyDeviceToDevice, stream_));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(1 + p) * mh_stride,
            tmp_mh, mh_b, cudaMemcpyDeviceToDevice, stream_));
    }
}

bool DeepSeekV41Model::can_run_2branch_tree(int start_pos, int len_a, int len_b) const noexcept {
    const int total = len_a + len_b;
    if (len_a < 2 || len_b < 1 || total > kMaxBitExactSpecM || total > kMaxGraphM) return false;
    for (int r : cfg_.compress_ratios) {
        if (r != 0 && r != 1 && r != 2) return false;
    }
    (void)start_pos;
    return true;
}

namespace detail {

struct TreeVerifyEval {
    int32_t acc_a = 0;
    int32_t acc_b = 0;
    int32_t bonus_a = 0;
    int32_t bonus_b = 0;
    int32_t cancelled = 0;
};

template <typename PredFn>
TreeVerifyEval evaluate_tree_2branch(const std::vector<int32_t>& branch_a,
                                     const std::vector<int32_t>& tail_b,
                                     PredFn&& get_pred,
                                     int shared_p,
                                     int len_a,
                                     int cur_out_len,
                                     int eff_max_new,
                                     int32_t eos_id) {
    TreeVerifyEval ev;
    ev.bonus_a = eos_id;
    bool hit_branch_point = false;
    int32_t pred_at_p = eos_id;
    for (int i = 0; i < static_cast<int>(branch_a.size()); ++i) {
        const int32_t pred = get_pred(i);
        if (pred == branch_a[static_cast<size_t>(i)]) {
            ++ev.acc_a;
            if (pred == eos_id || cur_out_len + ev.acc_a >= eff_max_new) {
                ev.bonus_a = pred;
                break;
            }
        } else {
            if (i == shared_p) {
                hit_branch_point = true;
                pred_at_p = pred;
            }
            ev.bonus_a = pred;
            break;
        }
    }
    if (ev.acc_a == static_cast<int>(branch_a.size())) ev.bonus_a = get_pred(static_cast<int>(branch_a.size()));
    ev.bonus_b = ev.bonus_a;

    const int max_b_tail = static_cast<int>(tail_b.size());
    if (hit_branch_point && max_b_tail > 0 && pred_at_p == tail_b[0]) {
        ev.acc_b = shared_p + 1;
        bool hit_end_b = (tail_b[0] == eos_id || cur_out_len + ev.acc_b >= eff_max_new);
        if (hit_end_b) {
            ev.bonus_b = tail_b[0];
        } else {
            for (int j = 0; j + 1 < max_b_tail; ++j) {
                const int32_t pred = get_pred(len_a + j);
                if (pred == tail_b[static_cast<size_t>(j + 1)]) {
                    ++ev.acc_b;
                    if (pred == eos_id || cur_out_len + ev.acc_b >= eff_max_new) {
                        ev.bonus_b = pred;
                        hit_end_b = true;
                        break;
                    }
                } else {
                    ev.bonus_b = pred;
                    hit_end_b = true;
                    break;
                }
            }
            if (!hit_end_b) ev.bonus_b = get_pred(len_a + max_b_tail - 1);
        }
    }
    return ev;
}

}  // namespace detail

bool DeepSeekV41Model::generate_verify_and_commit_tree_2branch(
    const std::vector<int32_t>& branch_a,
    const std::vector<int32_t>& branch_b,
    bool branch_b_is_copy,
    const GenerationParams& params,
    const std::function<void(int32_t)>& on_token,
    const std::function<bool()>& should_stop,
    GenerateCtx& ctx,
    bool& out_stop_decode_loop) {
    if (!ctx.is_greedy && !ctx.use_gpu_topk) return false;
    int p = 0;
    const int min_k = static_cast<int>(std::min(branch_a.size(), branch_b.size()));
    while (p < min_k && branch_a[static_cast<size_t>(p)] == branch_b[static_cast<size_t>(p)]) ++p;
    if (p >= static_cast<int>(branch_b.size()) || p >= static_cast<int>(branch_a.size())) return false;

    const int len_a = 1 + static_cast<int>(branch_a.size());
    const int max_b_tail = std::min(static_cast<int>(branch_b.size()) - p, kMaxBitExactSpecM - len_a);
    if (!can_run_2branch_tree(ctx.cur_pos, len_a, max_b_tail)) return false;

    const size_t saved_hist_len = token_history_.size();
    const auto comp_ckpts = save_compressor_checkpoints();

    auto& ts = *tree_spec_;
    ts.active = true;
    ts.start_pos = ctx.cur_pos;
    ts.len_a = len_a;
    ts.shared_p = p;
    ts.len_b = max_b_tail;
    ts.hist_b.assign(branch_b.begin() + p, branch_b.begin() + p + max_b_tail);
    ts.node_pos.resize(static_cast<size_t>(len_a + max_b_tail));
    for (int s = 0; s < len_a; ++s) ts.node_pos[static_cast<size_t>(s)] = ctx.cur_pos + s;
    for (int j = 0; j < max_b_tail; ++j) ts.node_pos[static_cast<size_t>(len_a + j)] = ctx.cur_pos + 1 + p + j;

    struct TreeActiveGuard {
        TreeSpecPlan& plan;
        ~TreeActiveGuard() { plan.active = false; }
    } active_guard{ts};

    std::vector<int32_t> flat_in;
    flat_in.reserve(static_cast<size_t>(len_a + max_b_tail));
    flat_in.push_back(ctx.next_tok);
    flat_in.insert(flat_in.end(), branch_a.begin(), branch_a.end());
    flat_in.insert(flat_in.end(), ts.hist_b.begin(), ts.hist_b.end());

    ctx.total_drafted += static_cast<int>(branch_a.size());
    if (branch_b_is_copy) ctx.total_copy_drafted += max_b_tail;

    bool verify_cancelled = (comm_->rank() == 0 && should_stop && should_stop());
    ctx.greedy_ids.clear();
    ctx.topk_pairs.clear();
    {
        detail::ArgmaxCancelGuard cancel_guard(verify_cancelled);
        (void)forward_internal(flat_in, ctx.cur_pos, true, ctx.use_spec,
                               ctx.is_greedy ? &ctx.greedy_ids : nullptr, nullptr,
                               ctx.is_greedy ? 0 : ctx.eff_gpu_topk,
                               ctx.is_greedy ? nullptr : &ctx.topk_pairs);
    }
    verify_cancelled = verify_cancelled || detail::last_argmax_saw_cancel();

    detail::TreeVerifyEval ev;
    if (!verify_cancelled) {
        if (ctx.is_greedy) {
            ev = detail::evaluate_tree_2branch(
                branch_a, ts.hist_b, [&](int row) { return ctx.greedy_ids[static_cast<size_t>(row)]; },
                p, len_a, static_cast<int>(ctx.output.size()), ctx.eff_max_new, cfg_.eos_token_id);
        } else {
            if (comm_->rank() == 0) {
                if (should_stop && should_stop()) {
                    ev.cancelled = 1;
                } else {
                    const bool use_lev = (ctx.draft_dists.size() == branch_a.size());
                    ev = detail::evaluate_tree_2branch(
                        branch_a, ts.hist_b,
                        [&](int row) {
                            const auto* rp = ctx.topk_pairs.data() + static_cast<size_t>(row) * ctx.eff_gpu_topk;
                            if (use_lev && row < static_cast<int>(branch_a.size())) {
                                const SparseTokenDist p_dist = build_sparse_dist_from_sorted_pairs(
                                    rp, ctx.eff_gpu_topk, params.temperature, params.top_p, params.top_k);
                                return leviathan_verify_step(
                                    branch_a[static_cast<size_t>(row)], ctx.draft_dists[static_cast<size_t>(row)],
                                    p_dist, ctx.rng, cfg_.eos_token_id).token;
                            }
                            return sample_topk_pairs(rp, ctx.eff_gpu_topk, params, ctx.rng);
                        },
                        p, len_a, static_cast<int>(ctx.output.size()), ctx.eff_max_new, cfg_.eos_token_id);
                }
            }
            if (comm_->world_size() > 1) {
                std::vector<detail::TreeVerifyEval> all_ev(static_cast<size_t>(comm_->world_size()));
                comm_->all_gather_bytes_host(&ev, all_ev.data(), sizeof(ev));
                ev = all_ev[0];
            }
            if (ev.cancelled != 0) verify_cancelled = true;
        }
    }
    if (verify_cancelled) {
        ctx.cancelled_any = true;
        rollback_compressor_after_verify(comp_ckpts, ctx.cur_pos, 1);
        token_history_.resize(saved_hist_len);
        ctx.next_tok = cfg_.eos_token_id;
        out_stop_decode_loop = true;
        return true;
    }

    token_history_.resize(saved_hist_len);
    finalize_tree_2branch_commit(branch_a, branch_b_is_copy, comp_ckpts, ev.acc_a, ev.acc_b,
                                 ev.bonus_a, ev.bonus_b, params, on_token, should_stop,
                                 ctx, out_stop_decode_loop);
    return true;
}

void DeepSeekV41Model::finalize_tree_2branch_commit(
    const std::vector<int32_t>& branch_a,
    bool branch_b_is_copy,
    const std::vector<CompressorCheckpoint>& comp_ckpts,
    int acc_a,
    int acc_b,
    int32_t bonus_a,
    int32_t bonus_b,
    const GenerationParams& params,
    const std::function<void(int32_t)>& on_token,
    const std::function<bool()>& should_stop,
    GenerateCtx& ctx,
    bool& out_stop_decode_loop) {
    auto& ts = *tree_spec_;
    const int p = ts.shared_p;
    const bool b_wins = (acc_b > acc_a);
    const int win_acc = b_wins ? acc_b : acc_a;
    const int32_t win_bonus = b_wins ? bonus_b : bonus_a;

    if (static_cast<int>(token_history_.size()) < ctx.cur_pos + 1 + win_acc) {
        token_history_.resize(static_cast<size_t>(ctx.cur_pos + 1 + win_acc));
    }
    token_history_[static_cast<size_t>(ctx.cur_pos)] = ctx.next_tok;

    bool stopped_1rank = false;
    int emitted = 0;
    for (int i = 0; i < win_acc; ++i) {
        const int32_t tok = (i < p || !b_wins) ? branch_a[static_cast<size_t>(i)]
                                               : ts.hist_b[static_cast<size_t>(i - p)];
        token_history_[static_cast<size_t>(ctx.cur_pos + 1 + i)] = tok;
        ctx.output.push_back(tok);
        ++emitted;
        if (on_token) on_token(tok);
        if (comm_->world_size() == 1 && should_stop && should_stop()) {
            stopped_1rank = true;
            ctx.cancelled_any = true;
            break;
        }
    }

    const int commit_acc = stopped_1rank ? emitted : win_acc;
    if (b_wins) {
        ctx.total_accepted += std::min(p, commit_acc);
        if (branch_b_is_copy) ctx.total_copy_accepted += std::max(0, commit_acc - p);
        else ctx.total_accepted += std::max(0, commit_acc - p);
        commit_tree_branch_b_kv(commit_acc, ctx.use_spec, ctx.mh_stride);
    } else {
        ctx.total_accepted += commit_acc;
        if (branch_b_is_copy && commit_acc <= p) ctx.copy_cooldown = 4;
        rollback_compressor_after_verify(comp_ckpts, ctx.cur_pos, 1 + commit_acc);
    }

    if (stopped_1rank) {
        out_stop_decode_loop = true;
        return;
    }
    if (params.dspark_adaptive && ctx.eff_conf_thresh >= 0.0f) {
        detail::update_adaptive_dspark_thresh(
            ctx.ema_accept_rate, ctx.eff_conf_thresh, acc_a, static_cast<int>(branch_a.size()));
    }
    if (static_cast<int>(ctx.output.size()) < ctx.eff_max_new && ctx.output.back() != cfg_.eos_token_id) {
        ctx.output.push_back(win_bonus);
        if (on_token) on_token(win_bonus);
    }
    ctx.next_tok = ctx.output.back();
    const int old_cur_pos = ctx.cur_pos;
    const int advance = 1 + win_acc;
    const int end_pos = old_cur_pos + advance;
    const bool will_continue = (static_cast<int>(ctx.output.size()) < ctx.eff_max_new &&
                                end_pos < cfg_.runtime_max_seq_len &&
                                ctx.next_tok != cfg_.eos_token_id);
    seed_dspark_after_decode_step(old_cur_pos, advance, will_continue, ctx);
    ctx.cur_pos = end_pos;
    token_history_.resize(static_cast<size_t>(ctx.cur_pos));
    if (static_cast<int>(image_mask_history_.size()) > ctx.cur_pos) {
        image_mask_history_.resize(static_cast<size_t>(ctx.cur_pos));
    }
}

}  // namespace spark
