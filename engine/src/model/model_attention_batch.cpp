#include "model_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace spark {

namespace {

void update_slot_cand_mask_and_merge_mode(const ModelConfig& cfg, int layer_id, int seqlen, int start_pos,
                                          int ratio, int comp_len, int comp_topk, int cand_cap,
                                          const float* idx_sc, GpuBuffer& cand_mask_buf, int& cand_width,
                                          int& cand_seqlen, int& topk_seqlen, int& topk_comp_k,
                                          const uint8_t*& out_cand_mask, int& out_merge_mode,
                                          cudaStream_t stream) {
    const bool need_cand = (comp_len > cand_cap && cfg.candidate_block_size > 0 && cfg.candidate_topk_blocks > 0);
    const bool is_cand_src = (layer_id == cfg.candidate_source_layer_id);
    bool uses_cand = (need_cand && cfg.candidate_source_layer_id >= 0 &&
                      layer_id > cfg.candidate_source_layer_id &&
                      cand_width == comp_len && cand_seqlen == seqlen);
    if (is_cand_src && need_cand) {
        const size_t need_cm = static_cast<size_t>(seqlen) * detail::cand_mask_row_bytes(comp_len, cfg.candidate_block_size);
        if (cand_mask_buf.bytes() < need_cm) cand_mask_buf.allocate(need_cm);
        kernels::launch_csa2_gpu_cand_blocks(idx_sc, cand_mask_buf.as<uint8_t>(), seqlen, comp_len,
                                             start_pos, ratio, cfg.candidate_block_size,
                                             cfg.candidate_topk_blocks, stream);
        cand_width = comp_len;
        cand_seqlen = seqlen;
        uses_cand = true;
    }
    out_cand_mask = uses_cand ? cand_mask_buf.as<uint8_t>() : nullptr;
    out_merge_mode = 0;
    topk_seqlen = seqlen;
    topk_comp_k = comp_topk;
}

}  // namespace

int DeepSeekV41Model::attn_batch_check_fast_path(int layer_id, int total_tokens,
                                                 const std::vector<BatchSlice>& slices,
                                                 const std::vector<int>& offsets) const {
    const int ratio = cfg_.compress_ratio(layer_id);
    const bool is_kv_src = (ratio > 0 && cfg_.is_kv_source(layer_id));
    bool can_batch = (cfg_.head_dim > 0 && cfg_.head_dim <= 512 &&
                      (ratio == 0 || ratio == 1 || ratio == 2) &&
                      (!is_kv_src || (cfg_.head_dim >= 16 && (cfg_.head_dim % 16 == 0))) &&
                      offsets.size() == slices.size());
    int n_active = 0, check_cursor = 0;
    uint64_t seen_slots_lo = 0ULL;
    for (size_t si = 0; si < slices.size() && can_batch; ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        if (offsets[si] != check_cursor || sl.slot_idx < 0 ||
            sl.slot_idx >= static_cast<int>(batch_slots_.size()) || sl.slot_idx >= 64 ||
            ((seen_slots_lo >> sl.slot_idx) & 1ULL) != 0ULL) {
            return 0;
        }
        seen_slots_lo |= (1ULL << sl.slot_idx);
        if (len >= 16 || (is_kv_src && ratio == 2 && batch_slots_[sl.slot_idx].kv_caches[layer_id].comp_kv_ring_dev.bytes() == 0)) {
            return 0;
        }
        check_cursor += len;
        ++n_active;
    }
    return (can_batch && check_cursor == total_tokens && n_active > 0) ? n_active : 0;
}

__nv_bfloat16* DeepSeekV41Model::attn_batch_compute_comp_latents(
    int layer_id, int total_tokens, int n_active, int ratio, const __nv_bfloat16* x_norm,
    const std::vector<BatchSlice>& slices, const std::vector<int>& offsets, int& out_total_new_groups) {
    out_total_new_groups = 0;
    for (const auto& sl : slices) {
        if (sl.tokens.empty()) continue;
        auto& slot = batch_slots_[sl.slot_idx];
        slot.active_kv_source_layer = layer_id;
        slot.shared_topk_seqlen = 0;
        slot.shared_topk_sw_k = 0;
        slot.shared_topk_comp_k = 0;
        slot.shared_topk_sw_len = 0;
    }
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* comp_wkv = weights_->find(pfx + "compressor.wkv.weight");
    if (!comp_wkv) return nullptr;

    for (const auto& sl : slices) {
        const int len = static_cast<int>(sl.tokens.size());
        if (len > 0) out_total_new_groups += (ratio == 1) ? len : (((sl.start_pos + len) / 2) - (sl.start_pos / 2));
    }
    if (ratio == 1) {
        auto* comp_lat_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
        kernels::launch_linear(x_norm, *comp_wkv, comp_lat_all, total_tokens, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        return comp_lat_all;
    }

    auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
    auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
    kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, total_tokens, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "compressor.wgate.weight"), raw_sc,
                                   total_tokens, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    __nv_bfloat16* comp_lat_all = (out_total_new_groups > 0)
        ? scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(out_total_new_groups) * cfg_.head_dim)
        : nullptr;
    const size_t pool_bytes = static_cast<size_t>(n_active) * sizeof(kernels::BatchCompPoolR2Desc);
    auto* h_pool = reinterpret_cast<kernels::BatchCompPoolR2Desc*>(alloc_batch_host_staging(pool_bytes));
    auto* d_pool = scratch_.alloc<kernels::BatchCompPoolR2Desc>(n_active);
    int ai = 0, g_off = 0;
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        auto& kc = batch_slots_[sl.slot_idx].kv_caches[layer_id];
        const int ng = ((sl.start_pos + len) / 2) - (sl.start_pos / 2);
        h_pool[ai++] = kernels::BatchCompPoolR2Desc{
            kc.comp_kv_ring_dev.as<float>(), kc.comp_score_ring_dev.as<float>(), offsets[si], len, sl.start_pos, g_off};
        g_off += ng;
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_pool, h_pool, pool_bytes, cudaMemcpyHostToDevice, stream_));
    kernels::launch_csa2_batched_compressor_pool_r2(raw_kv, raw_sc, d_pool, comp_lat_all, n_active, cfg_.head_dim, stream_);
    return comp_lat_all;
}

void DeepSeekV41Model::attn_batch_scatter_comp_groups(
    int layer_id, int total_new_groups, int ratio, const __nv_bfloat16* comp_lat_all,
    const float* cos_tbl, const float* sin_tbl, const std::vector<BatchSlice>& slices) {
    if (total_new_groups <= 0 || !comp_lat_all) return;
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* idx_wk = weights_->find(pfx + "indexer.wk.weight");
    const size_t sdesc_bytes = static_cast<size_t>(total_new_groups) * sizeof(kernels::BatchCompGroupScatterDesc);
    const size_t gpos_bytes = static_cast<size_t>(total_new_groups) * sizeof(int32_t);
    uint8_t* h_cg = alloc_batch_host_staging(sdesc_bytes + gpos_bytes);
    uint8_t* d_cg = scratch_.alloc<uint8_t>(sdesc_bytes + gpos_bytes);
    auto* h_sdesc = reinterpret_cast<kernels::BatchCompGroupScatterDesc*>(h_cg);
    auto* h_gpos = reinterpret_cast<int32_t*>(h_cg + sdesc_bytes);
    auto* d_sdesc = reinterpret_cast<kernels::BatchCompGroupScatterDesc*>(d_cg);
    auto* d_gpos = reinterpret_cast<int32_t*>(d_cg + sdesc_bytes);

    int g_cur = 0;
    for (const auto& sl : slices) {
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        auto& kc = batch_slots_[sl.slot_idx].kv_caches[layer_id];
        const int ng = (ratio == 1) ? len : (((sl.start_pos + len) / 2) - (sl.start_pos / 2));
        const int base_g = kc.comp_len;
        if (ng > 0 && detail::ensure_comp_kv_capacity(kc, cfg_, ratio, rope_len_, idx_wk != nullptr,
                                                      base_g, ng, stream_, "run_attention_kv_batch")) {
            invalidate_decode_graphs();
        }
        for (int g = 0; g < ng; ++g) {
            const int dst_g = base_g + g;
            h_gpos[g_cur] = dst_g * ratio;
            h_sdesc[g_cur++] = kernels::BatchCompGroupScatterDesc{
                kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(dst_g) * (cfg_.head_dim / 2),
                kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(dst_g) * (cfg_.head_dim / 16),
                idx_wk ? static_cast<void*>(kc.index_k.as<uint8_t>() + static_cast<size_t>(dst_g) * detail::index_k_row_bytes(cfg_)) : nullptr, 0ULL};
        }
        kc.comp_len += ng;
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_cg, h_cg, sdesc_bytes + gpos_bytes, cudaMemcpyHostToDevice, stream_));

    auto* lat_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.head_dim);
    detail::launch_rmsnorm_tensor(comp_lat_all, weights_->get(pfx + "compressor.norm.weight"),
                                  lat_norm, total_new_groups, cfg_.head_dim, cfg_.rms_norm_eps, stream_);

    const bool use_mxf4_idx = detail::use_mxf4_index_k(cfg_);
    const void* idx_k_packed = nullptr;
    if (idx_wk) {
        auto* idx_k_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.index_head_dim);
        auto* idx_k_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.index_head_dim);
        void* idx_k_out = use_mxf4_idx
            ? static_cast<void*>(scratch_.alloc<uint8_t>(static_cast<size_t>(total_new_groups) * kernels::kIndexMxf4RowBytes))
            : static_cast<void*>(idx_k_norm);
        detail::project_indexer_k(cfg_, *idx_wk, weights_->get(pfx + "indexer.k_norm.weight"), lat_norm,
                                  d_gpos, cos_tbl, sin_tbl, idx_k_raw, idx_k_norm, idx_k_out,
                                  total_new_groups, rope_len_, stream_);
        idx_k_packed = idx_k_out;
    }
    kernels::launch_apply_rope_tail(lat_norm, cos_tbl, sin_tbl, d_gpos, total_new_groups, 1,
                                    cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    kernels::launch_csa2_batched_pack_scatter_kv(
        lat_norm, idx_k_packed, d_sdesc, total_new_groups, cfg_.head_dim, cfg_.index_head_dim, stream_, use_mxf4_idx);
}

float* DeepSeekV41Model::attn_batch_compute_indexer_scores(
    int layer_id, int total_tokens, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
    const int32_t* pos_dev, const float* cos_tbl, const float* sin_tbl,
    const std::vector<BatchSlice>& slices, const std::vector<int>& offsets) {
    const int ratio = cfg_.compress_ratio(layer_id);
    if (ratio <= 0 || !cfg_.is_index_source(layer_id)) return nullptr;
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* idx_wqb = weights_->find(pfx + "indexer.wq_b.weight");
    const auto* idx_wp  = weights_->find(pfx + "indexer.weights_proj.weight");
    if (!idx_wqb || !idx_wp) return nullptr;

    const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                             ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks) : INT32_MAX;
    size_t total_idx_sc_elems = 0;
    for (const auto& sl : slices) {
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        const auto& slot = batch_slots_[sl.slot_idx];
        if (slot.active_kv_source_layer >= 0) {
            const int cl = slot.kv_caches[slot.active_kv_source_layer].comp_len;
            if (cl > cfg_.index_topk || cl > cand_cap) total_idx_sc_elems += static_cast<size_t>(len) * cl;
        }
    }
    if (total_idx_sc_elems == 0) return nullptr;

    const int n_idx_local_h = static_cast<int>(idx_wp->shape[0]);
    const bool use_mxf4_idx = detail::use_mxf4_index_k(cfg_);
    auto* idx_q_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * n_idx_local_h * cfg_.index_head_dim);
    auto* idx_w_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * n_idx_local_h);
    auto* idx_sc_cat = scratch_.alloc<float>(total_idx_sc_elems);
    detail::project_indexer_qw(cfg_, *idx_wqb, *idx_wp, x_norm, qr_norm, cos_tbl, sin_tbl, pos_dev,
                               idx_q_all, idx_w_all, total_tokens, n_idx_local_h, rope_len_, stream_,
                               nullptr, nullptr, /*skip_fp4_inplace=*/use_mxf4_idx);
    uint8_t* idx_q80_all = nullptr;
    if (use_mxf4_idx) {
        idx_q80_all = scratch_.alloc<uint8_t>(static_cast<size_t>(total_tokens) * n_idx_local_h * kernels::kIndexMxf4RowBytes);
        kernels::launch_pack_mxfp4_index_128(idx_q_all, idx_q80_all, total_tokens * n_idx_local_h, stream_);
    }
    const float hw_scale = 1.0f / (std::sqrt(static_cast<float>(cfg_.index_head_dim)) *
                                   std::sqrt(static_cast<float>(cfg_.index_n_heads)));
    size_t sc_off = 0;
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0 || batch_slots_[sl.slot_idx].active_kv_source_layer < 0) continue;
        auto& src_kc = batch_slots_[sl.slot_idx].kv_caches[batch_slots_[sl.slot_idx].active_kv_source_layer];
        const int cl = src_kc.comp_len;
        if (cl > cfg_.index_topk || cl > cand_cap) {
            if (use_mxf4_idx) {
                kernels::launch_csa2_indexer_scores_mxf4(
                    idx_q80_all + static_cast<size_t>(offsets[si]) * n_idx_local_h * kernels::kIndexMxf4RowBytes,
                    src_kc.index_k.as<uint8_t>(), idx_w_all + static_cast<size_t>(offsets[si]) * n_idx_local_h,
                    idx_sc_cat + sc_off, len, cl, n_idx_local_h, hw_scale, stream_);
            } else {
                kernels::launch_csa2_indexer_scores(
                    idx_q_all + static_cast<size_t>(offsets[si]) * n_idx_local_h * cfg_.index_head_dim,
                    src_kc.index_k.as<__nv_bfloat16>(), idx_w_all + static_cast<size_t>(offsets[si]) * n_idx_local_h,
                    idx_sc_cat + sc_off, len, cl, n_idx_local_h, cfg_.index_head_dim, hw_scale, stream_);
            }
            sc_off += static_cast<size_t>(len) * cl;
        }
    }
    if (tp_attn_ && n_idx_local_h < cfg_.index_n_heads) {
        comm_->all_reduce_sum_f32(idx_sc_cat, total_idx_sc_elems, stream_);
    }
    return idx_sc_cat;
}

void DeepSeekV41Model::attn_batch_prepare_slot_comp(
    int layer_id, int len, int start_pos, int ratio, int cand_cap, bool has_idx_weights,
    const float* idx_sc_cat, size_t& sc_off, SeqKVState& slot, const uint8_t*& comp_fp4_ptr,
    const uint8_t*& comp_sc_ptr, int& comp_len, int& comp_topk, int& merge_mode,
    const float*& slice_idx_sc, const uint8_t*& slice_cand_mask) {
    if (ratio <= 0 || slot.active_kv_source_layer < 0) return;
    auto& src_kc = slot.kv_caches[slot.active_kv_source_layer];
    comp_len = src_kc.comp_len;
    if (comp_len <= 0) return;

    comp_fp4_ptr = src_kc.comp_kv_fp4.as<uint8_t>();
    comp_sc_ptr = src_kc.comp_kv_scale.as<uint8_t>();
    comp_topk = std::min(cfg_.index_topk, comp_len);
    if (idx_sc_cat && has_idx_weights && (comp_len > cfg_.index_topk || comp_len > cand_cap)) {
        slice_idx_sc = idx_sc_cat + sc_off;
        sc_off += static_cast<size_t>(len) * comp_len;
        update_slot_cand_mask_and_merge_mode(
            cfg_, layer_id, len, start_pos, ratio, comp_len, comp_topk, cand_cap, slice_idx_sc,
            slot.shared_cand_mask_dev, slot.shared_candidates_width, slot.shared_cand_seqlen,
            slot.shared_topk_seqlen, slot.shared_topk_comp_k, slice_cand_mask, merge_mode, stream_);
    } else if (slot.shared_topk_seqlen == len && slot.shared_topk_comp_k == comp_topk) {
        merge_mode = 1;
    } else {
        merge_mode = 2;
        slot.shared_topk_seqlen = len;
        slot.shared_topk_comp_k = comp_topk;
    }
}

void DeepSeekV41Model::attn_batch_dispatch_sparse(
    int layer_id, int total_tokens, int n_active, const __nv_bfloat16* q, const __nv_bfloat16* kv_norm,
    const float* idx_sc_cat, __nv_bfloat16* attn_o, const std::vector<BatchSlice>& slices,
    const std::vector<int>& offsets) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    const bool has_idx_weights = (ratio > 0 && cfg_.is_index_source(layer_id) &&
                                  weights_->find(pfx + "indexer.wq_b.weight") != nullptr &&
                                  weights_->find(pfx + "indexer.weights_proj.weight") != nullptr);
    const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                             ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks) : INT32_MAX;

    const size_t sw_bytes = static_cast<size_t>(n_active) * sizeof(kernels::BatchSwSliceDesc);
    const size_t tok_bytes = static_cast<size_t>(total_tokens) * sizeof(kernels::BatchAttnTokenDesc);
    uint8_t* h_st = alloc_batch_host_staging(sw_bytes + tok_bytes);
    uint8_t* d_st = scratch_.alloc<uint8_t>(sw_bytes + tok_bytes);
    auto* h_sw_descs = reinterpret_cast<kernels::BatchSwSliceDesc*>(h_st);
    auto* h_tok_descs = reinterpret_cast<kernels::BatchAttnTokenDesc*>(h_st + sw_bytes);
    auto* d_sw_descs = reinterpret_cast<kernels::BatchSwSliceDesc*>(d_st);
    auto* d_tok_descs = reinterpret_cast<kernels::BatchAttnTokenDesc*>(d_st + sw_bytes);

    int ai = 0, max_total_topk = 0;
    size_t sc_off = 0;
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        const int off = offsets[si];
        auto& slot = batch_slots_[sl.slot_idx];
        auto& kc = slot.kv_caches[layer_id];

        const __nv_bfloat16* sw_kv_ptr = kc.window_kv.as<__nv_bfloat16>();
        __nv_bfloat16* sw_lin_ptr = nullptr;
        int sw_len = win_cap, sw_hist_len = -1, hist_len = 0;
        if (sl.start_pos == 0) {
            sw_kv_ptr = kv_norm + static_cast<size_t>(off) * cfg_.head_dim;
            sw_len = len;
            sw_hist_len = 0;
        } else if (len > 1) {
            hist_len = std::min(sl.start_pos, win - 1);
            sw_lin_ptr = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(hist_len + len) * cfg_.head_dim);
            sw_kv_ptr = sw_lin_ptr;
            sw_len = hist_len + len;
            sw_hist_len = hist_len;
        }
        h_sw_descs[ai++] = kernels::BatchSwSliceDesc{kc.window_kv.as<__nv_bfloat16>(), sw_lin_ptr, off, len, sl.start_pos, hist_len};

        const int sw_topk = (sw_hist_len >= 0) ? std::min(sw_len, win) : win;
        const uint8_t *comp_fp4_ptr = nullptr, *comp_sc_ptr = nullptr, *slice_cand_mask = nullptr;
        const float* slice_idx_sc = nullptr;
        int comp_len = 0, comp_topk = 0, merge_mode = 2;
        attn_batch_prepare_slot_comp(layer_id, len, sl.start_pos, ratio, cand_cap, has_idx_weights,
                                     idx_sc_cat, sc_off, slot, comp_fp4_ptr, comp_sc_ptr,
                                     comp_len, comp_topk, merge_mode, slice_idx_sc, slice_cand_mask);
        slot.shared_topk_sw_k = sw_topk;
        slot.shared_topk_sw_len = sw_len;

        const int slot_total_topk = sw_topk + comp_topk;
        max_total_topk = std::max(max_total_topk, slot_total_topk);
        const size_t need_topk_bytes = static_cast<size_t>(len) * std::max(1, slot_total_topk) * sizeof(int32_t);
        if (slot.shared_topk_idxs_dev.bytes() < need_topk_bytes) slot.shared_topk_idxs_dev.allocate(need_topk_bytes);
        int32_t* slot_topk_base = slot.shared_topk_idxs_dev.as<int32_t>();

        const size_t cm_row_bytes = detail::cand_mask_row_bytes(comp_len, cfg_.candidate_block_size);
        for (int s = 0; s < len; ++s) {
            h_tok_descs[off + s] = kernels::BatchAttnTokenDesc{
                sw_kv_ptr, comp_fp4_ptr, comp_sc_ptr,
                slice_idx_sc ? (slice_idx_sc + static_cast<size_t>(s) * comp_len) : nullptr,
                slice_cand_mask ? (slice_cand_mask + static_cast<size_t>(s) * cm_row_bytes) : nullptr,
                slot_topk_base + static_cast<size_t>(s) * slot_total_topk,
                s, sl.start_pos, sw_len, sw_topk, comp_len, comp_topk, sw_hist_len, merge_mode};
        }
    }

    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_st, h_st, sw_bytes + tok_bytes, cudaMemcpyHostToDevice, stream_));
    kernels::launch_csa2_batched_sw_kv(kv_norm, d_sw_descs, n_active, cfg_.head_dim, win, win_cap, stream_);
    kernels::launch_csa2_batched_topk_merge(d_tok_descs, total_tokens, win, ratio, stream_, cfg_.candidate_block_size);

    const auto* sink_t = weights_->find(pfx + "attn_sink");
    kernels::launch_csa2_batched_sparse_attn(
        q, d_tok_descs, sink_t ? static_cast<const float*>(sink_t->data) : nullptr, attn_o,
        total_tokens, n_local_heads_, cfg_.head_dim, max_total_topk,
        1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);
}

void DeepSeekV41Model::run_attention_kv_batch(
    int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm, const __nv_bfloat16* q,
    const __nv_bfloat16* kv_norm, const int32_t* pos_dev, __nv_bfloat16* attn_o, int total_tokens,
    int n_local_heads, const std::vector<BatchSlice>& slices, const std::vector<int>& offsets) {
    if (total_tokens <= 0 || slices.empty()) return;
    const int n_active = attn_batch_check_fast_path(layer_id, total_tokens, slices, offsets);
    if (n_active <= 0) {
        // Sarathi mixed prefill+decode fast path: batch contiguous leading decode slices (len < 16) together!
        size_t dec_end_si = 0;
        int dec_tokens = 0;
        while (dec_end_si < slices.size() && slices[dec_end_si].tokens.size() < 16) {
            dec_tokens += static_cast<int>(slices[dec_end_si].tokens.size());
            ++dec_end_si;
        }
        size_t fallback_start = 0;
        if (dec_end_si >= 2 && dec_tokens > 0 && dec_end_si < slices.size()) {
            std::vector<BatchSlice> dec_slices(slices.begin(), slices.begin() + dec_end_si);
            std::vector<int> dec_offs(offsets.begin(), offsets.begin() + dec_end_si);
            const int dec_n_act = attn_batch_check_fast_path(layer_id, dec_tokens, dec_slices, dec_offs);
            if (dec_n_act >= 2) {
                const size_t dec_mark = scratch_.mark();
                const int ratio = cfg_.compress_ratio(layer_id);
                const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
                const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
                if (ratio > 0 && cfg_.is_kv_source(layer_id)) {
                    int ng = 0;
                    auto* lat = attn_batch_compute_comp_latents(layer_id, dec_tokens, dec_n_act, ratio, x_norm, dec_slices, dec_offs, ng);
                    attn_batch_scatter_comp_groups(layer_id, ng, ratio, lat, cos_tbl, sin_tbl, dec_slices);
                }
                float* idx_sc = attn_batch_compute_indexer_scores(layer_id, dec_tokens, x_norm, qr_norm, pos_dev, cos_tbl, sin_tbl, dec_slices, dec_offs);
                attn_batch_dispatch_sparse(layer_id, dec_tokens, dec_n_act, q, kv_norm, idx_sc, attn_o, dec_slices, dec_offs);
                scratch_.restore(dec_mark);
                fallback_start = dec_end_si;
            }
        }
        for (size_t si = fallback_start; si < slices.size(); ++si) {
            const auto& sl = slices[si];
            const int len = static_cast<int>(sl.tokens.size());
            if (len == 0) continue;
            const int off = offsets[si];
            SlotSwapGuard swap_guard(this, batch_slots_[sl.slot_idx]);
            const size_t kv_slice_mark = scratch_.mark();
            run_attention_kv_slice(
                layer_id, x_norm + static_cast<size_t>(off) * cfg_.hidden_size,
                qr_norm + static_cast<size_t>(off) * cfg_.q_lora_rank,
                q + static_cast<size_t>(off) * n_local_heads * cfg_.head_dim,
                kv_norm + static_cast<size_t>(off) * cfg_.head_dim, pos_dev + off,
                attn_o + static_cast<size_t>(off) * n_local_heads * cfg_.head_dim, len, sl.start_pos, n_local_heads);
            scratch_.restore(kv_slice_mark);
        }
        return;
    }
    const size_t batch_mark = scratch_.mark();
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    if (ratio > 0 && cfg_.is_kv_source(layer_id)) {
        int ng = 0;
        auto* lat = attn_batch_compute_comp_latents(layer_id, total_tokens, n_active, ratio, x_norm, slices, offsets, ng);
        attn_batch_scatter_comp_groups(layer_id, ng, ratio, lat, cos_tbl, sin_tbl, slices);
    }
    float* idx_sc = attn_batch_compute_indexer_scores(layer_id, total_tokens, x_norm, qr_norm, pos_dev, cos_tbl, sin_tbl, slices, offsets);
    attn_batch_dispatch_sparse(layer_id, total_tokens, n_active, q, kv_norm, idx_sc, attn_o, slices, offsets);
    scratch_.restore(batch_mark);
}

}  // namespace spark
