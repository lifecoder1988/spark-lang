#include "model_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spark {

namespace {

void allreduce_tp2_indexer_qw(Communicator& comm, ScratchArena& scratch, const ModelConfig& cfg,
                              int rows, int n_idx_local_h, __nv_bfloat16*& inout_q,
                              __nv_bfloat16*& inout_w, cudaStream_t stream) {
    const int full_h = cfg.index_n_heads;
    const int idx_d = cfg.index_head_dim;
    const size_t q_elems = static_cast<size_t>(rows) * full_h * idx_d;
    const size_t w_elems = static_cast<size_t>(rows) * full_h;
    auto* qw_full = scratch.alloc<__nv_bfloat16>(q_elems + w_elems);
    SPARK_CUDA_CHECK(cudaMemsetAsync(qw_full, 0, (q_elems + w_elems) * sizeof(__nv_bfloat16), stream));
    __nv_bfloat16* q_full = qw_full;
    __nv_bfloat16* w_full = qw_full + q_elems;

    const size_t q_loc_row_b = static_cast<size_t>(n_idx_local_h) * idx_d * sizeof(__nv_bfloat16);
    const size_t q_full_row_b = static_cast<size_t>(full_h) * idx_d * sizeof(__nv_bfloat16);
    const size_t w_loc_row_b = static_cast<size_t>(n_idx_local_h) * sizeof(__nv_bfloat16);
    const size_t w_full_row_b = static_cast<size_t>(full_h) * sizeof(__nv_bfloat16);
    const int r = comm.rank();

    SPARK_CUDA_CHECK(cudaMemcpy2DAsync(
        reinterpret_cast<uint8_t*>(q_full) + static_cast<size_t>(r) * q_loc_row_b, q_full_row_b,
        inout_q, q_loc_row_b, q_loc_row_b, static_cast<size_t>(rows), cudaMemcpyDeviceToDevice, stream));
    SPARK_CUDA_CHECK(cudaMemcpy2DAsync(
        reinterpret_cast<uint8_t*>(w_full) + static_cast<size_t>(r) * w_loc_row_b, w_full_row_b,
        inout_w, w_loc_row_b, w_loc_row_b, static_cast<size_t>(rows), cudaMemcpyDeviceToDevice, stream));
    comm.all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(qw_full), q_elems + w_elems, stream);
    inout_q = q_full;
    inout_w = w_full;
}

}  // namespace

void DeepSeekV41Model::attn_update_sliding_window(LayerKVCache& kc, const __nv_bfloat16* kv_norm,
                                                  int seqlen, int start_pos, const __nv_bfloat16*& out_sw_kv,
                                                  int& out_sw_len, int& out_sw_hist_len,
                                                  bool pyramid_sliced) {
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    const int ring_keep = std::min(win_cap, win + 4);
    const size_t row_bytes = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);

    auto write_ring_tail = [&](int write_start, int write_n, int w_slot) {
        const int w_first = std::min(write_n, win_cap - w_slot);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(w_slot) * cfg_.head_dim,
                                         kv_norm + static_cast<size_t>(write_start) * cfg_.head_dim,
                                         static_cast<size_t>(w_first) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        if (write_n > w_first) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.as<__nv_bfloat16>(),
                                             kv_norm + static_cast<size_t>(write_start + w_first) * cfg_.head_dim,
                                             static_cast<size_t>(write_n - w_first) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    };

    if (pyramid_sliced) {
        const int write_n = std::min(seqlen, ring_keep);
        const int write_start = seqlen - write_n;
        write_ring_tail(write_start, write_n, (start_pos + write_start) % win_cap);
        out_sw_kv = kv_norm;
        out_sw_len = seqlen;
        out_sw_hist_len = 0;
        return;
    }
    if (start_pos == 0) {
        if (seqlen <= win_cap) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.data(), kv_norm, static_cast<size_t>(seqlen) * row_bytes,
                                             cudaMemcpyDeviceToDevice, stream_));
        } else {
            const int write_start = seqlen - ring_keep;
            write_ring_tail(write_start, ring_keep, write_start % win_cap);
        }
        out_sw_kv = kv_norm;
        out_sw_len = seqlen;
        out_sw_hist_len = 0;
        return;
    }
    if (seqlen <= std::min(kMaxGraphM, std::max(1, win_cap - win + 1))) {
        kernels::launch_write_sw_kv_ring(kv_norm, kc.window_kv.as<__nv_bfloat16>(),
                                         pos_dev_.as<int32_t>(), seqlen, win_cap, cfg_.head_dim, stream_);
        out_sw_kv = kc.window_kv.as<__nv_bfloat16>();
        out_sw_len = win_cap;
        out_sw_hist_len = -1;
        return;
    }

    const int hist_len = std::min(start_pos, win - 1);
    auto* sw_lin = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(hist_len + seqlen) * cfg_.head_dim);
    if (hist_len > 0) {
        const int h_start = (start_pos - hist_len) % win_cap;
        const int first_chunk = std::min(hist_len, win_cap - h_start);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin, kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                                         static_cast<size_t>(first_chunk) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        if (hist_len > first_chunk) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin + static_cast<size_t>(first_chunk) * cfg_.head_dim,
                                             kc.window_kv.as<__nv_bfloat16>(),
                                             static_cast<size_t>(hist_len - first_chunk) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    }
    SPARK_CUDA_CHECK(cudaMemcpyAsync(sw_lin + static_cast<size_t>(hist_len) * cfg_.head_dim,
                                     kv_norm, static_cast<size_t>(seqlen) * row_bytes, cudaMemcpyDeviceToDevice, stream_));

    const int keep_cap = (seqlen <= kMaxGraphM) ? std::max(win, win_cap - hist_len)
                                                : std::min(ring_keep, std::max(win, win_cap - hist_len));
    const int write_start = std::max(0, seqlen - keep_cap);
    write_ring_tail(write_start, seqlen - write_start, (start_pos + write_start) % win_cap);
    out_sw_kv = sw_lin;
    out_sw_len = hist_len + seqlen;
    out_sw_hist_len = hist_len;
}

int DeepSeekV41Model::attn_pool_compressor_host(LayerKVCache& kc, const __nv_bfloat16* x_norm,
                                                const MappedTensor& comp_wkv, const MappedTensor& comp_wgate,
                                                __nv_bfloat16* comp_lat, int seqlen, int start_pos, int ratio) {
    auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    kernels::launch_linear_f32_out(x_norm, comp_wkv, raw_kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    kernels::launch_linear_f32_out(x_norm, comp_wgate, raw_sc, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<float> h_kv(static_cast<size_t>(seqlen) * cfg_.head_dim);
    std::vector<float> h_sc(static_cast<size_t>(seqlen) * cfg_.head_dim);
    SPARK_CUDA_CHECK(cudaMemcpy(h_kv.data(), raw_kv, h_kv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    SPARK_CUDA_CHECK(cudaMemcpy(h_sc.data(), raw_sc, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (ratio == 2 && kc.comp_kv_ring_dev.bytes() > 0 && start_pos > 0 && (start_pos & 1) == 1) {
        const size_t roff = static_cast<size_t>((start_pos - 1) & 31) * cfg_.head_dim;
        SPARK_CUDA_CHECK(cudaMemcpy(kc.comp_kv_state.data(), kc.comp_kv_ring_dev.as<float>() + roff,
                                    static_cast<size_t>(cfg_.head_dim) * sizeof(float), cudaMemcpyDeviceToHost));
        SPARK_CUDA_CHECK(cudaMemcpy(kc.comp_score_state.data(), kc.comp_score_ring_dev.as<float>() + roff,
                                    static_cast<size_t>(cfg_.head_dim) * sizeof(float), cudaMemcpyDeviceToHost));
    }

    int new_groups = 0;
    std::vector<uint16_t> pooled_bf16;
    for (int s = 0; s < seqlen; ++s) {
        const int gpos = start_pos + s;
        const int slot = gpos % ratio;
        std::memcpy(kc.comp_kv_state.data() + static_cast<size_t>(slot) * cfg_.head_dim,
                    h_kv.data() + static_cast<size_t>(s) * cfg_.head_dim, cfg_.head_dim * sizeof(float));
        std::memcpy(kc.comp_score_state.data() + static_cast<size_t>(slot) * cfg_.head_dim,
                    h_sc.data() + static_cast<size_t>(s) * cfg_.head_dim, cfg_.head_dim * sizeof(float));
        if ((gpos + 1) % ratio == 0) {
            const size_t old_sz = pooled_bf16.size();
            pooled_bf16.resize(old_sz + cfg_.head_dim);
            for (int d = 0; d < cfg_.head_dim; ++d) {
                float mx = -1e30f;
                for (int r = 0; r < ratio; ++r) mx = std::max(mx, kc.comp_score_state[r * cfg_.head_dim + d]);
                float denom = 0.0f, acc = 0.0f;
                for (int r = 0; r < ratio; ++r) {
                    const float e = std::exp(kc.comp_score_state[r * cfg_.head_dim + d] - mx);
                    denom += e;
                    acc += e * kc.comp_kv_state[r * cfg_.head_dim + d];
                }
                pooled_bf16[old_sz + d] = detail::f32_to_bf16(acc / std::max(denom, 1e-30f));
            }
            ++new_groups;
        }
    }
    if (ratio == 2 && kc.comp_kv_ring_dev.bytes() > 0 && ((start_pos + seqlen) & 1) == 1) {
        const size_t roff = static_cast<size_t>((start_pos + seqlen - 1) & 31) * cfg_.head_dim;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_kv_ring_dev.as<float>() + roff,
                                         h_kv.data() + static_cast<size_t>(seqlen - 1) * cfg_.head_dim,
                                         cfg_.head_dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.comp_score_ring_dev.as<float>() + roff,
                                         h_sc.data() + static_cast<size_t>(seqlen - 1) * cfg_.head_dim,
                                         cfg_.head_dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    if (new_groups > 0) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(comp_lat, pooled_bf16.data(), pooled_bf16.size() * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice, stream_));
    }
    return new_groups;
}

void DeepSeekV41Model::attn_update_kv_source_compressor(int layer_id, const __nv_bfloat16* x_norm,
                                                        const int32_t* pos_dev, const float* cos_tbl, const float* sin_tbl,
                                                        int seqlen, int start_pos, int ratio) {
    active_kv_source_layer_ = layer_id;
    shared_topk_seqlen_ = 0;
    shared_topk_sw_k_ = 0;
    shared_topk_comp_k_ = 0;
    shared_topk_sw_len_ = 0;
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* comp_wkv = weights_->find(pfx + "compressor.wkv.weight");
    if (!comp_wkv) return;

    auto& kc = kv_caches_[layer_id];
    const size_t comp_tmp_mark = scratch_.mark();
    int new_groups = 0;
    auto* comp_lat = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    if (ratio == 1) {
        kernels::launch_linear(x_norm, *comp_wkv, comp_lat, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        new_groups = seqlen;
    } else if (ratio == 2 && kc.comp_kv_ring_dev.bytes() > 0) {
        auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
        auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
        kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "compressor.wgate.weight"), raw_sc, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        kernels::launch_compressor_pool_r2(raw_kv, raw_sc, kc.comp_kv_ring_dev.as<float>(), kc.comp_score_ring_dev.as<float>(),
                                           comp_lat, seqlen, start_pos, cfg_.head_dim, stream_);
        new_groups = ((start_pos + seqlen) / 2) - (start_pos / 2);
    } else {
        new_groups = attn_pool_compressor_host(kc, x_norm, *comp_wkv, weights_->get(pfx + "compressor.wgate.weight"),
                                               comp_lat, seqlen, start_pos, ratio);
    }
    if (new_groups <= 0) {
        scratch_.restore(comp_tmp_mark);
        return;
    }

    const int base_g = kc.comp_len;
    const auto* idx_wk = weights_->find(pfx + "indexer.wk.weight");
    if (detail::ensure_comp_kv_capacity(kc, cfg_, ratio, rope_len_, idx_wk != nullptr,
                                        base_g, new_groups, stream_, "run_attention_kv_slice")) {
        invalidate_decode_graphs();
    }

    auto* lat_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(new_groups) * cfg_.head_dim);
    detail::launch_rmsnorm_tensor(comp_lat, weights_->get(pfx + "compressor.norm.weight"),
                                  lat_norm, new_groups, cfg_.head_dim, cfg_.rms_norm_eps, stream_);

    const int32_t* gpos_dev = pos_dev;
    if (!(ratio == 1 && base_g == start_pos && new_groups == seqlen)) {
        std::vector<int32_t> gpos(new_groups);
        for (int g = 0; g < new_groups; ++g) gpos[g] = (base_g + g) * ratio;
        auto* gp_mut = scratch_.alloc<int32_t>(new_groups);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(gp_mut, gpos.data(), new_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        gpos_dev = gp_mut;
    }

    if (idx_wk) {
        auto* idx_k_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(new_groups) * cfg_.index_head_dim);
        uint8_t* idx_k_dst = kc.index_k.as<uint8_t>() + static_cast<size_t>(base_g) * detail::index_k_row_bytes(cfg_);
        __nv_bfloat16* idx_k_norm = detail::use_mxf4_index_k(cfg_)
            ? scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(new_groups) * cfg_.index_head_dim)
            : reinterpret_cast<__nv_bfloat16*>(idx_k_dst);
        detail::project_indexer_k(cfg_, *idx_wk, weights_->get(pfx + "indexer.k_norm.weight"), lat_norm,
                                  gpos_dev, cos_tbl, sin_tbl, idx_k_raw, idx_k_norm, idx_k_dst,
                                  new_groups, rope_len_, stream_);
    }
    kernels::launch_apply_rope_tail(lat_norm, cos_tbl, sin_tbl, gpos_dev, new_groups, 1,
                                    cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
    kernels::launch_pack_fp4_kv(lat_norm, kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(base_g) * (cfg_.head_dim / 2),
                                kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(base_g) * (cfg_.head_dim / 16),
                                new_groups, cfg_.head_dim, stream_);
    kc.comp_len += new_groups;
    scratch_.restore(comp_tmp_mark);
}

bool DeepSeekV41Model::attn_select_sparse_candidates(
    int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm, const int32_t* pos_dev,
    const float* cos_tbl, const float* sin_tbl, int seqlen, int start_pos, int ratio, int row_off,
    int sw_len, int sw_topk, int sw_hist_len, int32_t* topk_out,
    const uint8_t*& comp_fp4_ptr, const uint8_t*& comp_sc_ptr,
    int& comp_len, int& comp_topk, int& merge_mode, int& sw_len_delta) {
    sw_len_delta = 0;
    if (active_kv_source_layer_ < 0) return false;
    auto& src_kc = kv_caches_[active_kv_source_layer_];
    comp_len = src_kc.comp_len;
    if (comp_len <= 0) return false;

    comp_fp4_ptr = src_kc.comp_kv_fp4.as<uint8_t>();
    comp_sc_ptr  = src_kc.comp_kv_scale.as<uint8_t>();
    comp_topk = std::min(cfg_.index_topk, comp_len);
    const int full_end = row_off + seqlen;

    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const auto* idx_wqb = weights_->find(pfx + "indexer.wq_b.weight");
    const auto* idx_wp  = weights_->find(pfx + "indexer.weights_proj.weight");
    const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                             ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks) : INT32_MAX;
    const bool need_cand = (comp_len > cand_cap && cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0);
    if (cfg_.is_index_source(layer_id) && idx_wqb && idx_wp && (comp_len > cfg_.index_topk || need_cand)) {
        const int n_idx_local_h = static_cast<int>(idx_wp->shape[0]);
        const bool use_mxf4_idx = detail::use_mxf4_index_k(cfg_);
        auto* idx_q = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_idx_local_h * cfg_.index_head_dim);
        auto* idx_w = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_idx_local_h);
        detail::project_indexer_qw(cfg_, *idx_wqb, *idx_wp, x_norm, qr_norm, cos_tbl, sin_tbl, pos_dev,
                                   idx_q, idx_w, seqlen, n_idx_local_h, rope_len_, stream_,
                                   active_qr_fp8_, active_qr_sc_, /*skip_fp4_inplace=*/use_mxf4_idx);

        int eff_idx_h = n_idx_local_h;
        bool need_sc_ar = (tp_attn_ && n_idx_local_h < cfg_.index_n_heads);
        if (need_sc_ar && comm_->world_size() == 2 && n_idx_local_h * 2 == cfg_.index_n_heads &&
            ((comp_len >= 2048 && seqlen >= 32) || comp_len >= 4096)) {
            allreduce_tp2_indexer_qw(*comm_, scratch_, cfg_, seqlen, n_idx_local_h, idx_q, idx_w, stream_);
            eff_idx_h = cfg_.index_n_heads;
            need_sc_ar = false;
        }
        uint8_t* idx_q80 = nullptr;
        if (use_mxf4_idx) {
            idx_q80 = scratch_.alloc<uint8_t>(static_cast<size_t>(seqlen) * eff_idx_h * kernels::kIndexMxf4RowBytes);
            kernels::launch_pack_mxfp4_index_128(idx_q, idx_q80, seqlen * eff_idx_h, stream_);
        }

        const bool build_cand = (need_cand && layer_id == cfg_.candidate_source_layer_id);
        const bool align_super_cm = (build_cand && row_off == 0 && seqlen <= kMaxGraphM && use_mxf4_idx);
        const size_t cm_row_bytes = align_super_cm
            ? detail::cand_mask_row_bytes(detail::super_graph_comp_stride(comp_len), cfg_.candidate_block_size)
            : ((!build_cand && shared_candidates_row_bytes_ > 0 && shared_candidates_width_ == comp_len && shared_cand_seqlen_ == full_end)
                   ? shared_candidates_row_bytes_
                   : detail::cand_mask_row_bytes(comp_len, cfg_.candidate_block_size));
        uint8_t* base_cand_mask = nullptr;
        if (build_cand) {
            const size_t need_cm = static_cast<size_t>(full_end) * cm_row_bytes;
            if (shared_cand_mask_dev_.bytes() < need_cm) { invalidate_super_graphs(); shared_cand_mask_dev_.allocate(need_cm); }
            shared_candidates_width_ = comp_len; shared_cand_seqlen_ = full_end; shared_candidates_row_bytes_ = cm_row_bytes;
            base_cand_mask = shared_cand_mask_dev_.as<uint8_t>() + static_cast<size_t>(row_off) * cm_row_bytes;
        } else if (need_cand && cfg_.candidate_source_layer_id >= 0 && layer_id > cfg_.candidate_source_layer_id &&
                   shared_candidates_width_ == comp_len && shared_cand_seqlen_ == full_end) {
            base_cand_mask = shared_cand_mask_dev_.as<uint8_t>() + static_cast<size_t>(row_off) * cm_row_bytes;
        }
        const size_t scratch_free = (scratch_.capacity() > scratch_.used()) ? (scratch_.capacity() - scratch_.used()) : 0;
        const size_t max_idx_floats = std::min<size_t>(8ULL * 1024 * 1024, std::max<size_t>(static_cast<size_t>(comp_len), scratch_free / (2 * sizeof(float))));
        size_t max_rows_fit = max_idx_floats / static_cast<size_t>(comp_len);
        if (max_rows_fit >= 32) max_rows_fit &= ~size_t(31);
        else if (max_rows_fit >= 8) max_rows_fit &= ~size_t(7);
        const int strip_rows = std::min(seqlen, static_cast<int>(std::max<size_t>(1, max_rows_fit)));
        auto* idx_sc = scratch_.alloc<float>(static_cast<size_t>(strip_rows) * comp_len);
        const float hw_scale = 1.0f / (std::sqrt(static_cast<float>(cfg_.index_head_dim)) * std::sqrt(static_cast<float>(cfg_.index_n_heads)));
        const int total_topk = sw_topk + comp_topk;
        for (int s0 = 0; s0 < seqlen; s0 += strip_rows) {
            const int cs = std::min(strip_rows, seqlen - s0);
            uint8_t* strip_cm = base_cand_mask ? (base_cand_mask + static_cast<size_t>(s0) * cm_row_bytes) : nullptr;
            const uint8_t* skip_cm = (!build_cand && strip_cm != nullptr) ? strip_cm : nullptr;
            if (use_mxf4_idx) {
                kernels::launch_csa2_indexer_scores_mxf4(
                    idx_q80 + static_cast<size_t>(s0) * eff_idx_h * kernels::kIndexMxf4RowBytes,
                    src_kc.index_k.as<uint8_t>(), idx_w + static_cast<size_t>(s0) * eff_idx_h, idx_sc, cs, comp_len,
                    eff_idx_h, hw_scale, stream_, need_sc_ar ? -1 : (start_pos + s0), ratio,
                    skip_cm, skip_cm ? cfg_.candidate_block_size : 0, skip_cm ? cm_row_bytes : 0, need_sc_ar);
            } else {
                kernels::launch_csa2_indexer_scores(
                    idx_q + static_cast<size_t>(s0) * eff_idx_h * cfg_.index_head_dim,
                    src_kc.index_k.as<__nv_bfloat16>(), idx_w + static_cast<size_t>(s0) * eff_idx_h, idx_sc, cs, comp_len,
                    eff_idx_h, cfg_.index_head_dim, hw_scale, stream_, need_sc_ar ? -1 : (start_pos + s0), ratio);
            }
            if (need_sc_ar) comm_->all_reduce_sum_f32(idx_sc, static_cast<size_t>(cs) * comp_len, stream_);
            if (build_cand) {
                kernels::launch_csa2_gpu_cand_blocks(idx_sc, strip_cm, cs, comp_len, start_pos + s0, ratio,
                                                     cfg_.candidate_block_size, cfg_.candidate_topk_blocks, stream_,
                                                     nullptr, nullptr, 0, cm_row_bytes);
            }
            kernels::launch_csa2_gpu_topk_merge(idx_sc, strip_cm, topk_out + static_cast<size_t>(s0) * total_topk,
                cs, start_pos + s0, cfg_.sliding_window, sw_len, sw_topk, comp_len, comp_topk, ratio, 0, stream_,
                (sw_hist_len >= 0) ? (sw_hist_len + s0) : -1, 0, cfg_.candidate_block_size,
                nullptr, nullptr, 0, strip_cm ? cm_row_bytes : 0);
        }
        merge_mode = 0;
        shared_topk_seqlen_ = full_end; shared_topk_sw_k_ = sw_topk;
        shared_topk_comp_k_ = comp_topk; shared_topk_sw_len_ = sw_len;
        return true;
    }

    if (shared_topk_seqlen_ == full_end && shared_topk_sw_k_ == sw_topk && shared_topk_comp_k_ == comp_topk) {
        merge_mode = 1;
        sw_len_delta = sw_len - shared_topk_sw_len_;
        shared_topk_sw_len_ = sw_len;
    } else {
        merge_mode = 2;
        shared_topk_seqlen_ = full_end; shared_topk_sw_k_ = sw_topk;
        shared_topk_comp_k_ = comp_topk; shared_topk_sw_len_ = sw_len;
    }
    return false;
}

void DeepSeekV41Model::run_attention_kv_slice(int layer_id, const __nv_bfloat16* x_norm, const __nv_bfloat16* qr_norm,
                                              const __nv_bfloat16* q, const __nv_bfloat16* kv_norm,
                                              const int32_t* pos_dev, __nv_bfloat16* attn_o,
                                              int seqlen, int start_pos, int n_local_heads, int row_off) {
    if (is_tree_spec_active()) {
        run_tree_attention_kv_slice(layer_id, x_norm, qr_norm, q, kv_norm, pos_dev, attn_o, seqlen, n_local_heads);
        return;
    }
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    auto tp = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const __nv_bfloat16* sw_kv_ptr = nullptr;
    int sw_len = 0, sw_hist_len = -1;
    attn_update_sliding_window(kv_caches_[layer_id], kv_norm, seqlen, start_pos,
                               sw_kv_ptr, sw_len, sw_hist_len, row_off > 0);
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_qkv_ms, tp);

    const int win = cfg_.sliding_window;
    const int sw_topk = (sw_hist_len >= 0) ? std::min(sw_len, win) : win;
    int est_comp_topk = 0;
    if (ratio > 0) {
        if (cfg_.is_kv_source(layer_id)) {
            attn_update_kv_source_compressor(layer_id, x_norm, pos_dev, cos_tbl, sin_tbl, seqlen, start_pos, ratio);
        }
        if (active_kv_source_layer_ >= 0) {
            est_comp_topk = std::min(cfg_.index_topk, kv_caches_[active_kv_source_layer_].comp_len);
        }
    }
    const int total_topk = sw_topk + est_comp_topk;
    const size_t need_topk_b = static_cast<size_t>(row_off + seqlen) * std::max(1, total_topk) * sizeof(int32_t);
    if (shared_topk_idxs_dev_.bytes() < need_topk_b) {
        invalidate_decode_graphs();
        shared_topk_idxs_dev_.allocate(need_topk_b);
    }
    int32_t* topk_base = shared_topk_idxs_dev_.as<int32_t>() + static_cast<size_t>(row_off) * total_topk;

    const uint8_t *comp_fp4_ptr = nullptr, *comp_sc_ptr = nullptr;
    int comp_len = 0, comp_topk = 0, merge_mode = 2, sw_len_delta = 0;
    bool topk_merged = false;
    if (ratio > 0) {
        topk_merged = attn_select_sparse_candidates(
            layer_id, x_norm, qr_norm, pos_dev, cos_tbl, sin_tbl,
            seqlen, start_pos, ratio, row_off, sw_len, sw_topk, sw_hist_len, topk_base,
            comp_fp4_ptr, comp_sc_ptr, comp_len, comp_topk, merge_mode, sw_len_delta);
    }
    if (!topk_merged) {
        kernels::launch_csa2_gpu_topk_merge(nullptr, nullptr, topk_base, seqlen, start_pos, win,
                                            sw_len, sw_topk, comp_len, comp_topk, ratio, merge_mode,
                                            stream_, sw_hist_len, sw_len_delta);
    }
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_comp_idx_ms, tp);
    const auto* sink_t = weights_->find(pfx + "attn_sink");
    kernels::launch_csa2_sparse_attn(q, sw_kv_ptr, comp_fp4_ptr, comp_sc_ptr,
                                     sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
                                     topk_base, attn_o, seqlen, n_local_heads,
                                     cfg_.head_dim, sw_len, comp_len, total_topk,
                                     1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)), stream_);
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_csa2_ms, tp);
}

void DeepSeekV41Model::run_seg_attn_post_and_allreduce(
    int layer_id, int seqlen, __nv_bfloat16* attn_o, const int32_t* pos_dev,
    const float* cos_tbl, const float* sin_tbl, int n_local_heads, int n_local_groups,
    float* out_tp_partial_f32, __nv_bfloat16* out_tp_partial_bf16) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int group_in_dim = (n_local_heads * cfg_.head_dim) / n_local_groups;
    const auto& wo_a = weights_->get(pfx + "wo_a.weight");
    const auto& wo_b = weights_->get(pfx + "wo_b.weight");
    const int gidx = layer_id * kMaxGraphM + (seqlen - 1);
    auto* wo_mid = seg_wo_mid_.as<__nv_bfloat16>();

    detail::run_or_capture_graph(seg_attn_post_graphs_[gidx], seg_attn_post_warmed_[gidx], stream_, [&]() {
        kernels::launch_rope_inv_fp8_inplace(attn_o, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads,
                                             cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
        kernels::launch_grouped_wo_a_tensor(attn_o, wo_a, wo_mid, seqlen, n_local_groups, cfg_.o_lora_rank, group_in_dim, stream_);
        if (out_tp_partial_bf16) {
            kernels::launch_linear(wo_mid, wo_b, out_tp_partial_bf16, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
        } else {
            kernels::launch_linear_f32_out(wo_mid, wo_b, out_tp_partial_f32, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
        }
    });

    if (out_tp_partial_bf16) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(out_tp_partial_bf16), static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
    } else {
        comm_->all_reduce_sum_f32(out_tp_partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
    }
}

void DeepSeekV41Model::attn_project_wo(
    const std::string& pfx, const __nv_bfloat16* attn_o, __nv_bfloat16* attn_out, int seqlen,
    float* out_tp_partial_f32, __nv_bfloat16* out_tp_partial_bf16, __nv_bfloat16* overlap_wo_mid_out,
    std::chrono::steady_clock::time_point& tp) {
    const int group_in_dim = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
    const int wo_k = n_local_groups_ * cfg_.o_lora_rank;
    if (overlap_wo_mid_out != nullptr) {
        kernels::launch_grouped_wo_a_tensor(attn_o, weights_->get(pfx + "wo_a.weight"),
                                            overlap_wo_mid_out, seqlen, n_local_groups_, cfg_.o_lora_rank, group_in_dim, stream_);
        return;
    }
    auto* wo_mid = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * wo_k);
    kernels::launch_grouped_wo_a_tensor(attn_o, weights_->get(pfx + "wo_a.weight"),
                                        wo_mid, seqlen, n_local_groups_, cfg_.o_lora_rank, group_in_dim, stream_);
    const auto& wo_b = weights_->get(pfx + "wo_b.weight");
    if (tp_attn_) {
        if (use_bf16_rdma_) {
            auto* partial_bf16 = out_tp_partial_bf16 ? out_tp_partial_bf16 : attn_out;
            kernels::launch_linear(wo_mid, wo_b, partial_bf16, seqlen, cfg_.hidden_size, wo_k, false, stream_);
            detail::record_profile_span(profile_enabled_, stream_, prof_.attn_wo_ms, tp);
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(partial_bf16), static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
        } else {
            auto* partial_f32 = out_tp_partial_f32 ? out_tp_partial_f32 : scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.hidden_size);
            kernels::launch_linear_f32_out(wo_mid, wo_b, partial_f32, seqlen, cfg_.hidden_size, wo_k, false, stream_);
            detail::record_profile_span(profile_enabled_, stream_, prof_.attn_wo_ms, tp);
            comm_->all_reduce_sum_f32(partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            if (!out_tp_partial_f32) kernels::launch_copy_f32_to_bf16(attn_out, partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
        }
        detail::record_profile_span(profile_enabled_, stream_, prof_.attn_rdma_ms, tp);
    } else {
        kernels::launch_linear(wo_mid, wo_b, attn_out, seqlen, cfg_.hidden_size, wo_k, false, stream_);
        detail::record_profile_span(profile_enabled_, stream_, prof_.attn_wo_ms, tp);
    }
}

void DeepSeekV41Model::run_attention(int layer_id, const __nv_bfloat16* x_norm, __nv_bfloat16* attn_out,
                                     int seqlen, int start_pos, bool precomputed_qkv,
                                     float* out_tp_partial_f32, bool use_seg_post_graph,
                                     __nv_bfloat16* out_tp_partial_bf16, int row_off,
                                     __nv_bfloat16* overlap_wo_mid_out) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    const int32_t* pos_dev = pos_dev_.as<int32_t>() + row_off;

    auto* attn_o = use_seg_post_graph ? seg_attn_o_.as<__nv_bfloat16>()
                                      : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_heads_ * cfg_.head_dim);
    const size_t qkv_tmp_mark = scratch_.mark();
    auto* qr = precomputed_qkv ? seg_qr_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.q_lora_rank);
    auto* qr_norm = precomputed_qkv ? seg_qr_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.q_lora_rank);
    auto* q = precomputed_qkv ? seg_q_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_heads_ * cfg_.head_dim);
    auto* kv = precomputed_qkv ? seg_kv_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    auto* kv_norm = precomputed_qkv ? seg_kv_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    active_qr_fp8_ = nullptr;
    active_qr_sc_ = nullptr;
    auto tp = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (!precomputed_qkv) {
        const auto& wqa_t = weights_->get(pfx + "wq_a.weight");
        const auto& wkv_t = weights_->get(pfx + "wkv.weight");
        const auto& wqb_t = weights_->get(pfx + "wq_b.weight");
        const bool reuse_x_fp8 = (seqlen > 64 && (cfg_.hidden_size % 64 == 0) &&
                                  ((reinterpret_cast<uintptr_t>(x_norm) & 15u) == 0u) &&
                                  wqa_t.dtype == TensorDType::MXFP8_UE8M0 &&
                                  wkv_t.dtype == TensorDType::MXFP8_UE8M0);
        if (reuse_x_fp8) {
            const size_t xfp8_mark = scratch_.mark();
            const size_t x_elems = static_cast<size_t>(seqlen) * cfg_.hidden_size;
            auto* x_fp8 = scratch_.alloc<uint8_t>(x_elems);
            auto* x_sc  = scratch_.alloc<uint8_t>((x_elems + 31) / 32);
            kernels::launch_quant_bf16_to_mxfp8_gemm_act(x_norm, x_fp8, x_sc, seqlen, cfg_.hidden_size, stream_);
            if (!kernels::launch_linear_mxfp8_prequant(x_fp8, x_sc, wqa_t, qr, seqlen, cfg_.q_lora_rank, cfg_.hidden_size, false, stream_)) {
                kernels::launch_linear(x_norm, wqa_t, qr, seqlen, cfg_.q_lora_rank, cfg_.hidden_size, false, stream_);
            }
            if (!kernels::launch_linear_mxfp8_prequant(x_fp8, x_sc, wkv_t, kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_)) {
                kernels::launch_linear(x_norm, wkv_t, kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
            }
            scratch_.restore(xfp8_mark);
        } else {
            kernels::launch_linear(x_norm, wqa_t, qr, seqlen, cfg_.q_lora_rank, cfg_.hidden_size, false, stream_);
            kernels::launch_linear(x_norm, wkv_t, kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        }
        detail::launch_rmsnorm_tensor(qr, weights_->get(pfx + "q_norm.weight"), qr_norm, seqlen, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
        const auto* idx_wqb_chk = cfg_.is_index_source(layer_id) ? weights_->find(pfx + "indexer.wq_b.weight") : nullptr;
        const bool reuse_qr_fp8 = (seqlen > 64 && (cfg_.q_lora_rank % 64 == 0) && idx_wqb_chk != nullptr &&
                                   wqb_t.dtype == TensorDType::MXFP8_UE8M0 &&
                                   idx_wqb_chk->dtype == TensorDType::MXFP8_UE8M0);
        if (reuse_qr_fp8) {
            const size_t qr_elems = static_cast<size_t>(seqlen) * cfg_.q_lora_rank;
            auto* qr_fp8 = scratch_.alloc<uint8_t>(qr_elems);
            auto* qr_sc  = scratch_.alloc<uint8_t>((qr_elems + 31) / 32);
            kernels::launch_quant_bf16_to_mxfp8_gemm_act(qr_norm, qr_fp8, qr_sc, seqlen, cfg_.q_lora_rank, stream_);
            active_qr_fp8_ = qr_fp8;
            active_qr_sc_  = qr_sc;
            if (!kernels::launch_linear_mxfp8_prequant(qr_fp8, qr_sc, wqb_t, q, seqlen, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_)) {
                kernels::launch_linear(qr_norm, wqb_t, q, seqlen, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
            }
        } else {
            kernels::launch_linear(qr_norm, wqb_t, q, seqlen, n_local_heads_ * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
        }
        kernels::launch_apply_rope_tail(q, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads_, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);

        detail::launch_rmsnorm_rope_fp8_tensor(kv, weights_->get(pfx + "kv_norm.weight"),
                                               cos_tbl, sin_tbl, pos_dev, kv_norm, seqlen,
                                               cfg_.head_dim, cfg_.qk_rope_head_dim, cfg_.rms_norm_eps,
                                               true, stream_, rope_len_);
    }
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_qkv_ms, tp);

    run_attention_kv_slice(layer_id, x_norm, qr_norm, q, kv_norm, pos_dev, attn_o, seqlen, start_pos, n_local_heads_, row_off);
    active_qr_fp8_ = nullptr;
    active_qr_sc_ = nullptr;
    scratch_.restore(qkv_tmp_mark);
    if (profile_enabled_) tp = std::chrono::steady_clock::now();

    if (use_seg_post_graph && tp_attn_ && seqlen >= 1 && seqlen <= kMaxGraphM) {
        run_seg_attn_post_and_allreduce(layer_id, seqlen, attn_o, pos_dev, cos_tbl, sin_tbl,
                                        n_local_heads_, n_local_groups_, out_tp_partial_f32, out_tp_partial_bf16);
        return;
    }
    const auto& wo_a_chk = weights_->get(pfx + "wo_a.weight");
    const int group_in_dim_chk = (n_local_heads_ * cfg_.head_dim) / n_local_groups_;
    const bool wo_a_will_mxfp8_tc =
        (seqlen > 8 && wo_a_chk.dtype == TensorDType::MXFP8_UE8M0 &&
         (cfg_.o_lora_rank % 64 == 0) && (group_in_dim_chk % 32 == 0) &&
         (((reinterpret_cast<uintptr_t>(attn_o) | reinterpret_cast<uintptr_t>(wo_a_chk.data)) & 15u) == 0u));
    kernels::launch_rope_inv_fp8_inplace(attn_o, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads_,
                                         cfg_.head_dim, cfg_.qk_rope_head_dim, !wo_a_will_mxfp8_tc, stream_, rope_len_);
    detail::record_profile_span(profile_enabled_, stream_, prof_.attn_csa2_ms, tp);
    attn_project_wo(pfx, attn_o, attn_out, seqlen, out_tp_partial_f32, out_tp_partial_bf16, overlap_wo_mid_out, tp);
}

}  // namespace spark
