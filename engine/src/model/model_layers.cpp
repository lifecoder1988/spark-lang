#include "spark/model.hpp"
#include "spark/kernels.cuh"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spark {

namespace detail {

thread_local bool g_argmax_cancel_all = false;
thread_local const std::vector<uint8_t>* g_argmax_cancel_rows = nullptr;

void set_argmax_cancel_state(bool cancel_all, const std::vector<uint8_t>* cancel_rows) noexcept {
    g_argmax_cancel_all = cancel_all;
    g_argmax_cancel_rows = cancel_rows;
}

void get_argmax_cancel_state(bool& out_all, const std::vector<uint8_t>*& out_rows) noexcept {
    out_all = g_argmax_cancel_all;
    out_rows = g_argmax_cancel_rows;
}

}  // namespace detail

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1;
    return static_cast<uint16_t>((u + 0x7fff + lsb) >> 16);
}

}  // namespace

void DeepSeekV41Model::run_attention_kv_slice(int layer_id,
                                              const __nv_bfloat16* x_norm,
                                              const __nv_bfloat16* qr_norm,
                                              const __nv_bfloat16* q,
                                              const __nv_bfloat16* kv_norm,
                                              const int32_t* pos_dev,
                                              __nv_bfloat16* attn_o,
                                              int seqlen,
                                              int start_pos,
                                              int n_local_heads) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int ratio = cfg_.compress_ratio(layer_id);
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();
    auto prof_mark = [&](double& acc, std::chrono::steady_clock::time_point& t_prev) {
        if (!profile_enabled_) return;
        cudaStreamSynchronize(stream_);
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;
    };
    auto tp = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Write into padded sliding-window ring buffer [win_cap >= win + 32] so rejected verify drafts
    // never overwrite live [cur_pos - win + 1 .. cur_pos] history!
    auto& kc = kv_caches_[layer_id];
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    const __nv_bfloat16* sw_kv_ptr = nullptr;
    int sw_len = 0;
    int sw_hist_len = -1;  // >= 0 means linear [hist | cur] buffer; < 0 means ring buffer
    const size_t row_bytes = static_cast<size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16);

    if (start_pos == 0) {
        if (seqlen <= win_cap) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.data(), kv_norm,
                                             static_cast<size_t>(seqlen) * row_bytes,
                                             cudaMemcpyDeviceToDevice, stream_));
        } else {
            int write_start = seqlen - win;
            int w_slot = write_start % win_cap;
            int w_first = std::min(win, win_cap - w_slot);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(w_slot) * cfg_.head_dim,
                                             kv_norm + static_cast<size_t>(write_start) * cfg_.head_dim,
                                             static_cast<size_t>(w_first) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
            if (win > w_first) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(kc.window_kv.data(),
                                                 kv_norm + static_cast<size_t>(write_start + w_first) * cfg_.head_dim,
                                                 static_cast<size_t>(win - w_first) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
            }
        }
        sw_kv_ptr = kv_norm;
        sw_len = seqlen;
        sw_hist_len = 0;
    } else if (seqlen == 1) {
        int slot = start_pos % win_cap;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(slot) * cfg_.head_dim,
            kv_norm, row_bytes, cudaMemcpyDeviceToDevice, stream_));
        sw_kv_ptr = kc.window_kv.as<__nv_bfloat16>();
        sw_len = win_cap;
        sw_hist_len = -1;
    } else {
        // Multi-token continuation (RadixAttention suffix prefill OR DSpark batched verify):
        // Materialize contiguous [hist (min(start_pos, win-1)) | kv_norm (seqlen)] so every
        // query attends strictly causally with zero ring-buffer overwrite or future leak!
        int hist_len = std::min(start_pos, win - 1);
        auto* sw_lin = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(hist_len + seqlen) * cfg_.head_dim);
        if (hist_len > 0) {
            int h_start = (start_pos - hist_len) % win_cap;
            int first_chunk = std::min(hist_len, win_cap - h_start);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                sw_lin,
                kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(h_start) * cfg_.head_dim,
                static_cast<size_t>(first_chunk) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
            int rem = hist_len - first_chunk;
            if (rem > 0) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    sw_lin + static_cast<size_t>(first_chunk) * cfg_.head_dim,
                    kc.window_kv.as<__nv_bfloat16>(),
                    static_cast<size_t>(rem) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
            }
        }
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            sw_lin + static_cast<size_t>(hist_len) * cfg_.head_dim,
            kv_norm, static_cast<size_t>(seqlen) * row_bytes, cudaMemcpyDeviceToDevice, stream_));

        // Update padded ring buffer with the newest min(seqlen, win) rows in 1-2 contiguous copies!
        // Because win_cap >= win + 32, verify batches (seqlen <= 32) never clobber live history!
        int write_start = std::max(0, seqlen - win);
        int write_n = seqlen - write_start;
        int w_slot = (start_pos + write_start) % win_cap;
        int w_first = std::min(write_n, win_cap - w_slot);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            kc.window_kv.as<__nv_bfloat16>() + static_cast<size_t>(w_slot) * cfg_.head_dim,
            kv_norm + static_cast<size_t>(write_start) * cfg_.head_dim,
            static_cast<size_t>(w_first) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        if (write_n > w_first) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                kc.window_kv.as<__nv_bfloat16>(),
                kv_norm + static_cast<size_t>(write_start + w_first) * cfg_.head_dim,
                static_cast<size_t>(write_n - w_first) * row_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        sw_kv_ptr = sw_lin;
        sw_len = hist_len + seqlen;
        sw_hist_len = hist_len;
    }

    // Build sliding window & CSA2 compressed top-k indices 100% on GPU (ZERO D2H/H2D sync!)
    prof_mark(prof_.attn_qkv_ms, tp);
    int sw_topk = (sw_hist_len >= 0) ? std::min(sw_len, win) : win;
    const uint8_t* comp_fp4_ptr = nullptr;
    const uint8_t* comp_sc_ptr = nullptr;
    int comp_len = 0;
    int comp_topk = 0;
    int merge_mode = 2;  // 0=GPU topk from idx_sc, 1=reuse previous layer's GPU topk, 2=fallback recent
    const float* idx_sc_ptr = nullptr;
    const uint8_t* cand_mask_ptr = nullptr;

    if (ratio > 0) {
        if (cfg_.is_kv_source(layer_id)) {
            active_kv_source_layer_ = layer_id;
            shared_topk_seqlen_ = 0;
            shared_topk_comp_k_ = 0;
            // Compute compressed latent from x_norm via compressor.wkv (+ wgate if ratio > 1)
            const auto* comp_wkv = weights_->find(pfx + "compressor.wkv.weight");
            if (comp_wkv) {
                int new_groups = 0;
                auto* comp_lat = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
                if (ratio == 1) {
                    kernels::launch_linear(x_norm, *comp_wkv, comp_lat, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
                    new_groups = seqlen;
                } else if (ratio == 2 && seqlen <= 31 && kc.comp_kv_ring_dev.bytes() > 0) {
                    // Zero-host-sync GPU ratio=2 softmax pooling for decode/verify/short slices (32-slot ring, seqlen <= 31)!
                    auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
                    auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
                    kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
                    kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "compressor.wgate.weight"), raw_sc, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
                    kernels::launch_compressor_pool_r2(
                        raw_kv, raw_sc, kc.comp_kv_ring_dev.as<float>(), kc.comp_score_ring_dev.as<float>(),
                        comp_lat, seqlen, start_pos, cfg_.head_dim, stream_);
                    new_groups = ((start_pos + seqlen) / 2) - (start_pos / 2);
                } else {
                    // Ratio > 1 softmax pooling matching Compressor.forward in FP32 (prefill / ratio > 2)
                    auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
                    auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.head_dim);
                    kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
                    kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "compressor.wgate.weight"), raw_sc, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
                    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    std::vector<float> h_kv(static_cast<size_t>(seqlen) * cfg_.head_dim);
                    std::vector<float> h_sc(static_cast<size_t>(seqlen) * cfg_.head_dim);
                    SPARK_CUDA_CHECK(cudaMemcpy(h_kv.data(), raw_kv, h_kv.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    SPARK_CUDA_CHECK(cudaMemcpy(h_sc.data(), raw_sc, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    if (ratio == 2 && kc.comp_kv_ring_dev.bytes() > 0 && start_pos > 0 && (start_pos & 1) == 1) {
                        const int prev_rslot = (start_pos - 1) & 31;
                        SPARK_CUDA_CHECK(cudaMemcpy(
                            kc.comp_kv_state.data(),
                            kc.comp_kv_ring_dev.as<float>() + static_cast<size_t>(prev_rslot) * cfg_.head_dim,
                            static_cast<size_t>(cfg_.head_dim) * sizeof(float), cudaMemcpyDeviceToHost));
                        SPARK_CUDA_CHECK(cudaMemcpy(
                            kc.comp_score_state.data(),
                            kc.comp_score_ring_dev.as<float>() + static_cast<size_t>(prev_rslot) * cfg_.head_dim,
                            static_cast<size_t>(cfg_.head_dim) * sizeof(float), cudaMemcpyDeviceToHost));
                    }

                    std::vector<uint16_t> pooled_bf16;
                    for (int s = 0; s < seqlen; ++s) {
                        int gpos = start_pos + s;
                        int slot = gpos % ratio;
                        std::memcpy(kc.comp_kv_state.data() + static_cast<size_t>(slot) * cfg_.head_dim,
                                    h_kv.data() + static_cast<size_t>(s) * cfg_.head_dim,
                                    cfg_.head_dim * sizeof(float));
                        std::memcpy(kc.comp_score_state.data() + static_cast<size_t>(slot) * cfg_.head_dim,
                                    h_sc.data() + static_cast<size_t>(s) * cfg_.head_dim,
                                    cfg_.head_dim * sizeof(float));
                        if ((gpos + 1) % ratio == 0) {
                            size_t old_sz = pooled_bf16.size();
                            pooled_bf16.resize(old_sz + cfg_.head_dim);
                            for (int d = 0; d < cfg_.head_dim; ++d) {
                                float mx = -1e30f;
                                for (int r = 0; r < ratio; ++r) mx = std::max(mx, kc.comp_score_state[r * cfg_.head_dim + d]);
                                float denom = 0.0f, acc = 0.0f;
                                for (int r = 0; r < ratio; ++r) {
                                    float e = std::exp(kc.comp_score_state[r * cfg_.head_dim + d] - mx);
                                    denom += e;
                                    acc += e * kc.comp_kv_state[r * cfg_.head_dim + d];
                                }
                                pooled_bf16[old_sz + d] = f32_to_bf16(acc / std::max(denom, 1e-30f));
                            }
                            ++new_groups;
                        }
                    }
                    // Seed GPU ring history from the tail of prefill so subsequent zero-sync decode pairs seamlessly!
                    if (ratio == 2 && kc.comp_kv_ring_dev.bytes() > 0 && ((start_pos + seqlen) & 1) == 1) {
                        int last_gpos = start_pos + seqlen - 1;
                        int rslot = last_gpos & 31;
                        SPARK_CUDA_CHECK(cudaMemcpyAsync(
                            kc.comp_kv_ring_dev.as<float>() + static_cast<size_t>(rslot) * cfg_.head_dim,
                            h_kv.data() + static_cast<size_t>(seqlen - 1) * cfg_.head_dim,
                            cfg_.head_dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
                        SPARK_CUDA_CHECK(cudaMemcpyAsync(
                            kc.comp_score_ring_dev.as<float>() + static_cast<size_t>(rslot) * cfg_.head_dim,
                            h_sc.data() + static_cast<size_t>(seqlen - 1) * cfg_.head_dim,
                            cfg_.head_dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
                    }
                    if (new_groups > 0) {
                        SPARK_CUDA_CHECK(cudaMemcpyAsync(comp_lat, pooled_bf16.data(),
                                                         pooled_bf16.size() * sizeof(uint16_t),
                                                         cudaMemcpyHostToDevice, stream_));
                    }
                }
                if (new_groups > 0) {
                    const int base_g = kc.comp_len;
                    const auto* idx_wk = weights_->find(pfx + "indexer.wk.weight");
                    const size_t fp4_row_b = static_cast<size_t>(cfg_.head_dim / 2);
                    const size_t sc_row_b = static_cast<size_t>(cfg_.head_dim / 16);
                    const size_t idx_row_b = static_cast<size_t>(cfg_.index_head_dim) * sizeof(__nv_bfloat16);
                    size_t comp_slots = (fp4_row_b > 0 && sc_row_b > 0)
                                            ? std::min(kc.comp_kv_fp4.bytes() / fp4_row_b, kc.comp_kv_scale.bytes() / sc_row_b)
                                            : 0;
                    if (idx_wk && idx_row_b > 0) {
                        comp_slots = std::min(comp_slots, kc.index_k.bytes() / idx_row_b);
                    }
                    if (base_g < 0 || static_cast<size_t>(base_g + new_groups) > comp_slots) {
                        throw std::out_of_range("CSA2 compressed KV cache capacity exceeded in run_attention_kv_slice");
                    }

                    const auto& cnorm = weights_->get(pfx + "compressor.norm.weight");
                    auto* lat_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(new_groups) * cfg_.head_dim);
                    kernels::launch_rmsnorm(comp_lat,
                                            cnorm.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(cnorm.data) : nullptr,
                                            cnorm.dtype == TensorDType::FP32 ? static_cast<const float*>(cnorm.data) : nullptr,
                                            lat_norm, new_groups, cfg_.head_dim, cfg_.rms_norm_eps, stream_);

                    // Reuse pos_dev when ratio==1 and aligned, else upload gpos ONCE for both idx_k and lat_norm!
                    const int32_t* gpos_dev = nullptr;
                    if (ratio == 1 && base_g == start_pos && new_groups == seqlen) {
                        gpos_dev = pos_dev;
                    } else {
                        std::vector<int32_t> gpos(new_groups);
                        for (int g = 0; g < new_groups; ++g) gpos[g] = (base_g + g) * ratio;
                        auto* gp_mut = scratch_.alloc<int32_t>(new_groups);
                        SPARK_CUDA_CHECK(cudaMemcpyAsync(gp_mut, gpos.data(), new_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                        gpos_dev = gp_mut;
                    }

                    // Indexer K generation BEFORE RoPE/FP4 overwrite of latent (matches model.py lines 537-549!)
                    if (idx_wk) {
                        auto* idx_k_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(new_groups) * cfg_.index_head_dim);
                        auto* idx_k_dst = kc.index_k.as<__nv_bfloat16>() + static_cast<size_t>(base_g) * cfg_.index_head_dim;
                        kernels::launch_linear(lat_norm, *idx_wk, idx_k_raw, new_groups, cfg_.index_head_dim, cfg_.head_dim, false, stream_);
                        const auto& ikn = weights_->get(pfx + "indexer.k_norm.weight");
                        kernels::launch_rmsnorm(idx_k_raw,
                                                ikn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(ikn.data) : nullptr,
                                                ikn.dtype == TensorDType::FP32 ? static_cast<const float*>(ikn.data) : nullptr,
                                                idx_k_dst, new_groups, cfg_.index_head_dim, cfg_.rms_norm_eps, stream_);
                        kernels::launch_apply_rope_tail(idx_k_dst, cos_tbl, sin_tbl, gpos_dev, new_groups, 1, cfg_.index_head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
                        kernels::launch_act_quant_fp4_inplace(idx_k_dst, new_groups, cfg_.index_head_dim, 32, false, stream_);
                    }

                    // Apply compressed RoPE at group positions j * ratio, then pack directly to FP4 E4M3 KV cache!
                    kernels::launch_apply_rope_tail(lat_norm, cos_tbl, sin_tbl, gpos_dev, new_groups, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);

                    kernels::launch_pack_fp4_kv(
                        lat_norm,
                        kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(base_g) * (cfg_.head_dim / 2),
                        kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(base_g) * (cfg_.head_dim / 16),
                        new_groups, cfg_.head_dim, stream_);
                    kc.comp_len += new_groups;
                }
            }
        }

        if (active_kv_source_layer_ >= 0) {
            auto& src_kc = kv_caches_[active_kv_source_layer_];
            comp_len = src_kc.comp_len;
            if (comp_len > 0) {
                comp_fp4_ptr = src_kc.comp_kv_fp4.as<uint8_t>();
                comp_sc_ptr  = src_kc.comp_kv_scale.as<uint8_t>();
                comp_topk = std::min(cfg_.index_topk, comp_len);

                // 2-Level Hierarchical Sparse Indexer when indexer weights are present.
                // Lossless short-context skip: when comp_len <= index_topk (and within candidate budget),
                // every causal compressed slot is attended to regardless of score, so skip all 8 indexer
                // query projections + RDMA AllReduces (index_k writes above still run for >512 growth!).
                const auto* idx_wqb = weights_->find(pfx + "indexer.wq_b.weight");
                const auto* idx_wp  = weights_->find(pfx + "indexer.weights_proj.weight");
                const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                                         ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks)
                                         : INT32_MAX;
                const bool need_indexer = (comp_len > cfg_.index_topk || comp_len > cand_cap);
                if (cfg_.is_index_source(layer_id) && idx_wqb && idx_wp && need_indexer) {
                    int n_idx_local_h = static_cast<int>(idx_wp->shape[0]);
                    auto* idx_q = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_idx_local_h * cfg_.index_head_dim);
                    auto* idx_w = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_idx_local_h);
                    auto* idx_sc = scratch_.alloc<float>(static_cast<size_t>(seqlen) * comp_len);

                    kernels::launch_linear(qr_norm, *idx_wqb, idx_q, seqlen, n_idx_local_h * cfg_.index_head_dim, cfg_.q_lora_rank, false, stream_);
                    kernels::launch_apply_rope_tail(idx_q, cos_tbl, sin_tbl, pos_dev, seqlen, n_idx_local_h, cfg_.index_head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
                    kernels::launch_act_quant_fp4_inplace(idx_q, seqlen * n_idx_local_h, cfg_.index_head_dim, 32, false, stream_);
                    kernels::launch_linear(x_norm, *idx_wp, idx_w, seqlen, n_idx_local_h, cfg_.hidden_size, false, stream_);

                    float hw_scale = 1.0f / (std::sqrt(static_cast<float>(cfg_.index_head_dim)) *
                                             std::sqrt(static_cast<float>(cfg_.index_n_heads)));
                    kernels::launch_csa2_indexer_scores(
                        idx_q, src_kc.index_k.as<__nv_bfloat16>(), idx_w, idx_sc,
                        seqlen, comp_len, n_idx_local_h, cfg_.index_head_dim, hw_scale, stream_);
                    if (tp_attn_ && n_idx_local_h < cfg_.index_n_heads) {
                        comm_->all_reduce_sum_f32(idx_sc, static_cast<size_t>(seqlen) * comp_len, stream_);
                    }

                    // 100% GPU Level-1 candidate block selection (layer 20) — ZERO host sync!
                    bool is_cand_src = (layer_id == cfg_.candidate_source_layer_id);
                    bool uses_cand   = (cfg_.candidate_source_layer_id >= 0 && layer_id > cfg_.candidate_source_layer_id &&
                                        shared_candidates_width_ == comp_len &&
                                        shared_cand_seqlen_ == seqlen);
                    if (is_cand_src && cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0) {
                        size_t need_cm = static_cast<size_t>(seqlen) * comp_len;
                        if (shared_cand_mask_dev_.bytes() < need_cm) {
                            shared_cand_mask_dev_.allocate(need_cm);
                        }
                        kernels::launch_csa2_gpu_cand_blocks(
                            idx_sc, shared_cand_mask_dev_.as<uint8_t>(),
                            seqlen, comp_len, start_pos, ratio,
                            cfg_.candidate_block_size, cfg_.candidate_topk_blocks, stream_);
                        shared_candidates_width_ = comp_len;
                        shared_cand_seqlen_ = seqlen;
                        uses_cand = true;
                    }
                    idx_sc_ptr = idx_sc;
                    cand_mask_ptr = uses_cand ? shared_cand_mask_dev_.as<uint8_t>() : nullptr;
                    merge_mode = 0;
                    shared_topk_seqlen_ = seqlen;
                    shared_topk_comp_k_ = comp_topk;
                } else if (shared_topk_seqlen_ == seqlen && shared_topk_comp_k_ == comp_topk) {
                    // Reuse GPU-resident compressed top-k indices from prior indexer source layer!
                    merge_mode = 1;
                } else {
                    // Fallback recent compressed positions directly on GPU
                    merge_mode = 2;
                    shared_topk_seqlen_ = seqlen;
                    shared_topk_comp_k_ = comp_topk;
                }
            }
        }
    }

    const int total_topk = sw_topk + comp_topk;
    kernels::launch_csa2_gpu_topk_merge(
        idx_sc_ptr, cand_mask_ptr, shared_topk_idxs_dev_.as<int32_t>(),
        seqlen, start_pos, win, sw_len, sw_topk, comp_len, comp_topk, ratio, merge_mode, stream_, sw_hist_len);

    // Sparse Attention (SW + FP4 Compressed KV + attn_sink)
    prof_mark(prof_.attn_comp_idx_ms, tp);
    const auto* sink_t = weights_->find(pfx + "attn_sink");
    float softmax_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    kernels::launch_csa2_sparse_attn(
        q, sw_kv_ptr, comp_fp4_ptr, comp_sc_ptr,
        sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
        shared_topk_idxs_dev_.as<int32_t>(),
        attn_o, seqlen, n_local_heads, cfg_.head_dim, sw_len, comp_len, total_topk, softmax_scale, stream_);
    prof_mark(prof_.attn_csa2_ms, tp);
}

void DeepSeekV41Model::run_attention_kv_batch(int layer_id,
                                              const __nv_bfloat16* x_norm,
                                              const __nv_bfloat16* qr_norm,
                                              const __nv_bfloat16* q,
                                              const __nv_bfloat16* kv_norm,
                                              const int32_t* pos_dev,
                                              __nv_bfloat16* attn_o,
                                              int total_tokens,
                                              int n_local_heads,
                                              const std::vector<BatchSlice>& slices,
                                              const std::vector<int>& offsets) {
    if (total_tokens <= 0 || slices.empty()) return;

    const int D = cfg_.hidden_size;
    const int ratio = cfg_.compress_ratio(layer_id);
    const bool is_kv_src = (ratio > 0 && cfg_.is_kv_source(layer_id));

    bool can_batch = (cfg_.head_dim > 0 && cfg_.head_dim <= 512 &&
                      (ratio == 0 || ratio == 1 || ratio == 2) &&
                      (!is_kv_src || (cfg_.head_dim >= 16 && (cfg_.head_dim % 16 == 0))) &&
                      offsets.size() == slices.size());
    int n_active = 0;
    int check_cursor = 0;
    uint64_t seen_slots_lo = 0ULL;
    for (size_t si = 0; si < slices.size() && can_batch; ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        if (offsets[si] != check_cursor ||
            sl.slot_idx < 0 || sl.slot_idx >= static_cast<int>(batch_slots_.size()) ||
            sl.slot_idx >= 64 || ((seen_slots_lo >> sl.slot_idx) & 1ULL) != 0ULL) {
            can_batch = false;
            break;
        }
        seen_slots_lo |= (1ULL << sl.slot_idx);
        if (is_kv_src && ratio == 2) {
            if (len > 31 || batch_slots_[sl.slot_idx].kv_caches[layer_id].comp_kv_ring_dev.bytes() == 0) {
                can_batch = false;
                break;
            }
        }
        check_cursor += len;
        ++n_active;
    }
    if (check_cursor != total_tokens || n_active <= 0) can_batch = false;

    if (!can_batch) {
        for (size_t si = 0; si < slices.size(); ++si) {
            const auto& sl = slices[si];
            const int len = static_cast<int>(sl.tokens.size());
            if (len == 0) continue;
            const int off = offsets[si];
            SlotSwapGuard swap_guard(this, batch_slots_[sl.slot_idx]);
            const size_t kv_slice_mark = scratch_.mark();
            run_attention_kv_slice(
                layer_id,
                x_norm + static_cast<size_t>(off) * D,
                qr_norm + static_cast<size_t>(off) * cfg_.q_lora_rank,
                q + static_cast<size_t>(off) * n_local_heads * cfg_.head_dim,
                kv_norm + static_cast<size_t>(off) * cfg_.head_dim,
                pos_dev + off,
                attn_o + static_cast<size_t>(off) * n_local_heads * cfg_.head_dim,
                len, sl.start_pos, n_local_heads);
            scratch_.restore(kv_slice_mark);
        }
        return;
    }

    const size_t batch_mark = scratch_.mark();
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int win = cfg_.sliding_window;
    const int win_cap = window_ring_cap();
    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();

    // 1. Batched KV-source Compressor across all active slots (reads compressor weights ONCE at M = total_tokens!)
    if (is_kv_src) {
        for (const auto& sl : slices) {
            if (sl.tokens.empty()) continue;
            auto& slot = batch_slots_[sl.slot_idx];
            slot.active_kv_source_layer = layer_id;
            slot.shared_topk_seqlen = 0;
            slot.shared_topk_comp_k = 0;
        }
        const auto* comp_wkv = weights_->find(pfx + "compressor.wkv.weight");
        if (comp_wkv) {
            int total_new_groups = 0;
            for (const auto& sl : slices) {
                const int len = static_cast<int>(sl.tokens.size());
                if (len <= 0) continue;
                total_new_groups += (ratio == 1) ? len : (((sl.start_pos + len) / 2) - (sl.start_pos / 2));
            }

            __nv_bfloat16* comp_lat_all = nullptr;
            if (ratio == 1) {
                comp_lat_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
                kernels::launch_linear(x_norm, *comp_wkv, comp_lat_all, total_tokens, cfg_.head_dim, D, false, stream_);
            } else {
                auto* raw_kv = scratch_.alloc<float>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
                auto* raw_sc = scratch_.alloc<float>(static_cast<size_t>(total_tokens) * cfg_.head_dim);
                kernels::launch_linear_f32_out(x_norm, *comp_wkv, raw_kv, total_tokens, cfg_.head_dim, D, false, stream_);
                kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "compressor.wgate.weight"), raw_sc,
                                               total_tokens, cfg_.head_dim, D, false, stream_);
                if (total_new_groups > 0) {
                    comp_lat_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.head_dim);
                }
                const size_t pool_bytes = static_cast<size_t>(n_active) * sizeof(kernels::BatchCompPoolR2Desc);
                auto* h_pool = reinterpret_cast<kernels::BatchCompPoolR2Desc*>(alloc_batch_host_staging(pool_bytes));
                auto* d_pool = scratch_.alloc<kernels::BatchCompPoolR2Desc>(n_active);
                int ai = 0;
                int g_off = 0;
                for (size_t si = 0; si < slices.size(); ++si) {
                    const auto& sl = slices[si];
                    const int len = static_cast<int>(sl.tokens.size());
                    if (len <= 0) continue;
                    auto& kc = batch_slots_[sl.slot_idx].kv_caches[layer_id];
                    const int ng = ((sl.start_pos + len) / 2) - (sl.start_pos / 2);
                    h_pool[ai++] = kernels::BatchCompPoolR2Desc{
                        kc.comp_kv_ring_dev.as<float>(),
                        kc.comp_score_ring_dev.as<float>(),
                        offsets[si], len, sl.start_pos, g_off};
                    g_off += ng;
                }
                SPARK_CUDA_CHECK(cudaMemcpyAsync(d_pool, h_pool, pool_bytes, cudaMemcpyHostToDevice, stream_));
                kernels::launch_csa2_batched_compressor_pool_r2(
                    raw_kv, raw_sc, d_pool, comp_lat_all, n_active, cfg_.head_dim, stream_);
            }

            if (total_new_groups > 0) {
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
                const size_t fp4_row_b = static_cast<size_t>(cfg_.head_dim / 2);
                const size_t sc_row_b = static_cast<size_t>(cfg_.head_dim / 16);
                const size_t idx_row_b = static_cast<size_t>(cfg_.index_head_dim) * sizeof(__nv_bfloat16);
                for (const auto& sl : slices) {
                    const int len = static_cast<int>(sl.tokens.size());
                    if (len <= 0) continue;
                    auto& kc = batch_slots_[sl.slot_idx].kv_caches[layer_id];
                    const int ng = (ratio == 1) ? len : (((sl.start_pos + len) / 2) - (sl.start_pos / 2));
                    const int base_g = kc.comp_len;
                    if (ng > 0) {
                        size_t comp_slots = (fp4_row_b > 0 && sc_row_b > 0)
                                                ? std::min(kc.comp_kv_fp4.bytes() / fp4_row_b, kc.comp_kv_scale.bytes() / sc_row_b)
                                                : 0;
                        if (idx_wk && idx_row_b > 0) {
                            comp_slots = std::min(comp_slots, kc.index_k.bytes() / idx_row_b);
                        }
                        if (base_g < 0 || static_cast<size_t>(base_g + ng) > comp_slots) {
                            throw std::out_of_range("CSA2 compressed KV cache capacity exceeded in run_attention_kv_batch");
                        }
                    }
                    for (int g = 0; g < ng; ++g) {
                        const int dst_g = base_g + g;
                        h_gpos[g_cur] = dst_g * ratio;
                        h_sdesc[g_cur] = kernels::BatchCompGroupScatterDesc{
                            kc.comp_kv_fp4.as<uint8_t>() + static_cast<size_t>(dst_g) * (cfg_.head_dim / 2),
                            kc.comp_kv_scale.as<uint8_t>() + static_cast<size_t>(dst_g) * (cfg_.head_dim / 16),
                            idx_wk ? (kc.index_k.as<__nv_bfloat16>() + static_cast<size_t>(dst_g) * cfg_.index_head_dim) : nullptr,
                            0ULL};
                        ++g_cur;
                    }
                    kc.comp_len += ng;
                }
                SPARK_CUDA_CHECK(cudaMemcpyAsync(d_cg, h_cg, sdesc_bytes + gpos_bytes, cudaMemcpyHostToDevice, stream_));

                const auto& cnorm = weights_->get(pfx + "compressor.norm.weight");
                auto* lat_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.head_dim);
                kernels::launch_rmsnorm(
                    comp_lat_all,
                    cnorm.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(cnorm.data) : nullptr,
                    cnorm.dtype == TensorDType::FP32 ? static_cast<const float*>(cnorm.data) : nullptr,
                    lat_norm, total_new_groups, cfg_.head_dim, cfg_.rms_norm_eps, stream_);

                __nv_bfloat16* idx_k_norm = nullptr;
                if (idx_wk) {
                    auto* idx_k_raw = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.index_head_dim);
                    idx_k_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_new_groups) * cfg_.index_head_dim);
                    kernels::launch_linear(lat_norm, *idx_wk, idx_k_raw, total_new_groups, cfg_.index_head_dim, cfg_.head_dim, false, stream_);
                    const auto& ikn = weights_->get(pfx + "indexer.k_norm.weight");
                    kernels::launch_rmsnorm(
                        idx_k_raw,
                        ikn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(ikn.data) : nullptr,
                        ikn.dtype == TensorDType::FP32 ? static_cast<const float*>(ikn.data) : nullptr,
                        idx_k_norm, total_new_groups, cfg_.index_head_dim, cfg_.rms_norm_eps, stream_);
                    kernels::launch_apply_rope_tail(idx_k_norm, cos_tbl, sin_tbl, d_gpos, total_new_groups, 1,
                                                    cfg_.index_head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
                    kernels::launch_act_quant_fp4_inplace(idx_k_norm, total_new_groups, cfg_.index_head_dim, 32, false, stream_);
                }

                kernels::launch_apply_rope_tail(lat_norm, cos_tbl, sin_tbl, d_gpos, total_new_groups, 1,
                                                cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
                kernels::launch_csa2_batched_pack_scatter_kv(
                    lat_norm, idx_k_norm, d_sdesc, total_new_groups, cfg_.head_dim, cfg_.index_head_dim, stream_);
            }
        }
    }

    // 2. Optional Batched Sparse Indexer (when any slot has comp_len > index_topk on an index_source layer)
    const auto* idx_wqb = (ratio > 0 && cfg_.is_index_source(layer_id)) ? weights_->find(pfx + "indexer.wq_b.weight") : nullptr;
    const auto* idx_wp  = (ratio > 0 && cfg_.is_index_source(layer_id)) ? weights_->find(pfx + "indexer.weights_proj.weight") : nullptr;
    const int cand_cap = (cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0)
                             ? (cfg_.candidate_block_size * cfg_.candidate_topk_blocks)
                             : INT32_MAX;

    size_t total_idx_sc_elems = 0;
    if (idx_wqb && idx_wp) {
        for (const auto& sl : slices) {
            const int len = static_cast<int>(sl.tokens.size());
            if (len <= 0) continue;
            const auto& slot = batch_slots_[sl.slot_idx];
            if (slot.active_kv_source_layer >= 0) {
                const int cl = slot.kv_caches[slot.active_kv_source_layer].comp_len;
                if (cl > cfg_.index_topk || cl > cand_cap) {
                    total_idx_sc_elems += static_cast<size_t>(len) * cl;
                }
            }
        }
    }

    float* idx_sc_cat = nullptr;
    if (total_idx_sc_elems > 0) {
        const int n_idx_local_h = static_cast<int>(idx_wp->shape[0]);
        auto* idx_q_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * n_idx_local_h * cfg_.index_head_dim);
        auto* idx_w_all = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(total_tokens) * n_idx_local_h);
        idx_sc_cat = scratch_.alloc<float>(total_idx_sc_elems);

        kernels::launch_linear(qr_norm, *idx_wqb, idx_q_all, total_tokens, n_idx_local_h * cfg_.index_head_dim, cfg_.q_lora_rank, false, stream_);
        kernels::launch_apply_rope_tail(idx_q_all, cos_tbl, sin_tbl, pos_dev, total_tokens, n_idx_local_h,
                                        cfg_.index_head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
        kernels::launch_act_quant_fp4_inplace(idx_q_all, total_tokens * n_idx_local_h, cfg_.index_head_dim, 32, false, stream_);
        kernels::launch_linear(x_norm, *idx_wp, idx_w_all, total_tokens, n_idx_local_h, D, false, stream_);

        const float hw_scale = 1.0f / (std::sqrt(static_cast<float>(cfg_.index_head_dim)) *
                                       std::sqrt(static_cast<float>(cfg_.index_n_heads)));
        size_t sc_off = 0;
        for (size_t si = 0; si < slices.size(); ++si) {
            const auto& sl = slices[si];
            const int len = static_cast<int>(sl.tokens.size());
            if (len <= 0) continue;
            auto& slot = batch_slots_[sl.slot_idx];
            if (slot.active_kv_source_layer < 0) continue;
            auto& src_kc = slot.kv_caches[slot.active_kv_source_layer];
            const int cl = src_kc.comp_len;
            if (cl > cfg_.index_topk || cl > cand_cap) {
                const int off = offsets[si];
                kernels::launch_csa2_indexer_scores(
                    idx_q_all + static_cast<size_t>(off) * n_idx_local_h * cfg_.index_head_dim,
                    src_kc.index_k.as<__nv_bfloat16>(),
                    idx_w_all + static_cast<size_t>(off) * n_idx_local_h,
                    idx_sc_cat + sc_off,
                    len, cl, n_idx_local_h, cfg_.index_head_dim, hw_scale, stream_);
                sc_off += static_cast<size_t>(len) * cl;
            }
        }
        if (tp_attn_ && n_idx_local_h < cfg_.index_n_heads) {
            comm_->all_reduce_sum_f32(idx_sc_cat, total_idx_sc_elems, stream_);
        }
    }

    // 3. Pack [BatchSwSliceDesc | BatchAttnTokenDesc] into ONE pinned H2D upload + launch SW, topk_merge & sparse_attn!
    const size_t sw_bytes = static_cast<size_t>(n_active) * sizeof(kernels::BatchSwSliceDesc);
    const size_t tok_bytes = static_cast<size_t>(total_tokens) * sizeof(kernels::BatchAttnTokenDesc);
    uint8_t* h_st = alloc_batch_host_staging(sw_bytes + tok_bytes);
    uint8_t* d_st = scratch_.alloc<uint8_t>(sw_bytes + tok_bytes);
    auto* h_sw_descs = reinterpret_cast<kernels::BatchSwSliceDesc*>(h_st);
    auto* h_tok_descs = reinterpret_cast<kernels::BatchAttnTokenDesc*>(h_st + sw_bytes);
    auto* d_sw_descs = reinterpret_cast<kernels::BatchSwSliceDesc*>(d_st);
    auto* d_tok_descs = reinterpret_cast<kernels::BatchAttnTokenDesc*>(d_st + sw_bytes);

    int ai = 0;
    int max_total_topk = 0;
    size_t sc_off = 0;
    for (size_t si = 0; si < slices.size(); ++si) {
        const auto& sl = slices[si];
        const int len = static_cast<int>(sl.tokens.size());
        if (len <= 0) continue;
        const int off = offsets[si];
        auto& slot = batch_slots_[sl.slot_idx];
        auto& kc = slot.kv_caches[layer_id];

        const __nv_bfloat16* sw_kv_ptr = nullptr;
        __nv_bfloat16* sw_lin_ptr = nullptr;
        int sw_len = 0;
        int sw_hist_len = -1;
        int hist_len = 0;
        if (sl.start_pos == 0) {
            sw_kv_ptr = kv_norm + static_cast<size_t>(off) * cfg_.head_dim;
            sw_len = len;
            sw_hist_len = 0;
        } else if (len == 1) {
            sw_kv_ptr = kc.window_kv.as<__nv_bfloat16>();
            sw_len = win_cap;
            sw_hist_len = -1;
        } else {
            hist_len = std::min(sl.start_pos, win - 1);
            sw_lin_ptr = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(hist_len + len) * cfg_.head_dim);
            sw_kv_ptr = sw_lin_ptr;
            sw_len = hist_len + len;
            sw_hist_len = hist_len;
        }
        h_sw_descs[ai++] = kernels::BatchSwSliceDesc{
            kc.window_kv.as<__nv_bfloat16>(), sw_lin_ptr, off, len, sl.start_pos, hist_len};

        const int sw_topk = (sw_hist_len >= 0) ? std::min(sw_len, win) : win;
        const uint8_t* comp_fp4_ptr = nullptr;
        const uint8_t* comp_sc_ptr = nullptr;
        int comp_len = 0;
        int comp_topk = 0;
        int merge_mode = 2;
        const float* slice_idx_sc = nullptr;
        const uint8_t* slice_cand_mask = nullptr;

        if (ratio > 0 && slot.active_kv_source_layer >= 0) {
            auto& src_kc = slot.kv_caches[slot.active_kv_source_layer];
            comp_len = src_kc.comp_len;
            if (comp_len > 0) {
                comp_fp4_ptr = src_kc.comp_kv_fp4.as<uint8_t>();
                comp_sc_ptr = src_kc.comp_kv_scale.as<uint8_t>();
                comp_topk = std::min(cfg_.index_topk, comp_len);
                const bool need_indexer = (comp_len > cfg_.index_topk || comp_len > cand_cap);
                if (idx_sc_cat && idx_wqb && idx_wp && need_indexer) {
                    slice_idx_sc = idx_sc_cat + sc_off;
                    sc_off += static_cast<size_t>(len) * comp_len;

                    const bool is_cand_src = (layer_id == cfg_.candidate_source_layer_id);
                    bool uses_cand = (cfg_.candidate_source_layer_id >= 0 && layer_id > cfg_.candidate_source_layer_id &&
                                      slot.shared_candidates_width == comp_len &&
                                      slot.shared_cand_seqlen == len);
                    if (is_cand_src && cfg_.candidate_block_size > 0 && cfg_.candidate_topk_blocks > 0) {
                        const size_t need_cm = static_cast<size_t>(len) * comp_len;
                        if (slot.shared_cand_mask_dev.bytes() < need_cm) {
                            slot.shared_cand_mask_dev.allocate(need_cm);
                        }
                        kernels::launch_csa2_gpu_cand_blocks(
                            slice_idx_sc, slot.shared_cand_mask_dev.as<uint8_t>(),
                            len, comp_len, sl.start_pos, ratio,
                            cfg_.candidate_block_size, cfg_.candidate_topk_blocks, stream_);
                        slot.shared_candidates_width = comp_len;
                        slot.shared_cand_seqlen = len;
                        uses_cand = true;
                    }
                    slice_cand_mask = uses_cand ? slot.shared_cand_mask_dev.as<uint8_t>() : nullptr;
                    merge_mode = 0;
                    slot.shared_topk_seqlen = len;
                    slot.shared_topk_comp_k = comp_topk;
                } else if (slot.shared_topk_seqlen == len && slot.shared_topk_comp_k == comp_topk) {
                    merge_mode = 1;
                } else {
                    merge_mode = 2;
                    slot.shared_topk_seqlen = len;
                    slot.shared_topk_comp_k = comp_topk;
                }
            }
        }

        const int slot_total_topk = sw_topk + comp_topk;
        max_total_topk = std::max(max_total_topk, slot_total_topk);
        const size_t need_topk_bytes = static_cast<size_t>(len) * std::max(1, slot_total_topk) * sizeof(int32_t);
        if (slot.shared_topk_idxs_dev.bytes() < need_topk_bytes) {
            slot.shared_topk_idxs_dev.allocate(need_topk_bytes);
        }
        int32_t* slot_topk_base = slot.shared_topk_idxs_dev.as<int32_t>();

        for (int s = 0; s < len; ++s) {
            h_tok_descs[off + s] = kernels::BatchAttnTokenDesc{
                sw_kv_ptr,
                comp_fp4_ptr,
                comp_sc_ptr,
                slice_idx_sc ? (slice_idx_sc + static_cast<size_t>(s) * comp_len) : nullptr,
                slice_cand_mask ? (slice_cand_mask + static_cast<size_t>(s) * comp_len) : nullptr,
                slot_topk_base + static_cast<size_t>(s) * slot_total_topk,
                s,
                sl.start_pos,
                sw_len,
                sw_topk,
                comp_len,
                comp_topk,
                sw_hist_len,
                merge_mode};
        }
    }

    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_st, h_st, sw_bytes + tok_bytes, cudaMemcpyHostToDevice, stream_));
    kernels::launch_csa2_batched_sw_kv(kv_norm, d_sw_descs, n_active, cfg_.head_dim, win, win_cap, stream_);
    kernels::launch_csa2_batched_topk_merge(d_tok_descs, total_tokens, win, ratio, stream_);

    const auto* sink_t = weights_->find(pfx + "attn_sink");
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    kernels::launch_csa2_batched_sparse_attn(
        q, d_tok_descs,
        sink_t ? static_cast<const float*>(sink_t->data) : nullptr,
        attn_o, total_tokens, n_local_heads, cfg_.head_dim, max_total_topk, softmax_scale, stream_);

    scratch_.restore(batch_mark);
}

void DeepSeekV41Model::run_seg_attn_post_and_allreduce(int layer_id,
                                                       int seqlen,
                                                       __nv_bfloat16* attn_o,
                                                       const int32_t* pos_dev,
                                                       const float* cos_tbl,
                                                       const float* sin_tbl,
                                                       int n_local_heads,
                                                       int n_local_groups,
                                                       float* out_tp_partial_f32,
                                                       __nv_bfloat16* out_tp_partial_bf16) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const int group_in_dim = (n_local_heads * cfg_.head_dim) / n_local_groups;
    const auto& wo_a = weights_->get(pfx + "wo_a.weight");
    const auto& wo_b = weights_->get(pfx + "wo_b.weight");
    const int gidx = layer_id * kMaxGraphM + (seqlen - 1);
    auto* wo_mid = seg_wo_mid_.as<__nv_bfloat16>();
    auto post_body = [&]() {
        kernels::launch_apply_rope_tail(attn_o, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(attn_o, seqlen * n_local_heads, cfg_.head_dim, stream_);
        kernels::launch_grouped_wo_a_tensor(attn_o, wo_a, wo_mid, seqlen, n_local_groups, cfg_.o_lora_rank, group_in_dim, stream_);
        if (out_tp_partial_bf16) {
            kernels::launch_linear(wo_mid, wo_b, out_tp_partial_bf16, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
        } else {
            kernels::launch_linear_f32_out(wo_mid, wo_b, out_tp_partial_f32, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
        }
    };
    if (seg_attn_post_graphs_[gidx] != nullptr) {
        SPARK_CUDA_CHECK(cudaGraphLaunch(seg_attn_post_graphs_[gidx], stream_));
    } else if (!seg_attn_post_warmed_[gidx]) {
        seg_attn_post_warmed_[gidx] = 1;
        post_body();
    } else {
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
        post_body();
        SPARK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
        captured = true;
        SPARK_CUDA_CHECK(cudaGraphInstantiate(&seg_attn_post_graphs_[gidx], graph, 0));
        SPARK_CUDA_CHECK(cudaGraphDestroy(graph));
        SPARK_CUDA_CHECK(cudaGraphLaunch(seg_attn_post_graphs_[gidx], stream_));
    }
    if (out_tp_partial_bf16) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(out_tp_partial_bf16), static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
    } else {
        comm_->all_reduce_sum_f32(out_tp_partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
    }
}

void DeepSeekV41Model::run_attention(int layer_id,
                                     const __nv_bfloat16* x_norm,
                                     __nv_bfloat16* attn_out,
                                     int seqlen,
                                     int start_pos,
                                     bool precomputed_qkv,
                                     float* out_tp_partial_f32,
                                     bool use_seg_post_graph,
                                     __nv_bfloat16* out_tp_partial_bf16) {
    const std::string pfx = "layers." + std::to_string(layer_id) + ".attn.";
    const bool tp_attn = tp_attn_;
    const int n_local_heads = n_local_heads_;
    const int n_local_groups = n_local_groups_;
    const int ratio = cfg_.compress_ratio(layer_id);

    auto* qr = precomputed_qkv ? seg_qr_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.q_lora_rank);
    auto* qr_norm = precomputed_qkv ? seg_qr_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.q_lora_rank);
    auto* q = precomputed_qkv ? seg_q_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_heads * cfg_.head_dim);
    auto* kv = precomputed_qkv ? seg_kv_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    auto* kv_norm = precomputed_qkv ? seg_kv_norm_.as<__nv_bfloat16>() : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.head_dim);
    const int32_t* pos_dev = pos_dev_.as<int32_t>();

    const float* cos_tbl = (ratio > 0) ? rope_cos_comp_.as<float>() : rope_cos_sw_.as<float>();
    const float* sin_tbl = (ratio > 0) ? rope_sin_comp_.as<float>() : rope_sin_sw_.as<float>();

    auto prof_mark = [&](double& acc, std::chrono::steady_clock::time_point& t_prev) {
        if (!profile_enabled_) return;
        cudaStreamSynchronize(stream_);
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;
    };
    auto tp = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    if (!precomputed_qkv) {
        kernels::launch_linear(x_norm, weights_->get(pfx + "wq_a.weight"), qr, seqlen, cfg_.q_lora_rank, cfg_.hidden_size, false, stream_);
        const auto& qn_w = weights_->get(pfx + "q_norm.weight");
        kernels::launch_rmsnorm(qr,
                                qn_w.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(qn_w.data) : nullptr,
                                qn_w.dtype == TensorDType::FP32 ? static_cast<const float*>(qn_w.data) : nullptr,
                                qr_norm, seqlen, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
        kernels::launch_linear(qr_norm, weights_->get(pfx + "wq_b.weight"), q, seqlen, n_local_heads * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
        kernels::launch_apply_rope_tail(q, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);

        kernels::launch_linear(x_norm, weights_->get(pfx + "wkv.weight"), kv, seqlen, cfg_.head_dim, cfg_.hidden_size, false, stream_);
        const auto& kvn_w = weights_->get(pfx + "kv_norm.weight");
        kernels::launch_rmsnorm(kv,
                                kvn_w.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(kvn_w.data) : nullptr,
                                kvn_w.dtype == TensorDType::FP32 ? static_cast<const float*>(kvn_w.data) : nullptr,
                                kv_norm, seqlen, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
        kernels::launch_apply_rope_tail(kv_norm, cos_tbl, sin_tbl, pos_dev, seqlen, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(kv_norm, seqlen, cfg_.head_dim, stream_);
    }
    prof_mark(prof_.attn_qkv_ms, tp);

    auto* attn_o = use_seg_post_graph
                       ? seg_attn_o_.as<__nv_bfloat16>()
                       : scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_heads * cfg_.head_dim);
    {
        const size_t kv_slice_mark = scratch_.mark();
        run_attention_kv_slice(layer_id, x_norm, qr_norm, q, kv_norm, pos_dev, attn_o, seqlen, start_pos, n_local_heads);
        scratch_.restore(kv_slice_mark);
    }
    if (profile_enabled_) tp = std::chrono::steady_clock::now();

    int group_in_dim = (n_local_heads * cfg_.head_dim) / n_local_groups;
    const auto& wo_a = weights_->get(pfx + "wo_a.weight");
    const auto& wo_b = weights_->get(pfx + "wo_b.weight");

    if (use_seg_post_graph && tp_attn && seqlen >= 1 && seqlen <= kMaxGraphM) {
        run_seg_attn_post_and_allreduce(layer_id, seqlen, attn_o, pos_dev, cos_tbl, sin_tbl,
                                        n_local_heads, n_local_groups, out_tp_partial_f32, out_tp_partial_bf16);
        return;
    }

    // Inverse RoPE on tail 64 dims of output (critical DeepSeek-V4.1 CSA2 detail!)
    kernels::launch_apply_rope_tail(attn_o, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);

    // FP8 act_quant on attn_o -> grouped block-diagonal wo_a -> wo_b (+ TP AllReduce if TP=2)
    kernels::launch_act_quant_fp8_inplace(attn_o, seqlen * n_local_heads, cfg_.head_dim, stream_);
    prof_mark(prof_.attn_csa2_ms, tp);

    auto* wo_mid = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * n_local_groups * cfg_.o_lora_rank);
    kernels::launch_grouped_wo_a_tensor(attn_o, wo_a,
                                        wo_mid, seqlen, n_local_groups, cfg_.o_lora_rank, group_in_dim, stream_);

    if (tp_attn) {
        if (use_bf16_rdma_) {
            auto* partial_bf16 = out_tp_partial_bf16 ? out_tp_partial_bf16 : attn_out;
            kernels::launch_linear(wo_mid, wo_b, partial_bf16, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
            prof_mark(prof_.attn_wo_ms, tp);
            comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(partial_bf16), static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            prof_mark(prof_.attn_rdma_ms, tp);
        } else {
            auto* partial_f32 = out_tp_partial_f32 ? out_tp_partial_f32 : scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.hidden_size);
            kernels::launch_linear_f32_out(wo_mid, wo_b, partial_f32, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
            prof_mark(prof_.attn_wo_ms, tp);
            comm_->all_reduce_sum_f32(partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            if (!out_tp_partial_f32) {
                kernels::launch_copy_f32_to_bf16(attn_out, partial_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            }
            prof_mark(prof_.attn_rdma_ms, tp);
        }
    } else {
        kernels::launch_linear(wo_mid, wo_b, attn_out, seqlen, cfg_.hidden_size, n_local_groups * cfg_.o_lora_rank, false, stream_);
        prof_mark(prof_.attn_wo_ms, tp);
    }
}

void DeepSeekV41Model::run_moe(int layer_id,
                               const __nv_bfloat16* x_norm,
                               __nv_bfloat16* moe_out,
                               int seqlen,
                               bool is_mtp,
                               int mtp_stage,
                               const uint8_t* image_mask_dev) {
    const std::string pfx = is_mtp
                                ? ("mtp." + std::to_string(mtp_stage) + ".ffn.")
                                : ("layers." + std::to_string(layer_id) + ".ffn.");
    const int n_experts = is_mtp ? cfg_.dspark_n_routed_experts : cfg_.n_routed_experts;
    const int topk = is_mtp ? cfg_.dspark_num_experts_per_tok : cfg_.num_experts_per_tok;

    const MoEPartition& mp = is_mtp ? mtp_moe_part_[mtp_stage] : layer_moe_part_[layer_id];
    const int exp_start = mp.exp_start;
    const int exp_count = mp.exp_count;
    const int local_inter = mp.inter_dim;
    const int exp_end = exp_start + exp_count;

    // 1. Router gate logits -> sqrtsoftplus + bias + topk
    auto prof_mark_m = [&](double& acc, std::chrono::steady_clock::time_point& t_prev) {
        if (!profile_enabled_ || is_mtp) return;
        cudaStreamSynchronize(stream_);
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;
    };
    auto tpm = (profile_enabled_ && !is_mtp) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    auto* router_logits = scratch_.alloc<float>(static_cast<size_t>(seqlen) * n_experts);
    kernels::launch_linear_f32_out(x_norm, weights_->get(pfx + "gate.weight"), router_logits, seqlen, n_experts, cfg_.hidden_size, false, stream_);

    auto* topk_w = scratch_.alloc<float>(static_cast<size_t>(seqlen) * topk);
    auto* topk_i = scratch_.alloc<int32_t>(static_cast<size_t>(seqlen) * topk);
    const auto* gate_bias = weights_->find(pfx + "gate.bias");
    const auto* gate_bias_vl = (!is_mtp && image_mask_dev) ? weights_->find(pfx + "gate.bias_vl") : nullptr;
    kernels::launch_moe_gate(router_logits,
                             gate_bias ? static_cast<const float*>(gate_bias->data) : nullptr,
                             topk_w, topk_i, seqlen, n_experts, topk,
                             cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_,
                             is_mtp ? 1.0f : expert_topp(),
                             gate_bias_vl ? static_cast<const float*>(gate_bias_vl->data) : nullptr,
                             image_mask_dev,
                             is_mtp ? nullptr : expert_topp_dev_.as<float>());
    prof_mark_m(prof_.moe_gate_ms, tpm);

    // 2. Dispatch local routed experts:
    //    Fast path (seqlen <= 32: Decode M=1, DSpark draft M=5, DSpark verify M=6, short prefill):
    //    ZERO-HOST-SYNC fused batched GPU MoE dispatch (2 launches total!)
    auto* y_acc_f32 = scratch_.alloc<float>(static_cast<size_t>(seqlen) * cfg_.hidden_size);
    const size_t moe_tmp_mark = scratch_.mark();

    const int ubpw_chk = (!is_mtp && layer_id < static_cast<int>(layer_uniform_exl3_bpw_.size()))
                             ? layer_uniform_exl3_bpw_[layer_id]
                             : 0;
    const GpuBuffer& desc_buf = is_mtp ? mtp_expert_descs_[mtp_stage] : layer_expert_descs_[layer_id];
    const auto* first_e = weights_->find(pfx + "experts." + std::to_string(exp_start) + ".w1.weight");
    const bool is_pure_mxfp4 = (first_e && first_e->dtype == TensorDType::MXFP4_UE8M0);
    const bool is_exl3_layer = (!is_pure_mxfp4 && first_e && first_e->dtype == TensorDType::EXL3_TRELLIS);
    const bool is_uniform_exl3 = (!is_pure_mxfp4 && (ubpw_chk == 250 || ubpw_chk == 275 || ubpw_chk == 300));
    const auto& rcfg = RuntimeConfig::global();
    const int kExl3TcMinM = rcfg.exl3_tc_prefill_min_m;
    const int kDequantMinM = rcfg.exl3_dequant_min_m;
    const bool use_tc_prefill = (!is_mtp && seqlen >= kExl3TcMinM && is_exl3_layer &&
                                 desc_buf.bytes() > 0 && exp_count <= 1024 &&
                                 (cfg_.hidden_size % 32 == 0) && (local_inter % 32 == 0));
    const bool use_mxfp4_tc_prefill = (!is_mtp && seqlen >= 96 && is_pure_mxfp4 &&
                                       desc_buf.bytes() > 0 && exp_count <= 1024 &&
                                       (cfg_.hidden_size % 32 == 0) && (local_inter % 32 == 0));
    const bool any_tc_prefill = (use_tc_prefill || use_mxfp4_tc_prefill);
    const size_t fused_act_bytes = static_cast<size_t>(seqlen) * topk * local_inter * sizeof(__nv_bfloat16);
    const bool use_l2_dequant_prefill = (!any_tc_prefill && seqlen >= kDequantMinM &&
                                         is_uniform_exl3 &&
                                         (cfg_.hidden_size % 32 == 0) && (local_inter % 32 == 0));
    const bool use_fused_moe = (!any_tc_prefill && !use_l2_dequant_prefill &&
                                fused_act_bytes <= (32ULL * 1024 * 1024) &&
                                desc_buf.bytes() > 0);
    const auto& sh_w1 = weights_->get(pfx + "shared_experts.w1.weight");
    const auto& sh_w3 = weights_->get(pfx + "shared_experts.w3.weight");
    const auto& sh_w2 = weights_->get(pfx + "shared_experts.w2.weight");
    const int sh_inter = static_cast<int>(sh_w1.shape[0]);
    const bool eager_overlap_sh = (use_fused_moe && (is_uniform_exl3 || is_pure_mxfp4) &&
                                   sh_inter < cfg_.moe_intermediate_size && comm_->world_size() > 1 &&
                                   seqlen >= 1 && seqlen * topk <= 256 &&
                                   (cfg_.hidden_size % 128 == 0) &&
                                   (is_pure_mxfp4 || (local_inter % 128 == 0)));
    bool eager_fused_shared_done = false;
    bool tc_shared_pre_done = false;
    if (eager_overlap_sh) {
        size_t need_sh = static_cast<size_t>(seqlen) * sh_inter * sizeof(__nv_bfloat16);
        size_t need_so = static_cast<size_t>(seqlen) * cfg_.hidden_size * sizeof(float);
        if (shared_act_buf_.bytes() < need_sh || shared_out_f32_.bytes() < need_so) {
            invalidate_decode_graphs();
        }
        if (shared_g_buf_.bytes() < need_sh) shared_g_buf_.allocate(need_sh);
        if (shared_u_buf_.bytes() < need_sh) shared_u_buf_.allocate(need_sh);
        if (shared_act_buf_.bytes() < need_sh) shared_act_buf_.allocate(need_sh);
        if (shared_out_f32_.bytes() < need_so) shared_out_f32_.allocate(need_so);
        SPARK_CUDA_CHECK(cudaEventRecord(ev_xnorm_ready_, stream_));
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, ev_xnorm_ready_, 0));
        kernels::launch_shared_w13_swiglu(x_norm, sh_w1, sh_w3,
                                          shared_g_buf_.as<__nv_bfloat16>(), shared_u_buf_.as<__nv_bfloat16>(),
                                          shared_act_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, cfg_.hidden_size,
                                          cfg_.swiglu_limit, shared_stream_);
        kernels::launch_linear_f32_out(shared_act_buf_.as<__nv_bfloat16>(), sh_w2, shared_out_f32_.as<float>(), seqlen, cfg_.hidden_size, sh_inter, false, shared_stream_);
        SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, shared_stream_));
        if (is_pure_mxfp4 && !(seqlen == 1 && topk <= 16)) {
            SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(seqlen) * cfg_.hidden_size * sizeof(float), stream_));
        }
    } else if (any_tc_prefill && sh_inter < cfg_.moe_intermediate_size && comm_->world_size() > 1) {
        // Compute sharded shared_experts FIRST while x_norm (20-40 MiB) is still L2-hot, overwriting y_acc_f32
        // directly (accumulate=false) to skip cudaMemsetAsync (40-80 MiB) and the RMW read after routed MoE!
        auto* sh_g = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
        auto* sh_u = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
        auto* sh_a = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
        kernels::launch_linear(x_norm, sh_w1, sh_g, seqlen, sh_inter, cfg_.hidden_size, false, stream_);
        kernels::launch_linear(x_norm, sh_w3, sh_u, seqlen, sh_inter, cfg_.hidden_size, false, stream_);
        kernels::launch_swiglu_clamped(sh_g, sh_u, nullptr, sh_a, seqlen, sh_inter, cfg_.swiglu_limit, stream_);
        kernels::launch_linear_f32_out(sh_a, sh_w2, y_acc_f32, seqlen, cfg_.hidden_size, sh_inter, false, stream_);
        scratch_.restore(moe_tmp_mark);
        prof_mark_m(prof_.moe_shared_rdma_ms, tpm);
        tc_shared_pre_done = true;
    } else {
        SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(seqlen) * cfg_.hidden_size * sizeof(float), stream_));
    }

    bool tc_prefill_done = false;
    if (use_mxfp4_tc_prefill) {
        const size_t x2_elems = static_cast<size_t>(seqlen) * topk * local_inter;
        auto* tc_x2_fp8 = scratch_.alloc<uint8_t>(x2_elems);
        auto* tc_x2_sc  = scratch_.alloc<uint8_t>((x2_elems + 31) / 32);
        tc_prefill_done = kernels::launch_moe_prefill_mxfp4_tc(
            x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
            topk_i, topk_w, tc_x2_fp8, tc_x2_sc, y_acc_f32,
            exp_start, exp_count, topk, cfg_.hidden_size, local_inter,
            cfg_.swiglu_limit, seqlen, stream_);
        scratch_.restore(moe_tmp_mark);
    } else if (use_tc_prefill) {
        const size_t tc_elems = static_cast<size_t>(seqlen) * topk * local_inter;
        auto* tc_g = scratch_.alloc<__nv_bfloat16>(tc_elems);
        auto* tc_u = scratch_.alloc<__nv_bfloat16>(tc_elems);
        tc_prefill_done = kernels::launch_moe_prefill_exl3_fp8_tc(
            x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
            topk_i, topk_w, tc_g, tc_u, nullptr, y_acc_f32,
            exp_start, exp_count, topk, cfg_.hidden_size, local_inter,
            cfg_.swiglu_limit, seqlen, ubpw_chk, stream_);
        scratch_.restore(moe_tmp_mark);
    }
    if (!tc_prefill_done && use_fused_moe) {
        auto* act_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * topk * local_inter);
        if (is_pure_mxfp4) {
            const float* sh_ptr = eager_overlap_sh ? shared_out_f32_.as<float>() : nullptr;
            __nv_bfloat16* bf16_ptr = (eager_overlap_sh && use_bf16_rdma_) ? moe_out : nullptr;
            cudaEvent_t wait_ev = eager_overlap_sh ? ev_shared_done_ : nullptr;
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
                topk_i, topk_w, act_buf,
                exp_start, exp_count, topk, cfg_.hidden_size, local_inter,
                cfg_.swiglu_limit, stream_, seqlen);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                act_buf, desc_buf.as<kernels::ExpertWeightDesc>(),
                topk_i, y_acc_f32,
                exp_start, exp_count, topk, cfg_.hidden_size, local_inter,
                stream_, seqlen, /*reuse_groups=*/true, sh_ptr, bf16_ptr, wait_ev);
            eager_fused_shared_done = eager_overlap_sh;
        } else {
            const float* sh_ptr = eager_overlap_sh ? shared_out_f32_.as<float>() : nullptr;
            __nv_bfloat16* bf16_ptr = (eager_overlap_sh && use_bf16_rdma_) ? moe_out : nullptr;
            cudaEvent_t wait_ev = eager_overlap_sh ? ev_shared_done_ : nullptr;
            if (kernels::launch_moe_decode_exl3_paired(
                    x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
                    topk_i, topk_w, act_buf, y_acc_f32,
                    exp_start, exp_count, topk, cfg_.hidden_size, local_inter,
                    cfg_.swiglu_limit, seqlen, ubpw_chk, stream_, sh_ptr, bf16_ptr, wait_ev)) {
                eager_fused_shared_done = eager_overlap_sh;
            } else {
                if (eager_overlap_sh && seqlen * topk > 256) {
                    SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(seqlen) * cfg_.hidden_size * sizeof(float), stream_));
                }
                kernels::launch_moe_decode_w13_swiglu(
                    x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
                    topk_i, topk_w, act_buf,
                    exp_start, exp_count, topk, cfg_.hidden_size, local_inter,
                    cfg_.swiglu_limit, stream_, seqlen, ubpw_chk);
                kernels::launch_moe_decode_w2_reduce(
                    act_buf, desc_buf.as<kernels::ExpertWeightDesc>(),
                    topk_i, y_acc_f32,
                    exp_start, exp_count, topk, cfg_.hidden_size, local_inter,
                    stream_, seqlen, ubpw_chk, true, sh_ptr, bf16_ptr, wait_ev);
                eager_fused_shared_done = eager_overlap_sh;
            }
        }
        scratch_.restore(moe_tmp_mark);
    } else if (!tc_prefill_done) {
        auto* g_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.moe_intermediate_size);
        auto* u_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.moe_intermediate_size);
        auto* act_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.moe_intermediate_size);
        std::vector<float> h_w(static_cast<size_t>(seqlen) * topk);
        std::vector<int32_t> h_i(static_cast<size_t>(seqlen) * topk);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(h_w.data(), topk_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(h_i.data(), topk_i, h_i.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

        auto* exp_out = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.hidden_size);
        auto* tok_in = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * cfg_.hidden_size);
        auto* tok_sc = scratch_.alloc<float>(seqlen);

        std::vector<std::vector<std::pair<int, float>>> buckets(exp_count);
        for (int t = 0; t < seqlen; ++t) {
            for (int k = 0; k < topk; ++k) {
                int eid = h_i[t * topk + k];
                if (eid >= exp_start && eid < exp_end) {
                    buckets[eid - exp_start].emplace_back(t, h_w[t * topk + k]);
                }
            }
        }

        uint8_t* deq_fp8 = use_l2_dequant_prefill
                               ? scratch_.alloc<uint8_t>(static_cast<size_t>(cfg_.hidden_size) * local_inter)
                               : nullptr;
        uint8_t* deq_sc  = use_l2_dequant_prefill
                               ? scratch_.alloc<uint8_t>(static_cast<size_t>((cfg_.hidden_size + 31) / 32) * ((local_inter + 31) / 32))
                               : nullptr;

        for (int local_e = 0; local_e < exp_count; ++local_e) {
            const auto& items = buckets[local_e];
            if (items.empty()) continue;
            int eid = exp_start + local_e;
            int m_e = static_cast<int>(items.size());

            std::vector<float> scales_e(m_e);
            for (int j = 0; j < m_e; ++j) {
                int t = items[j].first;
                scales_e[j] = items[j].second;
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    tok_in + static_cast<size_t>(j) * cfg_.hidden_size,
                    x_norm + static_cast<size_t>(t) * cfg_.hidden_size,
                    static_cast<size_t>(cfg_.hidden_size) * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream_));
            }
            SPARK_CUDA_CHECK(cudaMemcpyAsync(tok_sc, scales_e.data(), m_e * sizeof(float), cudaMemcpyHostToDevice, stream_));

            const std::string ep = pfx + "experts." + std::to_string(eid) + ".";
            if (use_l2_dequant_prefill) {
                const auto& w1 = weights_->get(ep + "w1.weight");
                const auto& w3 = weights_->get(ep + "w3.weight");
                const auto& w2 = weights_->get(ep + "w2.weight");
                MappedTensor tmp{};
                tmp.dtype = TensorDType::MXFP8_UE8M0;
                tmp.data = deq_fp8;
                tmp.scale = deq_sc;
                kernels::launch_exl3_dequant_to_mxfp8(w1.data, w1.scale, w1.aux, w1.flags, w1.bpw_x100, deq_fp8, deq_sc, local_inter, cfg_.hidden_size, stream_);
                kernels::launch_linear(tok_in, tmp, g_buf, m_e, local_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_exl3_dequant_to_mxfp8(w3.data, w3.scale, w3.aux, w3.flags, w3.bpw_x100, deq_fp8, deq_sc, local_inter, cfg_.hidden_size, stream_);
                kernels::launch_linear(tok_in, tmp, u_buf, m_e, local_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_swiglu_clamped(g_buf, u_buf, tok_sc, act_buf, m_e, local_inter, cfg_.swiglu_limit, stream_);
                kernels::launch_exl3_dequant_to_mxfp8(w2.data, w2.scale, w2.aux, w2.flags, w2.bpw_x100, deq_fp8, deq_sc, cfg_.hidden_size, local_inter, stream_);
                kernels::launch_linear(act_buf, tmp, exp_out, m_e, cfg_.hidden_size, local_inter, false, stream_);
            } else {
                kernels::launch_linear(tok_in, weights_->get(ep + "w1.weight"), g_buf, m_e, local_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_linear(tok_in, weights_->get(ep + "w3.weight"), u_buf, m_e, local_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_swiglu_clamped(g_buf, u_buf, tok_sc, act_buf, m_e, local_inter, cfg_.swiglu_limit, stream_);
                kernels::launch_linear(act_buf, weights_->get(ep + "w2.weight"), exp_out, m_e, cfg_.hidden_size, local_inter, false, stream_);
            }

            for (int j = 0; j < m_e; ++j) {
                int t = items[j].first;
                kernels::launch_bf16_to_f32_add(
                    y_acc_f32 + static_cast<size_t>(t) * cfg_.hidden_size,
                    exp_out + static_cast<size_t>(j) * cfg_.hidden_size,
                    cfg_.hidden_size, stream_);
            }
        }
        scratch_.restore(moe_tmp_mark);
    }

    // 3. Shared expert + Cluster AllReduce (S6 SGLang Comm-Compute Overlap & 3x Single-AllReduce Fusion!)
    prof_mark_m(prof_.moe_routed_ms, tpm);

    if (sh_inter < cfg_.moe_intermediate_size && comm_->world_size() > 1) {
        if (eager_fused_shared_done) {
            if (use_bf16_rdma_) {
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(moe_out), static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            } else {
                comm_->all_reduce_sum_f32(y_acc_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
                kernels::launch_copy_f32_to_bf16(moe_out, y_acc_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            }
        } else {
            if (eager_overlap_sh) {
                SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_shared_done_, 0));
            }
            if (!tc_shared_pre_done) {
                auto* g_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
                auto* u_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
                auto* act_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
                kernels::launch_linear(x_norm, sh_w1, g_buf, seqlen, sh_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_linear(x_norm, sh_w3, u_buf, seqlen, sh_inter, cfg_.hidden_size, false, stream_);
                kernels::launch_swiglu_clamped(g_buf, u_buf, nullptr, act_buf, seqlen, sh_inter, cfg_.swiglu_limit, stream_);
                kernels::launch_linear_f32_out(act_buf, sh_w2, y_acc_f32, seqlen, cfg_.hidden_size, sh_inter, true, stream_);
            }
            if (use_bf16_rdma_) {
                kernels::launch_copy_f32_to_bf16(moe_out, y_acc_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
                comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(moe_out), static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            } else {
                comm_->all_reduce_sum_f32(y_acc_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
                kernels::launch_copy_f32_to_bf16(moe_out, y_acc_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
            }
        }
    } else if (comm_->world_size() > 1) {
        // 2x Spark replicated shared expert: run local shared expert on `shared_stream_` CONCURRENTLY
        // while `stream_` performs CX7 RoCE v2 AllReduce of routed MoE output!
        size_t need_sh = static_cast<size_t>(seqlen) * sh_inter * sizeof(__nv_bfloat16);
        if (shared_act_buf_.bytes() < need_sh) {
            invalidate_decode_graphs();
        }
        if (shared_g_buf_.bytes() < need_sh) shared_g_buf_.allocate(need_sh);
        if (shared_u_buf_.bytes() < need_sh) shared_u_buf_.allocate(need_sh);
        if (shared_act_buf_.bytes() < need_sh) shared_act_buf_.allocate(need_sh);
        SPARK_CUDA_CHECK(cudaEventRecord(ev_xnorm_ready_, stream_));
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, ev_xnorm_ready_, 0));
        kernels::launch_linear(x_norm, sh_w1, shared_g_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, cfg_.hidden_size, false, shared_stream_);
        kernels::launch_linear(x_norm, sh_w3, shared_u_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, cfg_.hidden_size, false, shared_stream_);
        kernels::launch_swiglu_clamped(shared_g_buf_.as<__nv_bfloat16>(), shared_u_buf_.as<__nv_bfloat16>(),
                                       nullptr, shared_act_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, cfg_.swiglu_limit, shared_stream_);
        kernels::launch_linear(shared_act_buf_.as<__nv_bfloat16>(), sh_w2, moe_out, seqlen, cfg_.hidden_size, sh_inter, false, shared_stream_);
        SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, shared_stream_));

        // Execute CX7 RoCE v2 AllReduce concurrently with shared_stream_!
        comm_->all_reduce_sum_f32(y_acc_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
        SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_shared_done_, 0));
        kernels::launch_add_f32_to_bf16(moe_out, y_acc_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
    } else {
        auto* g_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
        auto* u_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
        auto* act_buf = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * sh_inter);
        kernels::launch_linear(x_norm, sh_w1, g_buf, seqlen, sh_inter, cfg_.hidden_size, false, stream_);
        kernels::launch_linear(x_norm, sh_w3, u_buf, seqlen, sh_inter, cfg_.hidden_size, false, stream_);
        kernels::launch_swiglu_clamped(g_buf, u_buf, nullptr, act_buf, seqlen, sh_inter, cfg_.swiglu_limit, stream_);
        kernels::launch_linear(act_buf, sh_w2, moe_out, seqlen, cfg_.hidden_size, sh_inter, false, stream_);
        kernels::launch_add_f32_to_bf16(moe_out, y_acc_f32, static_cast<size_t>(seqlen) * cfg_.hidden_size, stream_);
    }
    prof_mark_m(prof_.moe_shared_rdma_ms, tpm);
}

void DeepSeekV41Model::run_decode_ffn_block(int layer_id,
                                            __nv_bfloat16* h_stream,
                                            float* pre_mix,
                                            const __nv_bfloat16* h_next,
                                            const float* attn_pre) {
    // Real-Model Single-Token Decode FFN/MoE + mHC CUDA Graph (15 GPU ops -> 1 cudaGraphLaunch!)
    // Uses 100% fixed device buffers (h_buf_, pre_mix_buf_, decode_*) so graph capture is invariant
    // across all start_pos / comp_len values with zero pointer mutation.
    auto launch_body = [&]() {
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

        const auto& fnw = weights_->get(lp + "ffn_norm.weight");
        kernels::launch_hc_pre_rmsnorm(
            h_next, attn_pre,
            fnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fnw.data) : nullptr,
            fnw.dtype == TensorDType::FP32 ? static_cast<const float*>(fnw.data) : nullptr,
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
        kernels::launch_moe_gate(router_logits,
                                 gate_bias ? static_cast<const float*>(gate_bias->data) : nullptr,
                                 topk_w, topk_i, 1, n_experts, topk,
                                 cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_,
                                 expert_topp(), nullptr, nullptr, expert_topp_dev_.as<float>());

        SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(D) * sizeof(float), stream_));

        const GpuBuffer& desc_buf = layer_expert_descs_[layer_id];
        const auto* first_e = weights_->find(pfx + "experts." + std::to_string(exp_start) + ".w1.weight");
        bool is_pure_mxfp4 = (first_e && first_e->dtype == TensorDType::MXFP4_UE8M0 &&
                              weights_->parallel_mode() != ParallelMode::TP_EP_2X);
        if (is_pure_mxfp4) {
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
                topk_i, topk_w, act_buf,
                exp_start, exp_count, topk, D, local_inter,
                cfg_.swiglu_limit, stream_, 1);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                act_buf, desc_buf.as<kernels::ExpertWeightDesc>(),
                topk_i, y_acc_f32,
                exp_start, exp_count, topk, D, local_inter,
                stream_, 1);
        } else {
            int uniform_bpw = (layer_id < static_cast<int>(layer_uniform_exl3_bpw_.size()))
                                  ? layer_uniform_exl3_bpw_[layer_id]
                                  : 0;
            kernels::launch_moe_decode_w13_swiglu(
                x_norm, desc_buf.as<kernels::ExpertWeightDesc>(),
                topk_i, topk_w, act_buf,
                exp_start, exp_count, topk, D, local_inter,
                cfg_.swiglu_limit, stream_, 1, uniform_bpw);
            kernels::launch_moe_decode_w2_reduce(
                act_buf, desc_buf.as<kernels::ExpertWeightDesc>(),
                topk_i, y_acc_f32,
                exp_start, exp_count, topk, D, local_inter,
                stream_, 1, uniform_bpw);
        }

        const auto& sh_w1 = weights_->get(pfx + "shared_experts.w1.weight");
        const auto& sh_w3 = weights_->get(pfx + "shared_experts.w3.weight");
        const auto& sh_w2 = weights_->get(pfx + "shared_experts.w2.weight");
        int sh_inter = static_cast<int>(sh_w1.shape[0]);
        kernels::launch_linear(x_norm, sh_w1, g_buf, 1, sh_inter, D, false, stream_);
        kernels::launch_linear(x_norm, sh_w3, u_buf, 1, sh_inter, D, false, stream_);
        kernels::launch_swiglu_clamped(g_buf, u_buf, nullptr, act_buf, 1, sh_inter, cfg_.swiglu_limit, stream_);
        kernels::launch_linear(act_buf, sh_w2, moe_out, 1, D, sh_inter, false, stream_);
        kernels::launch_add_f32_to_bf16(moe_out, y_acc_f32, static_cast<size_t>(D), stream_);

        kernels::launch_hc_post(moe_out, h_next, ffn_post, ffn_comb, h_stream, 1, D, hc, stream_);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(pre_mix, ffn_pre, static_cast<size_t>(hc) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    };

    if (decode_ffn_graphs_[layer_id] != nullptr) {
        SPARK_CUDA_CHECK(cudaGraphLaunch(decode_ffn_graphs_[layer_id], stream_));
        return;
    }
    if (!decode_ffn_warmed_[layer_id]) {
        decode_ffn_warmed_[layer_id] = 1;
        launch_body();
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
    launch_body();
    SPARK_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
    captured = true;
    SPARK_CUDA_CHECK(cudaGraphInstantiate(&decode_ffn_graphs_[layer_id], graph, 0));
    SPARK_CUDA_CHECK(cudaGraphDestroy(graph));
    SPARK_CUDA_CHECK(cudaGraphLaunch(decode_ffn_graphs_[layer_id], stream_));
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
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const bool tp_attn = tp_attn_;
    const std::string ffx = lp + "ffn.";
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

    const std::string ap = lp + "attn.";
    const int n_local_heads = n_local_heads_;
    const int n_local_groups = n_local_groups_;
    const int gidx = layer_id * kMaxGraphM + (seqlen - 1);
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

    auto run_or_capture = [&](std::vector<cudaGraphExec_t>& gvec, std::vector<uint8_t>& wvec, auto&& body) {
        if (gvec[gidx] != nullptr) {
            SPARK_CUDA_CHECK(cudaGraphLaunch(gvec[gidx], stream_));
            return;
        }
        if (!wvec[gidx]) {
            wvec[gidx] = 1;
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
        SPARK_CUDA_CHECK(cudaGraphInstantiate(&gvec[gidx], graph, 0));
        SPARK_CUDA_CHECK(cudaGraphDestroy(graph));
        SPARK_CUDA_CHECK(cudaGraphLaunch(gvec[gidx], stream_));
    };

    // Segment A: [optional folded prev hc_post + register-direct hc_pre_rmsnorm] + Attn mHC + Q/KV + RoPE + KV FP8 quant!
    run_or_capture(seg_attn_pre_graphs_, seg_attn_pre_warmed_, [&]() {
        const auto& anw = weights_->get(lp + "attn_norm.weight");
        const auto* anw_bf16 = anw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(anw.data) : nullptr;
        const auto* anw_f32  = anw.dtype == TensorDType::FP32 ? static_cast<const float*>(anw.data) : nullptr;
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
        const auto& qn_w = weights_->get(ap + "q_norm.weight");
        kernels::launch_rmsnorm(seg_qr_.as<__nv_bfloat16>(),
                                qn_w.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(qn_w.data) : nullptr,
                                qn_w.dtype == TensorDType::FP32 ? static_cast<const float*>(qn_w.data) : nullptr,
                                seg_qr_norm_.as<__nv_bfloat16>(), seqlen, cfg_.q_lora_rank, cfg_.rms_norm_eps, stream_);
        kernels::launch_linear(seg_qr_norm_.as<__nv_bfloat16>(), weights_->get(ap + "wq_b.weight"), seg_q_.as<__nv_bfloat16>(),
                               seqlen, n_local_heads * cfg_.head_dim, cfg_.q_lora_rank, false, stream_);
        kernels::launch_apply_rope_tail(seg_q_.as<__nv_bfloat16>(), cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
        kernels::launch_linear(x_norm, weights_->get(ap + "wkv.weight"), seg_kv_.as<__nv_bfloat16>(),
                               seqlen, cfg_.head_dim, D, false, stream_);
        const auto& kvn_w = weights_->get(ap + "kv_norm.weight");
        kernels::launch_rmsnorm(seg_kv_.as<__nv_bfloat16>(),
                                kvn_w.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(kvn_w.data) : nullptr,
                                kvn_w.dtype == TensorDType::FP32 ? static_cast<const float*>(kvn_w.data) : nullptr,
                                seg_kv_norm_.as<__nv_bfloat16>(), seqlen, cfg_.head_dim, cfg_.rms_norm_eps, stream_);
        kernels::launch_apply_rope_tail(seg_kv_norm_.as<__nv_bfloat16>(), cos_tbl, sin_tbl, pos_dev, seqlen, 1, cfg_.head_dim, cfg_.qk_rope_head_dim, false, stream_, rope_len_);
        kernels::launch_act_quant_fp8_inplace(seg_kv_norm_.as<__nv_bfloat16>(), seqlen, cfg_.head_dim, stream_);
    });

    // KV cache update & CSA2 sparse attention (single stream or batched multi-slot continuous batch)
    if (batch_slices == nullptr) {
        run_attention_kv_slice(layer_id, x_norm, seg_qr_norm_.as<__nv_bfloat16>(),
                               seg_q_.as<__nv_bfloat16>(), seg_kv_norm_.as<__nv_bfloat16>(),
                               pos_dev, attn_o, seqlen, start_pos, n_local_heads);
    } else {
        run_attention_kv_batch(layer_id, x_norm, seg_qr_norm_.as<__nv_bfloat16>(),
                               seg_q_.as<__nv_bfloat16>(), seg_kv_norm_.as<__nv_bfloat16>(),
                               pos_dev, attn_o, seqlen, n_local_heads,
                               *batch_slices, *batch_offsets);
    }

    // Segment A2 (TP Attn only): inv-RoPE + FP8 quant + grouped wo_a + wo_b (CUDA Graph) + TP AllReduce.
    // On EP_3X / Native-TP3 (!tp_attn), Attention has NO RDMA AllReduce, so inv-RoPE + wo_a + wo_b are
    // folded DIRECTLY into Segment B (seg_ffn_graphs_) -> only 2 CUDA Graph launches per layer!
    if (tp_attn) {
        run_seg_attn_post_and_allreduce(layer_id, seqlen, attn_o, pos_dev, cos_tbl, sin_tbl,
                                        n_local_heads, n_local_groups, y_acc_f32,
                                        use_bf16_rdma_ ? sub_out : nullptr);
    }

    // Segment B: [optional folded !tp_attn inv-RoPE + wo_a + wo_b] + fused attn hc_post_pre_rmsnorm +
    //            FFN mHC + gate + concurrent shared_stream_ + EXL3/MXFP4 routed MoE!
    run_or_capture(seg_ffn_graphs_, seg_ffn_warmed_, [&]() {
        const auto& fnw = weights_->get(lp + "ffn_norm.weight");
        const auto* fnw_bf16 = fnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fnw.data) : nullptr;
        const auto* fnw_f32  = fnw.dtype == TensorDType::FP32 ? static_cast<const float*>(fnw.data) : nullptr;
        if (!tp_attn) {
            const int group_in_dim = (n_local_heads * cfg_.head_dim) / n_local_groups;
            const auto& wo_a = weights_->get(ap + "wo_a.weight");
            const auto& wo_b = weights_->get(ap + "wo_b.weight");
            auto* wo_mid = seg_wo_mid_.as<__nv_bfloat16>();
            kernels::launch_apply_rope_tail(attn_o, cos_tbl, sin_tbl, pos_dev, seqlen, n_local_heads, cfg_.head_dim, cfg_.qk_rope_head_dim, true, stream_, rope_len_);
            kernels::launch_act_quant_fp8_inplace(attn_o, seqlen * n_local_heads, cfg_.head_dim, stream_);
            kernels::launch_grouped_wo_a_tensor(attn_o, wo_a, wo_mid, seqlen, n_local_groups, cfg_.o_lora_rank, group_in_dim, stream_);
            kernels::launch_linear(wo_mid, wo_b, sub_out, seqlen, D, n_local_groups * cfg_.o_lora_rank, false, stream_);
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

        const auto& sh_w1 = *sh_w1_chk;
        const auto& sh_w3 = weights_->get(ffx + "shared_experts.w3.weight");
        const auto& sh_w2 = weights_->get(ffx + "shared_experts.w2.weight");
        const int sh_inter = static_cast<int>(sh_w1.shape[0]);
        const MoEPartition& mp = layer_moe_part_[layer_id];
        const int exp_start = mp.exp_start;
        const int exp_count = mp.exp_count;
        const int local_inter = mp.inter_dim;
        const auto* first_e = weights_->find(ffx + "experts." + std::to_string(exp_start) + ".w1.weight");
        const bool is_pure_mxfp4 = (first_e && first_e->dtype == TensorDType::MXFP4_UE8M0);
        const int ubpw = (layer_id < static_cast<int>(layer_uniform_exl3_bpw_.size())) ? layer_uniform_exl3_bpw_[layer_id] : 0;
        const bool is_exl3_det = (!is_pure_mxfp4 && (ubpw == 250 || ubpw == 275 || ubpw == 300) &&
                                  (D % 128 == 0) && (local_inter % 128 == 0) &&
                                  seqlen * cfg_.num_experts_per_tok <= 256);
        const bool is_mxfp4_fused = (is_pure_mxfp4 && seqlen * cfg_.num_experts_per_tok <= 256);
        const bool is_mxfp4_det_m1 = (is_pure_mxfp4 && seqlen == 1 && cfg_.num_experts_per_tok <= 16);
        const bool overlap_shared = (seqlen >= 1 &&
                                     shared_act_buf_.bytes() >= static_cast<size_t>(seqlen) * sh_inter * sizeof(__nv_bfloat16) &&
                                     shared_out_f32_.bytes() >= static_cast<size_t>(seqlen) * D * sizeof(float));
        const bool overlap_shared_w2 = (overlap_shared && (is_exl3_det || is_mxfp4_fused));

        if (overlap_shared) {
            SPARK_CUDA_CHECK(cudaEventRecord(ev_xnorm_ready_, stream_));
            SPARK_CUDA_CHECK(cudaStreamWaitEvent(shared_stream_, ev_xnorm_ready_, 0));
            kernels::launch_shared_w13_swiglu(x_norm, sh_w1, sh_w3,
                                              decode_g_buf_.as<__nv_bfloat16>(), decode_u_buf_.as<__nv_bfloat16>(),
                                              shared_act_buf_.as<__nv_bfloat16>(), seqlen, sh_inter, D,
                                              cfg_.swiglu_limit, shared_stream_);
            if (overlap_shared_w2) {
                kernels::launch_linear_f32_out(shared_act_buf_.as<__nv_bfloat16>(), sh_w2, shared_out_f32_.as<float>(), seqlen, D, sh_inter, false, shared_stream_);
            }
            SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, shared_stream_));
        }

        auto* rlog = decode_router_logits_.as<float>();
        auto* tw = decode_topk_w_.as<float>();
        auto* ti = decode_topk_i_.as<int32_t>();
        kernels::launch_linear_f32_out(x_norm, weights_->get(ffx + "gate.weight"), rlog, seqlen, cfg_.n_routed_experts, D, false, stream_);
        const auto* gbias = weights_->find(ffx + "gate.bias");
        kernels::launch_moe_gate(rlog, gbias ? static_cast<const float*>(gbias->data) : nullptr,
                                 tw, ti, seqlen, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
                                 cfg_.norm_topk_prob, cfg_.routed_scaling_factor, stream_,
                                 expert_topp(), nullptr, nullptr, expert_topp_dev_.as<float>());

        bool fused_done = false;
        if (!is_exl3_det && !is_mxfp4_det_m1) {
            SPARK_CUDA_CHECK(cudaMemsetAsync(y_acc_f32, 0, static_cast<size_t>(seqlen) * D * sizeof(float), stream_));
        }
        if (is_pure_mxfp4) {
            const float* sh_ptr = overlap_shared_w2 ? shared_out_f32_.as<float>() : nullptr;
            __nv_bfloat16* bf16_ptr = (overlap_shared_w2 && use_bf16_rdma_) ? sub_out : nullptr;
            cudaEvent_t wait_ev = overlap_shared_w2 ? ev_shared_done_ : nullptr;
            kernels::launch_moe_decode_w13_swiglu_mxfp4(
                x_norm, layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
                ti, tw, decode_act_buf_.as<__nv_bfloat16>(),
                exp_start, exp_count, cfg_.num_experts_per_tok, D, local_inter,
                cfg_.swiglu_limit, stream_, seqlen);
            kernels::launch_moe_decode_w2_reduce_mxfp4(
                decode_act_buf_.as<__nv_bfloat16>(), layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
                ti, y_acc_f32, exp_start, exp_count, cfg_.num_experts_per_tok, D, local_inter,
                stream_, seqlen, /*reuse_groups=*/true, sh_ptr, bf16_ptr, wait_ev);
            fused_done = overlap_shared_w2;
        } else {
            const float* sh_ptr = overlap_shared_w2 ? shared_out_f32_.as<float>() : nullptr;
            __nv_bfloat16* bf16_ptr = (overlap_shared_w2 && use_bf16_rdma_) ? sub_out : nullptr;
            cudaEvent_t wait_ev = overlap_shared_w2 ? ev_shared_done_ : nullptr;
            if (kernels::launch_moe_decode_exl3_paired(
                    x_norm, layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
                    ti, tw, decode_act_buf_.as<__nv_bfloat16>(), y_acc_f32,
                    exp_start, exp_count, cfg_.num_experts_per_tok, D, local_inter,
                    cfg_.swiglu_limit, seqlen, ubpw, stream_, sh_ptr, bf16_ptr, wait_ev)) {
                fused_done = overlap_shared_w2;
            } else {
                kernels::launch_moe_decode_w13_swiglu(
                    x_norm, layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
                    ti, tw, decode_act_buf_.as<__nv_bfloat16>(),
                    exp_start, exp_count, cfg_.num_experts_per_tok, D, local_inter,
                    cfg_.swiglu_limit, stream_, seqlen, ubpw);
                kernels::launch_moe_decode_w2_reduce(
                    decode_act_buf_.as<__nv_bfloat16>(), layer_expert_descs_[layer_id].as<kernels::ExpertWeightDesc>(),
                    ti, y_acc_f32, exp_start, exp_count, cfg_.num_experts_per_tok, D, local_inter,
                    stream_, seqlen, ubpw, true, sh_ptr, bf16_ptr, wait_ev);
                fused_done = overlap_shared_w2;
            }
        }

        if (!fused_done) {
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
    });

    // Fused MoE AllReduce (BF16-wire default, FP32 opt-out) + [deferred into next seg_attn_pre when possible!]
    if (use_bf16_rdma_) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(sub_out), static_cast<size_t>(seqlen) * D, stream_);
        if (!defer_my_post) {
            kernels::launch_hc_post_bf16_update(
                sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre, seqlen, D, hc, stream_);
        }
    } else {
        comm_->all_reduce_sum_f32(y_acc_f32, static_cast<size_t>(seqlen) * D, stream_);
        if (!defer_my_post) {
            kernels::launch_hc_post_f32_update(
                y_acc_f32, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre, seqlen, D, hc, stream_);
        }
    }
    return true;
}

void DeepSeekV41Model::run_layer(int layer_id,
                                 __nv_bfloat16* h_stream,
                                 float* pre_mix,
                                 int seqlen,
                                 int start_pos,
                                 const std::vector<int32_t>& token_history,
                                 std::vector<std::future<std::vector<uint16_t>>>* engram_prefetch,
                                 const uint8_t* image_mask_dev,
                                 __nv_bfloat16* shared_x_norm_buf,
                                 bool* inout_x_norm_ready,
                                 size_t scratch_base_mark) {
    if (shared_x_norm_buf != nullptr) {
        scratch_.restore(scratch_base_mark);
    } else {
        scratch_.reset();
    }
    const bool precomputed_attn_xnorm = (shared_x_norm_buf != nullptr && inout_x_norm_ready != nullptr && *inout_x_norm_ready);
    if (inout_x_norm_ready != nullptr) *inout_x_norm_ready = false;
    const std::string lp = "layers." + std::to_string(layer_id) + ".";
    const int hc = cfg_.hc_mult;
    const int D = cfg_.hidden_size;

    // Optional NVMe Engram conditional memory injection (layers 1 and 14)
    auto prof_mark_l = [&](double& acc, std::chrono::steady_clock::time_point& t_prev) {
        if (!profile_enabled_) return;
        cudaStreamSynchronize(stream_);
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - t_prev).count();
        t_prev = now;
    };
    auto tpl = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    int eng_idx = cfg_.engram_index_for_layer(layer_id);
    if (eng_idx >= 0 && eng_idx < static_cast<int>(engram_tables_.size()) && engram_tables_[eng_idx]->is_open()) {
        const int ncols = engram_hasher_.n_hash_cols();
        const bool wkv_sharded = (eng_idx < static_cast<int>(engram_wkv_sharded_.size()) && engram_wkv_sharded_[eng_idx] != 0);
        const int local_cols = wkv_sharded ? (ncols / comm_->world_size()) : ncols;
        const int col_start = wkv_sharded ? (comm_->rank() * local_cols) : 0;
        std::vector<uint16_t> rows_bf16;
        if (engram_prefetch && eng_idx < static_cast<int>(engram_prefetch->size()) && (*engram_prefetch)[eng_idx].valid()) {
            rows_bf16 = (*engram_prefetch)[eng_idx].get();
        } else {
            std::vector<int64_t> hash_ids;
            engram_hasher_.compute_hashes(eng_idx, token_history, start_pos, seqlen, hash_ids,
                                          image_mask_history_.empty() ? nullptr : &image_mask_history_);
            if (wkv_sharded) {
                std::vector<int64_t> local_ids(static_cast<size_t>(seqlen) * local_cols);
                for (int s = 0; s < seqlen; ++s) {
                    for (int c = 0; c < local_cols; ++c) {
                        local_ids[static_cast<size_t>(s) * local_cols + c] =
                            hash_ids[static_cast<size_t>(s) * ncols + col_start + c];
                    }
                }
                rows_bf16.resize(local_ids.size() * cfg_.engram_head_dim);
                engram_tables_[eng_idx]->lookup_bf16(local_ids.data(), local_ids.size(), rows_bf16.data());
            } else {
                rows_bf16.resize(hash_ids.size() * cfg_.engram_head_dim);
                engram_tables_[eng_idx]->lookup_bf16(hash_ids.data(), hash_ids.size(), rows_bf16.data());
            }
        }

        const auto& wkv_t = weights_->get(lp + "engram.wkv.weight");
        const int out_dim = (hc + 1) * D;
        const int in_dim = local_cols * cfg_.engram_head_dim;
        auto* eng_in = scratch_.alloc<__nv_bfloat16>(rows_bf16.size());
        auto* eng_kv = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * out_dim);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(eng_in, rows_bf16.data(), rows_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
        if (wkv_sharded && comm_->world_size() > 1) {
            if (use_bf16_rdma_) {
                kernels::launch_linear(eng_in, wkv_t, eng_kv, seqlen, out_dim, in_dim, false, stream_);
                constexpr int kArChunkRows = 160;  // 7.81 MiB BF16 per chunk (<= 8 MiB RDMA_STAGE_BYTES)
                for (int r0 = 0; r0 < seqlen; r0 += kArChunkRows) {
                    int nr = std::min(kArChunkRows, seqlen - r0);
                    comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(eng_kv) + static_cast<size_t>(r0) * out_dim,
                                               static_cast<size_t>(nr) * out_dim, stream_);
                }
            } else {
                auto* eng_kv_f32 = scratch_.alloc<float>(static_cast<size_t>(seqlen) * out_dim);
                kernels::launch_linear_f32_out(eng_in, wkv_t, eng_kv_f32, seqlen, out_dim, in_dim, false, stream_);
                // Chunk AllReduce to <= 64 rows (~6.5 MiB) so prefills never exceed 8 MiB RDMA_STAGE_BYTES
                constexpr int kArChunkRows = 64;
                for (int r0 = 0; r0 < seqlen; r0 += kArChunkRows) {
                    int nr = std::min(kArChunkRows, seqlen - r0);
                    comm_->all_reduce_sum_f32(eng_kv_f32 + static_cast<size_t>(r0) * out_dim,
                                              static_cast<size_t>(nr) * out_dim, stream_);
                }
                kernels::launch_copy_f32_to_bf16(eng_kv, eng_kv_f32, static_cast<size_t>(seqlen) * out_dim, stream_);
            }
        } else {
            kernels::launch_linear(eng_in, wkv_t, eng_kv, seqlen, out_dim, in_dim, false, stream_);
        }
        kernels::launch_engram_gate_inject(
            h_stream, eng_kv,
            static_cast<const __nv_bfloat16*>(weights_->get(lp + "engram.q_weight").data),
            static_cast<const __nv_bfloat16*>(weights_->get(lp + "engram.k_weight").data),
            seqlen, hc, D, cfg_.rms_norm_eps, stream_, image_mask_dev);
        if (shared_x_norm_buf != nullptr) {
            scratch_.restore(scratch_base_mark);
        } else {
            scratch_.reset();
        }
        prof_mark_l(prof_.engram_ms, tpl);
    }

    if (!image_mask_dev && !precomputed_attn_xnorm && try_run_layer_segmented(layer_id, h_stream, pre_mix, seqlen, start_pos)) return;

    const bool can_graph_ffn = (!image_mask_dev && seqlen == 1 && use_decode_graph_ && comm_->world_size() == 1 &&
                                layer_expert_descs_[layer_id].bytes() > 0 &&
                                h_stream == h_buf_.as<__nv_bfloat16>() &&
                                pre_mix == pre_mix_buf_.as<float>());

    // ---- Attention Sub-block with Single-Pass Mega-mHC ----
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
        const auto& anw = weights_->get(lp + "attn_norm.weight");
        kernels::launch_hc_pre_rmsnorm(h_stream, pre_mix,
                                       anw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(anw.data) : nullptr,
                                       anw.dtype == TensorDType::FP32 ? static_cast<const float*>(anw.data) : nullptr,
                                       x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    }
    prof_mark_l(prof_.mhc_ms, tpl);
    const size_t attn_mark = scratch_.mark();
    run_attention(layer_id, x_norm, sub_out, seqlen, start_pos);
    scratch_.restore(attn_mark);
    if (profile_enabled_) tpl = std::chrono::steady_clock::now();

    // ---- MoE FFN Sub-block with Single-Pass Mega-mHC (CUDA-Graphed on M=1 Decode!) ----
    if (can_graph_ffn) {
        kernels::launch_hc_post(sub_out, h_stream, attn_post, attn_comb, h_next, seqlen, D, hc, stream_);
        prof_mark_l(prof_.mhc_ms, tpl);
        run_decode_ffn_block(layer_id, h_stream, pre_mix, h_next, attn_pre);
        return;
    }

    auto* ffn_pre = scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc);
    auto* ffn_post = scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc);
    auto* ffn_comb = scratch_.alloc<float>(static_cast<size_t>(seqlen) * hc * hc);

    const auto& fnw = weights_->get(lp + "ffn_norm.weight");
    kernels::launch_hc_post_bf16_pre_rmsnorm(
        sub_out, h_stream, attn_post, attn_comb, h_next, nullptr, nullptr,
        attn_pre,
        fnw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fnw.data) : nullptr,
        fnw.dtype == TensorDType::FP32 ? static_cast<const float*>(fnw.data) : nullptr,
        x_norm, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
    kernels::launch_hc_mixes_sinkhorn(
        h_next,
        static_cast<const float*>(weights_->get(lp + "hc_ffn_fn").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_scale").data),
        static_cast<const float*>(weights_->get(lp + "hc_ffn_base").data),
        ffn_pre, ffn_post, ffn_comb, seqlen, D, hc, cfg_.hc_sinkhorn_iters, cfg_.rms_norm_eps, cfg_.hc_eps, stream_);
    prof_mark_l(prof_.mhc_ms, tpl);
    const size_t ffn_mark = scratch_.mark();
    run_moe(layer_id, x_norm, sub_out, seqlen, false, 0, image_mask_dev);
    scratch_.restore(ffn_mark);
    if (profile_enabled_) tpl = std::chrono::steady_clock::now();

    const bool fuse_next_attn_norm =
        (shared_x_norm_buf != nullptr && inout_x_norm_ready != nullptr &&
         layer_id + 1 < cfg_.num_hidden_layers &&
         cfg_.engram_index_for_layer(layer_id + 1) < 0 &&
         (seqlen > kMaxGraphM || !use_decode_graph_ || profile_enabled_ || image_mask_dev != nullptr));
    if (fuse_next_attn_norm) {
        const auto& next_anw = weights_->get("layers." + std::to_string(layer_id + 1) + ".attn_norm.weight");
        kernels::launch_hc_post_bf16_pre_rmsnorm(
            sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre,
            ffn_pre,
            next_anw.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(next_anw.data) : nullptr,
            next_anw.dtype == TensorDType::FP32 ? static_cast<const float*>(next_anw.data) : nullptr,
            shared_x_norm_buf, seqlen, D, hc, cfg_.rms_norm_eps, stream_);
        *inout_x_norm_ready = true;
    } else {
        kernels::launch_hc_post_bf16_update(
            sub_out, h_next, ffn_post, ffn_comb, h_stream, pre_mix, ffn_pre, seqlen, D, hc, stream_);
    }
    prof_mark_l(prof_.mhc_ms, tpl);
}

std::vector<int32_t> DeepSeekV41Model::distributed_argmax_f32(const float* logits_local_dev,
                                                              int rows,
                                                              int local_v,
                                                              int vocab_start) {
    if (rows <= 0) return {};
    if (argmax_vals_dev_.bytes() < static_cast<size_t>(rows) * sizeof(float)) {
        argmax_vals_dev_.allocate(static_cast<size_t>(rows) * sizeof(float));
        argmax_idxs_dev_.allocate(static_cast<size_t>(rows) * sizeof(int32_t));
    }
    kernels::launch_argmax_f32(logits_local_dev, argmax_vals_dev_.as<float>(), argmax_idxs_dev_.as<int32_t>(),
                               rows, local_v, vocab_start, stream_);
    std::vector<float> h_vals(rows);
    std::vector<int32_t> h_idxs(rows);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(h_vals.data(), argmax_vals_dev_.data(), rows * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    SPARK_CUDA_CHECK(cudaMemcpyAsync(h_idxs.data(), argmax_idxs_dev_.data(), rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    bool cancel_all = false;
    const std::vector<uint8_t>* cancel_rows = nullptr;
    detail::get_argmax_cancel_state(cancel_all, cancel_rows);
    auto is_row_cancelled = [&](int r) -> bool {
        if (comm_->rank() != 0) return false;
        if (cancel_all) return true;
        return (cancel_rows != nullptr && r >= 0 && static_cast<size_t>(r) < cancel_rows->size() &&
                (*cancel_rows)[static_cast<size_t>(r)] != 0);
    };

    if (comm_->world_size() > 1) {
        struct ArgPair { float val; int32_t idx; };
        std::vector<ArgPair> local_p(rows);
        for (int r = 0; r < rows; ++r) {
            if (is_row_cancelled(r)) {
                local_p[r] = ArgPair{INFINITY, cfg_.eos_token_id};
            } else if (local_v < cfg_.vocab_size || comm_->rank() == 0) {
                local_p[r] = ArgPair{h_vals[r], h_idxs[r]};
            } else {
                local_p[r] = ArgPair{-INFINITY, cfg_.eos_token_id};
            }
        }
        std::vector<ArgPair> all_p(static_cast<size_t>(comm_->world_size()) * rows);
        comm_->all_gather_bytes_host(local_p.data(), all_p.data(), static_cast<size_t>(rows) * sizeof(ArgPair));
        for (int r = 0; r < rows; ++r) {
            float bv = all_p[r].val;
            int32_t bi = all_p[r].idx;
            if (!(std::isinf(bv) && bv > 0.0f && bi == cfg_.eos_token_id)) {
                for (int w = 1; w < comm_->world_size(); ++w) {
                    const auto& cand = all_p[static_cast<size_t>(w) * rows + r];
                    if (cand.val > bv || (cand.val == bv && cand.idx < bi)) {
                        bv = cand.val;
                        bi = cand.idx;
                    }
                }
            }
            h_idxs[r] = bi;
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            if (is_row_cancelled(r)) h_idxs[r] = cfg_.eos_token_id;
        }
    }
    return h_idxs;
}

std::vector<float> DeepSeekV41Model::forward_logits(const std::vector<int32_t>& tokens,
                                                    int start_pos,
                                                    const std::vector<ImageInput>* images) {
    if (start_pos < 0 || start_pos > cfg_.runtime_max_seq_len ||
        tokens.size() > 65535ULL ||
        static_cast<int>(tokens.size()) > cfg_.runtime_max_seq_len - start_pos) {
        throw std::invalid_argument(
            "DeepSeekV41Model::forward_logits: start_pos/seqlen out of [0, runtime_max_seq_len] or > 65535");
    }
    return forward_internal(tokens, start_pos, false, false, nullptr, images);
}

std::vector<float> DeepSeekV41Model::forward_internal(const std::vector<int32_t>& tokens,
                                                      int start_pos,
                                                      bool all_logits,
                                                      bool capture_main_hidden_dev,
                                                      std::vector<int32_t>* out_greedy_ids,
                                                      const std::vector<ImageInput>* images) {
    if (start_pos < 0 || start_pos > rope_len_) {
        throw std::invalid_argument("DeepSeekV41Model::forward_internal: start_pos out of [0, rope_len_] bounds");
    }
    if (tokens.size() > 65535ULL || static_cast<int>(tokens.size()) > rope_len_ - start_pos) {
        throw std::invalid_argument("DeepSeekV41Model::forward_internal: seqlen exceeds rope_len_ - start_pos or 65535");
    }
    const int seqlen = static_cast<int>(tokens.size());
    if (seqlen == 0) {
        if (out_greedy_ids) out_greedy_ids->clear();
        return {};
    }

    if (images && !images->empty()) {
        if ((!vision_encoder_ || !vision_encoder_->is_available()) &&
            weights_->has("vision.patch_embed.proj.weight") &&
            weights_->has("aligner.w2.weight")) {
            cfg_ = weights_->config();
            vision_encoder_ = std::make_unique<VisionEncoder>(*weights_, cfg_);
        }
        const int vp = cfg_.vision_patch_size;
        const int vr = cfg_.vision_downsample_ratio;
        for (const auto& img : *images) {
            if (img.start < 0 || img.n_vit_h <= 0 || img.n_vit_w <= 0 ||
                img.n_vit_h > 512 || img.n_vit_w > 512 ||
                img.n_llm_h <= 0 || img.n_llm_w <= 0 ||
                vp <= 0 || vr <= 0 ||
                img.n_llm_h != (img.n_vit_h + vr - 1) / vr ||
                img.n_llm_w != (img.n_vit_w + vr - 1) / vr ||
                img.types.size() != static_cast<size_t>(img.n_llm_h) * (img.n_llm_w + 1) + 2 ||
                img.patches_bf16.size() != static_cast<size_t>(img.n_vit_h) * img.n_vit_w * 3 * vp * vp) {
                throw std::invalid_argument("DeepSeekV41Model::forward_internal: malformed ImageInput grid/patch size");
            }
            int img_tok_cnt = 0;
            for (int8_t t : img.types) {
                if (t != kTokenTypeImage && t != kTokenTypeImageStart &&
                    t != kTokenTypeImageNewline && t != kTokenTypeImageEnd) {
                    throw std::invalid_argument("DeepSeekV41Model::forward_internal: invalid token type in ImageInput");
                }
                if (t == kTokenTypeImage) ++img_tok_cnt;
            }
            if (img_tok_cnt != img.n_llm_h * img.n_llm_w) {
                throw std::invalid_argument("DeepSeekV41Model::forward_internal: ImageInput kTokenTypeImage count mismatch");
            }
        }
    }

    if (static_cast<int>(token_history_.size()) < start_pos + seqlen) {
        token_history_.resize(start_pos + seqlen);
    }
    for (int i = 0; i < seqlen; ++i) token_history_[start_pos + i] = tokens[i];

    // Track per-position image_mask history (1 inside VL image spans, 0 for text tokens)
    std::vector<uint8_t> chunk_img_mask(static_cast<size_t>(seqlen), 0);
    bool has_chunk_images = false;
    if (images && !images->empty()) {
        for (const auto& img : *images) {
            int span_end = img.start + img.num_llm_tokens();
            int ov_s = std::max(start_pos, img.start);
            int ov_e = std::min(start_pos + seqlen, span_end);
            if (ov_s < ov_e) {
                has_chunk_images = true;
                for (int p = ov_s; p < ov_e; ++p) {
                    chunk_img_mask[static_cast<size_t>(p - start_pos)] = 1;
                }
            }
        }
    }
    if (has_chunk_images || !image_mask_history_.empty()) {
        if (static_cast<int>(image_mask_history_.size()) < start_pos + seqlen) {
            image_mask_history_.resize(start_pos + seqlen, 0);
        }
        for (int i = 0; i < seqlen; ++i) {
            image_mask_history_[start_pos + i] = chunk_img_mask[static_cast<size_t>(i)];
        }
    }

    // Always clear cross-step compressed top-k / candidate state at step start so layers
    // never reuse stale indices from the previous step's last kv_source layer!
    active_kv_source_layer_ = -1;
    shared_topk_seqlen_ = 0;
    shared_topk_comp_k_ = 0;
    shared_cand_seqlen_ = 0;
    shared_candidates_width_ = 0;

    // Async prefetch Engram NVMe tables SEQUENTIALLY (L1 FIRST with full 24-thread NVMe QD, then L14!)
    // so L14 (~25 ms later) never steals SSD queue depth from L1 (~1.6 ms away)!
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
            const int win_base = std::max(0, start_pos - std::max(0, cfg_.engram_max_ngram_size - 1));
            const int local_start = start_pos - win_base;
            std::vector<int32_t> hist_snap(
                token_history_.begin() + win_base,
                token_history_.begin() + start_pos + seqlen);
            std::vector<uint8_t> img_mask_snap;
            if (!image_mask_history_.empty() &&
                static_cast<int>(image_mask_history_.size()) >= start_pos + seqlen) {
                img_mask_snap.assign(image_mask_history_.begin() + win_base,
                                     image_mask_history_.begin() + start_pos + seqlen);
            }
            eng_driver = std::async(std::launch::async, [this, promises, hist_snap = std::move(hist_snap), img_mask_snap = std::move(img_mask_snap), local_start, seqlen]() {
                for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
                    if (!engram_tables_[ei] || !engram_tables_[ei]->is_open()) continue;
                    try {
                        std::vector<int64_t> hash_ids;
                        engram_hasher_.compute_hashes(static_cast<int>(ei), hist_snap, local_start, seqlen, hash_ids,
                                                      img_mask_snap.empty() ? nullptr : &img_mask_snap);
                        const bool wkv_sharded = (ei < engram_wkv_sharded_.size() && engram_wkv_sharded_[ei] != 0);
                        std::vector<uint16_t> rows_bf16;
                        if (wkv_sharded) {
                            const int ncols = engram_hasher_.n_hash_cols();
                            const int local_cols = ncols / comm_->world_size();
                            const int col_start = comm_->rank() * local_cols;
                            std::vector<int64_t> local_ids(static_cast<size_t>(seqlen) * local_cols);
                            for (int s = 0; s < seqlen; ++s) {
                                for (int c = 0; c < local_cols; ++c) {
                                    local_ids[static_cast<size_t>(s) * local_cols + c] =
                                        hash_ids[static_cast<size_t>(s) * ncols + col_start + c];
                                }
                            }
                            rows_bf16.resize(local_ids.size() * cfg_.engram_head_dim);
                            engram_tables_[ei]->lookup_bf16(local_ids.data(), local_ids.size(), rows_bf16.data());
                        } else {
                            rows_bf16.resize(hash_ids.size() * cfg_.engram_head_dim);
                            engram_tables_[ei]->lookup_bf16(hash_ids.data(), hash_ids.size(), rows_bf16.data());
                        }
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

    // 1. Parallel token embedding + AllReduce if sharded
    auto tf0 = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (profile_enabled_) ++prof_.calls;
    scratch_.reset();
    if (has_chunk_images && images) {
        size_t max_vit_n = 0;
        size_t max_llm_n = 0;
        for (const auto& img : *images) {
            int span_len = img.num_llm_tokens();
            int ov_s = std::max(start_pos, img.start);
            int ov_e = std::min(start_pos + seqlen, img.start + span_len);
            if (ov_s < ov_e) {
                max_vit_n = std::max(max_vit_n, static_cast<size_t>(img.n_vit_h) * static_cast<size_t>(img.n_vit_w));
                max_llm_n = std::max(max_llm_n, static_cast<size_t>(img.num_aligner_tokens()));
            }
        }
        if (max_vit_n > 0) {
            const size_t vdim = static_cast<size_t>(std::max(64, cfg_.vision_dim));
            const size_t vh = static_cast<size_t>(std::max(1, cfg_.vision_n_heads));
            const size_t vhead_dim = std::max<size_t>(1, vdim / vh);
            const size_t vinter = static_cast<size_t>(std::max<size_t>(vdim, cfg_.vision_inter_dim));
            const size_t vp = static_cast<size_t>(std::max(1, cfg_.vision_patch_size));
            const size_t vr = static_cast<size_t>(std::max(1, cfg_.vision_downsample_ratio));
            const size_t emb_bytes = static_cast<size_t>(seqlen) * (static_cast<size_t>(D) * 2 + 4);
            const size_t aligner_out_bytes = max_llm_n * static_cast<size_t>(D) * 2;
            const size_t x_persist_bytes = max_vit_n * vdim * 4;
            const size_t patch_tmp = max_vit_n * 3 * vp * vp * 2;
            const size_t attn_tmp = max_vit_n * (vhead_dim * 4 + vdim * 16);
            const size_t mlp_tmp = max_vit_n * (vhead_dim * 4 + vdim * 2 + vinter * 6);
            const size_t aligner_tmp = max_llm_n * (vdim * vr * vr + static_cast<size_t>(D)) * 2;
            const size_t need_vis = emb_bytes + aligner_out_bytes + x_persist_bytes +
                                    std::max({patch_tmp, attn_tmp, mlp_tmp, aligner_tmp}) + (16ULL * 1024 * 1024);
            if (scratch_.capacity() < need_vis) {
                scratch_.reserve(need_vis);
            }
        }
    }
    auto* tok_dev = scratch_.alloc<int32_t>(seqlen);
    auto* emb_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * D);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(tok_dev, tokens.data(), seqlen * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    int v_start = 0, v_count = 0;
    ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), v_start, v_count);
    const auto& emb_w = weights_->get("embed.weight");
    bool emb_sharded = (emb_w.shape[0] < cfg_.vocab_size);
    kernels::launch_parallel_embedding(
        tok_dev, static_cast<const __nv_bfloat16*>(emb_w.data), emb_dev,
        seqlen, D, emb_sharded ? v_start : 0, emb_sharded ? v_count : cfg_.vocab_size, stream_);
    if (emb_sharded && comm_->world_size() > 1) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(emb_dev), static_cast<size_t>(seqlen) * D, stream_);
    }

    // 1b. Splice 32-layer Vision Encoder + Aligner embeddings into overlapping image spans
    const uint8_t* active_img_mask_dev = nullptr;
    if (has_chunk_images) {
        if (!vision_encoder_ || !vision_encoder_->is_available()) {
            throw std::runtime_error("Image inputs provided, but this checkpoint has no Vision Encoder weights");
        }
        const auto* img_start_t   = weights_->find("image_start");
        const auto* img_newline_t = weights_->find("image_newline");
        const auto* img_end_t     = weights_->find("image_end");
        const size_t min_tok_emb_bytes = static_cast<size_t>(D) * sizeof(__nv_bfloat16);
        if (!img_start_t || !img_start_t->data || img_start_t->data_bytes < min_tok_emb_bytes ||
            !img_newline_t || !img_newline_t->data || img_newline_t->data_bytes < min_tok_emb_bytes ||
            !img_end_t || !img_end_t->data || img_end_t->data_bytes < min_tok_emb_bytes) {
            throw std::runtime_error(
                "Missing or invalid image_start / image_newline / image_end embedding tensor in .spkw");
        }
        const __nv_bfloat16* p_start   = static_cast<const __nv_bfloat16*>(img_start_t->data);
        const __nv_bfloat16* p_newline = static_cast<const __nv_bfloat16*>(img_newline_t->data);
        const __nv_bfloat16* p_end     = static_cast<const __nv_bfloat16*>(img_end_t->data);

        for (const auto& img : *images) {
            int span_len = img.num_llm_tokens();
            int ov_s = std::max(start_pos, img.start);
            int ov_e = std::min(start_pos + seqlen, img.start + span_len);
            if (ov_s >= ov_e) continue;

            const size_t vis_mark = scratch_.mark();
            auto* aligner_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(img.num_aligner_tokens()) * D);
            vision_encoder_->encode(img, aligner_dev, scratch_, stream_);

            int ov_len = ov_e - ov_s;
            int local_off = ov_s - img.start;
            std::vector<int8_t> sub_types(static_cast<size_t>(ov_len));
            std::vector<int32_t> sub_aidx(static_cast<size_t>(ov_len), -1);
            int a_cursor = 0;
            for (int k = 0; k < local_off; ++k) {
                if (img.types[static_cast<size_t>(k)] == kTokenTypeImage) ++a_cursor;
            }
            for (int k = 0; k < ov_len; ++k) {
                int8_t t = img.types[static_cast<size_t>(local_off + k)];
                sub_types[static_cast<size_t>(k)] = t;
                if (t == kTokenTypeImage) sub_aidx[static_cast<size_t>(k)] = a_cursor++;
            }
            auto* types_dev = scratch_.alloc<int8_t>(static_cast<size_t>(ov_len));
            auto* aidx_dev  = scratch_.alloc<int32_t>(static_cast<size_t>(ov_len));
            SPARK_CUDA_CHECK(cudaMemcpy(types_dev, sub_types.data(), static_cast<size_t>(ov_len), cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(aidx_dev, sub_aidx.data(), static_cast<size_t>(ov_len) * sizeof(int32_t), cudaMemcpyHostToDevice));
            kernels::launch_splice_image_embeddings(
                emb_dev + static_cast<size_t>(ov_s - start_pos) * D,
                types_dev, aidx_dev, aligner_dev,
                p_start, p_newline, p_end, ov_len, D, stream_);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            scratch_.restore(vis_mark);
        }

        if (image_mask_dev_.bytes() < static_cast<size_t>(seqlen)) {
            image_mask_dev_.allocate(static_cast<size_t>(seqlen));
        }
        SPARK_CUDA_CHECK(cudaMemcpy(image_mask_dev_.data(), chunk_img_mask.data(),
                                    static_cast<size_t>(seqlen), cudaMemcpyHostToDevice));
        active_img_mask_dev = image_mask_dev_.as<uint8_t>();
    }

    // Ensure reusable activation & topk buffers are large enough for seqlen (guards direct forward_logits calls)
    const size_t need_h_bytes = static_cast<size_t>(seqlen) * hc * D * sizeof(__nv_bfloat16);
    const size_t need_pre_bytes = static_cast<size_t>(seqlen) * hc * sizeof(float);
    const size_t need_topk_bytes = static_cast<size_t>(seqlen) * (cfg_.sliding_window + cfg_.index_topk) * sizeof(int32_t);
    if (h_buf_.bytes() < need_h_bytes || pre_mix_buf_.bytes() < need_pre_bytes) {
        invalidate_decode_graphs();
        if (h_buf_.bytes() < need_h_bytes) h_buf_.allocate(need_h_bytes);
        if (pre_mix_buf_.bytes() < need_pre_bytes) pre_mix_buf_.allocate(need_pre_bytes);
    }
    if (shared_topk_idxs_dev_.bytes() < need_topk_bytes) {
        shared_topk_idxs_dev_.allocate(need_topk_bytes);
    }

    // Single-launch broadcast embedding into hc_mult copies + identity pre_mix [1, 0, 0, 0] on GPU
    kernels::launch_broadcast_hc_init(
        emb_dev, h_buf_.as<__nv_bfloat16>(), pre_mix_buf_.as<float>(), seqlen, D, hc, stream_);
    if (profile_enabled_) {
        cudaStreamSynchronize(stream_);
        prof_.embed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
    }

    const bool capture_main = (capture_main_hidden_dev && has_dspark_ && !cfg_.dspark_target_layer_ids.empty());
    const int n_targets = static_cast<int>(cfg_.dspark_target_layer_ids.size());
    if (capture_main) {
        size_t need_mh = static_cast<size_t>(seqlen) * n_targets * D * sizeof(__nv_bfloat16);
        if (main_hidden_dev_.bytes() < need_mh) {
            main_hidden_dev_.allocate(need_mh);
        }
    }

    if (pos_dev_.bytes() < static_cast<size_t>(seqlen) * sizeof(int32_t)) {
        invalidate_decode_graphs();
        pos_dev_.allocate(static_cast<size_t>(seqlen) * sizeof(int32_t));
    }
    {
        std::vector<int32_t> pos_h(seqlen);
        for (int s = 0; s < seqlen; ++s) pos_h[s] = start_pos + s;
        SPARK_CUDA_CHECK(cudaMemcpyAsync(pos_dev_.data(), pos_h.data(), static_cast<size_t>(seqlen) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
    // 2. Run all 40 CED Transformer layers (GPU-only target layer hc-mean capture — ZERO host sync!)
    const bool use_prefill_xnorm_pipe =
        (seqlen > kMaxGraphM || !use_decode_graph_ || profile_enabled_ || active_img_mask_dev != nullptr);
    __nv_bfloat16* shared_x_norm = nullptr;
    size_t layer_base_mark = 0;
    bool x_norm_ready = false;
    if (use_prefill_xnorm_pipe) {
        scratch_.reset();
        shared_x_norm = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * D);
        layer_base_mark = scratch_.mark();
    }
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (capture_main) {
            for (int ti = 0; ti < n_targets; ++ti) {
                if (cfg_.dspark_target_layer_ids[ti] == l) {
                    kernels::launch_hc_mean_capture(
                        h_buf_.as<__nv_bfloat16>(), main_hidden_dev_.as<__nv_bfloat16>(),
                        seqlen, D, hc, n_targets, ti, stream_);
                }
            }
        }
        run_layer(l, h_buf_.as<__nv_bfloat16>(), pre_mix_buf_.as<float>(), seqlen, start_pos, token_history_,
                  engram_prefetch.empty() ? nullptr : &engram_prefetch, active_img_mask_dev,
                  shared_x_norm, use_prefill_xnorm_pipe ? &x_norm_ready : nullptr, layer_base_mark);
    }

    // 3. Final hc_pre collapse -> RMSNorm -> Parallel LM Head
    auto tf_lm = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    scratch_.reset();
    auto* normed = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(all_logits ? seqlen : 1) * D);
    const int n_out = all_logits ? seqlen : 1;
    const auto& fn = weights_->get("norm.weight");
    const size_t last_off = all_logits ? 0ULL : static_cast<size_t>(seqlen - 1);
    kernels::launch_hc_pre_rmsnorm(
        h_buf_.as<__nv_bfloat16>() + last_off * hc * D,
        pre_mix_buf_.as<float>() + last_off * hc,
        fn.dtype == TensorDType::BF16 ? static_cast<const __nv_bfloat16*>(fn.data) : nullptr,
        fn.dtype == TensorDType::FP32 ? static_cast<const float*>(fn.data) : nullptr,
        normed, n_out, D, hc, cfg_.rms_norm_eps, stream_);

    const auto& head_w = weights_->get("head.weight");
    int local_v = static_cast<int>(head_w.shape[0]);
    if (logits_local_.bytes() < static_cast<size_t>(n_out) * local_v * sizeof(float)) {
        invalidate_decode_graphs();
        logits_local_.allocate(static_cast<size_t>(n_out) * local_v * sizeof(float));
    }
    kernels::launch_linear_f32_out(normed, head_w, logits_local_.as<float>(), n_out, local_v, D, false, stream_);

    if (out_greedy_ids != nullptr) {
        int hs = (local_v < cfg_.vocab_size) ? v_start : 0;
        *out_greedy_ids = distributed_argmax_f32(logits_local_.as<float>(), n_out, local_v, hs);
        if (profile_enabled_) {
            prof_.lm_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf_lm).count();
        }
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
    if (profile_enabled_) {
        prof_.lm_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf_lm).count();
    }
    return logits;
}


}  // namespace spark
