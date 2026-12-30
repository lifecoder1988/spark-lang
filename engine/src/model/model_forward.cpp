#include "model_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spark {

namespace detail {

thread_local bool g_argmax_cancel_all = false;
thread_local const std::vector<uint8_t>* g_argmax_cancel_rows = nullptr;
thread_local bool g_argmax_saw_cancel = false;

void set_argmax_cancel_state(bool cancel_all, const std::vector<uint8_t>* cancel_rows) noexcept {
    g_argmax_cancel_all = cancel_all;
    g_argmax_cancel_rows = cancel_rows;
}

void get_argmax_cancel_state(bool& out_all, const std::vector<uint8_t>*& out_rows) noexcept {
    out_all = g_argmax_cancel_all;
    out_rows = g_argmax_cancel_rows;
}

bool last_argmax_saw_cancel() noexcept {
    return g_argmax_saw_cancel;
}

}  // namespace detail

namespace {

void reserve_vision_scratch_for_chunk(const ModelConfig& cfg,
                                      ScratchArena& scratch,
                                      const std::vector<ImageInput>& images,
                                      int start_pos,
                                      int seqlen) {
    size_t max_vit_n = 0;
    size_t max_llm_n = 0;
    for (const auto& img : images) {
        const int span_len = img.num_llm_tokens();
        const int ov_s = std::max(start_pos, img.start);
        const int ov_e = std::min(start_pos + seqlen, img.start + span_len);
        if (ov_s < ov_e) {
            max_vit_n = std::max(max_vit_n, static_cast<size_t>(img.n_vit_h) * static_cast<size_t>(img.n_vit_w));
            max_llm_n = std::max(max_llm_n, static_cast<size_t>(img.num_aligner_tokens()));
        }
    }
    if (max_vit_n == 0) return;

    const size_t D = static_cast<size_t>(cfg.hidden_size);
    const size_t vdim = static_cast<size_t>(std::max(64, cfg.vision_dim));
    const size_t vh = static_cast<size_t>(std::max(1, cfg.vision_n_heads));
    const size_t vhead_dim = std::max<size_t>(1, vdim / vh);
    const size_t vinter = static_cast<size_t>(std::max<size_t>(vdim, cfg.vision_inter_dim));
    const size_t vp = static_cast<size_t>(std::max(1, cfg.vision_patch_size));
    const size_t vr = static_cast<size_t>(std::max(1, cfg.vision_downsample_ratio));
    const size_t emb_bytes = static_cast<size_t>(seqlen) * (D * 2 + 4);
    const size_t aligner_out_bytes = max_llm_n * D * 2;
    const size_t x_persist_bytes = max_vit_n * vdim * 4;
    const size_t patch_tmp = max_vit_n * 3 * vp * vp * 2;
    const size_t attn_tmp = max_vit_n * (vhead_dim * 4 + vdim * 16);
    const size_t mlp_tmp = max_vit_n * (vhead_dim * 4 + vdim * 2 + vinter * 6);
    const size_t aligner_tmp = max_llm_n * (vdim * vr * vr + D) * 2;
    const size_t need_vis = emb_bytes + aligner_out_bytes + x_persist_bytes +
                            std::max({patch_tmp, attn_tmp, mlp_tmp, aligner_tmp}) + (16ULL * 1024 * 1024);
    if (scratch.capacity() < need_vis) scratch.reserve(need_vis);
}

int compute_last_full_pyramid_layer(const ModelConfig& cfg) noexcept {
    int last_full = -1;
    for (int id : cfg.kv_source_layer_ids) {
        if (id >= 0 && id < cfg.num_hidden_layers) last_full = std::max(last_full, id);
    }
    for (int id : cfg.engram_layer_ids) {
        if (id >= 0 && id < cfg.num_hidden_layers) last_full = std::max(last_full, id);
    }
    if (cfg.candidate_source_layer_id >= 0 && cfg.candidate_source_layer_id < cfg.num_hidden_layers) {
        last_full = std::max(last_full, cfg.candidate_source_layer_id);
    }
    return last_full;
}

}  // namespace

std::future<void> DeepSeekV41Model::submit_engram_task(std::function<void()> fn) {
    if (!engram_worker_) {
        engram_worker_ = std::make_unique<EngramPrefetchWorker>();
    }
    std::packaged_task<void()> task(std::move(fn));
    auto fut = task.get_future();
    {
        std::lock_guard<std::mutex> lk(engram_worker_->mu);
        engram_worker_->tasks.push_back(std::move(task));
    }
    engram_worker_->cv.notify_one();
    return fut;
}

void DeepSeekV41Model::stop_engram_worker() {
    if (engram_worker_) {
        engram_worker_->shutdown();
        engram_worker_.reset();
    }
}

std::vector<int32_t> DeepSeekV41Model::distributed_argmax_f32(const float* logits_local_dev,
                                                              int rows,
                                                              int local_v,
                                                              int vocab_start) {
    if (rows <= 0) return {};
    std::vector<float> h_vals(rows);
    std::vector<int32_t> h_idxs(rows);
    if (rows <= kernels::ArgmaxDoorbellOut::kMaxRows &&
        argmax_doorbell_host_ != nullptr && argmax_doorbell_dev_ != nullptr) {
        const uint64_t target_seq = ++argmax_doorbell_seq_;
        kernels::launch_argmax_f32_doorbell(
            logits_local_dev, argmax_doorbell_dev_, rows, local_v, vocab_start, target_seq, stream_);
        detail::wait_c2c_doorbell_u64(&argmax_doorbell_host_->seq, target_seq, stream_);
        std::memcpy(h_vals.data(), argmax_doorbell_host_->vals, static_cast<size_t>(rows) * sizeof(float));
        std::memcpy(h_idxs.data(), argmax_doorbell_host_->idxs, static_cast<size_t>(rows) * sizeof(int32_t));
    } else {
        if (argmax_vals_dev_.bytes() < static_cast<size_t>(rows) * sizeof(float)) {
            argmax_vals_dev_.allocate(static_cast<size_t>(rows) * sizeof(float));
            argmax_idxs_dev_.allocate(static_cast<size_t>(rows) * sizeof(int32_t));
        }
        kernels::launch_argmax_f32(logits_local_dev, argmax_vals_dev_.as<float>(), argmax_idxs_dev_.as<int32_t>(),
                                   rows, local_v, vocab_start, stream_);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(h_vals.data(), argmax_vals_dev_.data(), rows * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(h_idxs.data(), argmax_idxs_dev_.data(), rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    detail::g_argmax_saw_cancel = false;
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
            if (is_row_cancelled(r)) local_p[r] = ArgPair{INFINITY, cfg_.eos_token_id};
            else if (local_v < cfg_.vocab_size || comm_->rank() == 0) local_p[r] = ArgPair{h_vals[r], h_idxs[r]};
            else local_p[r] = ArgPair{-INFINITY, cfg_.eos_token_id};
        }
        std::vector<ArgPair> all_p(static_cast<size_t>(comm_->world_size()) * rows);
        comm_->all_gather_bytes_host(local_p.data(), all_p.data(), static_cast<size_t>(rows) * sizeof(ArgPair));
        for (int r = 0; r < rows; ++r) {
            float bv = all_p[r].val;
            int32_t bi = all_p[r].idx;
            if (std::isinf(bv) && bv > 0.0f && bi == cfg_.eos_token_id) {
                detail::g_argmax_saw_cancel = true;
            } else {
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
            if (is_row_cancelled(r)) {
                detail::g_argmax_saw_cancel = true;
                h_idxs[r] = cfg_.eos_token_id;
            }
        }
    }
    return h_idxs;
}

std::vector<kernels::TopKPair> DeepSeekV41Model::distributed_topk_f32(const float* logits_local_dev,
                                                                      int rows,
                                                                      int local_v,
                                                                      int vocab_start,
                                                                      int k) {
    if (rows <= 0 || k <= 0) return {};
    const size_t out_cnt = static_cast<size_t>(rows) * static_cast<size_t>(k);
    if (topk_pairs_dev_.requested_bytes() < out_cnt * sizeof(kernels::TopKPair)) {
        topk_pairs_dev_.allocate(out_cnt * sizeof(kernels::TopKPair));
    }
    const int num_chunks = (local_v + 4095) / 4096;
    kernels::TopKPair* s1_scratch = (num_chunks > 1)
        ? scratch_.alloc<kernels::TopKPair>(out_cnt * static_cast<size_t>(num_chunks))
        : nullptr;
    kernels::launch_topk_f32(logits_local_dev, topk_pairs_dev_.as<kernels::TopKPair>(),
                             s1_scratch, rows, local_v, vocab_start, k, stream_);
    std::vector<kernels::TopKPair> local_p(out_cnt);
    const size_t max_db_elems = static_cast<size_t>(kMaxGraphM) * static_cast<size_t>(kMaxGpuSampleTopK);
    if (out_cnt <= max_db_elems && topk_doorbell_pairs_host_ != nullptr &&
        topk_doorbell_pairs_dev_ != nullptr && topk_doorbell_seq_host_ != nullptr &&
        topk_doorbell_seq_dev_ != nullptr) {
        const uint64_t target_seq = ++topk_doorbell_seq_;
        kernels::launch_stage_and_signal_sys(
            topk_pairs_dev_.data(), topk_doorbell_pairs_dev_, out_cnt * sizeof(kernels::TopKPair),
            nullptr, nullptr, 0, topk_doorbell_seq_dev_, target_seq, stream_);
        detail::wait_c2c_doorbell_u64(topk_doorbell_seq_host_, target_seq, stream_);
        std::memcpy(local_p.data(), topk_doorbell_pairs_host_, out_cnt * sizeof(kernels::TopKPair));
    } else {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(local_p.data(), topk_pairs_dev_.data(),
                                         out_cnt * sizeof(kernels::TopKPair),
                                         cudaMemcpyDeviceToHost, stream_));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    detail::g_argmax_saw_cancel = false;
    bool cancel_all = false;
    const std::vector<uint8_t>* cancel_rows = nullptr;
    detail::get_argmax_cancel_state(cancel_all, cancel_rows);
    auto is_row_cancelled = [&](int r) -> bool {
        if (comm_->rank() != 0) return false;
        if (cancel_all) return true;
        return (cancel_rows != nullptr && r >= 0 && static_cast<size_t>(r) < cancel_rows->size() &&
                (*cancel_rows)[static_cast<size_t>(r)] != 0);
    };

    const int ws = comm_->world_size();
    if (ws <= 1) {
        for (int r = 0; r < rows; ++r) {
            if (is_row_cancelled(r)) {
                detail::g_argmax_saw_cancel = true;
                local_p[static_cast<size_t>(r) * k] = kernels::TopKPair{INFINITY, cfg_.eos_token_id};
                for (int j = 1; j < k; ++j) local_p[static_cast<size_t>(r) * k + j] = kernels::TopKPair{-INFINITY, -1};
            }
        }
        return local_p;
    }

    const bool rank_active = (local_v < cfg_.vocab_size || comm_->rank() == 0);
    for (int r = 0; r < rows; ++r) {
        auto* rp = local_p.data() + static_cast<size_t>(r) * k;
        if (is_row_cancelled(r)) {
            rp[0] = kernels::TopKPair{INFINITY, cfg_.eos_token_id};
            for (int j = 1; j < k; ++j) rp[j] = kernels::TopKPair{-INFINITY, -1};
        } else if (!rank_active) {
            for (int j = 0; j < k; ++j) rp[j] = kernels::TopKPair{-INFINITY, -1};
        }
    }

    std::vector<kernels::TopKPair> all_p(static_cast<size_t>(ws) * out_cnt);
    comm_->all_gather_bytes_host(local_p.data(), all_p.data(), out_cnt * sizeof(kernels::TopKPair));

    std::vector<kernels::TopKPair> merged(out_cnt, kernels::TopKPair{-INFINITY, -1});
    std::vector<int> cursors(static_cast<size_t>(ws), 0);
    for (int r = 0; r < rows; ++r) {
        auto* dst = merged.data() + static_cast<size_t>(r) * k;
        const auto& p0 = all_p[static_cast<size_t>(r) * k];
        if (std::isinf(p0.val) && p0.val > 0.0f && p0.idx == cfg_.eos_token_id) {
            detail::g_argmax_saw_cancel = true;
            dst[0] = p0;
            continue;
        }
        std::fill(cursors.begin(), cursors.end(), 0);
        for (int j = 0; j < k; ++j) {
            int best_w = -1;
            kernels::TopKPair best{-INFINITY, -1};
            for (int w = 0; w < ws; ++w) {
                const int c = cursors[static_cast<size_t>(w)];
                if (c >= k) continue;
                const auto& cand = all_p[(static_cast<size_t>(w) * rows + r) * k + c];
                if (cand.idx < 0) continue;
                if (best_w < 0 || cand.val > best.val || (cand.val == best.val && cand.idx < best.idx)) {
                    best = cand;
                    best_w = w;
                }
            }
            if (best_w < 0) break;
            dst[j] = best;
            ++cursors[static_cast<size_t>(best_w)];
        }
    }
    return merged;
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

void DeepSeekV41Model::validate_and_record_images(const std::vector<int32_t>& tokens,
                                                  int start_pos,
                                                  const std::vector<ImageInput>* images,
                                                  std::vector<uint8_t>& chunk_img_mask,
                                                  bool& has_chunk_images) {
    const int seqlen = static_cast<int>(tokens.size());
    if (images && !images->empty()) {
        if ((!vision_encoder_ || !vision_encoder_->is_available()) &&
            weights_->has("vision.patch_embed.proj.weight") && weights_->has("aligner.w2.weight")) {
            const int keep_max_seq = cfg_.runtime_max_seq_len;
            cfg_ = weights_->config();
            cfg_.runtime_max_seq_len = keep_max_seq;
            vision_encoder_ = std::make_unique<VisionEncoder>(*weights_, cfg_);
        }
        const int vp = cfg_.vision_patch_size;
        const int vr = cfg_.vision_downsample_ratio;
        for (const auto& img : *images) {
            if (img.start < 0 || img.n_vit_h <= 0 || img.n_vit_w <= 0 ||
                img.n_vit_h > 512 || img.n_vit_w > 512 ||
                img.n_llm_h <= 0 || img.n_llm_w <= 0 || vp <= 0 || vr <= 0 ||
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

    chunk_img_mask.assign(static_cast<size_t>(seqlen), 0);
    has_chunk_images = false;
    if (images && !images->empty()) {
        for (const auto& img : *images) {
            const int span_end = img.start + img.num_llm_tokens();
            const int ov_s = std::max(start_pos, img.start);
            const int ov_e = std::min(start_pos + seqlen, span_end);
            if (ov_s < ov_e) {
                has_chunk_images = true;
                for (int p = ov_s; p < ov_e; ++p) chunk_img_mask[static_cast<size_t>(p - start_pos)] = 1;
            }
        }
    }
    if (has_chunk_images || !image_mask_history_.empty()) {
        if (static_cast<int>(image_mask_history_.size()) < start_pos + seqlen) {
            image_mask_history_.resize(start_pos + seqlen, 0);
        }
        for (int i = 0; i < seqlen; ++i) image_mask_history_[start_pos + i] = chunk_img_mask[static_cast<size_t>(i)];
    }

    active_kv_source_layer_ = -1;
    shared_topk_seqlen_ = 0;
    shared_topk_sw_k_ = 0;
    shared_topk_comp_k_ = 0;
    shared_topk_sw_len_ = 0;
    shared_cand_seqlen_ = 0;
    shared_candidates_width_ = 0;
}

std::future<void> DeepSeekV41Model::start_single_engram_prefetch(
    int start_pos,
    int seqlen,
    std::vector<std::future<EngramPrefetchResult>>& engram_prefetch) {
    std::future<void> eng_driver;
    if (engram_tables_.empty()) return eng_driver;

    auto promises = std::make_shared<std::vector<std::promise<EngramPrefetchResult>>>(engram_tables_.size());
    engram_prefetch.resize(engram_tables_.size());
    bool any_open = false;
    for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
        if (engram_tables_[ei] && engram_tables_[ei]->is_open()) {
            engram_prefetch[ei] = (*promises)[ei].get_future();
            any_open = true;
        }
    }
    if (!any_open) return eng_driver;

    const int win_base = std::max(0, start_pos - std::max(0, cfg_.engram_max_ngram_size - 1));
    const int local_start = start_pos - win_base;
    std::vector<int32_t> hist_snap(token_history_.begin() + win_base, token_history_.begin() + start_pos + seqlen);
    std::vector<uint8_t> img_mask_snap;
    if (!image_mask_history_.empty() && static_cast<int>(image_mask_history_.size()) >= start_pos + seqlen) {
        img_mask_snap.assign(image_mask_history_.begin() + win_base, image_mask_history_.begin() + start_pos + seqlen);
    }
    const bool tree_active = is_tree_spec_active();
    eng_driver = submit_engram_task([this, promises, hist_snap = std::move(hist_snap),
                                     img_mask_snap = std::move(img_mask_snap), local_start, seqlen, tree_active]() {
        const int ncols = engram_hasher_.n_hash_cols();
        const int out_dim = (cfg_.hc_mult + 1) * cfg_.hidden_size;
        for (size_t ei = 0; ei < engram_tables_.size(); ++ei) {
            if (!engram_tables_[ei] || !engram_tables_[ei]->is_open()) continue;
            try {
                const bool wkv_sharded = (ei < engram_wkv_sharded_.size() && engram_wkv_sharded_[ei] != 0);
                const int local_cols = wkv_sharded ? (ncols / comm_->world_size()) : ncols;
                const int col_start = wkv_sharded ? (comm_->rank() * local_cols) : 0;
                std::vector<int64_t> local_ids;
                if (!tree_active) {
                    engram_hasher_.compute_hashes_sharded(
                        static_cast<int>(ei), hist_snap, local_start, seqlen, col_start, local_cols,
                        local_ids, img_mask_snap.empty() ? nullptr : &img_mask_snap);
                } else {
                    std::vector<int64_t> full_ids;
                    compute_active_engram_hashes(static_cast<int>(ei), hist_snap, local_start, seqlen,
                                                 img_mask_snap.empty() ? nullptr : &img_mask_snap, full_ids);
                    if (wkv_sharded) {
                        local_ids.resize(static_cast<size_t>(seqlen) * local_cols);
                        for (int s = 0; s < seqlen; ++s) {
                            for (int c = 0; c < local_cols; ++c) {
                                local_ids[static_cast<size_t>(s) * local_cols + c] =
                                    full_ids[static_cast<size_t>(s) * ncols + col_start + c];
                            }
                        }
                    } else {
                        local_ids = std::move(full_ids);
                    }
                }
                const int in_dim = local_cols * cfg_.engram_head_dim;
                const int lid = (ei < cfg_.engram_layer_ids.size()) ? cfg_.engram_layer_ids[ei] : -1;
                const auto* wkv_ptr = (lid >= 0) ? weights_->find("layers." + std::to_string(lid) + ".engram.wkv.weight") : nullptr;
                const bool use_raw_mxfp8 = (seqlen >= 32 && wkv_ptr && wkv_ptr->dtype == TensorDType::MXFP8_UE8M0 &&
                                            engram_tables_[ei]->is_mxfp8() && (in_dim % 64) == 0 && out_dim >= 128 &&
                                            (use_bf16_rdma_ || !wkv_sharded || comm_->world_size() == 1));
                EngramPrefetchResult res;
                if (use_raw_mxfp8) {
                    res.is_mxfp8 = true;
                    res.fp8.resize(local_ids.size() * cfg_.engram_head_dim);
                    res.sc.resize(local_ids.size() * (cfg_.engram_head_dim / 32));
                    engram_tables_[ei]->lookup_raw_mxfp8(local_ids.data(), local_ids.size(), res.fp8.data(), res.sc.data());
                } else {
                    res.bf16.resize(local_ids.size() * cfg_.engram_head_dim);
                    engram_tables_[ei]->lookup_bf16(local_ids.data(), local_ids.size(), res.bf16.data());
                }
                (*promises)[ei].set_value(std::move(res));
            } catch (...) {
                (*promises)[ei].set_exception(std::current_exception());
            }
        }
    });
    return eng_driver;
}

const uint8_t* DeepSeekV41Model::embed_and_splice_vision(const std::vector<int32_t>& tokens,
                                                         int start_pos,
                                                         bool has_chunk_images,
                                                         const std::vector<ImageInput>* images,
                                                         const std::vector<uint8_t>& chunk_img_mask,
                                                         int& out_v_start) {
    const int seqlen = static_cast<int>(tokens.size());
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const auto tf0 = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (profile_enabled_) ++prof_.calls;

    scratch_.reset();
    if (has_chunk_images && images) {
        reserve_vision_scratch_for_chunk(cfg_, scratch_, *images, start_pos, seqlen);
    }
    auto* tok_dev = scratch_.alloc<int32_t>(seqlen);
    auto* emb_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(seqlen) * D);
    {
        const size_t tb = static_cast<size_t>(seqlen) * sizeof(int32_t);
        auto* tok_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(tb));
        std::memcpy(tok_pin, tokens.data(), tb);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(tok_dev, tok_pin, tb, cudaMemcpyHostToDevice, stream_));
    }

    int v_count = 0;
    ModelConfig::shard_range(cfg_.vocab_size, comm_->rank(), comm_->world_size(), out_v_start, v_count);
    const auto& emb_w = weights_->get("embed.weight");
    const bool emb_sharded = (emb_w.shape[0] < cfg_.vocab_size);
    kernels::launch_parallel_embedding(
        tok_dev, static_cast<const __nv_bfloat16*>(emb_w.data), emb_dev,
        seqlen, D, emb_sharded ? out_v_start : 0, emb_sharded ? v_count : cfg_.vocab_size, stream_);
    if (emb_sharded && comm_->world_size() > 1) {
        comm_->all_reduce_sum_bf16(reinterpret_cast<uint16_t*>(emb_dev), static_cast<size_t>(seqlen) * D, stream_);
    }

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
            throw std::runtime_error("Missing or invalid image_start / image_newline / image_end embedding tensor in .spkw");
        }
        for (const auto& img : *images) {
            const int ov_s = std::max(start_pos, img.start);
            const int ov_e = std::min(start_pos + seqlen, img.start + img.num_llm_tokens());
            if (ov_s >= ov_e) continue;
            const size_t vis_mark = scratch_.mark();
            auto* aligner_dev = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(img.num_aligner_tokens()) * D);
            vision_encoder_->encode(img, aligner_dev, scratch_, stream_);

            const int ov_len = ov_e - ov_s;
            const int local_off = ov_s - img.start;
            std::vector<int8_t> sub_types(static_cast<size_t>(ov_len));
            std::vector<int32_t> sub_aidx(static_cast<size_t>(ov_len), -1);
            int a_cursor = 0;
            for (int k = 0; k < local_off; ++k) if (img.types[static_cast<size_t>(k)] == kTokenTypeImage) ++a_cursor;
            for (int k = 0; k < ov_len; ++k) {
                const int8_t t = img.types[static_cast<size_t>(local_off + k)];
                sub_types[static_cast<size_t>(k)] = t;
                if (t == kTokenTypeImage) sub_aidx[static_cast<size_t>(k)] = a_cursor++;
            }
            auto* types_dev = scratch_.alloc<int8_t>(static_cast<size_t>(ov_len));
            auto* aidx_dev  = scratch_.alloc<int32_t>(static_cast<size_t>(ov_len));
            SPARK_CUDA_CHECK(cudaMemcpy(types_dev, sub_types.data(), static_cast<size_t>(ov_len), cudaMemcpyHostToDevice));
            SPARK_CUDA_CHECK(cudaMemcpy(aidx_dev, sub_aidx.data(), static_cast<size_t>(ov_len) * sizeof(int32_t), cudaMemcpyHostToDevice));
            kernels::launch_splice_image_embeddings(
                emb_dev + static_cast<size_t>(ov_s - start_pos) * D, types_dev, aidx_dev, aligner_dev,
                static_cast<const __nv_bfloat16*>(img_start_t->data),
                static_cast<const __nv_bfloat16*>(img_newline_t->data),
                static_cast<const __nv_bfloat16*>(img_end_t->data), ov_len, D, stream_);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            scratch_.restore(vis_mark);
        }
        if (image_mask_dev_.bytes() < static_cast<size_t>(seqlen)) image_mask_dev_.allocate(static_cast<size_t>(seqlen));
        SPARK_CUDA_CHECK(cudaMemcpy(image_mask_dev_.data(), chunk_img_mask.data(), static_cast<size_t>(seqlen), cudaMemcpyHostToDevice));
        active_img_mask_dev = image_mask_dev_.as<uint8_t>();
    }

    const size_t need_h_bytes = static_cast<size_t>(seqlen) * hc * D * sizeof(__nv_bfloat16);
    const size_t need_pre_bytes = static_cast<size_t>(seqlen) * hc * sizeof(float);
    const size_t need_topk_bytes = static_cast<size_t>(seqlen) * (cfg_.sliding_window + cfg_.index_topk) * sizeof(int32_t);
    if (h_buf_.bytes() < need_h_bytes || pre_mix_buf_.bytes() < need_pre_bytes) {
        invalidate_decode_graphs();
        if (h_buf_.bytes() < need_h_bytes) h_buf_.allocate(need_h_bytes);
        if (pre_mix_buf_.bytes() < need_pre_bytes) pre_mix_buf_.allocate(need_pre_bytes);
    }
    if (shared_topk_idxs_dev_.bytes() < need_topk_bytes) {
        invalidate_decode_graphs();
        shared_topk_idxs_dev_.allocate(need_topk_bytes);
    }

    kernels::launch_broadcast_hc_init(emb_dev, h_buf_.as<__nv_bfloat16>(), pre_mix_buf_.as<float>(), seqlen, D, hc, stream_);
    if (profile_enabled_) {
        cudaStreamSynchronize(stream_);
        prof_.embed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
    }
    return active_img_mask_dev;
}

std::vector<float> DeepSeekV41Model::run_forward_lm_head(int seqlen,
                                                         bool all_logits,
                                                         int v_start,
                                                         std::vector<int32_t>* out_greedy_ids,
                                                         int gpu_topk,
                                                         std::vector<kernels::TopKPair>* out_topk_pairs) {
    const int D = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    const auto tf_lm = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    scratch_.reset();
    const int n_out = all_logits ? seqlen : 1;
    auto* normed = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(n_out) * D);
    const size_t last_off = all_logits ? 0ULL : static_cast<size_t>(seqlen - 1);
    detail::launch_hc_pre_rmsnorm_tensor(
        h_buf_.as<__nv_bfloat16>() + last_off * hc * D,
        pre_mix_buf_.as<float>() + last_off * hc,
        weights_->get("norm.weight"), normed, n_out, D, hc, cfg_.rms_norm_eps, stream_);

    const auto& head_w = weights_->get("head.weight");
    const int local_v = static_cast<int>(head_w.shape[0]);
    if (logits_local_.bytes() < static_cast<size_t>(n_out) * local_v * sizeof(float)) {
        invalidate_decode_graphs();
        logits_local_.allocate(static_cast<size_t>(n_out) * local_v * sizeof(float));
    }
    kernels::launch_linear_f32_out(normed, head_w, logits_local_.as<float>(), n_out, local_v, D, false, stream_);

    if (out_greedy_ids != nullptr) {
        const int hs = (local_v < cfg_.vocab_size) ? v_start : 0;
        *out_greedy_ids = distributed_argmax_f32(logits_local_.as<float>(), n_out, local_v, hs);
        if (profile_enabled_) {
            prof_.lm_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf_lm).count();
        }
        return {};
    }
    if (out_topk_pairs != nullptr && gpu_topk > 0) {
        const int hs = (local_v < cfg_.vocab_size) ? v_start : 0;
        *out_topk_pairs = distributed_topk_f32(logits_local_.as<float>(), n_out, local_v, hs, gpu_topk);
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

std::vector<float> DeepSeekV41Model::forward_internal(const std::vector<int32_t>& tokens,
                                                      int start_pos,
                                                      bool all_logits,
                                                      bool capture_main_hidden_dev,
                                                      std::vector<int32_t>* out_greedy_ids,
                                                      const std::vector<ImageInput>* images,
                                                      int gpu_topk,
                                                      std::vector<kernels::TopKPair>* out_topk_pairs,
                                                      bool compute_logits,
                                                      bool skip_decoder_layers) {
    if (start_pos < 0 || start_pos > rope_len_) {
        throw std::invalid_argument("DeepSeekV41Model::forward_internal: start_pos out of [0, rope_len_] bounds");
    }
    if (tokens.size() > 65535ULL || static_cast<int>(tokens.size()) > rope_len_ - start_pos) {
        throw std::invalid_argument("DeepSeekV41Model::forward_internal: seqlen exceeds rope_len_ - start_pos or 65535");
    }
    const int seqlen = static_cast<int>(tokens.size());
    if (seqlen == 0) {
        if (out_greedy_ids) out_greedy_ids->clear();
        if (out_topk_pairs) out_topk_pairs->clear();
        return {};
    }

    std::vector<uint8_t> chunk_img_mask;
    bool has_chunk_images = false;
    validate_and_record_images(tokens, start_pos, images, chunk_img_mask, has_chunk_images);

    std::vector<std::future<EngramPrefetchResult>> engram_prefetch;
    std::future<void> eng_driver = start_single_engram_prefetch(start_pos, seqlen, engram_prefetch);
    detail::PrefetchFutureGuard prefetch_guard{eng_driver};

    int v_start = 0;
    const uint8_t* active_img_mask_dev = embed_and_splice_vision(
        tokens, start_pos, has_chunk_images, images, chunk_img_mask, v_start);

    const int D = cfg_.hidden_size, hc = cfg_.hc_mult;
    const bool capture_main = (capture_main_hidden_dev && has_dspark_ && !cfg_.dspark_target_layer_ids.empty());
    const int n_targets = static_cast<int>(cfg_.dspark_target_layer_ids.size());
    const int block_pad = std::max((radix_cache_ ? radix_cache_->block_tokens() : 4) + 4, 8);
    const int cap_rows = all_logits ? seqlen : std::min(seqlen, std::max(1, cfg_.sliding_window + block_pad));
    const int cap_start = seqlen - cap_rows;
    if (capture_main) {
        const size_t need_mh = static_cast<size_t>(cap_rows) * n_targets * D * sizeof(__nv_bfloat16);
        if (main_hidden_dev_.bytes() < need_mh) { invalidate_decode_graphs(); main_hidden_dev_.allocate(need_mh); }
    }
    const size_t pb = static_cast<size_t>(seqlen) * sizeof(int32_t);
    if (pos_dev_.bytes() < pb) { invalidate_decode_graphs(); pos_dev_.allocate(pb); }
    {
        std::vector<int32_t> pos_h;
        fill_active_positions(start_pos, seqlen, pos_h);
        auto* pos_pin = reinterpret_cast<int32_t*>(alloc_batch_host_staging(pb));
        std::memcpy(pos_pin, pos_h.data(), pb);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(pos_dev_.data(), pos_pin, pb, cudaMemcpyHostToDevice, stream_));
    }

    const int last_full_layer = compute_last_full_pyramid_layer(cfg_);
    const int tail_keep = cfg_.sliding_window + std::max(4, block_pad);
    const bool no_pyr_off = (!all_logits && !is_tree_spec_active() && !RuntimeConfig::disable_pyramid_prefill_fast());
    const bool can_pyramid = (no_pyr_off && cfg_.sliding_window > 0 && seqlen > tail_keep &&
                              last_full_layer < cfg_.num_hidden_layers - 1);
    const int layer_limit = (skip_decoder_layers && no_pyr_off && !compute_logits && !capture_main &&
                             last_full_layer >= 0 && last_full_layer < cfg_.num_hidden_layers - 1)
                                ? (last_full_layer + 1) : cfg_.num_hidden_layers;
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
    for (int l = 0; l < layer_limit; ) {
        if (!use_prefill_xnorm_pipe && !can_pyramid) {
            const int ran = try_run_decode_super_graph_span(l, seqlen, start_pos, capture_main, n_targets);
            if (ran > 0) {
                l += ran;
                continue;
            }
        }
        if (capture_main) {
            for (int ti = 0; ti < n_targets; ++ti) {
                if (cfg_.dspark_target_layer_ids[ti] == l) {
                    kernels::launch_hc_mean_capture(
                        h_buf_.as<__nv_bfloat16>() + static_cast<size_t>(cap_start) * hc * D,
                        main_hidden_dev_.as<__nv_bfloat16>(),
                        cap_rows, D, hc, n_targets, ti, stream_);
                }
            }
        }
        int sub_seqlen = seqlen;
        if (can_pyramid && l > last_full_layer) {
            const int64_t cone = static_cast<int64_t>(tail_keep) +
                                 static_cast<int64_t>(cfg_.num_hidden_layers - 1 - l) *
                                 static_cast<int64_t>(std::max(1, cfg_.sliding_window - 1));
            if (cone < seqlen) sub_seqlen = static_cast<int>(cone);
        }
        const int row_off = seqlen - sub_seqlen;
        run_layer(l,
                  h_buf_.as<__nv_bfloat16>() + static_cast<size_t>(row_off) * hc * D,
                  pre_mix_buf_.as<float>() + static_cast<size_t>(row_off) * hc,
                  sub_seqlen, start_pos + row_off, token_history_,
                  engram_prefetch.empty() ? nullptr : &engram_prefetch,
                  active_img_mask_dev ? (active_img_mask_dev + row_off) : nullptr,
                  shared_x_norm ? (shared_x_norm + static_cast<size_t>(row_off) * D) : nullptr,
                  use_prefill_xnorm_pipe ? &x_norm_ready : nullptr, layer_base_mark, row_off);
        ++l;
    }

    if (!compute_logits) {
        if (out_greedy_ids) out_greedy_ids->clear();
        if (out_topk_pairs) out_topk_pairs->clear();
        return {};
    }
    return run_forward_lm_head(seqlen, all_logits, v_start, out_greedy_ids, gpu_topk, out_topk_pairs);
}

}  // namespace spark
