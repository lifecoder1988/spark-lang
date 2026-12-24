#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spark {

struct DeepSeekV41Model::BatchActiveSlot {
    int req_idx = 0;
    int slot_idx = 0;
    GenerationParams params;
    int prompt_len = 0;
    int cached_prompt_tokens = 0;
    int cur_pos = 0;
    int32_t next_tok = 0;
    bool use_spec = false;
    bool use_copy_drafter = false;
    bool used_copy_step = false;
    int copy_cooldown = 0;
    uint64_t rng = 42ULL;
    float ema_accept_rate = 0.65f;
    float eff_conf_thresh = 0.60f;
    int total_drafted = 0;
    int total_accepted = 0;
    int total_copy_drafted = 0;
    int total_copy_accepted = 0;
    int skipped_steps = 0;
    double conf_sum = 0.0;
    int conf_cnt = 0;
    double prefill_ms = 0.0;
    std::chrono::steady_clock::time_point t_prefill_done;
    std::vector<int32_t> output;
    std::vector<int32_t> drafts;
    std::vector<CompressorCheckpoint> comp_ckpts;
    int slice_off = 0;
    int pending_radix_snap_len = 0;
    int pending_seed_ppos = 0;
    int pending_last_cap_rows = 0;
    bool pending_slot_use_radix = false;
};

struct DeepSeekV41Model::BatchSchedulerCtx {
    int n_req = 0;
    size_t mh_stride = 0;
    int max_prefill_chunk = 512;
    int block_toks = 4;
    int next_req = 0;
    int max_conc = 0;
    int decode_steps = 0;
    int total_slot_steps = 0;
    double decode_wall_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    std::chrono::steady_clock::time_point td0;
    std::vector<int> free_slots;
    std::vector<BatchActiveSlot> active;
    std::vector<BatchResult> results;

    void finalize_slot(const BatchActiveSlot& a) {
        const auto now = std::chrono::steady_clock::now();
        BatchResult& br = results[a.req_idx];
        br.output_tokens = a.output;
        br.stats.prompt_tokens = a.prompt_len;
        br.stats.cached_prompt_tokens = a.cached_prompt_tokens;
        br.stats.generated_tokens = static_cast<int>(a.output.size());
        br.stats.prefill_ms = a.prefill_ms;
        br.stats.decode_ms = std::chrono::duration<double, std::milli>(now - a.t_prefill_done).count();
        br.stats.dspark_drafted = a.total_drafted;
        br.stats.dspark_accepted = a.total_accepted;
        br.stats.dspark_skipped_steps = a.skipped_steps;
        br.stats.copy_drafted = a.total_copy_drafted;
        br.stats.copy_accepted = a.total_copy_accepted;
        br.stats.dspark_avg_conf = (a.conf_cnt > 0) ? static_cast<float>(a.conf_sum / a.conf_cnt) : 0.0f;
        free_slots.push_back(a.slot_idx);
    }
};

bool DeepSeekV41Model::batch_prefill_admitted_slot(const BatchRequest& req,
                                                   BatchActiveSlot& a,
                                                   bool slot_use_radix,
                                                   const std::function<bool(int)>& should_stop_slot,
                                                   std::vector<float>& logits,
                                                   std::vector<int32_t>& greedy_ids,
                                                   std::vector<kernels::TopKPair>& topk_pairs,
                                                   bool& prefill_cancelled) {
    const int block_toks = radix_cache_ ? radix_cache_->block_tokens() : 4;
    const size_t mh_stride = static_cast<size_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size;
    const int max_prefill_chunk = std::min(std::max(1, max_prefill_chunk_), cfg_.runtime_max_seq_len);

    int matched_len = 0;
    std::shared_ptr<const RadixKVSnapshot> matched_snap;
    if (slot_use_radix && a.prompt_len > block_toks) {
        auto [mlen, snap] = radix_cache_->match_prefix(req.prompt_tokens, a.use_spec, cfg_.sliding_window);
        if (snap != nullptr && mlen > 0) { matched_len = mlen; matched_snap = std::move(snap); }
    }
    if (comm_->world_size() > 1 && slot_use_radix) {
        std::vector<int32_t> all_mlen(static_cast<size_t>(comm_->world_size()), 0);
        int32_t local_mlen = matched_len;
        comm_->all_gather_bytes_host(&local_mlen, all_mlen.data(), sizeof(int32_t));
        for (int r = 1; r < comm_->world_size(); ++r) {
            if (all_mlen[static_cast<size_t>(r)] != all_mlen[0]) { matched_len = 0; matched_snap.reset(); break; }
        }
    }

    const bool is_greedy = (a.params.temperature <= 0.0f);
    const int slot_gpu_topk = (!is_greedy && a.params.top_k >= 1 && a.params.top_k <= kMaxGpuSampleTopK)
                                  ? std::min(cfg_.vocab_size, a.params.top_k) : 0;
    bool aborted_1rank = false;
    SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
    if (matched_len > 0 && matched_snap) {
        restore_kv_snapshot(*matched_snap, req.prompt_tokens);
        if (a.use_spec && !matched_snap->has_mtp_kv) {
            for (auto& mkv : mtp_window_kv_) mkv.zero(stream_);
        }
        a.cached_prompt_tokens = matched_len;
    } else {
        matched_len = 0;
        reset_kv_cache();
    }

    std::vector<int> seg_ends;
    if (slot_use_radix && a.params.prefix_hint_len >= block_toks) {
        const int hint_end = (a.params.prefix_hint_len / block_toks) * block_toks;
        if (hint_end > matched_len && hint_end < a.prompt_len) seg_ends.push_back(hint_end);
    }
    seg_ends.push_back(a.prompt_len);
    const int prompt_aligned = (a.prompt_len / block_toks) * block_toks;

    int ppos = matched_len, last_cap_rows = 0;
    for (int seg_end : seg_ends) {
        if (seg_end <= ppos) continue;
        while (ppos < seg_end) {
            if (comm_->world_size() == 1 && should_stop_slot && should_stop_slot(a.req_idx)) {
                aborted_1rank = true;
                break;
            }
            const int step_end = detail::compute_prefill_step_end(ppos, seg_end, max_prefill_chunk);
            std::vector<int32_t> chunk(req.prompt_tokens.begin() + ppos, req.prompt_tokens.begin() + step_end);
            const int c_len = static_cast<int>(chunk.size());
            const bool is_last = (step_end == a.prompt_len);
            if (is_last && comm_->world_size() > 1 && comm_->rank() == 0 &&
                should_stop_slot && should_stop_slot(a.req_idx)) {
                prefill_cancelled = true;
            }
            {
                detail::ArgmaxCancelGuard cancel_guard((is_greedy || slot_gpu_topk > 0) && is_last && prefill_cancelled);
                logits = forward_internal(chunk, ppos, false, a.use_spec,
                                          (is_greedy && is_last) ? &greedy_ids : nullptr, nullptr,
                                          (slot_gpu_topk > 0 && is_last) ? slot_gpu_topk : 0,
                                          (slot_gpu_topk > 0 && is_last) ? &topk_pairs : nullptr);
            }
            last_cap_rows = std::min(c_len, std::max(1, cfg_.sliding_window + block_toks));
            if (!is_last && a.use_spec && mh_stride > 0) {
                run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(),
                                            ppos + (c_len - last_cap_rows), last_cap_rows);
            } else if (is_last) {
                a.pending_seed_ppos = ppos;
                a.pending_last_cap_rows = last_cap_rows;
                a.pending_slot_use_radix = slot_use_radix;
                if (slot_use_radix && !prefill_cancelled && prompt_aligned > matched_len &&
                    (prompt_aligned % block_toks == 0)) {
                    a.pending_radix_snap_len = prompt_aligned;
                }
            }
            ppos = step_end;
        }
        if (aborted_1rank) break;
        if (seg_end < a.prompt_len && slot_use_radix && !prefill_cancelled &&
            ppos > matched_len && (ppos % block_toks == 0)) {
            const bool has_mtp = (a.use_spec && mh_stride > 0 && last_cap_rows > 0);
            std::vector<uint16_t> mh_snap(has_mtp ? mh_stride : 0u);
            if (has_mtp) {
                SPARK_CUDA_CHECK(cudaMemcpyAsync(
                    mh_snap.data(),
                    main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(last_cap_rows - 1) * mh_stride,
                    mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
            }
            radix_cache_->insert_prefix(req.prompt_tokens,
                                        capture_kv_snapshot(ppos, mh_snap.empty() ? nullptr : &mh_snap, has_mtp));
            matched_len = ppos;
        }
    }
    return !aborted_1rank;
}

void DeepSeekV41Model::batch_commit_prompt_radix(const BatchRequest& req, BatchActiveSlot& a) {
    const size_t mh_stride = static_cast<size_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size;
    const int last_cap_rows = a.pending_last_cap_rows;
    const int snap_len = a.pending_radix_snap_len;
    a.pending_radix_snap_len = 0;
    a.pending_last_cap_rows = 0;
    if (last_cap_rows <= 0 && snap_len <= 0) return;

    SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
    const int c_len = a.prompt_len - a.pending_seed_ppos;
    const int diff = (snap_len > 0) ? (a.prompt_len - snap_len) : 0;
    if (a.use_spec && mh_stride > 0 && last_cap_rows > 0) {
        const int seed_n = (diff > 0 && diff < last_cap_rows) ? (last_cap_rows - diff) : last_cap_rows;
        run_dspark_prefill_seed_dev(
            main_hidden_dev_.as<__nv_bfloat16>(), a.pending_seed_ppos + (c_len - last_cap_rows), seed_n);
    }
    if (snap_len > 0 && a.pending_slot_use_radix) {
        const bool has_mtp = (a.use_spec && mh_stride > 0 && diff >= 0 && diff < last_cap_rows);
        std::vector<uint16_t> mh_snap;
        if (has_mtp) {
            mh_snap.resize(mh_stride);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                mh_snap.data(),
                main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(last_cap_rows - 1 - diff) * mh_stride,
                mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
        }
        radix_cache_->insert_prefix(
            req.prompt_tokens, capture_kv_snapshot(snap_len, mh_snap.empty() ? nullptr : &mh_snap, has_mtp));
    }
    if (snap_len > 0 && a.use_spec && mh_stride > 0 && diff > 0 && diff < last_cap_rows) {
        run_dspark_prefill_seed_dev(
            main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(last_cap_rows - diff) * mh_stride,
            snap_len, diff);
    }
}

void DeepSeekV41Model::batch_admit_waiting_requests(const std::vector<BatchRequest>& requests,
                                                    const std::function<void(int, int32_t)>& on_slot_token,
                                                    const std::function<bool(int)>& should_stop_slot,
                                                    BatchSchedulerCtx& ctx) {
    auto resolve_topp = [&](float tp) -> float {
        return (std::isfinite(tp) && tp > 0.0f && tp <= 1.0f) ? tp : default_expert_topp();
    };
    while (ctx.next_req < ctx.n_req && !ctx.free_slots.empty()) {
        const int sidx = ctx.free_slots.back();
        ctx.free_slots.pop_back();
        ensure_batch_slot(sidx);
        batch_slots_[sidx].token_history.clear();
        batch_slots_[sidx].image_mask_history.clear();

        const auto& req = requests[ctx.next_req];
        BatchActiveSlot a;
        a.req_idx = ctx.next_req++;
        a.slot_idx = sidx;
        a.params = req.params;
        a.prompt_len = static_cast<int>(req.prompt_tokens.size());
        if (a.params.max_new_tokens <= 0 ||
            (comm_->world_size() == 1 && should_stop_slot && should_stop_slot(a.req_idx))) {
            a.t_prefill_done = std::chrono::steady_clock::now();
            ctx.finalize_slot(a);
            continue;
        }
        a.params.max_new_tokens = std::min(a.params.max_new_tokens,
                                           std::max(1, cfg_.runtime_max_seq_len - a.prompt_len + 1));
        a.use_spec = (req.params.enable_dspark && has_dspark_);
        a.use_copy_drafter = (req.params.temperature <= 0.0f) &&
                             (req.params.enable_copy_drafter ||
                              RuntimeConfig::global().copy_drafter ||
                              RuntimeConfig::global().suffix_decoding);
        a.rng = req.params.seed ? req.params.seed : 42ULL;
        a.eff_conf_thresh = detail::init_adaptive_dspark_thresh(req.params.dspark_conf_threshold, req.params.temperature);

        const float a_topp = resolve_topp(a.params.expert_topp);
        set_expert_topp(a_topp);
        const bool slot_use_radix = (use_radix_cache_ && a.params.enable_radix_cache &&
                                     a_topp >= 1.0f - 1e-6f && radix_cache_ != nullptr);

        const auto tp0 = std::chrono::steady_clock::now();
        std::vector<float> logits;
        std::vector<int32_t> greedy_ids;
        std::vector<kernels::TopKPair> topk_pairs;
        bool prefill_cancelled = false;
        const bool prefill_ok = batch_prefill_admitted_slot(
            req, a, slot_use_radix, should_stop_slot, logits, greedy_ids, topk_pairs, prefill_cancelled);
        a.t_prefill_done = std::chrono::steady_clock::now();
        a.prefill_ms = std::chrono::duration<double, std::milli>(a.t_prefill_done - tp0).count();
        if (!prefill_ok || (comm_->world_size() == 1 && should_stop_slot && should_stop_slot(a.req_idx))) {
            ctx.finalize_slot(a);
            continue;
        }

        const bool is_greedy = (a.params.temperature <= 0.0f);
        if (is_greedy && !greedy_ids.empty()) {
            a.next_tok = greedy_ids[0];
        } else {
            int32_t tok = cfg_.eos_token_id;
            if (comm_->rank() == 0) {
                if (prefill_cancelled || (should_stop_slot && should_stop_slot(a.req_idx))) {
                    prefill_cancelled = true;
                    tok = cfg_.eos_token_id;
                } else if (!topk_pairs.empty()) {
                    tok = sample_topk_pairs(topk_pairs.data(), static_cast<int>(topk_pairs.size()), a.params, a.rng);
                } else {
                    tok = sample_logits(logits.data(), cfg_.vocab_size, a.params, a.rng);
                }
            }
            if (comm_->world_size() > 1) {
                std::vector<int32_t> all_toks(static_cast<size_t>(comm_->world_size()), cfg_.eos_token_id);
                comm_->all_gather_bytes_host(&tok, all_toks.data(), sizeof(int32_t));
                tok = all_toks[0];
            }
            a.next_tok = tok;
        }
        a.cur_pos = a.prompt_len;
        if (prefill_cancelled) {
            ctx.finalize_slot(a);
            continue;
        }
        a.output.push_back(a.next_tok);
        if (on_slot_token) on_slot_token(a.req_idx, a.next_tok);
        batch_commit_prompt_radix(req, a);
        if (static_cast<int>(a.output.size()) >= a.params.max_new_tokens ||
            a.cur_pos >= cfg_.runtime_max_seq_len ||
            a.next_tok == cfg_.eos_token_id ||
            (comm_->world_size() == 1 && should_stop_slot && should_stop_slot(a.req_idx))) {
            ctx.finalize_slot(a);
        } else {
            ctx.active.push_back(std::move(a));
        }
    }
}

void DeepSeekV41Model::batch_draft_active_slots(BatchSchedulerCtx& ctx,
                                                bool& any_spec,
                                                bool& all_greedy) {
    const int kEnvBatchMaxDraft = RuntimeConfig::global().batch_max_draft;
    const int n_act = static_cast<int>(ctx.active.size());
    const int conc_draft_cap = (kEnvBatchMaxDraft >= 0) ? kEnvBatchMaxDraft
                             : (n_act <= 1 ? cfg_.dspark_block_size
                             : (n_act == 2 ? 4
                             : (n_act <= 4 ? 3 : 2)));
    int budget_rem = 42 - n_act;
    any_spec = false;
    all_greedy = true;
    std::vector<int> spec_idxs;
    std::vector<DraftSlotReq> dreqs;
    for (int ai = 0; ai < n_act; ++ai) {
        auto& a = ctx.active[ai];
        a.drafts.clear();
        a.comp_ckpts.clear();
        a.used_copy_step = false;
        if (a.params.temperature > 0.0f) all_greedy = false;
        const int rem_fit = std::min({budget_rem,
                                      cfg_.runtime_max_seq_len - 1 - a.cur_pos,
                                      a.params.max_new_tokens - static_cast<int>(a.output.size()) - 1});
        if (a.use_spec) any_spec = true;
        if ((a.use_spec || a.use_copy_drafter) && a.use_copy_drafter && a.copy_cooldown == 0 && rem_fit > 0) {
            const int copy_cap = (kEnvBatchMaxDraft >= 0)
                                     ? kEnvBatchMaxDraft
                                     : (n_act <= 1 ? 7 : std::min(7, conc_draft_cap * 2));
            a.drafts = try_copy_draft_suffix_hist(
                batch_slots_[a.slot_idx].token_history, a.cur_pos, a.next_tok, std::min(copy_cap, rem_fit));
            if (!a.drafts.empty()) {
                a.used_copy_step = true;
                a.total_copy_drafted += static_cast<int>(a.drafts.size());
                budget_rem -= static_cast<int>(a.drafts.size());
            }
        }
        if (a.copy_cooldown > 0) --a.copy_cooldown;
        if (a.use_spec && !a.used_copy_step) {
            const int allow_k = std::min({cfg_.dspark_block_size, conc_draft_cap, rem_fit});
            if (allow_k > 0) {
                spec_idxs.push_back(ai);
                dreqs.push_back(DraftSlotReq{a.slot_idx, a.next_tok, a.cur_pos - 1, a.eff_conf_thresh, allow_k});
            }
        }
    }
    std::vector<std::vector<int32_t>> b_drafts;
    std::vector<std::vector<float>> b_confs;
    const bool used_batched_draft = (dreqs.size() >= 2 && run_dspark_draft_batch_dev(dreqs, b_drafts, b_confs));
    for (size_t di = 0; di < spec_idxs.size(); ++di) {
        auto& a = ctx.active[spec_idxs[di]];
        const int allow_k = std::min(dreqs[di].max_draft, budget_rem);
        if (allow_k <= 0) continue;
        std::vector<float> step_confs;
        if (used_batched_draft) {
            a.drafts = std::move(b_drafts[di]);
            step_confs = std::move(b_confs[di]);
        } else {
            SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
            a.drafts = run_dspark_draft_dev(a.next_tok, nullptr, a.cur_pos - 1, a.eff_conf_thresh, &step_confs, true);
        }
        if (static_cast<int>(a.drafts.size()) > allow_k) a.drafts.resize(allow_k);
        for (float c : step_confs) { a.conf_sum += c; ++a.conf_cnt; }
        if (a.drafts.empty()) {
            ++a.skipped_steps;
            if (a.params.dspark_adaptive && a.eff_conf_thresh >= 0.0f) {
                a.eff_conf_thresh = std::max(0.15f, a.eff_conf_thresh - 0.03f);
            }
        } else {
            a.total_drafted += static_cast<int>(a.drafts.size());
            budget_rem -= static_cast<int>(a.drafts.size());
        }
    }
}

void DeepSeekV41Model::batch_forward_and_sample_step(const std::function<bool(int)>& should_stop_slot,
                                                     bool any_spec,
                                                     bool all_greedy,
                                                     BatchSchedulerCtx& ctx,
                                                     std::vector<uint8_t>& slot_cancelled,
                                                     std::vector<int32_t>& greedy_ids,
                                                     std::vector<int32_t>& batch_picked) {
    std::vector<BatchSlice> slices;
    slices.reserve(ctx.active.size());
    int off = 0;
    for (auto& a : ctx.active) {
        if (!a.drafts.empty()) {
            SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
            a.comp_ckpts = save_compressor_checkpoints();
        }
        BatchSlice sl;
        sl.slot_idx = a.slot_idx;
        sl.start_pos = a.cur_pos;
        sl.tokens.reserve(1 + a.drafts.size());
        sl.tokens.push_back(a.next_tok);
        sl.tokens.insert(sl.tokens.end(), a.drafts.begin(), a.drafts.end());
        a.slice_off = off;
        off += static_cast<int>(sl.tokens.size());
        slices.push_back(std::move(sl));
    }

    slot_cancelled.assign(ctx.active.size(), 0);
    int batch_gpu_topk = 0;
    if (!all_greedy) {
        bool can_tk = true;
        int max_tk = 1;
        for (const auto& a : ctx.active) {
            if (a.params.temperature > 0.0f) {
                if (a.params.top_k < 1 || a.params.top_k > kMaxGpuSampleTopK) { can_tk = false; break; }
                max_tk = std::max(max_tk, a.params.top_k);
            }
        }
        if (can_tk) batch_gpu_topk = std::min(cfg_.vocab_size, max_tk);
    }
    std::vector<uint8_t> row_cancel_mask;
    bool any_slot_cancelled = false;
    if (comm_->rank() == 0 && should_stop_slot) {
        for (size_t ai = 0; ai < ctx.active.size(); ++ai) {
            if (should_stop_slot(ctx.active[ai].req_idx)) {
                slot_cancelled[ai] = 1;
                any_slot_cancelled = true;
            }
        }
        if (any_slot_cancelled && (all_greedy || batch_gpu_topk > 0)) {
            row_cancel_mask.assign(static_cast<size_t>(off), 0);
            for (size_t ai = 0; ai < ctx.active.size(); ++ai) {
                if (!slot_cancelled[ai]) continue;
                const int n_toks = 1 + static_cast<int>(ctx.active[ai].drafts.size());
                for (int rel = 0; rel < n_toks; ++rel) {
                    row_cancel_mask[static_cast<size_t>(ctx.active[ai].slice_off + rel)] = 1;
                }
            }
        }
    }

    const auto td_v0 = std::chrono::steady_clock::now();
    ctx.draft_ms += std::chrono::duration<double, std::milli>(td_v0 - ctx.td0).count();
    greedy_ids.clear();
    std::vector<kernels::TopKPair> batch_topk_pairs;
    std::vector<float> all_l;
    {
        detail::ArgmaxCancelGuard cancel_guard(
            false, ((all_greedy || batch_gpu_topk > 0) && any_slot_cancelled) ? &row_cancel_mask : nullptr);
        if (ctx.active.size() == 1) {
            SlotSwapGuard swap_guard(this, batch_slots_[ctx.active[0].slot_idx]);
            all_l = forward_internal(slices[0].tokens, slices[0].start_pos, true, any_spec,
                                     all_greedy ? &greedy_ids : nullptr, nullptr,
                                     batch_gpu_topk, batch_gpu_topk > 0 ? &batch_topk_pairs : nullptr);
        } else {
            all_l = forward_batch_tokens(slices, true, any_spec, all_greedy ? &greedy_ids : nullptr,
                                         batch_gpu_topk, batch_gpu_topk > 0 ? &batch_topk_pairs : nullptr);
        }
    }
    ctx.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td_v0).count();
    ++ctx.decode_steps;
    ctx.total_slot_steps += static_cast<int>(ctx.active.size());

    batch_picked.clear();
    if (!all_greedy) {
        batch_picked.assign(static_cast<size_t>(off), cfg_.eos_token_id);
        if (comm_->rank() == 0) {
            for (size_t ai = 0; ai < ctx.active.size(); ++ai) {
                auto& a = ctx.active[ai];
                if (slot_cancelled[ai] || (should_stop_slot && should_stop_slot(a.req_idx))) {
                    slot_cancelled[ai] = 1;
                    continue;
                }
                const int rem_budget = a.params.max_new_tokens - static_cast<int>(a.output.size());
                const int n_drafts = static_cast<int>(a.drafts.size());
                for (int rel = 0; rel <= n_drafts; ++rel) {
                    const int idx = a.slice_off + rel;
                    const int32_t sampled = (batch_gpu_topk > 0)
                        ? sample_topk_pairs(batch_topk_pairs.data() + static_cast<size_t>(idx) * batch_gpu_topk,
                                            batch_gpu_topk, a.params, a.rng)
                        : sample_logits(all_l.data() + static_cast<size_t>(idx) * cfg_.vocab_size,
                                        cfg_.vocab_size, a.params, a.rng);
                    batch_picked[static_cast<size_t>(idx)] = sampled;
                    if (rel < n_drafts) {
                        if (sampled != a.drafts[static_cast<size_t>(rel)] ||
                            sampled == cfg_.eos_token_id || (rel + 1) >= rem_budget) {
                            break;
                        }
                    }
                }
            }
        }
        if (comm_->world_size() > 1 && off > 0) {
            std::vector<int32_t> all_bp(static_cast<size_t>(comm_->world_size()) * off, cfg_.eos_token_id);
            comm_->all_gather_bytes_host(batch_picked.data(), all_bp.data(), static_cast<size_t>(off) * sizeof(int32_t));
            std::memcpy(batch_picked.data(), all_bp.data(), static_cast<size_t>(off) * sizeof(int32_t));
        }
    }
}

void DeepSeekV41Model::batch_verify_and_advance_slots(const std::function<void(int, int32_t)>& on_slot_token,
                                                      const std::function<bool(int)>& should_stop_slot,
                                                      bool all_greedy,
                                                      const std::vector<uint8_t>& slot_cancelled,
                                                      const std::vector<int32_t>& greedy_ids,
                                                      const std::vector<int32_t>& batch_picked,
                                                      BatchSchedulerCtx& ctx) {
    std::vector<BatchActiveSlot> next_active;
    next_active.reserve(ctx.active.size());
    std::vector<SeedSlotReq> seed_reqs;
    seed_reqs.reserve(ctx.active.size());

    for (size_t ai = 0; ai < ctx.active.size(); ++ai) {
        auto& a = ctx.active[ai];
        if (slot_cancelled[ai]) {
            if (!a.drafts.empty()) {
                SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
                rollback_compressor_after_verify(a.comp_ckpts, a.cur_pos, 1);
            }
            a.next_tok = cfg_.eos_token_id;
            ctx.finalize_slot(a);
            continue;
        }
        auto pick_tok = [&](int rel) -> int32_t {
            const int idx = a.slice_off + rel;
            return all_greedy ? greedy_ids[idx] : batch_picked[static_cast<size_t>(idx)];
        };
        int accepted = 0;
        int32_t bonus_tok = cfg_.eos_token_id;
        bool stopped_mid_verify_1rank = false;
        if (!a.drafts.empty()) {
            for (size_t i = 0; i < a.drafts.size(); ++i) {
                const int32_t target_tok = pick_tok(static_cast<int>(i));
                if (target_tok == a.drafts[i]) {
                    a.output.push_back(target_tok);
                    if (on_slot_token) on_slot_token(a.req_idx, target_tok);
                    ++accepted;
                    if (comm_->world_size() == 1 && should_stop_slot && should_stop_slot(a.req_idx)) {
                        stopped_mid_verify_1rank = true;
                        break;
                    }
                    if (target_tok == cfg_.eos_token_id || static_cast<int>(a.output.size()) >= a.params.max_new_tokens) {
                        bonus_tok = target_tok;
                        break;
                    }
                } else {
                    bonus_tok = target_tok;
                    break;
                }
            }
            if (a.used_copy_step) {
                a.total_copy_accepted += accepted;
                if (accepted == 0) a.copy_cooldown = 2;
            } else {
                a.total_accepted += accepted;
            }
            if (accepted < static_cast<int>(a.drafts.size())) {
                SlotSwapGuard swap_guard(this, batch_slots_[a.slot_idx]);
                rollback_compressor_after_verify(a.comp_ckpts, a.cur_pos, 1 + accepted);
            }
            if (stopped_mid_verify_1rank) {
                ctx.finalize_slot(a);
                continue;
            }
            if (!a.used_copy_step && a.params.dspark_adaptive && a.eff_conf_thresh >= 0.0f) {
                detail::update_adaptive_dspark_thresh(
                    a.ema_accept_rate, a.eff_conf_thresh, accepted, static_cast<int>(a.drafts.size()));
            }
            if (accepted == static_cast<int>(a.drafts.size()) &&
                static_cast<int>(a.output.size()) < a.params.max_new_tokens &&
                a.output.back() != cfg_.eos_token_id) {
                bonus_tok = pick_tok(static_cast<int>(a.drafts.size()));
            }
            if (static_cast<int>(a.output.size()) < a.params.max_new_tokens && a.output.back() != cfg_.eos_token_id) {
                a.output.push_back(bonus_tok);
                if (on_slot_token) on_slot_token(a.req_idx, bonus_tok);
            }
        } else {
            const int32_t picked0 = pick_tok(0);
            a.output.push_back(picked0);
            if (on_slot_token) on_slot_token(a.req_idx, picked0);
        }
        a.next_tok = a.output.back();
        const int old_pos = a.cur_pos;
        const int advance = 1 + accepted;
        a.cur_pos += advance;
        const bool done = (static_cast<int>(a.output.size()) >= a.params.max_new_tokens ||
                           a.cur_pos >= cfg_.runtime_max_seq_len ||
                           a.next_tok == cfg_.eos_token_id ||
                           (comm_->world_size() == 1 && should_stop_slot && should_stop_slot(a.req_idx)));
        if (!done) {
            if (a.use_spec && ctx.mh_stride > 0) {
                seed_reqs.push_back(SeedSlotReq{
                    a.slot_idx,
                    main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(a.slice_off) * ctx.mh_stride,
                    old_pos, advance});
            }
            if (static_cast<int>(batch_slots_[a.slot_idx].token_history.size()) > a.cur_pos) {
                batch_slots_[a.slot_idx].token_history.resize(a.cur_pos);
            }
            if (static_cast<int>(batch_slots_[a.slot_idx].image_mask_history.size()) > a.cur_pos) {
                batch_slots_[a.slot_idx].image_mask_history.resize(a.cur_pos);
            }
        }
        if (done) ctx.finalize_slot(a);
        else next_active.push_back(std::move(a));
    }
    if (!seed_reqs.empty()) run_dspark_prefill_seed_batch_dev(seed_reqs);
    ctx.active = std::move(next_active);
}

std::vector<BatchResult> DeepSeekV41Model::generate_batch(const std::vector<BatchRequest>& requests,
                                                          int max_batch,
                                                          BatchStats* batch_stats,
                                                          const std::function<void(int, int32_t)>& on_slot_token,
                                                          const std::function<bool(int)>& should_stop_slot) {
    const int n_req = static_cast<int>(requests.size());
    if (n_req == 0) return {};
    for (int i = 0; i < n_req; ++i) {
        const auto& req = requests[i];
        if (req.prompt_tokens.empty()) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: prompt_tokens must not be empty");
        }
        if (!std::isfinite(req.params.temperature) || req.params.temperature < 0.0f) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: temperature must be finite and >= 0");
        }
        if (static_cast<int>(req.prompt_tokens.size()) > cfg_.runtime_max_seq_len) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: prompt_len exceeds runtime_max_seq_len");
        }
    }
    auto resolve_topp = [&](float tp) -> float {
        return (std::isfinite(tp) && tp > 0.0f && tp <= 1.0f) ? tp : default_expert_topp();
    };
    struct ExpertToppGuard {
        DeepSeekV41Model* self;
        ExpertToppGuard(DeepSeekV41Model* m, float topp) : self(m) { self->set_expert_topp(topp); }
        ~ExpertToppGuard() { if (self) self->set_expert_topp(self->default_expert_topp()); }
    } topp_guard(this, resolve_topp(requests[0].params.expert_topp));

    max_batch = std::clamp(max_batch, 1, std::min(16, n_req));
    BatchSchedulerCtx ctx;
    ctx.n_req = n_req;
    ctx.mh_stride = static_cast<size_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size;
    ctx.max_prefill_chunk = std::min(std::max(1, max_prefill_chunk_), cfg_.runtime_max_seq_len);
    ctx.block_toks = radix_cache_ ? radix_cache_->block_tokens() : 4;
    ctx.results.resize(n_req);
    for (int s = max_batch - 1; s >= 0; --s) ctx.free_slots.push_back(s);

    const auto t_wall0 = std::chrono::steady_clock::now();
    while (ctx.next_req < n_req || !ctx.active.empty()) {
        batch_admit_waiting_requests(requests, on_slot_token, should_stop_slot, ctx);
        if (comm_->world_size() == 1 && should_stop_slot && !ctx.active.empty()) {
            std::vector<BatchActiveSlot> kept;
            kept.reserve(ctx.active.size());
            for (auto& a : ctx.active) {
                if (should_stop_slot(a.req_idx)) ctx.finalize_slot(a);
                else kept.push_back(std::move(a));
            }
            ctx.active = std::move(kept);
            if (ctx.active.empty() && ctx.next_req < n_req) continue;
        }
        if (ctx.active.empty()) break;
        ctx.max_conc = std::max(ctx.max_conc, static_cast<int>(ctx.active.size()));

        float step_topp = 0.0f;
        for (const auto& s : ctx.active) step_topp = std::max(step_topp, resolve_topp(s.params.expert_topp));
        if (step_topp > 0.0f) set_expert_topp(step_topp);

        ctx.td0 = std::chrono::steady_clock::now();
        bool any_spec = false, all_greedy = true;
        batch_draft_active_slots(ctx, any_spec, all_greedy);

        std::vector<uint8_t> slot_cancelled;
        std::vector<int32_t> greedy_ids;
        std::vector<int32_t> batch_picked;
        batch_forward_and_sample_step(should_stop_slot, any_spec, all_greedy, ctx,
                                      slot_cancelled, greedy_ids, batch_picked);
        batch_verify_and_advance_slots(on_slot_token, should_stop_slot, all_greedy,
                                       slot_cancelled, greedy_ids, batch_picked, ctx);
        ctx.decode_wall_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ctx.td0).count();
    }

    const auto t_wall1 = std::chrono::steady_clock::now();
    if (batch_stats) {
        BatchStats bs{};
        bs.num_requests = n_req;
        bs.max_concurrency = ctx.max_conc;
        bs.wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
        bs.decode_wall_ms = ctx.decode_wall_ms;
        bs.draft_ms = ctx.draft_ms;
        bs.verify_ms = ctx.verify_ms;
        bs.decode_steps = ctx.decode_steps;
        bs.total_slot_steps = ctx.total_slot_steps;
        for (const auto& r : ctx.results) {
            bs.total_prompt_tokens += r.stats.prompt_tokens;
            bs.total_generated_tokens += r.stats.generated_tokens;
            bs.dspark_drafted += r.stats.dspark_drafted;
            bs.dspark_accepted += r.stats.dspark_accepted;
        }
        *batch_stats = bs;
    }
    return ctx.results;
}

}  // namespace spark
