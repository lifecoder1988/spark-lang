#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace spark {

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
    std::function<void(int)> on_release_slot;
    std::function<void(int, const BatchResult&)> on_slot_done;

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
        if (on_release_slot) on_release_slot(a.slot_idx);
        free_slots.push_back(a.slot_idx);
        if (on_slot_done) on_slot_done(a.req_idx, br);
    }
};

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
        a.use_copy_drafter = (req.params.enable_copy_drafter ||
                              RuntimeConfig::copy_drafter_fast() ||
                              RuntimeConfig::suffix_decoding_fast());
        a.rng = req.params.seed ? req.params.seed : 42ULL;
        a.eff_conf_thresh = detail::init_adaptive_dspark_thresh(req.params.dspark_conf_threshold, req.params.temperature);

        const float a_topp = resolve_topp(a.params.expert_topp);
        set_expert_topp(a_topp);
        const bool slot_use_radix = (use_radix_cache_ && a.params.enable_radix_cache &&
                                     a_topp >= 1.0f - 1e-6f && radix_cache_ != nullptr);

        const auto tp0 = std::chrono::steady_clock::now();
        a.t_prefill_start = tp0;
        a.is_prefilling = !ctx.active.empty();
        std::vector<float> logits;
        std::vector<int32_t> greedy_ids;
        std::vector<kernels::TopKPair> topk_pairs;
        bool prefill_cancelled = false;
        const bool prefill_ok = batch_prefill_admitted_slot(
            req, a, slot_use_radix, should_stop_slot, logits, greedy_ids, topk_pairs, prefill_cancelled);
        if (a.is_prefilling && prefill_ok) {
            a.t_prefill_done = tp0;
            ctx.active.push_back(std::move(a));
            continue;
        }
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
                struct SyncTokCancel { int32_t tok; int32_t cancelled; };
                SyncTokCancel local_tc{tok, prefill_cancelled ? 1 : 0};
                std::vector<SyncTokCancel> all_tc(static_cast<size_t>(comm_->world_size()),
                                                  SyncTokCancel{cfg_.eos_token_id, 0});
                comm_->all_gather_bytes_host(&local_tc, all_tc.data(), sizeof(SyncTokCancel));
                tok = all_tc[0].tok;
                prefill_cancelled = (all_tc[0].cancelled != 0);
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
    const int kEnvBatchMaxDraft = RuntimeConfig::batch_max_draft_fast();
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
        if (a.use_spec) any_spec = true;
        if (a.is_prefilling) continue;
        const int rem_fit = std::min({budget_rem,
                                      cfg_.runtime_max_seq_len - 1 - a.cur_pos,
                                      a.params.max_new_tokens - static_cast<int>(a.output.size()) - 1});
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

void DeepSeekV41Model::batch_build_step_slices(const std::vector<BatchRequest>& requests,
                                               BatchSchedulerCtx& ctx,
                                               std::vector<BatchSlice>& slices,
                                               std::vector<int>& logit_rows,
                                               bool& has_prefill_slice) {
    slices.clear();
    slices.reserve(ctx.active.size());
    logit_rows.clear();
    int off = 0;
    has_prefill_slice = false;
    // Emit decode slices FIRST so Sarathi mixed prefill+decode batches keep decode tokens contiguous at [0..dec_tokens).
    BatchActiveSlot* prefill_slot = nullptr;
    for (auto& a : ctx.active) {
        a.prefill_chunk_len = 0;
        a.logit_off = -1;
        if (a.is_prefilling) {
            if (!prefill_slot) prefill_slot = &a;
            continue;
        }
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
        a.logit_off = static_cast<int>(logit_rows.size());
        for (size_t r = 0; r < sl.tokens.size(); ++r) logit_rows.push_back(off + static_cast<int>(r));
        off += static_cast<int>(sl.tokens.size());
        slices.push_back(std::move(sl));
    }
    if (prefill_slot != nullptr) {
        auto& a = *prefill_slot;
        has_prefill_slice = true;
        const auto& ptoks = requests[static_cast<size_t>(a.req_idx)].prompt_tokens;
        const int chunk = std::min(512, a.prompt_len - a.prefill_pos);
        BatchSlice sl;
        sl.slot_idx = a.slot_idx;
        sl.start_pos = a.prefill_pos;
        sl.tokens.assign(ptoks.begin() + a.prefill_pos, ptoks.begin() + a.prefill_pos + chunk);
        a.slice_off = off;
        a.prefill_chunk_len = chunk;
        if (a.prefill_pos + chunk == a.prompt_len) {
            a.logit_off = static_cast<int>(logit_rows.size());
            logit_rows.push_back(off + chunk - 1);
        }
        off += chunk;
        slices.push_back(std::move(sl));
    }
}

void DeepSeekV41Model::batch_forward_and_sample_step(const std::vector<BatchRequest>& requests,
                                                     const std::function<bool(int)>& should_stop_slot,
                                                     bool any_spec,
                                                     bool all_greedy,
                                                     BatchSchedulerCtx& ctx,
                                                     std::vector<uint8_t>& slot_cancelled,
                                                     std::vector<int32_t>& greedy_ids,
                                                     std::vector<int32_t>& batch_picked) {
    std::vector<BatchSlice> slices;
    std::vector<int> logit_rows;
    bool has_prefill_slice = false;
    batch_build_step_slices(requests, ctx, slices, logit_rows, has_prefill_slice);

    const int n_logit_rows = static_cast<int>(logit_rows.size());
    slot_cancelled.assign(ctx.active.size(), 0);
    int batch_gpu_topk = 0;
    if (!all_greedy && n_logit_rows > 0) {
        bool can_tk = true;
        int max_tk = 1;
        for (const auto& a : ctx.active) {
            if (a.logit_off >= 0 && a.params.temperature > 0.0f) {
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
        if (any_slot_cancelled && n_logit_rows > 0 && (all_greedy || batch_gpu_topk > 0)) {
            row_cancel_mask.assign(static_cast<size_t>(n_logit_rows), 0);
            for (size_t ai = 0; ai < ctx.active.size(); ++ai) {
                if (!slot_cancelled[ai] || ctx.active[ai].logit_off < 0) continue;
                const int n_toks = ctx.active[ai].is_prefilling ? 1 : (1 + static_cast<int>(ctx.active[ai].drafts.size()));
                for (int rel = 0; rel < n_toks; ++rel) {
                    row_cancel_mask[static_cast<size_t>(ctx.active[ai].logit_off + rel)] = 1;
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
            false, ((all_greedy || batch_gpu_topk > 0) && any_slot_cancelled && !row_cancel_mask.empty()) ? &row_cancel_mask : nullptr);
        if (ctx.active.size() == 1 && !ctx.active[0].is_prefilling) {
            SlotSwapGuard swap_guard(this, batch_slots_[ctx.active[0].slot_idx]);
            all_l = forward_internal(slices[0].tokens, slices[0].start_pos, true, any_spec,
                                     all_greedy ? &greedy_ids : nullptr, nullptr,
                                     batch_gpu_topk, batch_gpu_topk > 0 ? &batch_topk_pairs : nullptr);
        } else {
            all_l = forward_batch_tokens(slices, true, any_spec, all_greedy ? &greedy_ids : nullptr,
                                         batch_gpu_topk, batch_gpu_topk > 0 ? &batch_topk_pairs : nullptr,
                                         has_prefill_slice ? &logit_rows : nullptr);
        }
    }
    ctx.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td_v0).count();
    ++ctx.decode_steps;
    ctx.total_slot_steps += static_cast<int>(ctx.active.size());

    batch_picked.clear();
    if (!all_greedy && n_logit_rows > 0) {
        batch_picked.assign(static_cast<size_t>(n_logit_rows), cfg_.eos_token_id);
        if (comm_->rank() == 0) {
            for (size_t ai = 0; ai < ctx.active.size(); ++ai) {
                auto& a = ctx.active[ai];
                if (a.logit_off < 0) continue;
                if (slot_cancelled[ai] || (should_stop_slot && should_stop_slot(a.req_idx))) {
                    slot_cancelled[ai] = 1;
                    continue;
                }
                const int rem_budget = a.params.max_new_tokens - static_cast<int>(a.output.size());
                const int n_drafts = a.is_prefilling ? 0 : static_cast<int>(a.drafts.size());
                for (int rel = 0; rel <= n_drafts; ++rel) {
                    const int idx = a.logit_off + rel;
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
        if (comm_->world_size() > 1) {
            std::vector<int32_t> all_bp(static_cast<size_t>(comm_->world_size()) * n_logit_rows, cfg_.eos_token_id);
            comm_->all_gather_bytes_host(batch_picked.data(), all_bp.data(), static_cast<size_t>(n_logit_rows) * sizeof(int32_t));
            std::memcpy(batch_picked.data(), all_bp.data(), static_cast<size_t>(n_logit_rows) * sizeof(int32_t));
        }
    }
}

void DeepSeekV41Model::batch_advance_prefill_slot(const std::vector<BatchRequest>& requests,
                                                  BatchActiveSlot& a,
                                                  bool cancelled,
                                                  bool all_greedy,
                                                  const std::vector<int32_t>& greedy_ids,
                                                  const std::vector<int32_t>& batch_picked,
                                                  const std::function<void(int, int32_t)>& on_slot_token,
                                                  const std::function<bool(int)>& should_stop_slot,
                                                  BatchSchedulerCtx& ctx,
                                                  std::vector<BatchActiveSlot>& next_active,
                                                  std::vector<SeedSlotReq>& seed_reqs) {
    if (cancelled) { ctx.finalize_slot(a); return; }
    if (a.prefill_chunk_len <= 0) { next_active.push_back(std::move(a)); return; }
    a.prefill_pos += a.prefill_chunk_len;
    const int tail_n = std::min(a.prefill_chunk_len, std::max(1, cfg_.sliding_window + ctx.block_toks));
    if (a.use_spec && ctx.mh_stride > 0 && (a.prompt_len - a.prefill_pos) < cfg_.sliding_window + ctx.block_toks) {
        seed_reqs.push_back(SeedSlotReq{
            a.slot_idx,
            main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(a.slice_off + a.prefill_chunk_len - tail_n) * ctx.mh_stride,
            a.prefill_pos - tail_n, tail_n});
    }
    if (a.prefill_pos < a.prompt_len) { next_active.push_back(std::move(a)); return; }
    a.t_prefill_done = std::chrono::steady_clock::now();
    a.prefill_ms = std::chrono::duration<double, std::milli>(a.t_prefill_done - a.t_prefill_start).count();
    a.is_prefilling = false;
    a.cur_pos = a.prompt_len;
    a.next_tok = all_greedy ? greedy_ids[a.logit_off] : batch_picked[static_cast<size_t>(a.logit_off)];
    a.output.push_back(a.next_tok);
    if (on_slot_token) on_slot_token(a.req_idx, a.next_tok);
    const int aligned_p = (a.prompt_len / ctx.block_toks) * ctx.block_toks;
    const int pre_gen_p = (a.prompt_len > 3) ? (((a.prompt_len - 3) / ctx.block_toks) * ctx.block_toks) : 0;
    if (a.prefill_use_radix) {
        SlotSwapGuard sg(this, batch_slots_[a.slot_idx]);
        if (pre_gen_p > a.prefill_matched_len) {
            auto st = radix_cache_->insert_prefix(
                requests[static_cast<size_t>(a.req_idx)].prompt_tokens,
                capture_kv_snapshot(pre_gen_p, nullptr, false, a.matched_snap.get()));
            if (st) a.matched_snap = std::move(st);
        }
        if (aligned_p > std::max(a.prefill_matched_len, pre_gen_p)) {
            auto st = radix_cache_->insert_prefix(
                requests[static_cast<size_t>(a.req_idx)].prompt_tokens,
                capture_kv_snapshot(aligned_p, nullptr, false, a.matched_snap.get()));
            if (st) a.matched_snap = std::move(st);
        }
    }
    const bool done = (static_cast<int>(a.output.size()) >= a.params.max_new_tokens ||
                       a.cur_pos >= cfg_.runtime_max_seq_len || a.next_tok == cfg_.eos_token_id ||
                       (comm_->world_size() == 1 && should_stop_slot && should_stop_slot(a.req_idx)));
    if (done) ctx.finalize_slot(a);
    else next_active.push_back(std::move(a));
}

void DeepSeekV41Model::batch_verify_and_advance_slots(const std::vector<BatchRequest>& requests,
                                                      const std::function<void(int, int32_t)>& on_slot_token,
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
        if (a.is_prefilling) {
            batch_advance_prefill_slot(requests, a, slot_cancelled[ai] != 0, all_greedy, greedy_ids,
                                       batch_picked, on_slot_token, should_stop_slot, ctx, next_active, seed_reqs);
            continue;
        }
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
            const int idx = a.logit_off + rel;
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

std::vector<BatchResult> DeepSeekV41Model::generate_batch(
    const std::vector<BatchRequest>& requests,
    int max_batch,
    BatchStats* batch_stats,
    const std::function<void(int, int32_t)>& on_slot_token,
    const std::function<bool(int)>& should_stop_slot,
    const std::function<void(int, const BatchResult&)>& on_slot_done,
    const std::function<int(int, std::vector<BatchRequest>&)>& poll_admit) {
    if (requests.empty()) return {};
    auto validate_req = [&](const BatchRequest& req) {
        if (req.prompt_tokens.empty()) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: prompt_tokens must not be empty");
        }
        if (!std::isfinite(req.params.temperature) || req.params.temperature < 0.0f) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: temperature must be finite and >= 0");
        }
        if (static_cast<int>(req.prompt_tokens.size()) > cfg_.runtime_max_seq_len) {
            throw std::invalid_argument("DeepSeekV41Model::generate_batch: prompt_len exceeds runtime_max_seq_len");
        }
    };
    for (const auto& req : requests) validate_req(req);
    std::vector<BatchRequest> all_requests = requests;
    auto resolve_topp = [&](float tp) -> float {
        return (std::isfinite(tp) && tp > 0.0f && tp <= 1.0f) ? tp : default_expert_topp();
    };
    struct ExpertToppGuard {
        DeepSeekV41Model* self;
        ExpertToppGuard(DeepSeekV41Model* m, float topp) : self(m) { self->set_expert_topp(topp); }
        ~ExpertToppGuard() { if (self) self->set_expert_topp(self->default_expert_topp()); }
    } topp_guard(this, resolve_topp(all_requests[0].params.expert_topp));

    max_batch = poll_admit ? std::clamp(max_batch, 1, 16)
                           : std::clamp(max_batch, 1, std::min(16, static_cast<int>(all_requests.size())));
    BatchSchedulerCtx ctx;
    ctx.n_req = static_cast<int>(all_requests.size());
    ctx.mh_stride = static_cast<size_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size;
    ctx.max_prefill_chunk = std::min(std::max(1, max_prefill_chunk_), cfg_.runtime_max_seq_len);
    ctx.block_toks = radix_cache_ ? radix_cache_->block_tokens() : 4;
    ctx.results.resize(all_requests.size());
    ctx.on_slot_done = on_slot_done;
    ctx.on_release_slot = [this](int slot_idx) {
        if (slot_idx >= 0 && slot_idx < static_cast<int>(batch_slots_.size())) {
            if (detail::shrink_oversized_kv_buffers(batch_slots_[static_cast<size_t>(slot_idx)].kv_caches,
                                                    shared_cand_mask_dev_, cfg_, rope_len_)) {
                invalidate_decode_graphs();
            }
        }
    };
    for (int s = max_batch - 1; s >= 0; --s) ctx.free_slots.push_back(s);

    const auto t_wall0 = std::chrono::steady_clock::now();
    while (ctx.next_req < ctx.n_req || !ctx.active.empty()) {
        if (poll_admit && !ctx.free_slots.empty() && ctx.next_req >= ctx.n_req) {
            std::vector<BatchRequest> added;
            const int n_added = poll_admit(static_cast<int>(ctx.free_slots.size()), added);
            if (n_added > 0 && !added.empty()) {
                for (auto& nr : added) {
                    validate_req(nr);
                    all_requests.push_back(std::move(nr));
                }
                ctx.n_req = static_cast<int>(all_requests.size());
                ctx.results.resize(all_requests.size());
            }
        }
        batch_admit_waiting_requests(all_requests, on_slot_token, should_stop_slot, ctx);
        if (comm_->world_size() == 1 && should_stop_slot && !ctx.active.empty()) {
            std::vector<BatchActiveSlot> kept;
            kept.reserve(ctx.active.size());
            for (auto& a : ctx.active) {
                if (should_stop_slot(a.req_idx)) ctx.finalize_slot(a);
                else kept.push_back(std::move(a));
            }
            ctx.active = std::move(kept);
            if (ctx.active.empty() && ctx.next_req < ctx.n_req) continue;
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
        batch_forward_and_sample_step(all_requests, should_stop_slot, any_spec, all_greedy, ctx,
                                      slot_cancelled, greedy_ids, batch_picked);
        batch_verify_and_advance_slots(all_requests, on_slot_token, should_stop_slot, all_greedy,
                                       slot_cancelled, greedy_ids, batch_picked, ctx);
        ctx.decode_wall_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ctx.td0).count();
    }

    const auto t_wall1 = std::chrono::steady_clock::now();
    if (batch_stats) {
        BatchStats bs{};
        bs.num_requests = ctx.n_req;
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
