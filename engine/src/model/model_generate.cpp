#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace spark {

int32_t DeepSeekV41Model::sample_logits(const float* logits_ptr,
                                        int V,
                                        const GenerationParams& params,
                                        uint64_t& rng_state) {
    if (params.temperature <= 0.0f) {
        return static_cast<int32_t>(std::max_element(logits_ptr, logits_ptr + V) - logits_ptr);
    }
    const int k = std::min(V, std::max(1, params.top_k));
    std::vector<int32_t> idxs(V);
    std::iota(idxs.begin(), idxs.end(), 0);
    std::partial_sort(idxs.begin(), idxs.begin() + k, idxs.end(),
                      [&](int a, int b) {
                          return (logits_ptr[a] > logits_ptr[b]) ||
                                 (logits_ptr[a] == logits_ptr[b] && a < b);
                      });

    const float max_l = logits_ptr[idxs[0]];
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((logits_ptr[idxs[i]] - max_l) / params.temperature);
        sum += probs[i];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) return idxs[0];

    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; ++i) {
        probs[i] /= sum;
        cum += probs[i];
        if (cum >= params.top_p) { cut = i + 1; break; }
    }
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    float u = static_cast<float>((rng_state * 2685821657736338717ULL) >> 40) / static_cast<float>(1ULL << 24);
    u *= cum;
    float acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        acc += probs[i];
        if (u <= acc) return idxs[i];
    }
    return idxs[0];
}

int32_t DeepSeekV41Model::sample_topk_pairs(const kernels::TopKPair* row_pairs,
                                            int avail_k,
                                            const GenerationParams& params,
                                            uint64_t& rng_state) {
    const SparseTokenDist dist = build_sparse_dist_from_sorted_pairs(
        row_pairs, avail_k, params.temperature, params.top_p, params.top_k);
    return sample_sparse_dist(dist, rng_state, cfg_.eos_token_id);
}

void DeepSeekV41Model::generate_match_and_restore_radix(const std::vector<int32_t>& prompt_tokens,
                                                        const std::vector<ImageInput>* images,
                                                        GenerateCtx& ctx) {
    if (ctx.use_radix && ctx.has_images) {
        if (!detail::prepare_multimodal_radix_keys(prompt_tokens, images, ctx.radix_tokens, ctx.image_span_keys)) {
            ctx.use_radix = false;
        }
    }
    const auto& rkeys = ctx.radix_tokens.empty() ? prompt_tokens : ctx.radix_tokens;
    std::shared_ptr<const RadixKVSnapshot> matched_snap;
    if (ctx.use_radix && ctx.prompt_len > ctx.block_toks) {
        auto [mlen, snap] = radix_cache_->match_prefix(rkeys, ctx.use_spec, cfg_.sliding_window);
        if (snap != nullptr && mlen > 0) {
            ctx.matched_len = mlen;
            matched_snap = std::move(snap);
        }
    }
    if (comm_->world_size() > 1) {
        std::vector<int32_t> all_mlen(static_cast<size_t>(comm_->world_size()), 0);
        int32_t local_mlen = ctx.matched_len;
        comm_->all_gather_bytes_host(&local_mlen, all_mlen.data(), sizeof(int32_t));
        bool all_same = true;
        for (int r = 1; r < comm_->world_size(); ++r) {
            if (all_mlen[static_cast<size_t>(r)] != all_mlen[0]) all_same = false;
        }
        if (!all_same) {
            ctx.matched_len = 0;
            matched_snap.reset();
        }
    }
    if (ctx.matched_len > 0 && matched_snap) {
        ctx.matched_snap = matched_snap;
        restore_kv_snapshot(*matched_snap, prompt_tokens, images);
        if (ctx.use_spec && !matched_snap->has_mtp_kv) {
            for (auto& mkv : mtp_window_kv_) mkv.zero(stream_);
        }
        if (ctx.use_spec && matched_snap->has_mtp_kv &&
            matched_snap->last_main_hidden_bf16.size() == ctx.mh_stride && ctx.mh_stride > 0) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(last_mh_dev_.data(), matched_snap->last_main_hidden_bf16.data(),
                                             ctx.mh_stride * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
            ctx.has_last_mh = true;
        }
    } else {
        ctx.matched_len = 0;
        reset_kv_cache();
    }
}

bool DeepSeekV41Model::generate_run_prefill(const std::vector<int32_t>& prompt_tokens,
                                            const std::vector<ImageInput>* images,
                                            const std::function<bool()>& should_stop,
                                            GenerateCtx& ctx) {
    std::vector<int> seg_ends;
    if (ctx.use_radix && ctx.prefix_hint_len >= ctx.block_toks) {
        const int hint_end = (ctx.prefix_hint_len / ctx.block_toks) * ctx.block_toks;
        if (hint_end > ctx.matched_len && hint_end < ctx.prompt_len &&
            !radix_pos_splits_image(hint_end, ctx.image_span_keys)) {
            seg_ends.push_back(hint_end);
        }
    }
    seg_ends.push_back(ctx.prompt_len);

    int prefill_pos = ctx.matched_len;
    const int max_prefill_chunk = std::min(max_prefill_chunk_, cfg_.runtime_max_seq_len);
    const int prompt_aligned = (ctx.prompt_len / ctx.block_toks) * ctx.block_toks;
    const int pre_gen_aligned = (ctx.prompt_len > 3)
                                    ? (((ctx.prompt_len - 3) / ctx.block_toks) * ctx.block_toks)
                                    : 0;
    const int block_pad = std::max((radix_cache_ ? radix_cache_->block_tokens() : 4) + 4, 8);
    int last_saved_len = ctx.matched_len;

    for (int seg_end : seg_ends) {
        if (seg_end <= prefill_pos) continue;
        while (prefill_pos < seg_end) {
            if (comm_->world_size() == 1 && should_stop && should_stop()) return false;
            const int step_end = detail::compute_prefill_step_end(prefill_pos, seg_end, max_prefill_chunk);
            std::vector<int32_t> chunk(prompt_tokens.begin() + prefill_pos, prompt_tokens.begin() + step_end);
            const int c_len = static_cast<int>(chunk.size());
            const bool is_last_chunk = (step_end == ctx.prompt_len);
            if (is_last_chunk && comm_->world_size() > 1 && comm_->rank() == 0 && should_stop && should_stop()) {
                ctx.prefill_cancelled = true;
            }
            {
                ctx.topk_pairs.clear();
                detail::ArgmaxCancelGuard cancel_guard((ctx.use_gpu_greedy || ctx.use_gpu_topk) &&
                                                       is_last_chunk && ctx.prefill_cancelled);
                const bool need_seed = ctx.use_spec && ctx.mh_stride > 0 &&
                                       (is_last_chunk || (ctx.use_radix && step_end == seg_end) ||
                                        (prompt_aligned - step_end) < cfg_.sliding_window + block_pad);
                const bool skip_dec = (!is_last_chunk && step_end < seg_end && !need_seed &&
                                       detail::can_skip_nonfinal_decoder_layers(
                                           cfg_, step_end, seg_end, max_prefill_chunk, block_pad));
                ctx.logits = forward_internal(chunk, prefill_pos, false, need_seed,
                                              (ctx.use_gpu_greedy && is_last_chunk) ? &ctx.greedy_ids : nullptr,
                                              ctx.has_images ? images : nullptr,
                                              (ctx.use_gpu_topk && is_last_chunk) ? ctx.eff_gpu_topk : 0,
                                              (ctx.use_gpu_topk && is_last_chunk) ? &ctx.topk_pairs : nullptr,
                                              is_last_chunk, skip_dec);
                if (is_last_chunk && (ctx.use_gpu_greedy || ctx.use_gpu_topk) && detail::last_argmax_saw_cancel()) {
                    ctx.prefill_cancelled = true;
                }
            }
            const int cap_rows = std::min(c_len, std::max(1, cfg_.sliding_window + block_pad));
            const int mh_base_pos = prefill_pos + (c_len - cap_rows);
            int seed_stop = ctx.prompt_len;
            if (is_last_chunk && ctx.use_radix) {
                const int first_snap = (pre_gen_aligned > last_saved_len &&
                                        !radix_pos_splits_image(pre_gen_aligned, ctx.image_span_keys))
                                           ? pre_gen_aligned : 0;
                const int second_snap = (prompt_aligned > std::max(last_saved_len, first_snap) &&
                                         !radix_pos_splits_image(prompt_aligned, ctx.image_span_keys))
                                            ? prompt_aligned : 0;
                ctx.pending_radix_pre_len = first_snap;
                ctx.pending_radix_snap_len = second_snap;
                ctx.last_cap_rows = cap_rows;
                if (first_snap > 0 && (ctx.prompt_len - first_snap) < cap_rows) seed_stop = first_snap;
                else if (second_snap > 0 && (ctx.prompt_len - second_snap) < cap_rows) seed_stop = second_snap;
            }
            const bool need_seed_now = ctx.use_spec && ctx.mh_stride > 0 &&
                                       (is_last_chunk || (ctx.use_radix && step_end == seg_end) ||
                                        (prompt_aligned - step_end) < cfg_.sliding_window + block_pad);
            if (need_seed_now) {
                const int diff = is_last_chunk ? (ctx.prompt_len - seed_stop) : 0;
                const int seed_rows = (diff > 0 && diff < cap_rows) ? (cap_rows - diff) : cap_rows;
                run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), mh_base_pos, seed_rows);
                if (is_last_chunk || (ctx.use_radix && step_end == seg_end)) {
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(
                        last_mh_dev_.data(),
                        main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(cap_rows - 1) * ctx.mh_stride,
                        ctx.mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                    ctx.has_last_mh = true;
                }
            }
            prefill_pos = step_end;
        }
        if (seg_end < ctx.prompt_len && ctx.use_radix && prefill_pos > last_saved_len &&
            (prefill_pos % ctx.block_toks == 0)) {
            std::vector<uint16_t> last_mh_snap;
            if (ctx.has_last_mh) {
                last_mh_snap.resize(ctx.mh_stride);
                SPARK_CUDA_CHECK(cudaMemcpyAsync(last_mh_snap.data(), last_mh_dev_.data(),
                                                 ctx.mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
            }
            auto stored = radix_cache_->insert_prefix(
                ctx.radix_tokens.empty() ? prompt_tokens : ctx.radix_tokens,
                capture_kv_snapshot(prefill_pos, last_mh_snap.empty() ? nullptr : &last_mh_snap,
                                    ctx.use_spec, ctx.matched_snap.get()));
            if (stored) ctx.matched_snap = std::move(stored);
            last_saved_len = prefill_pos;
        }
    }
    return true;
}

void DeepSeekV41Model::generate_commit_prompt_radix(const std::vector<int32_t>& prompt_tokens,
                                                    GenerateCtx& ctx) {
    const int pre_len = ctx.pending_radix_pre_len;
    const int snap_len = ctx.pending_radix_snap_len;
    ctx.pending_radix_pre_len = 0;
    ctx.pending_radix_snap_len = 0;
    if (pre_len <= 0 && snap_len <= 0) return;

    int seeded_to = ctx.prompt_len;
    if (ctx.use_spec && ctx.mh_stride > 0) {
        if (pre_len > 0 && (ctx.prompt_len - pre_len) < ctx.last_cap_rows) seeded_to = pre_len;
        else if (snap_len > 0 && (ctx.prompt_len - snap_len) < ctx.last_cap_rows) seeded_to = snap_len;
    }

    auto commit_one = [&](int target_len) {
        if (target_len <= 0 || ctx.cancelled_any || !ctx.use_radix) return;
        const int diff = ctx.prompt_len - target_len;
        const bool can_mtp = (ctx.use_spec && ctx.mh_stride > 0 && diff >= 0 && diff < ctx.last_cap_rows);
        if (can_mtp && target_len > seeded_to) {
            const int adv = target_len - seeded_to;
            const int row_off = ctx.last_cap_rows - (ctx.prompt_len - seeded_to);
            run_dspark_prefill_seed_dev(
                main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(row_off) * ctx.mh_stride,
                seeded_to, adv);
            seeded_to = target_len;
        }
        const bool exact_mtp = (can_mtp && seeded_to == target_len);
        std::vector<uint16_t> mh_snap;
        if (exact_mtp && ctx.has_last_mh) {
            mh_snap.resize(ctx.mh_stride);
            const __nv_bfloat16* src = (diff == 0)
                ? last_mh_dev_.as<__nv_bfloat16>()
                : (main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(ctx.last_cap_rows - 1 - diff) * ctx.mh_stride);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(mh_snap.data(), src,
                                             ctx.mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
        }
        auto stored = radix_cache_->insert_prefix(
            ctx.radix_tokens.empty() ? prompt_tokens : ctx.radix_tokens,
            capture_kv_snapshot(target_len, mh_snap.empty() ? nullptr : &mh_snap,
                                exact_mtp, ctx.matched_snap.get()));
        if (stored) ctx.matched_snap = std::move(stored);
    };

    commit_one(pre_len);
    commit_one(snap_len);

    if (ctx.use_spec && ctx.mh_stride > 0 && seeded_to < ctx.prompt_len && !ctx.cancelled_any) {
        const int rem = ctx.prompt_len - seeded_to;
        if (rem > 0 && rem <= ctx.last_cap_rows) {
            run_dspark_prefill_seed_dev(
                main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(ctx.last_cap_rows - rem) * ctx.mh_stride,
                seeded_to, rem);
        }
    }
}

int32_t DeepSeekV41Model::generate_select_next_token(std::vector<float>& step_logits,
                                                     const std::vector<int32_t>& g_ids,
                                                     const GenerationParams& params,
                                                     const std::function<void(float*, int)>& logit_processor,
                                                     const std::function<bool()>& should_stop,
                                                     bool already_cancelled,
                                                     GenerateCtx& ctx,
                                                     bool& out_cancelled) {
    out_cancelled = already_cancelled || (comm_->world_size() == 1 && should_stop && should_stop());
    if (ctx.use_gpu_greedy && !g_ids.empty()) {
        return out_cancelled ? cfg_.eos_token_id : g_ids[0];
    }
    int32_t tok = cfg_.eos_token_id;
    if (comm_->rank() == 0) {
        if (out_cancelled || (should_stop && should_stop())) {
            out_cancelled = true;
            tok = cfg_.eos_token_id;
        } else if (ctx.use_gpu_topk && static_cast<int>(ctx.topk_pairs.size()) >= ctx.eff_gpu_topk) {
            tok = sample_topk_pairs(ctx.topk_pairs.data(), ctx.eff_gpu_topk, params, ctx.rng);
        } else {
            if (logit_processor) logit_processor(step_logits.data(), cfg_.vocab_size);
            tok = sample_logits(step_logits.data(), cfg_.vocab_size, params, ctx.rng);
        }
    }
    if (comm_->world_size() > 1) {
        struct SyncTokCancel { int32_t tok; int32_t cancelled; };
        SyncTokCancel local_tc{tok, out_cancelled ? 1 : 0};
        std::vector<SyncTokCancel> all_tc(static_cast<size_t>(comm_->world_size()),
                                          SyncTokCancel{cfg_.eos_token_id, 0});
        comm_->all_gather_bytes_host(&local_tc, all_tc.data(), sizeof(SyncTokCancel));
        tok = all_tc[0].tok;
        out_cancelled = (all_tc[0].cancelled != 0);
    }
    return tok;
}

void DeepSeekV41Model::generate_sample_verify_tokens(const std::vector<int32_t>& drafts,
                                                     std::vector<float>& all_l,
                                                     const GenerationParams& params,
                                                     const std::function<void(float*, int)>& logit_processor,
                                                     const std::function<bool()>& should_stop,
                                                     GenerateCtx& ctx,
                                                     std::vector<int32_t>& verify_toks,
                                                     bool& verify_cancelled) {
    verify_toks.assign(drafts.size() + 1, cfg_.eos_token_id);
    if (ctx.is_greedy) {
        for (size_t i = 0; i <= drafts.size(); ++i) verify_toks[i] = ctx.greedy_ids[i];
        return;
    }
    if (comm_->rank() == 0) {
        if (verify_cancelled || (should_stop && should_stop())) {
            verify_cancelled = true;
        } else {
            const int rem_budget = ctx.eff_max_new - static_cast<int>(ctx.output.size());
            const bool use_leviathan = (ctx.use_gpu_topk && !drafts.empty() &&
                                        ctx.draft_dists.size() == drafts.size());
            for (size_t i = 0; i <= drafts.size(); ++i) {
                int32_t sampled = cfg_.eos_token_id;
                bool accepted_i = false;
                if (i < drafts.size() && use_leviathan) {
                    const SparseTokenDist p_dist = build_sparse_dist_from_sorted_pairs(
                        ctx.topk_pairs.data() + i * static_cast<size_t>(ctx.eff_gpu_topk),
                        ctx.eff_gpu_topk, params.temperature, params.top_p, params.top_k);
                    const LeviathanResult lr = leviathan_verify_step(
                        drafts[i], ctx.draft_dists[i], p_dist, ctx.rng, cfg_.eos_token_id);
                    sampled = lr.token;
                    accepted_i = lr.accepted;
                } else if (ctx.use_gpu_topk) {
                    sampled = sample_topk_pairs(
                        ctx.topk_pairs.data() + i * static_cast<size_t>(ctx.eff_gpu_topk),
                        ctx.eff_gpu_topk, params, ctx.rng);
                    accepted_i = (i < drafts.size() && sampled == drafts[i]);
                } else {
                    float* row_logits = all_l.data() + i * static_cast<size_t>(cfg_.vocab_size);
                    if (logit_processor) logit_processor(row_logits, cfg_.vocab_size);
                    sampled = sample_logits(row_logits, cfg_.vocab_size, params, ctx.rng);
                    accepted_i = (i < drafts.size() && sampled == drafts[i]);
                }
                verify_toks[i] = sampled;
                if (i < drafts.size()) {
                    if (!accepted_i || sampled == cfg_.eos_token_id ||
                        static_cast<int>(i + 1) >= rem_budget) {
                        break;
                    }
                }
            }
        }
    }
    if (comm_->world_size() > 1) {
        std::vector<int32_t> all_vt(static_cast<size_t>(comm_->world_size()) * verify_toks.size(), cfg_.eos_token_id);
        comm_->all_gather_bytes_host(verify_toks.data(), all_vt.data(), verify_toks.size() * sizeof(int32_t));
        std::memcpy(verify_toks.data(), all_vt.data(), verify_toks.size() * sizeof(int32_t));
    }
}

void DeepSeekV41Model::generate_verify_and_commit_spec(
    const std::vector<int32_t>& drafts, bool used_copy, const GenerationParams& params,
    const std::function<void(int32_t)>& on_token, const std::function<void(float*, int)>& logit_processor,
    const std::function<bool()>& should_stop, GenerateCtx& ctx, bool& stop_decode_loop) {
    if (used_copy) ctx.total_copy_drafted += static_cast<int>(drafts.size());
    else ctx.total_drafted += static_cast<int>(drafts.size());

    auto comp_ckpts = save_compressor_checkpoints();
    std::vector<int32_t> verify_in;
    verify_in.reserve(1 + drafts.size());
    verify_in.push_back(ctx.next_tok);
    verify_in.insert(verify_in.end(), drafts.begin(), drafts.end());

    ctx.greedy_ids.clear();
    ctx.topk_pairs.clear();
    bool verify_cancelled = (comm_->rank() == 0 && should_stop && should_stop());
    std::vector<float> all_l;
    const auto t_ver0 = (comm_->rank() == 0) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        detail::ArgmaxCancelGuard cancel_guard((ctx.is_greedy || ctx.use_gpu_topk) && verify_cancelled);
        all_l = forward_internal(verify_in, ctx.cur_pos, true, ctx.use_spec,
                                 ctx.is_greedy ? &ctx.greedy_ids : nullptr, nullptr,
                                 ctx.use_gpu_topk ? ctx.eff_gpu_topk : 0,
                                 ctx.use_gpu_topk ? &ctx.topk_pairs : nullptr);
    }
    if (comm_->rank() == 0 && !verify_cancelled) {
        update_dspark_timing_ema(static_cast<int>(verify_in.size()),
                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ver0).count());
    }

    std::vector<int32_t> verify_toks;
    generate_sample_verify_tokens(drafts, all_l, params, logit_processor, should_stop, ctx, verify_toks, verify_cancelled);
    if (verify_cancelled) {
        ctx.cancelled_any = true;
        rollback_compressor_after_verify(comp_ckpts, ctx.cur_pos, 1);
        ctx.next_tok = cfg_.eos_token_id;
        stop_decode_loop = true;
        return;
    }

    int accepted = 0;
    int32_t bonus_tok = cfg_.eos_token_id;
    bool stopped_mid_verify_1rank = false;
    for (size_t i = 0; i < drafts.size(); ++i) {
        const int32_t target_tok = verify_toks[i];
        if (target_tok == drafts[i]) {
            ctx.output.push_back(target_tok);
            if (on_token) on_token(target_tok);
            ++accepted;
            if (comm_->world_size() == 1 && should_stop && should_stop()) {
                stopped_mid_verify_1rank = true;
                ctx.cancelled_any = true;
                break;
            }
            if (target_tok == cfg_.eos_token_id || static_cast<int>(ctx.output.size()) >= ctx.eff_max_new) {
                bonus_tok = target_tok;
                break;
            }
        } else {
            bonus_tok = target_tok;
            break;
        }
    }
    if (used_copy) {
        ctx.total_copy_accepted += accepted;
        if (accepted == 0) ctx.copy_cooldown = 4;
    } else {
        ctx.total_accepted += accepted;
    }
    if (accepted < static_cast<int>(drafts.size())) {
        rollback_compressor_after_verify(comp_ckpts, ctx.cur_pos, 1 + accepted);
    }
    if (stopped_mid_verify_1rank) {
        stop_decode_loop = true;
        return;
    }
    if (!used_copy && params.dspark_adaptive && ctx.eff_conf_thresh >= 0.0f) {
        detail::update_adaptive_dspark_thresh(
            ctx.ema_accept_rate, ctx.eff_conf_thresh, accepted, static_cast<int>(drafts.size()));
    }

    if (accepted == static_cast<int>(drafts.size()) &&
        static_cast<int>(ctx.output.size()) < ctx.eff_max_new &&
        ctx.output.back() != cfg_.eos_token_id) {
        bonus_tok = verify_toks[drafts.size()];
    }
    if (static_cast<int>(ctx.output.size()) < ctx.eff_max_new && ctx.output.back() != cfg_.eos_token_id) {
        ctx.output.push_back(bonus_tok);
        if (on_token) on_token(bonus_tok);
    }
    ctx.next_tok = ctx.output.back();
    const int old_cur_pos = ctx.cur_pos;
    const int advance = 1 + accepted;
    const int end_pos = old_cur_pos + advance;
    const bool will_continue = (static_cast<int>(ctx.output.size()) < ctx.eff_max_new &&
                                end_pos < cfg_.runtime_max_seq_len &&
                                ctx.next_tok != cfg_.eos_token_id);
    seed_dspark_after_decode_step(old_cur_pos, advance, will_continue, ctx);
    ctx.cur_pos = end_pos;
    if (static_cast<int>(token_history_.size()) > ctx.cur_pos) token_history_.resize(ctx.cur_pos);
    if (static_cast<int>(image_mask_history_.size()) > ctx.cur_pos) image_mask_history_.resize(ctx.cur_pos);
}

bool DeepSeekV41Model::generate_try_spec_step(const GenerationParams& params,
                                              const std::function<void(int32_t)>& on_token,
                                              const std::function<void(float*, int)>& logit_processor,
                                              const std::function<bool()>& should_stop,
                                              GenerateCtx& ctx,
                                              bool& stop_decode_loop) {
    const int rem_fit = std::min(cfg_.runtime_max_seq_len - 1 - ctx.cur_pos,
                                 ctx.eff_max_new - static_cast<int>(ctx.output.size()) - 1);
    if ((!ctx.use_spec && !ctx.use_copy_drafter) || rem_fit <= 0) return false;

    std::vector<int32_t> copy_drafts;
    if (ctx.use_copy_drafter && ctx.copy_cooldown == 0) {
        copy_drafts = try_copy_draft_suffix(ctx.cur_pos, ctx.next_tok, std::min(7, rem_fit));
    }
    if (ctx.copy_cooldown > 0) --ctx.copy_cooldown;

    const bool can_neural = (ctx.use_spec && ctx.has_last_mh && std::min(cfg_.dspark_block_size, rem_fit) > 0);
    std::vector<int32_t> drafts;
    bool used_copy = false;
    int32_t step0_alt = -1;

    ctx.draft_dists.clear();
    if (!can_neural) {
        if (ctx.use_copy_drafter && !copy_drafts.empty()) {
            drafts = std::move(copy_drafts);
            used_copy = true;
        } else {
            return false;
        }
    } else if (!ctx.use_tree_dspark && ctx.use_copy_drafter && copy_drafts.size() >= 6) {
        drafts = std::move(copy_drafts);
        used_copy = true;
    } else {
        const int max_draft_fit = std::min(cfg_.dspark_block_size, rem_fit);
        const auto td0 = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<float> step_confs;
        const bool want_stochastic = (!ctx.is_greedy && ctx.use_gpu_topk);
        drafts = run_dspark_draft_dev(ctx.next_tok, last_mh_dev_.as<__nv_bfloat16>(),
                                      ctx.cur_pos - 1, ctx.eff_conf_thresh, &step_confs, true,
                                      ctx.use_tree_dspark ? &step0_alt : nullptr,
                                      want_stochastic ? &params : nullptr,
                                      want_stochastic ? &ctx.draft_rng : nullptr,
                                      want_stochastic ? &ctx.draft_dists : nullptr);
        if (profile_enabled_) {
            prof_.dspark_draft_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - td0).count();
        }
        for (float c : step_confs) {
            ctx.conf_sum += static_cast<double>(c);
            ++ctx.conf_cnt;
        }
        if (static_cast<int>(drafts.size()) > max_draft_fit) {
            drafts.resize(max_draft_fit);
            if (static_cast<int>(ctx.draft_dists.size()) > max_draft_fit) ctx.draft_dists.resize(max_draft_fit);
        }

        if (drafts.empty() && !copy_drafts.empty()) {
            ctx.draft_dists.clear();
            drafts = std::move(copy_drafts);
            used_copy = true;
        } else if (!drafts.empty() && !copy_drafts.empty()) {
            const bool prefix_matches = (copy_drafts.size() > drafts.size()) &&
                                        std::equal(drafts.begin(), drafts.end(), copy_drafts.begin());
            if (prefix_matches) {
                const int graft_cap = std::min({static_cast<int>(copy_drafts.size()), 7, rem_fit});
                const size_t old_sz = drafts.size();
                drafts.insert(drafts.end(), copy_drafts.begin() + old_sz, copy_drafts.begin() + graft_cap);
                if (ctx.draft_dists.size() == old_sz) {
                    for (int g = static_cast<int>(old_sz); g < graft_cap; ++g) {
                        ctx.draft_dists.push_back(SparseTokenDist::point_mass(copy_drafts[static_cast<size_t>(g)]));
                    }
                }
            } else if (ctx.use_tree_dspark && copy_drafts.size() >= 6 &&
                       generate_verify_and_commit_tree_2branch(
                           drafts, copy_drafts, /*branch_b_is_copy=*/true, params, on_token,
                           should_stop, ctx, stop_decode_loop)) {
                return true;
            } else if (ctx.use_copy_drafter && copy_drafts.size() >= 6) {
                ctx.draft_dists.clear();
                drafts = std::move(copy_drafts);
                used_copy = true;
            }
        } else if (!drafts.empty() && ctx.use_tree_dspark && step0_alt >= 0 && step0_alt != drafts[0] &&
                   (comm_->world_size() == 1 || !use_decode_graph_ ||
                    (!step_confs.empty() && step_confs[0] < 0.65f))) {
            std::vector<int32_t> alt_branch{step0_alt};
            if (generate_verify_and_commit_tree_2branch(
                    drafts, alt_branch, /*branch_b_is_copy=*/false, params, on_token,
                    should_stop, ctx, stop_decode_loop)) {
                return true;
            }
        }
    }
    if (drafts.empty()) {
        ++ctx.skipped_steps;
        if (params.dspark_adaptive && ctx.eff_conf_thresh >= 0.0f) {
            ctx.eff_conf_thresh = std::max(0.15f, ctx.eff_conf_thresh - 0.03f);
        }
        return false;
    }
    generate_verify_and_commit_spec(drafts, used_copy, params, on_token, logit_processor,
                                    should_stop, ctx, stop_decode_loop);
    return true;
}

bool DeepSeekV41Model::generate_run_plain_step(const GenerationParams& params,
                                               const std::function<void(int32_t)>& on_token,
                                               const std::function<void(float*, int)>& logit_processor,
                                               const std::function<bool()>& should_stop,
                                               GenerateCtx& ctx) {
    ctx.greedy_ids.clear();
    ctx.topk_pairs.clear();
    const bool step_cancel = (comm_->rank() == 0 && should_stop && should_stop());
    const auto t_pln0 = (comm_->rank() == 0) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        detail::ArgmaxCancelGuard cancel_guard((ctx.use_gpu_greedy || ctx.use_gpu_topk) && step_cancel);
        ctx.logits = forward_internal({ctx.next_tok}, ctx.cur_pos, false, ctx.use_spec,
                                      ctx.use_gpu_greedy ? &ctx.greedy_ids : nullptr, nullptr,
                                      ctx.use_gpu_topk ? ctx.eff_gpu_topk : 0,
                                      ctx.use_gpu_topk ? &ctx.topk_pairs : nullptr);
    }
    if (comm_->rank() == 0 && !step_cancel) {
        update_dspark_timing_ema(1, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pln0).count());
    }
    ++ctx.cur_pos;
    bool tok_cancelled = false;
    ctx.next_tok = generate_select_next_token(ctx.logits, ctx.greedy_ids, params, logit_processor,
                                              should_stop, step_cancel, ctx, tok_cancelled);
    if (tok_cancelled) {
        ctx.cancelled_any = true;
        ctx.next_tok = cfg_.eos_token_id;
        return false;
    }
    ctx.output.push_back(ctx.next_tok);
    if (on_token) on_token(ctx.next_tok);
    const bool will_continue = (static_cast<int>(ctx.output.size()) < ctx.eff_max_new &&
                                ctx.cur_pos < cfg_.runtime_max_seq_len &&
                                ctx.next_tok != cfg_.eos_token_id);
    seed_dspark_after_decode_step(ctx.cur_pos - 1, 1, will_continue, ctx);
    return true;
}

void DeepSeekV41Model::seed_dspark_after_decode_step(int old_cur_pos,
                                                     int advance,
                                                     bool will_continue,
                                                     GenerateCtx& ctx) {
    if (!ctx.use_spec || ctx.mh_stride <= 0 || advance < 1) return;
    const int end_pos = old_cur_pos + advance;
    if (will_continue) {
        run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), old_cur_pos, advance);
        if (ctx.use_radix && (end_pos % ctx.block_toks == 0)) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                last_mh_dev_.data(),
                main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(advance - 1) * ctx.mh_stride,
                ctx.mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        }
        ctx.has_last_mh = true;
    } else if (ctx.use_radix) {
        const int final_aligned = (end_pos / ctx.block_toks) * ctx.block_toks;
        const int seed_n = final_aligned - old_cur_pos;
        if (final_aligned > ctx.prompt_len && seed_n >= 1) {
            run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), old_cur_pos, seed_n);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                last_mh_dev_.data(),
                main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(seed_n - 1) * ctx.mh_stride,
                ctx.mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            ctx.has_last_mh = true;
            ctx.final_radix_has_mtp = true;
        } else if (final_aligned > ctx.prompt_len && seed_n == 0) {
            ctx.final_radix_has_mtp = ctx.has_last_mh;
        } else {
            ctx.final_radix_has_mtp = false;
        }
    }
}

void DeepSeekV41Model::generate_commit_final_radix(const GenerateCtx& ctx) {
    const int final_aligned = (ctx.cur_pos / ctx.block_toks) * ctx.block_toks;
    if (ctx.cancelled_any || !ctx.use_radix || final_aligned <= ctx.prompt_len ||
        static_cast<int>(token_history_.size()) < final_aligned) {
        return;
    }
    const bool save_mtp = (ctx.use_spec && ctx.final_radix_has_mtp);
    std::vector<uint16_t> last_mh_snap;
    if (save_mtp && ctx.has_last_mh) {
        last_mh_snap.resize(ctx.mh_stride);
        SPARK_CUDA_CHECK(cudaMemcpy(last_mh_snap.data(), last_mh_dev_.data(),
                                    ctx.mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }
    if (ctx.radix_tokens.empty()) {
        radix_cache_->insert_prefix(
            token_history_,
            capture_kv_snapshot(final_aligned, last_mh_snap.empty() ? nullptr : &last_mh_snap,
                                save_mtp, ctx.matched_snap.get()));
    } else {
        std::vector<int32_t> final_keys = ctx.radix_tokens;
        if (static_cast<int>(final_keys.size()) < final_aligned) {
            final_keys.insert(final_keys.end(),
                              token_history_.begin() + static_cast<ptrdiff_t>(final_keys.size()),
                              token_history_.begin() + static_cast<ptrdiff_t>(final_aligned));
        }
        radix_cache_->insert_prefix(
            final_keys,
            capture_kv_snapshot(final_aligned, last_mh_snap.empty() ? nullptr : &last_mh_snap,
                                save_mtp, ctx.matched_snap.get()));
    }
}

std::vector<int32_t> DeepSeekV41Model::generate(
    const std::vector<int32_t>& prompt_tokens, const GenerationParams& params, GenerationStats* stats,
    const std::function<void(int32_t)>& on_token, const std::function<void(float*, int)>& logit_processor,
    const std::vector<ImageInput>* images, const std::function<bool()>& should_stop) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("DeepSeekV41Model::generate: prompt_tokens must not be empty");
    }
    if (!std::isfinite(params.temperature) || params.temperature < 0.0f) {
        throw std::invalid_argument("DeepSeekV41Model::generate: temperature must be finite and >= 0");
    }
    const int prompt_len = static_cast<int>(prompt_tokens.size());
    if (prompt_len > cfg_.runtime_max_seq_len) {
        throw std::invalid_argument("DeepSeekV41Model::generate: prompt length (" +
                                    std::to_string(prompt_len) + ") exceeds runtime_max_seq_len (" +
                                    std::to_string(cfg_.runtime_max_seq_len) + ")");
    }
    if (params.max_new_tokens <= 0 || (comm_->world_size() == 1 && should_stop && should_stop())) {
        if (stats) { *stats = GenerationStats{}; stats->prompt_tokens = prompt_len; }
        return {};
    }

    const float req_topp = (std::isfinite(params.expert_topp) && params.expert_topp > 0.0f && params.expert_topp <= 1.0f)
                               ? params.expert_topp
                               : default_expert_topp();
    struct ExpertToppGuard {
        DeepSeekV41Model* self;
        ExpertToppGuard(DeepSeekV41Model* m, float topp) : self(m) { self->set_expert_topp(topp); }
        ~ExpertToppGuard() { if (self) self->set_expert_topp(self->default_expert_topp()); }
    } topp_guard(this, req_topp);

    const auto t0 = std::chrono::steady_clock::now();
    const bool constrained = (logit_processor != nullptr || params.force_rank0_sampling);
    const bool lossless_moe = (expert_topp() >= 1.0f - 1e-6f);

    GenerateCtx ctx;
    ctx.init_for_request(prompt_len, cfg_, params, constrained, lossless_moe, use_radix_cache_,
                         has_dspark_, radix_cache_.get(), images != nullptr && !images->empty());

    generate_match_and_restore_radix(prompt_tokens, images, ctx);
    if (!generate_run_prefill(prompt_tokens, images, should_stop, ctx)) {
        const auto t_abort = std::chrono::steady_clock::now();
        if (stats) {
            *stats = GenerationStats{};
            stats->prompt_tokens = prompt_len;
            stats->cached_prompt_tokens = ctx.matched_len;
            stats->prefill_ms = std::chrono::duration<double, std::milli>(t_abort - t0).count();
        }
        return {};
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (profile_enabled_) {
        if (RuntimeConfig::global().profile_prefill && comm_->rank() == 0) {
            const std::string lbl = "prefill-" + std::to_string(prompt_len);
            print_profile(lbl.c_str());
        }
        prof_.reset();
    }

    if (comm_->world_size() == 1 && should_stop && should_stop()) ctx.prefill_cancelled = true;
    bool first_cancelled = false;
    ctx.next_tok = generate_select_next_token(ctx.logits, ctx.greedy_ids, params, logit_processor,
                                              should_stop, ctx.prefill_cancelled, ctx, first_cancelled);
    if (!first_cancelled) {
        ctx.output.push_back(ctx.next_tok);
        if (on_token) on_token(ctx.next_tok);
    } else {
        ctx.cancelled_any = true;
        ctx.next_tok = cfg_.eos_token_id;
    }
    generate_commit_prompt_radix(prompt_tokens, ctx);
    const auto t_dec0 = std::chrono::steady_clock::now();
    ctx.cur_pos = prompt_len;

    while (static_cast<int>(ctx.output.size()) < ctx.eff_max_new &&
           ctx.cur_pos < cfg_.runtime_max_seq_len &&
           ctx.next_tok != cfg_.eos_token_id) {
        if (comm_->world_size() == 1 && should_stop && should_stop()) {
            ctx.cancelled_any = true;
            break;
        }
        bool stop_decode_loop = false;
        if (generate_try_spec_step(params, on_token, logit_processor, should_stop, ctx, stop_decode_loop)) {
            if (stop_decode_loop) break;
            continue;
        }
        if (!generate_run_plain_step(params, on_token, logit_processor, should_stop, ctx)) break;
    }

    if (comm_->world_size() > 1) {
        int32_t local_commit = ctx.cancelled_any ? -1 : ctx.cur_pos;
        std::vector<int32_t> all_commits(static_cast<size_t>(comm_->world_size()), -1);
        comm_->all_gather_bytes_host(&local_commit, all_commits.data(), sizeof(int32_t));
        for (int32_t c : all_commits) {
            if (c != ctx.cur_pos || c < 0) ctx.cancelled_any = true;
        }
    }
    generate_commit_final_radix(ctx);
    if (!ctx.cancelled_any && (ctx.use_copy_drafter || ctx.use_tree_dspark)) {
        ingest_suffix_corpus(token_history_, ctx.cur_pos);
    }
    const auto t2 = std::chrono::steady_clock::now();
    if (stats) {
        *stats = GenerationStats{
            prompt_len, ctx.matched_len, static_cast<int>(ctx.output.size()),
            std::chrono::duration<double, std::milli>(t1 - t0).count(),
            std::chrono::duration<double, std::milli>(t2 - t_dec0).count(),
            ctx.total_drafted, ctx.total_accepted, ctx.skipped_steps,
            ctx.total_copy_drafted, ctx.total_copy_accepted,
            (ctx.conf_cnt > 0) ? static_cast<float>(ctx.conf_sum / ctx.conf_cnt) : 0.0f};
    }
    return ctx.output;
}

}  // namespace spark
