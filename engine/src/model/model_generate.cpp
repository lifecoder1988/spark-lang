#include "spark/model.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace spark {

namespace detail {
void set_argmax_cancel_state(bool cancel_all, const std::vector<uint8_t>* cancel_rows) noexcept;
void get_argmax_cancel_state(bool& out_all, const std::vector<uint8_t>*& out_rows) noexcept;

struct ArgmaxCancelGuard {
    bool prev_all = false;
    const std::vector<uint8_t>* prev_rows = nullptr;
    explicit ArgmaxCancelGuard(bool all, const std::vector<uint8_t>* rows = nullptr) {
        get_argmax_cancel_state(prev_all, prev_rows);
        set_argmax_cancel_state(all, rows);
    }
    ~ArgmaxCancelGuard() {
        set_argmax_cancel_state(prev_all, prev_rows);
    }
};
}  // namespace detail

int32_t DeepSeekV41Model::sample_logits(const float* logits_ptr,
                                        int V,
                                        const GenerationParams& params,
                                        uint64_t& rng_state) {
    if (params.temperature <= 0.0f) {
        return static_cast<int32_t>(std::max_element(logits_ptr, logits_ptr + V) - logits_ptr);
    }
    int k = std::min(V, std::max(1, params.top_k));
    std::vector<int32_t> idxs(V);
    std::iota(idxs.begin(), idxs.end(), 0);
    std::partial_sort(idxs.begin(), idxs.begin() + k, idxs.end(),
                      [&](int a, int b) { return logits_ptr[a] > logits_ptr[b]; });

    float max_l = logits_ptr[idxs[0]];
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((logits_ptr[idxs[i]] - max_l) / params.temperature);
        sum += probs[i];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) {
        return idxs[0];
    }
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

std::vector<int32_t> DeepSeekV41Model::generate(const std::vector<int32_t>& prompt_tokens,
                                                const GenerationParams& params,
                                                GenerationStats* stats,
                                                const std::function<void(int32_t)>& on_token,
                                                const std::function<void(float*, int)>& logit_processor,
                                                const std::vector<ImageInput>* images,
                                                const std::function<bool()>& should_stop) {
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
        if (stats) {
            *stats = GenerationStats{};
            stats->prompt_tokens = prompt_len;
        }
        return {};
    }
    const int max_total_new = std::max(1, cfg_.runtime_max_seq_len - prompt_len + 1);
    const int eff_max_new = std::min(params.max_new_tokens, max_total_new);

    uint64_t rng = params.seed ? params.seed : 42ULL;
    auto t0 = std::chrono::steady_clock::now();

    // RAII scope guard: apply request expert_topp for this call and ALWAYS restore default_expert_topp()
    // on exit so a lossy request never poisons subsequent lossless calls or RadixPrefixCache!
    const float req_topp = (std::isfinite(params.expert_topp) && params.expert_topp > 0.0f && params.expert_topp <= 1.0f)
                               ? params.expert_topp
                               : default_expert_topp();
    struct ExpertToppGuard {
        DeepSeekV41Model* self;
        ExpertToppGuard(DeepSeekV41Model* m, float topp) : self(m) {
            self->set_expert_topp(topp);
        }
        ~ExpertToppGuard() {
            if (self) self->set_expert_topp(self->default_expert_topp());
        }
    } topp_guard(this, req_topp);

    const bool constrained = (logit_processor != nullptr || params.force_rank0_sampling);
    const bool has_images = (images != nullptr && !images->empty());
    const bool use_spec = (!constrained && params.enable_dspark && has_dspark_);
    const bool is_greedy = (params.temperature <= 0.0f);
    const bool use_gpu_greedy = (is_greedy && !constrained);
    const bool lossless_moe = (expert_topp() >= 1.0f - 1e-6f);
    const bool use_radix = (!has_images && lossless_moe && use_radix_cache_ && params.enable_radix_cache && radix_cache_ != nullptr);
    const int block_toks = radix_cache_ ? radix_cache_->block_tokens() : 4;
    const size_t mh_stride = static_cast<size_t>(cfg_.dspark_target_layer_ids.size()) * cfg_.hidden_size;
    bool has_last_mh = false;

    int matched_len = 0;
    std::shared_ptr<const RadixKVSnapshot> matched_snap;
    if (use_radix && prompt_len > block_toks) {
        auto [mlen, snap] = radix_cache_->match_prefix(prompt_tokens, use_spec, cfg_.sliding_window);
        if (snap != nullptr && mlen > 0) {
            matched_len = mlen;
            matched_snap = std::move(snap);
        }
    }
    if (comm_->world_size() > 1) {
        // Ensure every rank agrees on matched_len (fallback to 0 on any cross-rank cache discrepancy).
        std::vector<int32_t> all_mlen(static_cast<size_t>(comm_->world_size()), 0);
        int32_t local_mlen = matched_len;
        comm_->all_gather_bytes_host(&local_mlen, all_mlen.data(), sizeof(int32_t));
        bool all_same = true;
        for (int r = 1; r < comm_->world_size(); ++r) {
            if (all_mlen[static_cast<size_t>(r)] != all_mlen[0]) all_same = false;
        }
        if (!all_same) {
            matched_len = 0;
            matched_snap.reset();
        }
    }
    if (matched_len > 0 && matched_snap) {
        restore_kv_snapshot(*matched_snap, prompt_tokens);
        if (use_spec && !matched_snap->has_mtp_kv) {
            // Suffix length is guaranteed >= cfg_.sliding_window, so suffix prefill seeds all MTP slots cleanly.
            for (auto& mkv : mtp_window_kv_) mkv.zero(stream_);
        }
        if (use_spec && matched_snap->has_mtp_kv &&
            matched_snap->last_main_hidden_bf16.size() == mh_stride && mh_stride > 0) {
            SPARK_CUDA_CHECK(cudaMemcpyAsync(last_mh_dev_.data(), matched_snap->last_main_hidden_bf16.data(),
                                             mh_stride * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
            has_last_mh = true;
        }
    } else {
        matched_len = 0;
        reset_kv_cache();
    }

    // Build ordered prefill checkpoints (optional shared system-prompt hint + aligned prompt end)
    std::vector<int> seg_ends;
    if (use_radix && params.prefix_hint_len >= block_toks) {
        int hint_end = (params.prefix_hint_len / block_toks) * block_toks;
        if (hint_end > matched_len && hint_end < prompt_len) {
            seg_ends.push_back(hint_end);
        }
    }
    int prompt_aligned = (prompt_len / block_toks) * block_toks;
    if (use_radix && prompt_aligned > matched_len && prompt_aligned < prompt_len) {
        if (seg_ends.empty() || seg_ends.back() != prompt_aligned) {
            seg_ends.push_back(prompt_aligned);
        }
    }
    seg_ends.push_back(prompt_len);

    std::vector<float> logits;
    std::vector<int32_t> greedy_ids;
    int prefill_pos = matched_len;

    const int max_prefill_chunk = std::min(max_prefill_chunk_, cfg_.runtime_max_seq_len);
    bool prefill_cancelled = false;
    bool cancelled_any = false;
    for (int seg_end : seg_ends) {
        if (seg_end <= prefill_pos) continue;
        while (prefill_pos < seg_end) {
            if (comm_->world_size() == 1 && should_stop && should_stop()) {
                auto t_abort = std::chrono::steady_clock::now();
                if (stats) {
                    *stats = GenerationStats{};
                    stats->prompt_tokens = prompt_len;
                    stats->cached_prompt_tokens = matched_len;
                    stats->prefill_ms = std::chrono::duration<double, std::milli>(t_abort - t0).count();
                }
                return {};
            }
            // Keep idx_sc = cur_chunk * comp_len * 4 within ScratchArena budget (256 MiB for 8K arena, else 128 MiB)
            const uint64_t max_idx_sc_bytes = (scratch_.capacity() >= 1200ULL * 1024 * 1024)
                                                  ? (256ULL * 1024 * 1024)
                                                  : (128ULL * 1024 * 1024);
            int cur_chunk = max_prefill_chunk;
            while (cur_chunk > 256) {
                int est_comp = prefill_pos + cur_chunk;
                if (static_cast<uint64_t>(cur_chunk) * static_cast<uint64_t>(est_comp) * 4ULL <= max_idx_sc_bytes) {
                    break;
                }
                cur_chunk /= 2;
            }
            int step_end = std::min(seg_end, prefill_pos + cur_chunk);
            std::vector<int32_t> chunk(prompt_tokens.begin() + prefill_pos, prompt_tokens.begin() + step_end);
            int c_len = static_cast<int>(chunk.size());
            bool is_last_chunk = (step_end == prompt_len);
            if (is_last_chunk && comm_->world_size() > 1 && comm_->rank() == 0 && should_stop && should_stop()) {
                prefill_cancelled = true;
            }
            {
                detail::ArgmaxCancelGuard cancel_guard(use_gpu_greedy && is_last_chunk && prefill_cancelled);
                logits = forward_internal(chunk, prefill_pos, false, use_spec,
                                          (use_gpu_greedy && is_last_chunk) ? &greedy_ids : nullptr,
                                          has_images ? images : nullptr);
            }
            if (use_spec && mh_stride > 0) {
                run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), prefill_pos, c_len);
                if (is_last_chunk || (use_radix && step_end == seg_end)) {
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(
                        last_mh_dev_.data(),
                        main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(c_len - 1) * mh_stride,
                        mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                    has_last_mh = true;
                }
            }
            prefill_pos = step_end;
        }
        if (use_radix && prefill_pos > matched_len && (prefill_pos % block_toks == 0)) {
            std::vector<uint16_t> last_mh_snap;
            if (has_last_mh) {
                last_mh_snap.resize(mh_stride);
                SPARK_CUDA_CHECK(cudaMemcpy(last_mh_snap.data(), last_mh_dev_.data(),
                                            mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            radix_cache_->insert_prefix(
                prompt_tokens,
                capture_kv_snapshot(prefill_pos, last_mh_snap.empty() ? nullptr : &last_mh_snap, use_spec));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    // Reset phase profile after prefill so SPARK_PROFILE=1 measures pure decode/verify (not prefill)!
    if (profile_enabled_) {
        if (RuntimeConfig::global().profile_prefill && comm_->rank() == 0) {
            std::string lbl = "prefill-" + std::to_string(prompt_len);
            print_profile(lbl.c_str());
        }
        prof_.reset();
    }

    auto select_next_token = [&](std::vector<float>& step_logits,
                                 const std::vector<int32_t>& g_ids,
                                 bool already_cancelled,
                                 bool& out_cancelled) -> int32_t {
        out_cancelled = already_cancelled;
        if (use_gpu_greedy && !g_ids.empty()) return g_ids[0];
        int32_t tok = cfg_.eos_token_id;
        if (comm_->rank() == 0) {
            if (already_cancelled || (should_stop && should_stop())) {
                out_cancelled = true;
                tok = cfg_.eos_token_id;
            } else {
                if (logit_processor) {
                    logit_processor(step_logits.data(), cfg_.vocab_size);
                }
                tok = sample_logits(step_logits.data(), cfg_.vocab_size, params, rng);
            }
        }
        if (comm_->world_size() > 1) {
            // Always broadcast rank-0 sampled token so non-greedy / constrained / cancelled ranks stay in lockstep.
            std::vector<int32_t> all_toks(static_cast<size_t>(comm_->world_size()), cfg_.eos_token_id);
            comm_->all_gather_bytes_host(&tok, all_toks.data(), sizeof(int32_t));
            tok = all_toks[0];
        }
        return tok;
    };

    if (comm_->world_size() == 1 && should_stop && should_stop()) {
        prefill_cancelled = true;
    }
    bool first_cancelled = false;
    int32_t next_tok = select_next_token(logits, greedy_ids, prefill_cancelled, first_cancelled);
    std::vector<int32_t> output;
    if (!first_cancelled) {
        output.push_back(next_tok);
        if (on_token) on_token(next_tok);
    } else {
        cancelled_any = true;
        next_tok = cfg_.eos_token_id;
    }

    int cur_pos = prompt_len;
    int total_drafted = 0, total_accepted = 0, skipped_steps = 0;
    int total_copy_drafted = 0, total_copy_accepted = 0;
    int copy_cooldown = 0;
    const bool use_copy_drafter = (is_greedy && (params.enable_copy_drafter || RuntimeConfig::global().copy_drafter));
    double conf_sum = 0.0;
    int conf_cnt = 0;

    // S8 Confidence-Adaptive DSpark controller state (negative threshold activates optimal p_cum stopping)
    float ema_accept_rate = 0.65f;
    float eff_conf_thresh = (params.dspark_conf_threshold < 0.0f)
        ? -1.0f
        : std::clamp(
              params.dspark_conf_threshold + 0.10f * std::min(1.0f, std::max(0.0f, params.temperature)),
              0.15f, 0.96f);

    while (static_cast<int>(output.size()) < eff_max_new &&
           cur_pos < cfg_.runtime_max_seq_len &&
           next_tok != cfg_.eos_token_id) {
        if (comm_->world_size() == 1 && should_stop && should_stop()) {
            cancelled_any = true;
            break;
        }
        const int max_draft_fit = std::min({
            cfg_.dspark_block_size,
            cfg_.runtime_max_seq_len - 1 - cur_pos,
            eff_max_new - static_cast<int>(output.size()) - 1});
        if (use_spec && has_last_mh && max_draft_fit > 0) {
            std::vector<int32_t> drafts;
            bool used_copy = false;
            // 0. Lossless COPY_FIRST Suffix Copy-Drafter (identical on all ranks, skips ~6.7 ms DSpark draft!)
            if (use_copy_drafter && copy_cooldown == 0 && cur_pos >= 6 &&
                static_cast<int>(token_history_.size()) >= cur_pos) {
                const int max_k = std::min(kMaxGraphM - 1, max_draft_fit);
                if (max_k >= 2) {
                    const int32_t s1 = token_history_[cur_pos - 1];
                    const int32_t s2 = token_history_[cur_pos - 2];
                    const int32_t s3 = token_history_[cur_pos - 3];
                    const int32_t s4 = token_history_[cur_pos - 4];
                    const int32_t s5 = token_history_[cur_pos - 5];
                    const int min_j = std::max(5, cur_pos - 4096);
                    int best_j = -1;
                    int best_len = 0;
                    for (int j = cur_pos - 3; j >= min_j; --j) {
                        if (token_history_[j] == next_tok && token_history_[j - 1] == s1 &&
                            token_history_[j - 2] == s2 && token_history_[j - 3] == s3 &&
                            token_history_[j - 4] == s4 && token_history_[j - 5] == s5) {
                            int mlen = 6;
                            while (mlen < 12 && j - mlen >= 0 && cur_pos - mlen >= 0 &&
                                   token_history_[j - mlen] == token_history_[cur_pos - mlen]) {
                                ++mlen;
                            }
                            if (mlen > best_len) {
                                best_len = mlen;
                                best_j = j;
                                if (best_len >= 10) break;
                            }
                        }
                    }
                    if (best_j >= 0) {
                        for (int t = 1; t <= max_k && best_j + t < cur_pos; ++t) {
                            int32_t cand = token_history_[best_j + t];
                            if (cand == cfg_.eos_token_id) break;
                            drafts.push_back(cand);
                        }
                        if (drafts.size() >= 2) {
                            used_copy = true;
                        } else {
                            drafts.clear();
                        }
                    }
                }
            }
            if (copy_cooldown > 0) --copy_cooldown;

            if (!used_copy) {
                // 1. Draft up to dspark_block_size tokens with S8 adaptive confidence gating (100% GPU main_hidden!)
                auto td0 = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                std::vector<float> step_confs;
                drafts = run_dspark_draft_dev(next_tok, last_mh_dev_.as<__nv_bfloat16>(), cur_pos - 1, eff_conf_thresh, &step_confs, true);
                if (profile_enabled_) {
                    prof_.dspark_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                }
                for (float c : step_confs) {
                    conf_sum += static_cast<double>(c);
                    ++conf_cnt;
                }
                if (static_cast<int>(drafts.size()) > max_draft_fit) {
                    drafts.resize(max_draft_fit);
                }
            }
            if (drafts.empty()) {
                ++skipped_steps;
                if (params.dspark_adaptive && eff_conf_thresh >= 0.0f) {
                    // Gently relax threshold after a skip so speculative drafting recovers on easier spans
                    eff_conf_thresh = std::max(0.15f, eff_conf_thresh - 0.03f);
                }
            } else {
                if (used_copy) total_copy_drafted += static_cast<int>(drafts.size());
                else total_drafted += static_cast<int>(drafts.size());
                // 2. Single batched main-model verify pass on [next_tok, draft_0, ..., draft_{k-1}]
                auto comp_ckpts = save_compressor_checkpoints();
                std::vector<int32_t> verify_in;
                verify_in.reserve(1 + drafts.size());
                verify_in.push_back(next_tok);
                verify_in.insert(verify_in.end(), drafts.begin(), drafts.end());

                greedy_ids.clear();
                bool verify_cancelled = (comm_->rank() == 0 && should_stop && should_stop());
                std::vector<float> all_l;
                {
                    detail::ArgmaxCancelGuard cancel_guard(is_greedy && verify_cancelled);
                    all_l = forward_internal(verify_in, cur_pos, true, true, is_greedy ? &greedy_ids : nullptr);
                }

                int accepted = 0;
                int32_t bonus_tok = cfg_.eos_token_id;
                std::vector<int32_t> verify_toks(drafts.size() + 1, cfg_.eos_token_id);
                if (is_greedy) {
                    for (size_t i = 0; i <= drafts.size(); ++i) verify_toks[i] = greedy_ids[i];
                } else {
                    if (comm_->rank() == 0) {
                        if (verify_cancelled || (should_stop && should_stop())) {
                            verify_cancelled = true;
                        } else {
                            const int rem_budget = eff_max_new - static_cast<int>(output.size());
                            for (size_t i = 0; i <= drafts.size(); ++i) {
                                float* row_logits = all_l.data() + i * static_cast<size_t>(cfg_.vocab_size);
                                if (logit_processor) {
                                    logit_processor(row_logits, cfg_.vocab_size);
                                }
                                int32_t sampled = sample_logits(row_logits, cfg_.vocab_size, params, rng);
                                verify_toks[i] = sampled;
                                if (i < drafts.size()) {
                                    // Stop advancing PRNG on first rejected draft / EOS / budget limit
                                    // so fixed seed matches --no-dspark PRNG progression identically!
                                    if (sampled != drafts[i] ||
                                        sampled == cfg_.eos_token_id ||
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

                if (verify_cancelled) {
                    cancelled_any = true;
                    rollback_compressor_after_verify(comp_ckpts, cur_pos, 1);
                    next_tok = cfg_.eos_token_id;
                    break;
                }

                bool stopped_mid_verify_1rank = false;
                for (size_t i = 0; i < drafts.size(); ++i) {
                    int32_t target_tok = verify_toks[i];
                    if (target_tok == drafts[i]) {
                        output.push_back(target_tok);
                        if (on_token) on_token(target_tok);
                        ++accepted;
                        if (comm_->world_size() == 1 && should_stop && should_stop()) {
                            stopped_mid_verify_1rank = true;
                            cancelled_any = true;
                            break;
                        }
                        if (target_tok == cfg_.eos_token_id || static_cast<int>(output.size()) >= eff_max_new) {
                            bonus_tok = target_tok;
                            break;
                        }
                    } else {
                        bonus_tok = target_tok;
                        break;
                    }
                }
                if (used_copy) {
                    total_copy_accepted += accepted;
                    if (accepted == 0) copy_cooldown = 2;
                } else {
                    total_accepted += accepted;
                }
                if (accepted < static_cast<int>(drafts.size())) {
                    // Roll back rejected compressed KV groups so comp_len never drifts ahead!
                    rollback_compressor_after_verify(comp_ckpts, cur_pos, 1 + accepted);
                }
                if (stopped_mid_verify_1rank) {
                    break;
                }
                if (!used_copy && params.dspark_adaptive && eff_conf_thresh >= 0.0f) {
                    float step_acc = static_cast<float>(accepted) / static_cast<float>(drafts.size());
                    ema_accept_rate = 0.70f * ema_accept_rate + 0.30f * step_acc;
                    if (ema_accept_rate > 0.75f) {
                        eff_conf_thresh = std::max(0.15f, eff_conf_thresh - 0.05f);
                    } else if (ema_accept_rate < 0.35f) {
                        eff_conf_thresh = std::min(0.95f, eff_conf_thresh + 0.07f);
                    }
                }

                if (accepted == static_cast<int>(drafts.size()) &&
                    static_cast<int>(output.size()) < eff_max_new &&
                    output.back() != cfg_.eos_token_id) {
                    bonus_tok = verify_toks[drafts.size()];
                }
                if (static_cast<int>(output.size()) < eff_max_new && output.back() != cfg_.eos_token_id) {
                    output.push_back(bonus_tok);
                    if (on_token) on_token(bonus_tok);
                }
                next_tok = output.back();
                int old_cur_pos = cur_pos;
                int advance = 1 + accepted;
                // Seed ALL `advance` accepted tokens [old_cur_pos .. old_cur_pos + advance - 1] in ONE batched call
                // so run_dspark_draft_dev skips duplicate 78 MB main_proj + 3x M=1 wkv reads!
                const bool will_continue = (static_cast<int>(output.size()) < eff_max_new &&
                                            cur_pos + advance < cfg_.runtime_max_seq_len &&
                                            next_tok != cfg_.eos_token_id);
                if (advance >= 1 && (will_continue || use_radix)) {
                    run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), old_cur_pos, advance);
                }
                if (mh_stride > 0) {
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(
                        last_mh_dev_.data(),
                        main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(advance - 1) * mh_stride,
                        mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                    has_last_mh = true;
                }
                cur_pos += advance;
                if (static_cast<int>(token_history_.size()) > cur_pos) {
                    token_history_.resize(cur_pos);
                }
                if (static_cast<int>(image_mask_history_.size()) > cur_pos) {
                    image_mask_history_.resize(cur_pos);
                }
                continue;
            }
        }

        // Standard single-token decode step (uses per-layer CUDA Graph for FFN/MoE!)
        greedy_ids.clear();
        bool step_cancel = (comm_->rank() == 0 && should_stop && should_stop());
        {
            detail::ArgmaxCancelGuard cancel_guard(use_gpu_greedy && step_cancel);
            logits = forward_internal({next_tok}, cur_pos, false, use_spec, use_gpu_greedy ? &greedy_ids : nullptr);
        }
        ++cur_pos;
        bool tok_cancelled = false;
        next_tok = select_next_token(logits, greedy_ids, step_cancel, tok_cancelled);
        if (tok_cancelled) {
            cancelled_any = true;
            next_tok = cfg_.eos_token_id;
            break;
        }
        output.push_back(next_tok);
        if (on_token) on_token(next_tok);
        if (use_spec && mh_stride > 0) {
            run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), cur_pos - 1, 1);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                last_mh_dev_.data(), main_hidden_dev_.data(),
                mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
            has_last_mh = true;
        }
    }

    // Cache completed multi-turn prefix if ending on a clean block boundary (skip if cancelled)
    if (!cancelled_any && use_radix && cur_pos > prompt_len && (cur_pos % block_toks == 0) &&
        static_cast<int>(token_history_.size()) >= cur_pos) {
        std::vector<uint16_t> last_mh_snap;
        if (has_last_mh) {
            last_mh_snap.resize(mh_stride);
            SPARK_CUDA_CHECK(cudaMemcpy(last_mh_snap.data(), last_mh_dev_.data(),
                                        mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }
        radix_cache_->insert_prefix(token_history_, capture_kv_snapshot(cur_pos, last_mh_snap.empty() ? nullptr : &last_mh_snap, use_spec));
    }

    auto t2 = std::chrono::steady_clock::now();

    if (stats) {
        stats->prompt_tokens = prompt_len;
        stats->cached_prompt_tokens = matched_len;
        stats->generated_tokens = static_cast<int>(output.size());
        stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        stats->dspark_drafted = total_drafted;
        stats->dspark_accepted = total_accepted;
        stats->dspark_skipped_steps = skipped_steps;
        stats->copy_drafted = total_copy_drafted;
        stats->copy_accepted = total_copy_accepted;
        stats->dspark_avg_conf = (conf_cnt > 0) ? static_cast<float>(conf_sum / conf_cnt) : 0.0f;
    }
    return output;
}


}  // namespace spark
