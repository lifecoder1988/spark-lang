#include "model_internal.hpp"
#include "spark/runtime_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace spark {

struct DeepSeekV41Model::GenerateCtx {
    int prompt_len = 0;
    int eff_max_new = 0;
    int prefix_hint_len = 0;
    uint64_t rng = 42ULL;
    bool has_images = false;
    bool use_spec = false;
    bool is_greedy = false;
    bool use_gpu_greedy = false;
    bool use_gpu_topk = false;
    int eff_gpu_topk = 0;
    bool use_radix = false;
    bool use_copy_drafter = false;
    int block_toks = 4;
    size_t mh_stride = 0;
    bool has_last_mh = false;
    int matched_len = 0;
    bool prefill_cancelled = false;
    bool cancelled_any = false;
    int cur_pos = 0;
    int32_t next_tok = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int skipped_steps = 0;
    int total_copy_drafted = 0;
    int total_copy_accepted = 0;
    int copy_cooldown = 0;
    double conf_sum = 0.0;
    int conf_cnt = 0;
    float ema_accept_rate = 0.65f;
    float eff_conf_thresh = 0.60f;
    std::vector<float> logits;
    std::vector<int32_t> greedy_ids;
    std::vector<kernels::TopKPair> topk_pairs;
    std::vector<int32_t> output;

    void init_for_request(int plen, const ModelConfig& cfg, const GenerationParams& params,
                          bool constrained, bool lossless_moe, bool model_use_radix,
                          bool has_dspark, const RadixPrefixCache* radix_cache, bool has_imgs) {
        prompt_len = plen;
        eff_max_new = std::min(params.max_new_tokens, std::max(1, cfg.runtime_max_seq_len - plen + 1));
        prefix_hint_len = params.prefix_hint_len;
        rng = params.seed ? params.seed : 42ULL;
        has_images = has_imgs;
        use_spec = (!constrained && params.enable_dspark && has_dspark);
        is_greedy = (params.temperature <= 0.0f);
        use_gpu_greedy = (is_greedy && !constrained);
        use_gpu_topk = (!is_greedy && !constrained && params.top_k >= 1 && params.top_k <= kMaxGpuSampleTopK);
        eff_gpu_topk = use_gpu_topk ? std::min(cfg.vocab_size, params.top_k) : 0;
        use_radix = (!has_images && lossless_moe && model_use_radix && params.enable_radix_cache && radix_cache != nullptr);
        use_copy_drafter = (is_greedy && !constrained && (params.enable_copy_drafter || RuntimeConfig::global().copy_drafter));
        block_toks = radix_cache ? radix_cache->block_tokens() : 4;
        mh_stride = static_cast<size_t>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
        eff_conf_thresh = detail::init_adaptive_dspark_thresh(params.dspark_conf_threshold, params.temperature);
    }
};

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
    if (avail_k <= 0 || row_pairs == nullptr || row_pairs[0].idx < 0) return cfg_.eos_token_id;
    if (params.temperature <= 0.0f || (std::isinf(row_pairs[0].val) && row_pairs[0].val > 0.0f)) {
        return row_pairs[0].idx;
    }
    const int req_k = std::min(avail_k, std::max(1, params.top_k));
    int k = 0;
    while (k < req_k && row_pairs[k].idx >= 0) ++k;
    if (k <= 0) return cfg_.eos_token_id;

    const float max_l = row_pairs[0].val;
    float probs[kMaxGpuSampleTopK];
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((row_pairs[i].val - max_l) / params.temperature);
        sum += probs[i];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) return row_pairs[0].idx;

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
        if (u <= acc) return row_pairs[i].idx;
    }
    return row_pairs[0].idx;
}

void DeepSeekV41Model::generate_match_and_restore_radix(const std::vector<int32_t>& prompt_tokens,
                                                        GenerateCtx& ctx) {
    std::shared_ptr<const RadixKVSnapshot> matched_snap;
    if (ctx.use_radix && ctx.prompt_len > ctx.block_toks) {
        auto [mlen, snap] = radix_cache_->match_prefix(prompt_tokens, ctx.use_spec, cfg_.sliding_window);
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
        restore_kv_snapshot(*matched_snap, prompt_tokens);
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
        if (hint_end > ctx.matched_len && hint_end < ctx.prompt_len) seg_ends.push_back(hint_end);
    }
    const int prompt_aligned = (ctx.prompt_len / ctx.block_toks) * ctx.block_toks;
    if (ctx.use_radix && prompt_aligned > ctx.matched_len && prompt_aligned < ctx.prompt_len) {
        if (seg_ends.empty() || seg_ends.back() != prompt_aligned) seg_ends.push_back(prompt_aligned);
    }
    seg_ends.push_back(ctx.prompt_len);

    int prefill_pos = ctx.matched_len;
    const int max_prefill_chunk = std::min(max_prefill_chunk_, cfg_.runtime_max_seq_len);
    const uint64_t max_idx_sc_bytes = (scratch_.capacity() >= 1200ULL * 1024 * 1024)
                                          ? (256ULL * 1024 * 1024)
                                          : (128ULL * 1024 * 1024);

    for (int seg_end : seg_ends) {
        if (seg_end <= prefill_pos) continue;
        while (prefill_pos < seg_end) {
            if (comm_->world_size() == 1 && should_stop && should_stop()) return false;
            int cur_chunk = max_prefill_chunk;
            while (cur_chunk > 256) {
                const int est_comp = prefill_pos + cur_chunk;
                if (static_cast<uint64_t>(cur_chunk) * static_cast<uint64_t>(est_comp) * 4ULL <= max_idx_sc_bytes) break;
                cur_chunk /= 2;
            }
            const int step_end = std::min(seg_end, prefill_pos + cur_chunk);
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
                ctx.logits = forward_internal(chunk, prefill_pos, false, ctx.use_spec,
                                              (ctx.use_gpu_greedy && is_last_chunk) ? &ctx.greedy_ids : nullptr,
                                              ctx.has_images ? images : nullptr,
                                              (ctx.use_gpu_topk && is_last_chunk) ? ctx.eff_gpu_topk : 0,
                                              (ctx.use_gpu_topk && is_last_chunk) ? &ctx.topk_pairs : nullptr);
            }
            if (ctx.use_spec && ctx.mh_stride > 0) {
                run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), prefill_pos, c_len);
                if (is_last_chunk || (ctx.use_radix && step_end == seg_end)) {
                    SPARK_CUDA_CHECK(cudaMemcpyAsync(
                        last_mh_dev_.data(),
                        main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(c_len - 1) * ctx.mh_stride,
                        ctx.mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
                    ctx.has_last_mh = true;
                }
            }
            prefill_pos = step_end;
        }
        if (ctx.use_radix && prefill_pos > ctx.matched_len && (prefill_pos % ctx.block_toks == 0)) {
            std::vector<uint16_t> last_mh_snap;
            if (ctx.has_last_mh) {
                last_mh_snap.resize(ctx.mh_stride);
                SPARK_CUDA_CHECK(cudaMemcpy(last_mh_snap.data(), last_mh_dev_.data(),
                                            ctx.mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            radix_cache_->insert_prefix(
                prompt_tokens,
                capture_kv_snapshot(prefill_pos, last_mh_snap.empty() ? nullptr : &last_mh_snap, ctx.use_spec));
        }
    }
    return true;
}

int32_t DeepSeekV41Model::generate_select_next_token(std::vector<float>& step_logits,
                                                     const std::vector<int32_t>& g_ids,
                                                     const GenerationParams& params,
                                                     const std::function<void(float*, int)>& logit_processor,
                                                     const std::function<bool()>& should_stop,
                                                     bool already_cancelled,
                                                     GenerateCtx& ctx,
                                                     bool& out_cancelled) {
    out_cancelled = already_cancelled;
    if (ctx.use_gpu_greedy && !g_ids.empty()) return g_ids[0];
    int32_t tok = cfg_.eos_token_id;
    if (comm_->rank() == 0) {
        if (already_cancelled || (should_stop && should_stop())) {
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
        std::vector<int32_t> all_toks(static_cast<size_t>(comm_->world_size()), cfg_.eos_token_id);
        comm_->all_gather_bytes_host(&tok, all_toks.data(), sizeof(int32_t));
        tok = all_toks[0];
    }
    return tok;
}

std::vector<int32_t> DeepSeekV41Model::try_copy_draft_suffix_hist(const std::vector<int32_t>& hist,
                                                                  int cur_pos,
                                                                  int32_t next_tok,
                                                                  int max_draft_fit) const {
    std::vector<int32_t> drafts;
    if (cur_pos < 6 || static_cast<int>(hist.size()) < cur_pos) return drafts;
    const int cap_k = std::min(7, max_draft_fit);
    if (cap_k < 2) return drafts;

    const int32_t s1 = hist[cur_pos - 1];
    const int32_t s2 = hist[cur_pos - 2];
    const int32_t s3 = hist[cur_pos - 3];
    const int32_t s4 = hist[cur_pos - 4];
    const int32_t s5 = hist[cur_pos - 5];
    const int min_j = std::max(5, cur_pos - 4096);
    int best_j = -1;
    int best_len = 0;
    for (int j = cur_pos - 3; j >= min_j; --j) {
        if (hist[j] == next_tok && hist[j - 1] == s1 &&
            hist[j - 2] == s2 && hist[j - 3] == s3 &&
            hist[j - 4] == s4 && hist[j - 5] == s5) {
            int mlen = 6;
            while (mlen < 12 && j - mlen >= 0 && cur_pos - mlen >= 0 &&
                   hist[j - mlen] == hist[cur_pos - mlen]) {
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
        const int max_k = std::min(cap_k, (best_len >= 8) ? 7 : 5);
        for (int t = 1; t <= max_k && best_j + t < cur_pos; ++t) {
            const int32_t cand = hist[best_j + t];
            if (cand == cfg_.eos_token_id) break;
            drafts.push_back(cand);
        }
        if (drafts.size() < 2) drafts.clear();
    }
    return drafts;
}

std::vector<int32_t> DeepSeekV41Model::try_copy_draft_suffix(int cur_pos,
                                                             int32_t next_tok,
                                                             int max_draft_fit) const {
    return try_copy_draft_suffix_hist(token_history_, cur_pos, next_tok, max_draft_fit);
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
            for (size_t i = 0; i <= drafts.size(); ++i) {
                int32_t sampled = cfg_.eos_token_id;
                if (ctx.use_gpu_topk) {
                    sampled = sample_topk_pairs(
                        ctx.topk_pairs.data() + i * static_cast<size_t>(ctx.eff_gpu_topk),
                        ctx.eff_gpu_topk, params, ctx.rng);
                } else {
                    float* row_logits = all_l.data() + i * static_cast<size_t>(cfg_.vocab_size);
                    if (logit_processor) logit_processor(row_logits, cfg_.vocab_size);
                    sampled = sample_logits(row_logits, cfg_.vocab_size, params, ctx.rng);
                }
                verify_toks[i] = sampled;
                if (i < drafts.size()) {
                    if (sampled != drafts[i] || sampled == cfg_.eos_token_id ||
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
    {
        detail::ArgmaxCancelGuard cancel_guard((ctx.is_greedy || ctx.use_gpu_topk) && verify_cancelled);
        all_l = forward_internal(verify_in, ctx.cur_pos, true, ctx.use_spec,
                                 ctx.is_greedy ? &ctx.greedy_ids : nullptr, nullptr,
                                 ctx.use_gpu_topk ? ctx.eff_gpu_topk : 0,
                                 ctx.use_gpu_topk ? &ctx.topk_pairs : nullptr);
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
        if (accepted == 0) ctx.copy_cooldown = 2;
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
    const bool will_continue = (static_cast<int>(ctx.output.size()) < ctx.eff_max_new &&
                                ctx.cur_pos + advance < cfg_.runtime_max_seq_len &&
                                ctx.next_tok != cfg_.eos_token_id);
    if (ctx.use_spec && advance >= 1 && (will_continue || ctx.use_radix)) {
        run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), old_cur_pos, advance);
    }
    if (ctx.use_spec && ctx.mh_stride > 0) {
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            last_mh_dev_.data(),
            main_hidden_dev_.as<__nv_bfloat16>() + static_cast<size_t>(advance - 1) * ctx.mh_stride,
            ctx.mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        ctx.has_last_mh = true;
    }
    ctx.cur_pos += advance;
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

    std::vector<int32_t> drafts;
    bool used_copy = false;
    if (ctx.use_copy_drafter && ctx.copy_cooldown == 0) {
        drafts = try_copy_draft_suffix(ctx.cur_pos, ctx.next_tok, std::min(7, rem_fit));
        used_copy = !drafts.empty();
    }
    if (ctx.copy_cooldown > 0) --ctx.copy_cooldown;

    if (!used_copy) {
        const int max_draft_fit = std::min(cfg_.dspark_block_size, rem_fit);
        if (!ctx.use_spec || !ctx.has_last_mh || max_draft_fit <= 0) return false;
        const auto td0 = profile_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::vector<float> step_confs;
        drafts = run_dspark_draft_dev(ctx.next_tok, last_mh_dev_.as<__nv_bfloat16>(),
                                      ctx.cur_pos - 1, ctx.eff_conf_thresh, &step_confs, true);
        if (profile_enabled_) {
            prof_.dspark_draft_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - td0).count();
        }
        for (float c : step_confs) {
            ctx.conf_sum += static_cast<double>(c);
            ++ctx.conf_cnt;
        }
        if (static_cast<int>(drafts.size()) > max_draft_fit) drafts.resize(max_draft_fit);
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
    {
        detail::ArgmaxCancelGuard cancel_guard((ctx.use_gpu_greedy || ctx.use_gpu_topk) && step_cancel);
        ctx.logits = forward_internal({ctx.next_tok}, ctx.cur_pos, false, ctx.use_spec,
                                      ctx.use_gpu_greedy ? &ctx.greedy_ids : nullptr, nullptr,
                                      ctx.use_gpu_topk ? ctx.eff_gpu_topk : 0,
                                      ctx.use_gpu_topk ? &ctx.topk_pairs : nullptr);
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
    if (ctx.use_spec && ctx.mh_stride > 0) {
        run_dspark_prefill_seed_dev(main_hidden_dev_.as<__nv_bfloat16>(), ctx.cur_pos - 1, 1);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(
            last_mh_dev_.data(), main_hidden_dev_.data(),
            ctx.mh_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
        ctx.has_last_mh = true;
    }
    return true;
}

void DeepSeekV41Model::generate_commit_final_radix(const GenerateCtx& ctx) {
    if (ctx.cancelled_any || !ctx.use_radix || ctx.cur_pos <= ctx.prompt_len ||
        (ctx.cur_pos % ctx.block_toks != 0) || static_cast<int>(token_history_.size()) < ctx.cur_pos) {
        return;
    }
    std::vector<uint16_t> last_mh_snap;
    if (ctx.has_last_mh) {
        last_mh_snap.resize(ctx.mh_stride);
        SPARK_CUDA_CHECK(cudaMemcpy(last_mh_snap.data(), last_mh_dev_.data(),
                                    ctx.mh_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }
    radix_cache_->insert_prefix(
        token_history_,
        capture_kv_snapshot(ctx.cur_pos, last_mh_snap.empty() ? nullptr : &last_mh_snap, ctx.use_spec));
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

    generate_match_and_restore_radix(prompt_tokens, ctx);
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

    generate_commit_final_radix(ctx);
    const auto t2 = std::chrono::steady_clock::now();
    if (stats) {
        *stats = GenerationStats{
            prompt_len, ctx.matched_len, static_cast<int>(ctx.output.size()),
            std::chrono::duration<double, std::milli>(t1 - t0).count(),
            std::chrono::duration<double, std::milli>(t2 - t1).count(),
            ctx.total_drafted, ctx.total_accepted, ctx.skipped_steps,
            ctx.total_copy_drafted, ctx.total_copy_accepted,
            (ctx.conf_cnt > 0) ? static_cast<float>(ctx.conf_sum / ctx.conf_cnt) : 0.0f};
    }
    return ctx.output;
}

}  // namespace spark
