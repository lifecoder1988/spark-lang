#include "spark/suffix_cache.hpp"

#include <algorithm>

namespace spark {

namespace {

constexpr int kMaxHistoryScanTokens = 65536;
constexpr int kMaxCandidateEvaluations = 96;
constexpr size_t kHistIndexBuckets = 16384;

inline uint32_t hash_trigram_u32(int32_t t0, int32_t t1, int32_t t2) noexcept {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(t0)) * 0x9E3779B185EBCA87ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(t1)) * 0xC2B2AE3D27D4EB4FULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(t2)) * 0x165667B19E3779F9ULL;
    h ^= (h >> 31);
    return static_cast<uint32_t>(h) & static_cast<uint32_t>(kHistIndexBuckets - 1);
}

inline uint64_t sample_hist_fingerprint(const int32_t* hist, int len) noexcept {
    uint64_t fp = static_cast<uint64_t>(len) * 0x9E3779B185EBCA87ULL;
    if (len <= 0) return fp;
    for (int k = 0; k < 8; ++k) {
        const int idx = (len > 1) ? ((len - 1) * k) / 7 : 0;
        fp ^= static_cast<uint64_t>(static_cast<uint32_t>(hist[idx])) + 0x9E3779B97F4A7C15ULL + (fp << 6) + (fp >> 2);
    }
    return fp;
}

// Thread-local O(1) incremental trigram index for active request history (replaces O(64K) reverse linear scan).
struct ThreadLocalHistoryIndex {
    std::vector<int32_t> head;
    std::vector<int32_t> prev;
    const int32_t* ptr = nullptr;
    int indexed_upto = 0;  // exclusive upper bound of indexed positions j in [2, indexed_upto)
    uint64_t fp_at_indexed = 0;

    void sync_to(const int32_t* hist, int cur_pos) {
        const int target_upto = std::max(2, cur_pos - 1);  // valid j <= cur_pos - 2
        if (head.empty()) head.assign(kHistIndexBuckets, -1);
        const bool can_inc = (hist == ptr && indexed_upto >= 2 && target_upto >= indexed_upto &&
                              sample_hist_fingerprint(hist, indexed_upto) == fp_at_indexed);
        if (!can_inc) {
            std::fill(head.begin(), head.end(), -1);
            const int start_j = std::max(2, target_upto - kMaxHistoryScanTokens);
            if (static_cast<int>(prev.size()) < target_upto) prev.resize(static_cast<size_t>(target_upto) + 256u);
            for (int j = start_j; j < target_upto; ++j) {
                const uint32_t b = hash_trigram_u32(hist[j - 2], hist[j - 1], hist[j]);
                prev[static_cast<size_t>(j)] = head[b];
                head[b] = j;
            }
        } else if (target_upto > indexed_upto) {
            if (static_cast<int>(prev.size()) < target_upto) prev.resize(static_cast<size_t>(target_upto) + 256u);
            for (int j = indexed_upto; j < target_upto; ++j) {
                const uint32_t b = hash_trigram_u32(hist[j - 2], hist[j - 1], hist[j]);
                prev[static_cast<size_t>(j)] = head[b];
                head[b] = j;
            }
        }
        ptr = hist;
        indexed_upto = target_upto;
        fp_at_indexed = sample_hist_fingerprint(hist, target_upto);
    }
};

inline int64_t score_candidate(int mlen, int cont_hits, int ctx_hits, int recency_bonus) noexcept {
    const int conf_permille = (ctx_hits > 0) ? ((cont_hits * 1000) / ctx_hits) : 0;
    return static_cast<int64_t>(mlen) * 2048LL +
           static_cast<int64_t>(conf_permille) * 4LL +
           static_cast<int64_t>(std::min(cont_hits, 16)) * 128LL +
           static_cast<int64_t>(recency_bonus);
}

}  // namespace

SuffixCorpusCache::SuffixCorpusCache(size_t capacity_tokens)
    : cap_(std::max<size_t>(256, capacity_tokens)),
      ring_(cap_, kBoundarySentinel),
      table_(kNumBuckets) {}

void SuffixCorpusCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    std::fill(ring_.begin(), ring_.end(), kBoundarySentinel);
    for (auto& b : table_) b = Bucket{};
    write_cursor_ = 0;
    queries_ = 0;
    history_hits_ = 0;
    corpus_hits_ = 0;
}

uint32_t SuffixCorpusCache::hash_trigram(int32_t t0, int32_t t1, int32_t t2) noexcept {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(t0)) * 0x9E3779B185EBCA87ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(t1)) * 0xC2B2AE3D27D4EB4FULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(t2)) * 0x165667B19E3779F9ULL;
    h ^= (h >> 31);
    return static_cast<uint32_t>(h) & static_cast<uint32_t>(kNumBuckets - 1);
}

int32_t SuffixCorpusCache::ring_at_locked(int64_t logical_pos) const noexcept {
    const int64_t min_valid = std::max<int64_t>(0, write_cursor_ - static_cast<int64_t>(cap_));
    if (logical_pos < min_valid || logical_pos >= write_cursor_) return kBoundarySentinel;
    return ring_[static_cast<size_t>(logical_pos % static_cast<int64_t>(cap_))];
}

void SuffixCorpusCache::ingest_sequence(const int32_t* tokens, size_t count) {
    if (!tokens || count < static_cast<size_t>(kMinOrder + 1)) return;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t max_keep = (cap_ > 2) ? (cap_ - 1) : 0;
    const size_t start = (count > max_keep) ? (count - max_keep) : 0;
    const size_t n = count - start;
    if (n < static_cast<size_t>(kMinOrder + 1)) return;

    ring_[static_cast<size_t>(write_cursor_ % static_cast<int64_t>(cap_))] = kBoundarySentinel;
    ++write_cursor_;

    const int64_t base_pos = write_cursor_;
    for (size_t i = 0; i < n; ++i) {
        const int32_t tok = (tokens[start + i] == kBoundarySentinel) ? 0 : tokens[start + i];
        const int64_t lpos = base_pos + static_cast<int64_t>(i);
        ring_[static_cast<size_t>(lpos % static_cast<int64_t>(cap_))] = tok;
        if (i >= 2 && i + 1 < n) {
            const int32_t t0 = tokens[start + i - 2];
            const int32_t t1 = tokens[start + i - 1];
            if (t0 != kBoundarySentinel && t1 != kBoundarySentinel) {
                Bucket& b = table_[hash_trigram(t0, t1, tok)];
                const uint8_t w = b.next_way;
                b.pos[w] = static_cast<int32_t>(lpos % static_cast<int64_t>(cap_));
                b.gen[w] = static_cast<uint32_t>(lpos / static_cast<int64_t>(cap_));
                b.next_way = static_cast<uint8_t>((w + 1) & (kBucketWays - 1));
            }
        }
    }
    write_cursor_ += static_cast<int64_t>(n);
}

int SuffixCorpusCache::compute_adaptive_draft_len(int matched_suffix_len,
                                                  int context_hits,
                                                  float empirical_conf,
                                                  int max_draft) noexcept {
    const int cap = std::min(max_draft, kMaxDraftTokens);
    if (cap <= 0 || matched_suffix_len < kMinOrder) return 0;
    if (matched_suffix_len == 3 && (context_hits < 2 || empirical_conf < 0.75f)) return 0;
    if (matched_suffix_len == 4 && context_hits < 2 && empirical_conf < 0.60f) return 0;

    int target = 3;
    if (matched_suffix_len >= 12) target = 15;
    else if (matched_suffix_len >= 8) target = 11;
    else if (matched_suffix_len >= 6) target = 8;
    else if (matched_suffix_len == 5) target = 6;
    else if (matched_suffix_len == 4) target = 4;

    if (context_hits >= 3 && empirical_conf >= 0.90f) target = std::min(kMaxDraftTokens, target + 2);
    else if (context_hits >= 2 && empirical_conf < 0.55f) target = std::max(2, target / 2);
    return std::min(cap, target);
}

SuffixDraftMatch SuffixCorpusCache::match_history(const int32_t* hist,
                                                  int cur_pos,
                                                  int32_t next_tok,
                                                  int max_draft,
                                                  int32_t eos_token_id) const {
    SuffixDraftMatch out;
    const int cap = std::min(max_draft, kMaxDraftTokens);
    if (!hist || cur_pos < kMinOrder || cap < 2) return out;

    const int32_t p1 = hist[cur_pos - 1];
    const int32_t p2 = hist[cur_pos - 2];
    const int min_j = std::max(2, cur_pos - kMaxHistoryScanTokens);

    struct Hit {
        int j;
        int mlen;
        int32_t first_cont;
    };
    Hit hits[kMaxCandidateEvaluations];
    int n_hits = 0;
    int max_mlen = 0;

    if (cur_pos <= 256) {
        for (int j = cur_pos - 2; j >= min_j && n_hits < kMaxCandidateEvaluations; --j) {
            if (hist[j] != next_tok || hist[j - 1] != p1 || hist[j - 2] != p2) continue;
            if (j + 1 >= cur_pos || hist[j + 1] == eos_token_id) continue;
            int mlen = 3;
            while (mlen < kMaxOrder && (j - mlen) >= 0 && (cur_pos - mlen) >= 0 &&
                   hist[j - mlen] == hist[cur_pos - mlen]) {
                ++mlen;
            }
            hits[n_hits++] = Hit{j, mlen, hist[j + 1]};
            if (mlen > max_mlen) max_mlen = mlen;
        }
    } else {
        static thread_local ThreadLocalHistoryIndex hidx;
        hidx.sync_to(hist, cur_pos);
        const uint32_t b = hash_trigram_u32(p2, p1, next_tok);
        for (int j = hidx.head[b]; j >= min_j && n_hits < kMaxCandidateEvaluations; j = hidx.prev[static_cast<size_t>(j)]) {
            if (j > cur_pos - 2) continue;
            if (hist[j] != next_tok || hist[j - 1] != p1 || hist[j - 2] != p2) continue;
            if (j + 1 >= cur_pos || hist[j + 1] == eos_token_id) continue;
            int mlen = 3;
            while (mlen < kMaxOrder && (j - mlen) >= 0 && (cur_pos - mlen) >= 0 &&
                   hist[j - mlen] == hist[cur_pos - mlen]) {
                ++mlen;
            }
            hits[n_hits++] = Hit{j, mlen, hist[j + 1]};
            if (mlen > max_mlen) max_mlen = mlen;
        }
    }
    if (n_hits == 0) return out;

    const int eval_order = std::max(kMinOrder, std::min(max_mlen, 6));
    int best_idx = -1;
    int64_t best_score = -1;
    int best_ctx_hits = 0;
    int best_cont_hits = 0;

    for (int hi = 0; hi < n_hits; ++hi) {
        const Hit& h = hits[hi];
        const int eff_order = std::min(h.mlen, eval_order);
        int ctx_cnt = 0;
        int cont_cnt = 0;
        for (int hj = 0; hj < n_hits; ++hj) {
            if (hits[hj].mlen >= eff_order) {
                ++ctx_cnt;
                if (hits[hj].first_cont == h.first_cont) ++cont_cnt;
            }
        }
        const int64_t sc = score_candidate(h.mlen, cont_cnt, ctx_cnt, kMaxCandidateEvaluations - hi);
        if (sc > best_score) {
            best_score = sc;
            best_idx = hi;
            best_ctx_hits = std::max(1, ctx_cnt);
            best_cont_hits = std::max(1, cont_cnt);
        }
    }
    if (best_idx < 0) return out;

    const Hit& win = hits[best_idx];
    const float conf = (win.mlen >= 5 && best_ctx_hits == 1)
                           ? 1.0f
                           : (static_cast<float>(best_cont_hits) / static_cast<float>(best_ctx_hits));
    const int allow = compute_adaptive_draft_len(
        win.mlen, (win.mlen >= 5) ? std::max(2, best_ctx_hits) : best_ctx_hits, conf, cap);
    if (allow < 2) return out;

    for (int t = 1; t <= allow && (win.j + t) < cur_pos; ++t) {
        const int32_t cand = hist[win.j + t];
        if (cand == eos_token_id || cand == kBoundarySentinel) break;
        out.tokens.push_back(cand);
    }
    if (out.tokens.size() < 2) {
        out.tokens.clear();
        return out;
    }
    out.matched_suffix_len = win.mlen;
    out.context_hits = best_ctx_hits;
    out.empirical_conf = conf;
    out.from_corpus = false;
    return out;
}

SuffixDraftMatch SuffixCorpusCache::match_corpus(const int32_t* hist,
                                                 int cur_pos,
                                                 int32_t next_tok,
                                                 int max_draft,
                                                 int32_t eos_token_id) const {
    SuffixDraftMatch out;
    const int cap = std::min(max_draft, kMaxDraftTokens);
    if (!hist || cur_pos < 2 || cap < 2) return out;

    const int32_t p1 = hist[cur_pos - 1];
    const int32_t p2 = hist[cur_pos - 2];
    std::lock_guard<std::mutex> lk(mu_);
    if (write_cursor_ < kMinOrder + 1) return out;

    const Bucket& b = table_[hash_trigram(p2, p1, next_tok)];
    int64_t cand_lpos[kBucketWays];
    int cand_mlen[kBucketWays];
    int32_t cand_first[kBucketWays];
    int n_cand = 0;

    for (int w = 0; w < kBucketWays; ++w) {
        if (b.pos[w] < 0) continue;
        const int64_t lpos = static_cast<int64_t>(b.gen[w]) * static_cast<int64_t>(cap_) + b.pos[w];
        if (ring_at_locked(lpos) != next_tok ||
            ring_at_locked(lpos - 1) != p1 ||
            ring_at_locked(lpos - 2) != p2) {
            continue;
        }
        const int32_t fc = ring_at_locked(lpos + 1);
        if (fc == kBoundarySentinel || fc == eos_token_id) continue;
        int mlen = 3;
        while (mlen < kMaxOrder && (cur_pos - mlen) >= 0) {
            const int32_t rv = ring_at_locked(lpos - mlen);
            if (rv == kBoundarySentinel || rv != hist[cur_pos - mlen]) break;
            ++mlen;
        }
        cand_lpos[n_cand] = lpos;
        cand_mlen[n_cand] = mlen;
        cand_first[n_cand] = fc;
        ++n_cand;
    }
    if (n_cand == 0) return out;

    int best_i = -1;
    int64_t best_sc = -1;
    int best_ctx = 1;
    int best_cont = 1;
    for (int i = 0; i < n_cand; ++i) {
        int ctx_c = 0;
        int cont_c = 0;
        for (int j = 0; j < n_cand; ++j) {
            if (cand_mlen[j] >= std::min(cand_mlen[i], 5)) {
                ++ctx_c;
                if (cand_first[j] == cand_first[i]) ++cont_c;
            }
        }
        const int recency = static_cast<int>(cand_lpos[i] == *std::max_element(cand_lpos, cand_lpos + n_cand));
        const int64_t sc = score_candidate(cand_mlen[i], cont_c, ctx_c, recency * 32);
        if (sc > best_sc) {
            best_sc = sc;
            best_i = i;
            best_ctx = std::max(1, ctx_c);
            best_cont = std::max(1, cont_c);
        }
    }
    if (best_i < 0 || (cand_mlen[best_i] < 4 && best_cont < 2)) return out;

    const float conf = (cand_mlen[best_i] >= 5 && best_ctx == 1)
                           ? 0.90f
                           : (static_cast<float>(best_cont) / static_cast<float>(best_ctx));
    const int allow = compute_adaptive_draft_len(
        cand_mlen[best_i], (cand_mlen[best_i] >= 5) ? std::max(2, best_ctx) : best_ctx, conf, cap);
    if (allow < 2) return out;

    for (int t = 1; t <= allow; ++t) {
        const int32_t tok = ring_at_locked(cand_lpos[best_i] + t);
        if (tok == kBoundarySentinel || tok == eos_token_id) break;
        out.tokens.push_back(tok);
    }
    if (out.tokens.size() < 2) {
        out.tokens.clear();
        return out;
    }
    out.matched_suffix_len = cand_mlen[best_i];
    out.context_hits = best_ctx;
    out.empirical_conf = conf;
    out.from_corpus = true;
    return out;
}

SuffixDraftMatch SuffixCorpusCache::query(const std::vector<int32_t>& hist,
                                          int cur_pos,
                                          int32_t next_tok,
                                          int max_draft,
                                          int32_t eos_token_id) const {
    if (cur_pos < 2 || static_cast<int>(hist.size()) < cur_pos || max_draft < 2) return {};
    SuffixDraftMatch h_match = match_history(hist.data(), cur_pos, next_tok, max_draft, eos_token_id);
    SuffixDraftMatch c_match;
    if (h_match.matched_suffix_len < 8) {
        c_match = match_corpus(hist.data(), cur_pos, next_tok, max_draft, eos_token_id);
    }

    std::lock_guard<std::mutex> lk(mu_);
    ++queries_;
    const bool pick_corpus = (!c_match.tokens.empty() &&
                              (h_match.tokens.empty() ||
                               c_match.matched_suffix_len > h_match.matched_suffix_len + 1));
    if (pick_corpus) {
        ++corpus_hits_;
        return c_match;
    }
    if (!h_match.tokens.empty()) {
        ++history_hits_;
        return h_match;
    }
    return {};
}

SuffixCacheStats SuffixCorpusCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    SuffixCacheStats s;
    s.capacity_tokens = cap_;
    s.corpus_tokens = static_cast<size_t>(std::min<int64_t>(write_cursor_, static_cast<int64_t>(cap_)));
    s.queries = queries_;
    s.history_hits = history_hits_;
    s.corpus_hits = corpus_hits_;
    return s;
}

}  // namespace spark
