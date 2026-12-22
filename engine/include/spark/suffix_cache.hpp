#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace spark {

struct SuffixDraftMatch {
    std::vector<int32_t> tokens;
    int matched_suffix_len = 0;
    int context_hits = 0;
    float empirical_conf = 0.0f;
    bool from_corpus = false;
};

struct SuffixCacheStats {
    size_t corpus_tokens = 0;
    size_t capacity_tokens = 0;
    uint64_t queries = 0;
    uint64_t history_hits = 0;
    uint64_t corpus_hits = 0;
};

// Pure-CPU SuffixDecoding engine (Oliaro et al. / NeurIPS 2025 inspired):
//   1. Fast multi-order longest-suffix matcher (orders 3..64) over full request history (up to 64K tokens)
//      with empirical continuation frequency scoring & adaptive draft length scaling (up to 15 tokens).
//   2. Thread-safe bounded cross-request corpus ring + 4-way associative trigram hash table (< 1 MiB RAM)
//      enabling speculative drafting of repeated JSON schemas, code idioms, and multi-turn boilerplate
//      even on their first occurrence within a new request.
class SuffixCorpusCache {
public:
    static constexpr int kMinOrder = 3;
    static constexpr int kMaxOrder = 64;
    static constexpr int kMaxDraftTokens = 15;
    static constexpr int32_t kBoundarySentinel = -2147483647 - 1;  // INT32_MIN

    explicit SuffixCorpusCache(size_t capacity_tokens = 65536);

    void clear();

    // Ingest a prompt or completed sequence into the bounded cross-request corpus ring.
    void ingest_sequence(const int32_t* tokens, size_t count);
    void ingest_sequence(const std::vector<int32_t>& tokens) {
        ingest_sequence(tokens.data(), tokens.size());
    }

    // Compute adaptive draft cap in [0, max_draft] from matched suffix length & empirical agreement.
    static int compute_adaptive_draft_len(int matched_suffix_len,
                                          int context_hits,
                                          float empirical_conf,
                                          int max_draft) noexcept;

    // Match against active request history [hist[0..cur_pos-1], next_tok] without locking corpus mutex.
    SuffixDraftMatch match_history(const int32_t* hist,
                                   int cur_pos,
                                   int32_t next_tok,
                                   int max_draft,
                                   int32_t eos_token_id) const;

    // Match against cross-request corpus ring for context suffix [hist[0..cur_pos-1], next_tok].
    SuffixDraftMatch match_corpus(const int32_t* hist,
                                  int cur_pos,
                                  int32_t next_tok,
                                  int max_draft,
                                  int32_t eos_token_id) const;

    // Unified query combining full-context in-request history + cross-request corpus ring.
    SuffixDraftMatch query(const std::vector<int32_t>& hist,
                           int cur_pos,
                           int32_t next_tok,
                           int max_draft,
                           int32_t eos_token_id) const;

    SuffixCacheStats stats() const;

private:
    static constexpr size_t kNumBuckets = 16384;  // Power of two
    static constexpr int kBucketWays = 4;

    struct Bucket {
        int32_t pos[kBucketWays] = {-1, -1, -1, -1};
        uint32_t gen[kBucketWays] = {0, 0, 0, 0};
        uint8_t next_way = 0;
    };

    static uint32_t hash_trigram(int32_t t0, int32_t t1, int32_t t2) noexcept;
    int32_t ring_at_locked(int64_t logical_pos) const noexcept;

    size_t cap_ = 65536;
    mutable std::mutex mu_;
    std::vector<int32_t> ring_;
    std::vector<Bucket> table_;
    int64_t write_cursor_ = 0;
    mutable uint64_t queries_ = 0;
    mutable uint64_t history_hits_ = 0;
    mutable uint64_t corpus_hits_ = 0;
};

}  // namespace spark
