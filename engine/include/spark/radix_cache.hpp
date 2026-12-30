#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace spark {

// Immutable ref-counted page of CSA2 compressed KV + index_k rows (shared across Radix tree snapshots!).
struct CompKVBlock {
    static constexpr int kBlockRows = 64;
    int n_rows = 0;
    std::vector<uint8_t> comp_kv_fp4;
    std::vector<uint8_t> comp_kv_scale;
    std::vector<uint8_t> index_k;

    size_t approx_bytes() const noexcept {
        return comp_kv_fp4.size() + comp_kv_scale.size() + index_k.size();
    }
};

// Compact host-side snapshot of DeepSeek-V4.1-Flash-1214 CSA2 KV state at a
// block-aligned prefix boundary (multiple of lcm(compress_ratios), so all
// partial compressor buffers are guaranteed empty -> 100% bit-exact restore!).
struct LayerKVSnapshot {
    // Full sliding-window ring buffer state at prefix boundary (win * head_dim * 2B,
    // or prefix_len * head_dim * 2B when prefix_len < win).
    std::vector<uint8_t> window_kv_bytes;
    int window_rows = 0;

    // Only populated on kv_source layers (4 of 40 layers on 1214 -> ~288 B/group + 80 B index_k!).
    // Prefer block-paged shared `comp_blocks`; flat vectors kept for backwards-compatible callers/tests.
    int comp_len = 0;
    std::vector<std::shared_ptr<const CompKVBlock>> comp_blocks;
    std::vector<uint8_t> comp_kv_fp4;
    std::vector<uint8_t> comp_kv_scale;
    std::vector<uint8_t> index_k;

    size_t non_block_bytes() const noexcept {
        return window_kv_bytes.size() + comp_kv_fp4.size() + comp_kv_scale.size() + index_k.size();
    }

    size_t approx_bytes() const {
        size_t b = non_block_bytes();
        for (const auto& blk : comp_blocks) {
            if (blk) b += blk->approx_bytes();
        }
        return b;
    }
};

struct RadixKVSnapshot {
    int prefix_len = 0;
    int active_kv_source_layer = -1;
    bool has_mtp_kv = false;
    std::vector<LayerKVSnapshot> layers;
    // Optional DSpark MTP sliding-window KV snapshots
    std::vector<std::vector<uint8_t>> mtp_window_kv_bytes;
    // Optional last-token main_hidden BF16 for immediate DSpark seeding on exact match
    std::vector<uint16_t> last_main_hidden_bf16;

    size_t non_block_bytes() const {
        size_t total = last_main_hidden_bf16.size() * sizeof(uint16_t);
        for (const auto& l : layers) total += l.non_block_bytes();
        for (const auto& m : mtp_window_kv_bytes) total += m.size();
        return total;
    }

    size_t approx_bytes() const {
        size_t total = last_main_hidden_bf16.size() * sizeof(uint16_t);
        for (const auto& l : layers) total += l.approx_bytes();
        for (const auto& m : mtp_window_kv_bytes) total += m.size();
        return total;
    }
};

struct RadixCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t cached_tokens_served = 0;
    size_t current_bytes = 0;
    size_t max_bytes = 0;
    size_t num_entries = 0;
};

struct RadixImageSpanKey {
    int start = 0;
    int len = 0;
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;
};

// Deterministic 128-bit content hash over preprocessed image geometry, token types, and BF16 patches.
std::pair<uint64_t, uint64_t> hash_image_payload_128(
    int n_vit_h,
    int n_vit_w,
    int n_llm_h,
    int n_llm_w,
    const int8_t* types,
    size_t n_types,
    const uint16_t* patches_bf16,
    size_t n_patches) noexcept;

// Build Radix Tree lookup/insert keys by tagging each image span [start, start + len) with
// negative (MSB=1) position-salted 31-bit hashes strictly disjoint from non-negative vocab IDs.
std::vector<int32_t> build_multimodal_radix_keys(
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<RadixImageSpanKey>& image_spans);

bool radix_pos_splits_image(int pos, const std::vector<RadixImageSpanKey>& image_spans) noexcept;

// SGLang-inspired RadixAttention Prefix KV Cache for DeepSeek-V4.1 CSA2.
// Organizes block-aligned token sequences into a compressed radix tree with LRU
// eviction under a strict memory budget, enabling 10-50x TTFT speedup on shared
// system prompts and multi-turn chat with zero accuracy loss.
class RadixPrefixCache {
public:
    explicit RadixPrefixCache(int block_tokens = 4, size_t max_bytes = 2ULL * 1024 * 1024 * 1024);

    int block_tokens() const { return block_tokens_; }
    void set_max_bytes(size_t max_bytes);
    void clear();

    // Find the longest block-aligned cached prefix strictly shorter than tokens.size()
    // (leaving at least 1 token to run forward and produce next-token logits).
    // Returns {matched_len, shared_snapshot_ptr} (or {0, nullptr} on miss).
    // Returning shared_ptr keeps the snapshot alive safely even under concurrent eviction.
    std::pair<int, std::shared_ptr<const RadixKVSnapshot>> match_prefix(
        const std::vector<int32_t>& tokens,
        bool require_mtp = false,
        int mtp_sliding_window = 0);

    // Insert (or refresh) a snapshot at `snap.prefix_len` tokens (must be a multiple of block_tokens_).
    // Returns the stored snapshot handle (or nullptr if rejected by alignment/budget) for block-sharing chains.
    std::shared_ptr<const RadixKVSnapshot> insert_prefix(const std::vector<int32_t>& tokens, RadixKVSnapshot snap);

    RadixCacheStats stats() const;

private:
    struct Node {
        std::vector<int32_t> edge_tokens;  // non-empty except for root
        Node* parent = nullptr;
        std::unordered_map<int32_t, std::unique_ptr<Node>> children;
        std::shared_ptr<RadixKVSnapshot> snapshot;
        uint64_t last_access = 0;
        size_t snap_bytes = 0;
    };

    void evict_if_needed(Node* protected_node = nullptr);
    void collect_lru_candidates(Node* node, Node* protected_node, std::vector<Node*>& out);
    void prune_empty_ancestors(Node* node);
    void acquire_snapshot_bytes(const RadixKVSnapshot& snap);
    void release_snapshot_bytes(const RadixKVSnapshot& snap);

    mutable std::mutex mu_;
    int block_tokens_ = 4;
    size_t max_bytes_ = 2ULL * 1024 * 1024 * 1024;
    size_t current_bytes_ = 0;
    size_t num_entries_ = 0;
    uint64_t clock_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t cached_tokens_served_ = 0;
    std::unordered_map<const CompKVBlock*, size_t> block_refs_;
    std::unique_ptr<Node> root_;
};

}  // namespace spark
