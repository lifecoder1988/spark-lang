#include "spark/radix_cache.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace spark {

namespace {

inline uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t rotl64(uint64_t x, unsigned r) noexcept {
    r &= 63u;
    return r ? ((x << r) | (x >> (64u - r))) : x;
}

inline void absorb_u64_pair(uint64_t& h0, uint64_t& h1, uint64_t v) noexcept {
    h0 = (h0 ^ v) * 0x100000001B3ULL;
    h0 = rotl64(h0, 27u) ^ h1;
    h1 = (h1 ^ (v * 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
    h1 = rotl64(h1, 31u) + h0;
}

}  // namespace

std::pair<uint64_t, uint64_t> hash_image_payload_128(
    int n_vit_h,
    int n_vit_w,
    int n_llm_h,
    int n_llm_w,
    const int8_t* types,
    size_t n_types,
    const uint16_t* patches_bf16,
    size_t n_patches) noexcept {
    uint64_t h0 = 0xCBF29CE484222325ULL;
    uint64_t h1 = 0xD1B54A32D192ED03ULL;
    absorb_u64_pair(h0, h1, (static_cast<uint64_t>(static_cast<uint32_t>(n_vit_h)) << 32) |
                                static_cast<uint32_t>(n_vit_w));
    absorb_u64_pair(h0, h1, (static_cast<uint64_t>(static_cast<uint32_t>(n_llm_h)) << 32) |
                                static_cast<uint32_t>(n_llm_w));
    absorb_u64_pair(h0, h1, static_cast<uint64_t>(n_types));
    absorb_u64_pair(h0, h1, static_cast<uint64_t>(n_patches));

    if (types != nullptr && n_types > 0) {
        size_t i = 0;
        for (; i + 8 <= n_types; i += 8) {
            uint64_t word = 0;
            std::memcpy(&word, types + i, sizeof(word));
            absorb_u64_pair(h0, h1, word);
        }
        if (i < n_types) {
            uint64_t tail = 0;
            std::memcpy(&tail, types + i, n_types - i);
            absorb_u64_pair(h0, h1, tail ^ (static_cast<uint64_t>(n_types - i) << 56));
        }
    }
    if (patches_bf16 != nullptr && n_patches > 0) {
        size_t i = 0;
        for (; i + 4 <= n_patches; i += 4) {
            uint64_t word = 0;
            std::memcpy(&word, patches_bf16 + i, sizeof(word));
            absorb_u64_pair(h0, h1, word);
        }
        if (i < n_patches) {
            uint64_t tail = 0;
            std::memcpy(&tail, patches_bf16 + i, (n_patches - i) * sizeof(uint16_t));
            absorb_u64_pair(h0, h1, tail ^ (static_cast<uint64_t>(n_patches - i) << 56));
        }
    }
    return {splitmix64_mix(h0 ^ h1), splitmix64_mix(h1 ^ rotl64(h0, 19u))};
}

std::vector<int32_t> build_multimodal_radix_keys(
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<RadixImageSpanKey>& image_spans) {
    std::vector<int32_t> keys = prompt_tokens;
    const size_t n = keys.size();
    for (const auto& sp : image_spans) {
        if (sp.len <= 0 || sp.start < 0 || static_cast<size_t>(sp.start) >= n) continue;
        const size_t end = std::min(n, static_cast<size_t>(sp.start) + static_cast<size_t>(sp.len));
        for (size_t pos = static_cast<size_t>(sp.start); pos < end; ++pos) {
            const uint64_t k = static_cast<uint64_t>(pos - static_cast<size_t>(sp.start));
            const uint64_t z = splitmix64_mix(
                sp.hash_lo ^ (k * 0x9E3779B97F4A7C15ULL) ^ rotl64(sp.hash_hi, static_cast<unsigned>(k & 63u)));
            const uint32_t tagged = 0x80000000u | static_cast<uint32_t>(z & 0x7FFFFFFFu);
            keys[pos] = static_cast<int32_t>(tagged);
        }
    }
    return keys;
}

bool radix_pos_splits_image(int pos, const std::vector<RadixImageSpanKey>& image_spans) noexcept {
    for (const auto& sp : image_spans) {
        if (sp.len > 0 && sp.start < pos && pos < sp.start + sp.len) return true;
    }
    return false;
}

RadixPrefixCache::RadixPrefixCache(int block_tokens, size_t max_bytes)
    : block_tokens_(std::max(1, block_tokens)),
      max_bytes_(max_bytes),
      root_(std::make_unique<Node>()) {}

void RadixPrefixCache::set_max_bytes(size_t max_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    max_bytes_ = max_bytes;
    evict_if_needed();
}

void RadixPrefixCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    root_ = std::make_unique<Node>();
    block_refs_.clear();
    current_bytes_ = 0;
    num_entries_ = 0;
}

void RadixPrefixCache::acquire_snapshot_bytes(const RadixKVSnapshot& snap) {
    current_bytes_ += snap.non_block_bytes();
    for (const auto& l : snap.layers) {
        for (const auto& blk : l.comp_blocks) {
            if (!blk) continue;
            auto& rc = block_refs_[blk.get()];
            if (rc++ == 0) current_bytes_ += blk->approx_bytes();
        }
    }
}

void RadixPrefixCache::release_snapshot_bytes(const RadixKVSnapshot& snap) {
    const size_t nb = snap.non_block_bytes();
    current_bytes_ = (current_bytes_ >= nb) ? (current_bytes_ - nb) : 0;
    for (const auto& l : snap.layers) {
        for (const auto& blk : l.comp_blocks) {
            if (!blk) continue;
            auto it = block_refs_.find(blk.get());
            if (it != block_refs_.end()) {
                if (it->second <= 1) {
                    const size_t bb = blk->approx_bytes();
                    current_bytes_ = (current_bytes_ >= bb) ? (current_bytes_ - bb) : 0;
                    block_refs_.erase(it);
                } else {
                    --it->second;
                }
            }
        }
    }
}

std::pair<int, std::shared_ptr<const RadixKVSnapshot>> RadixPrefixCache::match_prefix(
    const std::vector<int32_t>& tokens,
    bool require_mtp,
    int mtp_sliding_window) {
    std::lock_guard<std::mutex> lk(mu_);
    if (tokens.size() <= static_cast<size_t>(block_tokens_) || max_bytes_ == 0) {
        ++misses_;
        return {0, nullptr};
    }

    // Must leave at least 1 uncached token to compute next-token logits.
    const size_t max_match = tokens.size() - 1;
    Node* cur = root_.get();
    size_t pos = 0;
    Node* best_node = nullptr;
    int best_len = 0;
    ++clock_;

    while (pos < max_match) {
        auto it = cur->children.find(tokens[pos]);
        if (it == cur->children.end()) break;
        Node* child = it->second.get();
        const auto& edge = child->edge_tokens;
        size_t matched_in_edge = 0;
        while (matched_in_edge < edge.size() &&
               pos + matched_in_edge < max_match &&
               edge[matched_in_edge] == tokens[pos + matched_in_edge]) {
            ++matched_in_edge;
        }
        if (matched_in_edge < edge.size()) {
            break;  // Partial edge match cannot hit the snapshot stored at the end of `child`.
        }
        pos += edge.size();
        cur = child;
        cur->last_access = clock_;
        if (cur->snapshot &&
            cur->snapshot->prefix_len == static_cast<int>(pos) &&
            (!require_mtp || cur->snapshot->has_mtp_kv ||
             (mtp_sliding_window > 0 &&
              static_cast<int>(tokens.size()) - static_cast<int>(pos) >= mtp_sliding_window))) {
            best_node = cur;
            best_len = static_cast<int>(pos);
        }
    }

    if (best_node && best_len > 0) {
        best_node->last_access = clock_;
        ++hits_;
        cached_tokens_served_ += static_cast<uint64_t>(best_len);
        return {best_len, best_node->snapshot};
    }
    ++misses_;
    return {0, nullptr};
}

std::shared_ptr<const RadixKVSnapshot> RadixPrefixCache::insert_prefix(const std::vector<int32_t>& tokens, RadixKVSnapshot snap) {
    std::lock_guard<std::mutex> lk(mu_);
    const int plen = snap.prefix_len;
    if (plen <= 0 || plen % block_tokens_ != 0 || static_cast<size_t>(plen) > tokens.size()) {
        return nullptr;
    }
    const size_t snap_sz = snap.approx_bytes();
    if (max_bytes_ == 0 || snap_sz > max_bytes_) {
        return nullptr;
    }

    ++clock_;
    Node* cur = root_.get();
    const RadixKVSnapshot* deepest_anc = nullptr;
    size_t pos = 0;

    while (pos < static_cast<size_t>(plen)) {
        if (cur->snapshot) deepest_anc = cur->snapshot.get();
        int32_t key = tokens[pos];
        auto it = cur->children.find(key);
        if (it == cur->children.end()) {
            auto leaf = std::make_unique<Node>();
            leaf->parent = cur;
            leaf->edge_tokens.assign(tokens.begin() + pos, tokens.begin() + plen);
            leaf->last_access = clock_;
            Node* leaf_ptr = leaf.get();
            cur->children.emplace(key, std::move(leaf));
            cur = leaf_ptr;
            pos = static_cast<size_t>(plen);
            break;
        }

        Node* child = it->second.get();
        const auto& edge = child->edge_tokens;
        size_t common = 0;
        while (common < edge.size() &&
               pos + common < static_cast<size_t>(plen) &&
               edge[common] == tokens[pos + common]) {
            ++common;
        }

        if (common == edge.size()) {
            // Full edge match: descend into child
            pos += common;
            cur = child;
            cur->last_access = clock_;
        } else {
            // Split `child` at `common`
            auto mid = std::make_unique<Node>();
            mid->parent = cur;
            mid->edge_tokens.assign(edge.begin(), edge.begin() + common);
            mid->last_access = clock_;

            // Move existing child under `mid` with suffix edge
            std::unique_ptr<Node> old_child = std::move(it->second);
            old_child->edge_tokens.erase(old_child->edge_tokens.begin(), old_child->edge_tokens.begin() + common);
            old_child->parent = mid.get();
            int32_t old_next_key = old_child->edge_tokens[0];
            mid->children.emplace(old_next_key, std::move(old_child));

            Node* mid_ptr = mid.get();
            it->second = std::move(mid);
            pos += common;
            cur = mid_ptr;
        }
    }

    // Deduplicate full immutable compressed-KV pages against deepest cached ancestor prefix!
    if (deepest_anc != nullptr && deepest_anc->layers.size() == snap.layers.size()) {
        for (size_t l = 0; l < snap.layers.size(); ++l) {
            auto& dst_blks = snap.layers[l].comp_blocks;
            const auto& anc_blks = deepest_anc->layers[l].comp_blocks;
            const size_t lim = std::min(dst_blks.size(), anc_blks.size());
            for (size_t b = 0; b < lim; ++b) {
                if (dst_blks[b] && anc_blks[b] &&
                    dst_blks[b]->n_rows == CompKVBlock::kBlockRows &&
                    anc_blks[b]->n_rows == CompKVBlock::kBlockRows &&
                    dst_blks[b]->comp_kv_fp4.size() == anc_blks[b]->comp_kv_fp4.size()) {
                    dst_blks[b] = anc_blks[b];
                }
            }
        }
    }

    if (cur->snapshot) {
        if (cur->snapshot->has_mtp_kv && !snap.has_mtp_kv) {
            cur->last_access = clock_;
            return cur->snapshot;
        }
        release_snapshot_bytes(*cur->snapshot);
    } else {
        ++num_entries_;
    }
    cur->snapshot = std::make_shared<RadixKVSnapshot>(std::move(snap));
    cur->snap_bytes = snap_sz;
    cur->last_access = clock_;
    acquire_snapshot_bytes(*cur->snapshot);

    auto stored = cur->snapshot;
    evict_if_needed(cur);
    return stored;
}

void RadixPrefixCache::collect_lru_candidates(Node* node, Node* protected_node, std::vector<Node*>& out) {
    if (!node) return;
    if (node != root_.get() && node != protected_node && node->snapshot) {
        out.push_back(node);
    }
    for (auto& kv : node->children) {
        collect_lru_candidates(kv.second.get(), protected_node, out);
    }
}

void RadixPrefixCache::prune_empty_ancestors(Node* node) {
    while (node && node != root_.get() && !node->snapshot) {
        Node* p = node->parent;
        if (!p || node->edge_tokens.empty()) break;
        int32_t key = node->edge_tokens[0];
        if (node->children.empty()) {
            p->children.erase(key);
            node = p;
        } else if (node->children.size() == 1) {
            // Coalesce empty internal node with its sole child to prevent single-child chain bloat.
            auto only_it = node->children.begin();
            std::unique_ptr<Node> child = std::move(only_it->second);
            child->edge_tokens.insert(child->edge_tokens.begin(),
                                      node->edge_tokens.begin(),
                                      node->edge_tokens.end());
            child->parent = p;
            p->children[key] = std::move(child);
            node = p;
        } else {
            break;
        }
    }
}

void RadixPrefixCache::evict_if_needed(Node* protected_node) {
    while (current_bytes_ > max_bytes_ && num_entries_ > 0) {
        std::vector<Node*> cands;
        collect_lru_candidates(root_.get(), protected_node, cands);
        if (cands.empty()) break;
        // Prefer evicting leaf snapshots first (preserving shared prefix roots), then oldest LRU!
        auto victim_it = std::min_element(cands.begin(), cands.end(), [](const Node* a, const Node* b) {
            bool a_leaf = a->children.empty();
            bool b_leaf = b->children.empty();
            if (a_leaf != b_leaf) return a_leaf;
            return a->last_access < b->last_access;
        });
        Node* victim = *victim_it;
        if (victim->snapshot) release_snapshot_bytes(*victim->snapshot);
        victim->snap_bytes = 0;
        victim->snapshot.reset();
        --num_entries_;
        prune_empty_ancestors(victim);
    }
}

RadixCacheStats RadixPrefixCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return RadixCacheStats{hits_, misses_, cached_tokens_served_, current_bytes_, max_bytes_, num_entries_};
}

}  // namespace spark
