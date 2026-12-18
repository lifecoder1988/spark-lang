#include "spark/radix_cache.hpp"

#include <algorithm>
#include <utility>

namespace spark {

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
    current_bytes_ = 0;
    num_entries_ = 0;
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

void RadixPrefixCache::insert_prefix(const std::vector<int32_t>& tokens, RadixKVSnapshot snap) {
    std::lock_guard<std::mutex> lk(mu_);
    const int plen = snap.prefix_len;
    if (plen <= 0 || plen % block_tokens_ != 0 || static_cast<size_t>(plen) > tokens.size()) {
        return;
    }
    const size_t snap_sz = snap.approx_bytes();
    if (max_bytes_ == 0 || snap_sz > max_bytes_) {
        return;
    }

    ++clock_;
    Node* cur = root_.get();
    size_t pos = 0;

    while (pos < static_cast<size_t>(plen)) {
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

    if (cur->snapshot) {
        if (cur->snapshot->has_mtp_kv && !snap.has_mtp_kv) {
            cur->last_access = clock_;
            return;
        }
        current_bytes_ -= cur->snap_bytes;
    } else {
        ++num_entries_;
    }
    cur->snapshot = std::make_shared<RadixKVSnapshot>(std::move(snap));
    cur->snap_bytes = snap_sz;
    cur->last_access = clock_;
    current_bytes_ += snap_sz;

    evict_if_needed(cur);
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
        current_bytes_ -= victim->snap_bytes;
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
