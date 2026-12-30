#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace spark {

// Compact normalized sparse token distribution (top-k + top-p nucleus, <= 64 entries)
// for zero-allocation lossless Leviathan speculative rejection sampling at T > 0.
struct SparseTokenDist {
    static constexpr int kMaxSupport = 64;
    int32_t ids[kMaxSupport]{};
    float probs[kMaxSupport]{};
    int size = 0;

    float prob_of(int32_t tok) const noexcept {
        for (int i = 0; i < size; ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0f;
    }

    static SparseTokenDist point_mass(int32_t tok) noexcept {
        SparseTokenDist d;
        d.ids[0] = tok;
        d.probs[0] = 1.0f;
        d.size = 1;
        return d;
    }
};

struct LeviathanResult {
    int32_t token = 0;
    bool accepted = false;
};

// xorshift64* uniform draw in [0, 1) matching sample_logits / sample_topk_pairs.
inline float next_uniform_f32(uint64_t& rng_state) noexcept {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return static_cast<float>((rng_state * 2685821657736338717ULL) >> 40) / static_cast<float>(1ULL << 24);
}

// Build exact normalized top-k + top-p distribution from descending-sorted {val, idx} pairs.
template <typename PairT>
inline SparseTokenDist build_sparse_dist_from_sorted_pairs(const PairT* pairs,
                                                           int avail_k,
                                                           float temperature,
                                                           float top_p,
                                                           int top_k) noexcept {
    SparseTokenDist out;
    if (avail_k <= 0 || pairs == nullptr || pairs[0].idx < 0) return out;
    if (temperature <= 0.0f || (std::isinf(pairs[0].val) && pairs[0].val > 0.0f)) {
        return SparseTokenDist::point_mass(pairs[0].idx);
    }
    const int req_k = std::min({avail_k, std::max(1, top_k), SparseTokenDist::kMaxSupport});
    int k = 0;
    while (k < req_k && pairs[k].idx >= 0) ++k;
    if (k <= 0) return out;

    const float max_l = pairs[0].val;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        out.ids[i] = pairs[i].idx;
        out.probs[i] = std::exp((pairs[i].val - max_l) / temperature);
        sum += out.probs[i];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) {
        return SparseTokenDist::point_mass(pairs[0].idx);
    }

    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; ++i) {
        out.probs[i] /= sum;
        cum += out.probs[i];
        if (cum >= top_p) {
            cut = i + 1;
            break;
        }
    }
    if (cum > 0.0f && std::isfinite(cum)) {
        const float inv_cum = 1.0f / cum;
        for (int i = 0; i < cut; ++i) out.probs[i] *= inv_cum;
    } else {
        return SparseTokenDist::point_mass(pairs[0].idx);
    }
    out.size = cut;
    return out;
}

inline int32_t sample_sparse_dist(const SparseTokenDist& dist,
                                  uint64_t& rng_state,
                                  int32_t fallback_id) noexcept {
    if (dist.size <= 0) return fallback_id;
    if (dist.size == 1) return dist.ids[0];
    const float u = next_uniform_f32(rng_state);
    float acc = 0.0f;
    for (int i = 0; i < dist.size; ++i) {
        acc += dist.probs[i];
        if (u <= acc) return dist.ids[i];
    }
    return dist.ids[dist.size - 1];
}

// 100% lossless Leviathan/Chen speculative rejection sampling step:
//   - Accept draft_tok ~ q with probability min(1, p(draft_tok) / q(draft_tok)).
//   - On reject, sample residual token from norm(max(0, p(x) - q(x))).
// Marginal output distribution is identically p(x) for ANY valid draft distribution q.
inline LeviathanResult leviathan_verify_step(int32_t draft_tok,
                                             const SparseTokenDist& q_dist,
                                             const SparseTokenDist& p_dist,
                                             uint64_t& rng_state,
                                             int32_t fallback_id) noexcept {
    if (p_dist.size <= 0) return LeviathanResult{fallback_id, false};
    const float p_val = p_dist.prob_of(draft_tok);
    const float q_val = q_dist.prob_of(draft_tok);
    const float alpha = (q_val > 0.0f) ? std::min(1.0f, p_val / q_val) : 0.0f;
    const float u = next_uniform_f32(rng_state);
    if (u < alpha) {
        return LeviathanResult{draft_tok, true};
    }

    float residual[SparseTokenDist::kMaxSupport];
    double r_sum = 0.0;
    int last_pos_idx = -1;
    for (int i = 0; i < p_dist.size; ++i) {
        const float r = std::max(0.0f, p_dist.probs[i] - q_dist.prob_of(p_dist.ids[i]));
        residual[i] = r;
        if (r > 0.0f) {
            r_sum += static_cast<double>(r);
            last_pos_idx = i;
        }
    }
    if (r_sum > 1e-12 && last_pos_idx >= 0) {
        const double u2 = static_cast<double>(next_uniform_f32(rng_state)) * r_sum;
        double acc = 0.0;
        for (int i = 0; i < p_dist.size; ++i) {
            if (residual[i] <= 0.0f) continue;
            acc += static_cast<double>(residual[i]);
            if (u2 < acc) return LeviathanResult{p_dist.ids[i], false};
        }
        return LeviathanResult{p_dist.ids[last_pos_idx], false};
    }
    if (p_val > 0.0f && q_val > 0.0f) return LeviathanResult{draft_tok, true};
    const int32_t fb = sample_sparse_dist(p_dist, rng_state, fallback_id);
    return LeviathanResult{fb, fb == draft_tok};
}

}  // namespace spark
