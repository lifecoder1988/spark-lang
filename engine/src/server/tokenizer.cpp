#include "spark/tokenizer.hpp"
#include "spark/json_lite.hpp"
#include "tokenizer_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <sstream>
#include <string_view>
#include <unordered_map>

namespace spark {

using namespace tok_internal;

namespace {

// DeepSeek-V3/V4 Byte-Level BPE 3-stage pre-tokenizer matching official tokenizer.json Sequence([Split, Split, Split]):
//   Stage 1 (Isolated): \p{N}{1,3}
//   Stage 2 (Isolated): [一-龥぀-ゟ゠-ヿ]+  (separates CJK Han & Hiragana/Katakana cleanly from Latin/other scripts)
//   Stage 3 (Isolated): [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
//                     | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//                     |  ?[\p{P}\p{S}]+[\r\n]*
//                     | \s*[\r\n]+
//                     | \s+(?!\S)
//                     | \s+
bool try_stage3_alpha_or_letter(std::string_view text, size_t i, uint32_t cp, size_t len, size_t& out_end) {
    const size_t n = text.size();
    // Branch 1: [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    if (is_ascii_punct_cp(cp) && i + len < n) {
        uint32_t cp2 = 0;
        size_t len2 = decode_utf8_cp(text, i + len, cp2);
        if (is_ascii_alpha_cp(cp2)) {
            size_t j = i + len + len2;
            while (j < n) {
                uint32_t c3 = 0;
                size_t l3 = decode_utf8_cp(text, j, c3);
                if (!is_ascii_alpha_cp(c3)) break;
                j += l3;
            }
            out_end = j;
            return true;
        }
    }

    // Branch 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if (is_letter_or_mark_cp(cp)) {
        size_t j = i + len;
        while (j < n) {
            uint32_t c2 = 0;
            size_t l2 = decode_utf8_cp(text, j, c2);
            if (!is_letter_or_mark_cp(c2)) break;
            j += l2;
        }
        out_end = j;
        return true;
    }
    if (!is_newline_cp(cp) && !is_unicode_letter_cp(cp) && !is_punct_or_symbol_cp(cp) && i + len < n) {
        uint32_t cp2 = 0;
        size_t len2 = decode_utf8_cp(text, i + len, cp2);
        if (is_letter_or_mark_cp(cp2)) {
            size_t j = i + len + len2;
            while (j < n) {
                uint32_t c3 = 0;
                size_t l3 = decode_utf8_cp(text, j, c3);
                if (!is_letter_or_mark_cp(c3)) break;
                j += l3;
            }
            out_end = j;
            return true;
        }
    }
    return false;
}

bool try_stage3_punct_or_ws(std::string_view text, size_t i, uint32_t cp, size_t len, size_t& out_end) {
    const size_t n = text.size();
    // Branch 3:  ?[\p{P}\p{S}]+[\r\n]*
    if (is_punct_or_symbol_cp(cp) || (cp == ' ' && i + len < n)) {
        size_t p_start = i;
        bool matched_punct = false;
        if (is_punct_or_symbol_cp(cp)) {
            matched_punct = true;
            p_start = i + len;
        } else if (cp == ' ' && i + len < n) {
            uint32_t cp2 = 0;
            size_t len2 = decode_utf8_cp(text, i + len, cp2);
            if (is_punct_or_symbol_cp(cp2)) {
                matched_punct = true;
                p_start = i + len + len2;
            }
        }
        if (matched_punct) {
            size_t j = p_start;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = decode_utf8_cp(text, j, c2);
                if (!is_punct_or_symbol_cp(c2)) break;
                j += l2;
            }
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = decode_utf8_cp(text, j, c2);
                if (!is_newline_cp(c2)) break;
                j += l2;
            }
            out_end = j;
            return true;
        }
    }

    // Branches 4, 5, 6: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (is_whitespace_cp(cp)) {
        size_t j = i + len;
        size_t last_nl_end = is_newline_cp(cp) ? j : 0;
        size_t prev_ws_pos = i;
        size_t ws_count = 1;
        while (j < n) {
            uint32_t c2 = 0;
            size_t l2 = decode_utf8_cp(text, j, c2);
            if (!is_whitespace_cp(c2)) break;
            prev_ws_pos = j;
            j += l2;
            ++ws_count;
            if (is_newline_cp(c2)) last_nl_end = j;
        }
        if (last_nl_end > 0) {
            out_end = last_nl_end;  // Branch 4: \s*[\r\n]+
        } else if (j < n && ws_count >= 2) {
            out_end = prev_ws_pos;  // Branch 5: \s+(?!\S) leaves final whitespace char attached to following \S!
        } else {
            out_end = j;            // Branch 5 (at end-of-piece) or Branch 6 (\s+)
        }
        return true;
    }
    return false;
}

void pretokenize_stage3(std::string_view text, std::vector<std::string_view>& out) {
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        uint32_t cp = 0;
        size_t len = decode_utf8_cp(text, i, cp);
        size_t next_i = 0;
        if (try_stage3_alpha_or_letter(text, i, cp, len, next_i) ||
            try_stage3_punct_or_ws(text, i, cp, len, next_i)) {
            out.push_back(text.substr(i, next_i - i));
            i = next_i;
            continue;
        }
        // Unmatched codepoint(s) (e.g. isolated digits from Stage 1 or control chars)
        out.push_back(text.substr(i, len));
        i += len;
    }
}

void pretokenize_deepseek(std::string_view text, std::vector<std::string_view>& out) {
    out.clear();
    if (text.empty()) return;

    // Stage 1: Isolated Split on \p{N}{1,3}
    std::vector<std::string_view> stage1;
    stage1.reserve(text.size() / 3 + 4);
    {
        size_t i = 0;
        size_t gap_start = 0;
        const size_t n = text.size();
        while (i < n) {
            uint32_t cp = 0;
            size_t len = decode_utf8_cp(text, i, cp);
            if (is_unicode_number_cp(cp)) {
                if (i > gap_start) stage1.push_back(text.substr(gap_start, i - gap_start));
                size_t j = i + len;
                int digits = 1;
                while (j < n && digits < 3) {
                    uint32_t c2 = 0;
                    size_t l2 = decode_utf8_cp(text, j, c2);
                    if (!is_unicode_number_cp(c2)) break;
                    j += l2;
                    ++digits;
                }
                stage1.push_back(text.substr(i, j - i));
                i = j;
                gap_start = i;
            } else {
                i += len;
            }
        }
        if (gap_start < n) stage1.push_back(text.substr(gap_start));
    }

    // Stage 2: Isolated Split on [CJK_Han + Hiragana + Katakana]+, piped directly into Stage 3
    for (std::string_view piece : stage1) {
        if (piece.empty()) continue;
        // Fast check: if piece begins with a number from Stage 1, emit directly without Stage 2/3 overhead!
        uint32_t first_cp = 0;
        decode_utf8_cp(piece, 0, first_cp);
        if (is_unicode_number_cp(first_cp)) {
            out.push_back(piece);
            continue;
        }
        size_t i = 0;
        size_t gap_start = 0;
        const size_t n = piece.size();
        while (i < n) {
            uint32_t cp = 0;
            size_t len = decode_utf8_cp(piece, i, cp);
            if (is_cjk_or_kana_cp(cp)) {
                if (i > gap_start) {
                    pretokenize_stage3(piece.substr(gap_start, i - gap_start), out);
                }
                // Separate Kana runs from CJK Han runs cleanly so mixed Japanese Kanji+Kana also splits cleanly,
                // while contiguous Han words and contiguous Kana words each stay intact for BPE merges!
                const bool want_kana = is_kana_cp(cp);
                size_t j = i + len;
                while (j < n) {
                    uint32_t c2 = 0;
                    size_t l2 = decode_utf8_cp(piece, j, c2);
                    if (want_kana ? !is_kana_cp(c2) : !is_cjk_han_cp(c2)) break;
                    j += l2;
                }
                out.push_back(piece.substr(i, j - i));
                i = j;
                gap_start = i;
            } else {
                i += len;
            }
        }
        if (gap_start < n) {
            pretokenize_stage3(piece.substr(gap_start), out);
        }
    }
}

struct AddedTok {
    std::string content;
    int32_t id = -1;
    bool special = true;
};

bool parse_vocab_json_section(std::string_view sv,
                              const char* data_cstr,
                              size_t model_s,
                              size_t model_e,
                              std::vector<std::pair<std::string, int32_t>>& pairs,
                              int& max_id) {
    size_t vs = 0, ve = 0;
    if (!find_json_field_value(sv, model_s, model_e, "vocab", vs, ve)) {
        // Fallback: top-level "vocab" for minimal test fixtures
        if (!find_json_field_value(sv, 0, sv.size(), "vocab", vs, ve)) {
            return false;
        }
    }
    // Parse vocab object { "token": id, ... } using RFC 8259 string parser (with UTF-16 surrogate pairs)
    size_t p = vs;
    while (p < ve && sv[p] != '{') ++p;
    if (p >= ve) return false;
    ++p;
    while (p < ve) {
        while (p < ve && (sv[p] == ' ' || sv[p] == '\n' || sv[p] == '\r' || sv[p] == '\t' || sv[p] == ',')) ++p;
        if (p >= ve || sv[p] == '}') break;
        std::string tok;
        if (!JsonParser::parse_string_at(sv, p, tok)) return false;
        while (p < ve && (sv[p] == ' ' || sv[p] == '\t' || sv[p] == '\r' || sv[p] == '\n')) ++p;
        if (p >= ve || sv[p] != ':') return false;
        ++p;
        while (p < ve && (sv[p] == ' ' || sv[p] == '\t' || sv[p] == '\r' || sv[p] == '\n')) ++p;
        char* ep = nullptr;
        long id = std::strtol(data_cstr + p, &ep, 10);
        if (ep == data_cstr + p) return false;
        p = static_cast<size_t>(ep - data_cstr);
        if (id >= 0 && id < 2000000) {
            pairs.emplace_back(std::move(tok), static_cast<int32_t>(id));
            if (id > max_id) max_id = static_cast<int>(id);
        }
    }
    return true;
}

void parse_added_tokens_section(std::string_view sv, std::vector<AddedTok>& added_tokens, int& max_id) {
    size_t as = 0, ae = 0;
    if (!find_json_field_value(sv, 0, sv.size(), "added_tokens", as, ae)) return;
    JsonValue arr;
    if (!JsonParser::parse(sv.substr(as, ae - as), arr) || !arr.is_array()) return;
    for (const auto& item : arr.arr_val) {
        if (!item.is_object()) continue;
        const auto* id_v = item.find("id");
        const auto* content_v = item.find("content");
        if (!id_v || !id_v->is_number() || !content_v || !content_v->is_string()) continue;
        int64_t id = id_v->as_int(-1);
        if (id < 0 || id >= 2000000) continue;
        const auto* sp_v = item.find("special");
        bool is_sp = sp_v ? sp_v->as_bool(true) : true;
        AddedTok at{content_v->as_string(), static_cast<int32_t>(id), is_sp};
        if (static_cast<int>(id) > max_id) max_id = static_cast<int>(id);
        added_tokens.push_back(std::move(at));
    }
}

void parse_merges_section(std::string_view sv,
                          size_t model_s,
                          size_t model_e,
                          const std::unordered_map<std::string, int32_t>& token_to_id,
                          const std::function<void(uint64_t, uint32_t, int32_t)>& on_merge) {
    size_t mgs = 0, mge = 0;
    if (!find_json_field_value(sv, model_s, model_e, "merges", mgs, mge) &&
        !find_json_field_value(sv, 0, sv.size(), "merges", mgs, mge)) {
        return;
    }
    size_t p = mgs;
    while (p < mge && sv[p] != '[') ++p;
    if (p >= mge) return;
    ++p;
    uint32_t rank = 0;
    std::string left, right, merged;
    while (p < mge) {
        while (p < mge && (sv[p] == ' ' || sv[p] == '\n' || sv[p] == '\r' || sv[p] == '\t' || sv[p] == ',')) ++p;
        if (p >= mge || sv[p] == ']') break;
        left.clear();
        right.clear();
        if (sv[p] == '"') {
            std::string pair_str;
            if (!JsonParser::parse_string_at(sv, p, pair_str)) break;
            auto sp = pair_str.find(' ');
            if (sp != std::string::npos) {
                left.assign(pair_str, 0, sp);
                right.assign(pair_str, sp + 1, std::string::npos);
            }
        } else if (sv[p] == '[') {
            ++p;
            while (p < mge && (sv[p] == ' ' || sv[p] == '\n' || sv[p] == '\r' || sv[p] == '\t')) ++p;
            if (!JsonParser::parse_string_at(sv, p, left)) break;
            while (p < mge && (sv[p] == ' ' || sv[p] == '\n' || sv[p] == '\r' || sv[p] == '\t' || sv[p] == ',')) ++p;
            if (!JsonParser::parse_string_at(sv, p, right)) break;
            while (p < mge && sv[p] != ']') ++p;
            if (p < mge) ++p;
        } else {
            break;
        }
        if (!left.empty() && !right.empty()) {
            auto it_l = token_to_id.find(left);
            auto it_r = token_to_id.find(right);
            if (it_l != token_to_id.end() && it_r != token_to_id.end()) {
                merged = left + right;
                auto it_m = token_to_id.find(merged);
                if (it_m != token_to_id.end()) {
                    on_merge(pack_pair(it_l->second, it_r->second), rank, it_m->second);
                }
            }
        }
        ++rank;
    }
}

void encode_bpe_greedy_fallback(const std::string& chunk,
                                const std::unordered_map<std::string, int32_t>& token_to_id,
                                const std::vector<uint8_t>& is_special,
                                const int32_t (&byte_token_id)[256],
                                std::vector<int32_t>& out) {
    auto is_sp = [&](int32_t id) {
        return id >= 0 && static_cast<size_t>(id) < is_special.size() && is_special[id] != 0;
    };
    const auto& tbl = bpe_tables();
    std::string bpe = tbl.bytes_to_bpe_str(chunk);
    size_t i = 0;
    while (i < bpe.size()) {
        int32_t best_id = -1;
        size_t best_len = 0;
        size_t max_len = std::min<size_t>(64, bpe.size() - i);
        for (size_t len = max_len; len >= 1; --len) {
            auto it = token_to_id.find(bpe.substr(i, len));
            if (it != token_to_id.end() && !is_sp(it->second)) {
                best_id = it->second;
                best_len = len;
                break;
            }
        }
        if (best_id >= 0) {
            out.push_back(best_id);
            i += best_len;
        } else {
            // Advance by 1 UTF-8 codepoint instead of splitting a multi-byte sequence
            uint32_t cp = 0;
            size_t clen = decode_utf8_cp(bpe, i, cp);
            auto itb = tbl.cp_to_byte.find(cp);
            if (itb != tbl.cp_to_byte.end() && byte_token_id[itb->second] >= 0) {
                out.push_back(byte_token_id[itb->second]);
            } else if (!is_sp(0)) {
                out.push_back(0);
            }
            i += clen;
        }
    }
}

}  // namespace

bool Tokenizer::load(const std::string& tokenizer_json_path) {
    loaded_ = false;
    id_to_token_.clear();
    is_special_.clear();
    token_to_id_.clear();
    special_to_id_.clear();
    merge_map_.clear();
    max_special_len_ = 0;
    std::memset(special_first_char_, 0, sizeof(special_first_char_));
    for (int b = 0; b < 256; ++b) byte_token_id_[b] = -1;

    std::ifstream ifs(tokenizer_json_path);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string data = oss.str();
    std::string_view sv(data);

    size_t model_s = 0, model_e = sv.size();
    size_t ms = 0, me = 0;
    if (find_json_field_value(sv, 0, sv.size(), "model", ms, me)) {
        model_s = ms;
        model_e = me;
    }

    int max_id = -1;
    std::vector<std::pair<std::string, int32_t>> pairs;
    pairs.reserve(131072);
    if (!parse_vocab_json_section(sv, data.c_str(), model_s, model_e, pairs, max_id)) {
        return false;
    }

    std::vector<AddedTok> added_tokens;
    parse_added_tokens_section(sv, added_tokens, max_id);
    if (pairs.empty() && added_tokens.empty()) return false;

    id_to_token_.assign(static_cast<size_t>(max_id) + 1, "");
    is_special_.assign(static_cast<size_t>(max_id) + 1, 0);
    token_to_id_.reserve(pairs.size() + added_tokens.size());
    for (auto& kv : pairs) {
        id_to_token_[kv.second] = kv.first;
        token_to_id_[kv.first] = kv.second;
    }
    for (auto& at : added_tokens) {
        id_to_token_[at.id] = at.content;
        token_to_id_[at.content] = at.id;
        if (at.special) {
            is_special_[at.id] = 1;
            special_to_id_[at.content] = at.id;
            if (!at.content.empty()) {
                special_first_char_[static_cast<unsigned char>(at.content[0])] = 1;
                if (at.content.size() > max_special_len_) max_special_len_ = at.content.size();
            }
        }
    }

    const auto& tbl = bpe_tables();
    for (int b = 0; b < 256; ++b) {
        auto it = token_to_id_.find(tbl.byte_to_utf8[b]);
        if (it != token_to_id_.end()) byte_token_id_[b] = it->second;
    }

    merge_map_.reserve(131072);
    parse_merges_section(sv, model_s, model_e, token_to_id_, [this](uint64_t key, uint32_t rank, int32_t mid) {
        merge_map_.emplace(key, MergeEntry{rank, mid});
    });

    loaded_ = true;
    return true;
}

bool Tokenizer::is_special_token(int32_t id) const {
    return id >= 0 && static_cast<size_t>(id) < is_special_.size() && is_special_[id] != 0;
}

int32_t Tokenizer::token_id(const std::string& tok) const {
    auto it = special_to_id_.find(tok);
    if (it != special_to_id_.end()) return it->second;
    auto it2 = token_to_id_.find(tok);
    if (it2 != token_to_id_.end()) return it2->second;
    return -1;
}

void Tokenizer::encode_bpe_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;
    if (!merge_map_.empty()) {
        const size_t n = chunk.size();
        if (n == 1) {
            int32_t bid = byte_token_id_[static_cast<unsigned char>(chunk[0])];
            if (bid >= 0) {
                out.push_back(bid);
                return;
            }
        } else {
            struct BpeNode {
                int32_t sym;
                int32_t prev;
                int32_t next;
                uint32_t ver;
            };
            struct HeapItem {
                uint32_t rank;
                int32_t merged_id;
                int32_t left_idx;
                uint32_t left_ver;
                int32_t right_idx;
                uint32_t right_ver;
                bool operator>(const HeapItem& o) const {
                    if (rank != o.rank) return rank > o.rank;
                    return left_idx > o.left_idx;
                }
            };

            std::vector<BpeNode> nodes(n);
            bool all_bytes_mapped = true;
            for (size_t i = 0; i < n; ++i) {
                int32_t bid = byte_token_id_[static_cast<unsigned char>(chunk[i])];
                if (bid < 0) {
                    all_bytes_mapped = false;
                    break;
                }
                nodes[i] = BpeNode{
                    bid,
                    static_cast<int32_t>(i) - 1,
                    (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1,
                    0u
                };
            }
            if (all_bytes_mapped) {
                // O(N log N) priority-ordered Byte-Level BPE via indexed doubly-linked list + min-heap!
                std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
                auto try_push = [&](int32_t l, int32_t r) {
                    if (l < 0 || r < 0) return;
                    auto it = merge_map_.find(pack_pair(nodes[l].sym, nodes[r].sym));
                    if (it != merge_map_.end()) {
                        pq.push(HeapItem{
                            it->second.rank,
                            it->second.merged_id,
                            l, nodes[l].ver,
                            r, nodes[r].ver
                        });
                    }
                };
                for (size_t i = 0; i + 1 < n; ++i) {
                    try_push(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
                }
                while (!pq.empty()) {
                    HeapItem top = pq.top();
                    pq.pop();
                    int32_t l = top.left_idx;
                    int32_t r = top.right_idx;
                    if (nodes[l].ver != top.left_ver ||
                        nodes[r].ver != top.right_ver ||
                        nodes[l].next != r) {
                        continue;
                    }
                    nodes[l].sym = top.merged_id;
                    ++nodes[l].ver;
                    int32_t nxt = nodes[r].next;
                    nodes[l].next = nxt;
                    if (nxt >= 0) nodes[nxt].prev = l;
                    nodes[r].ver = std::numeric_limits<uint32_t>::max();

                    try_push(nodes[l].prev, l);
                    try_push(l, nxt);
                }
                for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
                    out.push_back(nodes[cur].sym);
                }
                return;
            }
        }
    }

    // Fallback (only for synthetic vocab-only fixtures lacking merges): greedy longest-match on BPE string
    encode_bpe_greedy_fallback(chunk, token_to_id_, is_special_, byte_token_id_, out);
}

void Tokenizer::encode_plain_span(const std::string& seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;
    if (merge_map_.empty()) {
        encode_bpe_chunk(seg, out);
        return;
    }
    std::vector<std::string_view> chunks;
    pretokenize_deepseek(seg, chunks);
    std::string tmp;
    for (std::string_view ch : chunks) {
        tmp.assign(ch.data(), ch.size());
        encode_bpe_chunk(tmp, out);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> ids;
    if (!loaded_) {
        ids.reserve(text.size());
        for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
        return ids;
    }
    if (!allow_special || special_to_id_.empty()) {
        encode_plain_span(text, ids);
        return ids;
    }

    size_t i = 0;
    size_t plain_start = 0;
    while (i < text.size()) {
        int32_t sp_id = -1;
        size_t sp_len = 0;
        if (special_first_char_[static_cast<unsigned char>(text[i])]) {
            size_t max_sp = std::min(max_special_len_, text.size() - i);
            for (size_t len = max_sp; len >= 1; --len) {
                auto it = special_to_id_.find(text.substr(i, len));
                if (it != special_to_id_.end()) {
                    sp_id = it->second;
                    sp_len = len;
                    break;
                }
            }
        }
        if (sp_id >= 0) {
            if (i > plain_start) encode_plain_span(text.substr(plain_start, i - plain_start), ids);
            ids.push_back(sp_id);
            i += sp_len;
            plain_start = i;
            continue;
        }
        ++i;
    }
    if (plain_start < text.size()) encode_plain_span(text.substr(plain_start), ids);
    return ids;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special) const {
    if (!loaded_) {
        if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
        return "";
    }
    if (id < 0 || id >= static_cast<int32_t>(id_to_token_.size())) {
        return "";
    }
    if (is_special_token(id)) {
        return skip_special ? "" : id_to_token_[id];
    }
    const std::string& raw = id_to_token_[id];
    return bpe_tables().bpe_str_to_bytes(raw);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id, skip_special);
    return out;
}

std::string Tokenizer::decode_token_stream(int32_t id, std::string& utf8_carry, bool skip_special) const {
    utf8_carry += decode_token(id, skip_special);
    if (utf8_carry.empty()) return "";

    // Strict RFC 3629 UTF-8 streaming decoder:
    // - Holds incomplete valid 1..3 byte prefixes at the tail in `utf8_carry`.
    // - Replaces invalid/overlong/surrogate/out-of-range maximal subparts with U+FFFD ("\xEF\xBF\xBD").
    std::string emit;
    emit.reserve(utf8_carry.size());
    size_t i = 0;
    const size_t n = utf8_carry.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(utf8_carry[i]);
        if (c < 0x80u) {
            emit.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1 >= n) break;  // Incomplete valid 2-byte prefix
            unsigned char c1 = static_cast<unsigned char>(utf8_carry[i + 1]);
            if (c1 >= 0x80u && c1 <= 0xBFu) {
                emit.append(utf8_carry.data() + i, 2);
                i += 2;
            } else {
                emit += "\xEF\xBF\xBD";
                ++i;
            }
            continue;
        }
        if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 1 >= n) break;  // Incomplete valid 3-byte prefix (1 byte)
            unsigned char c1 = static_cast<unsigned char>(utf8_carry[i + 1]);
            bool c1_ok = (c == 0xE0u) ? (c1 >= 0xA0u && c1 <= 0xBFu)
                       : (c == 0xEDu) ? (c1 >= 0x80u && c1 <= 0x9Fu)
                                      : (c1 >= 0x80u && c1 <= 0xBFu);
            if (!c1_ok) {
                emit += "\xEF\xBF\xBD";
                ++i;
                continue;
            }
            if (i + 2 >= n) break;  // Incomplete valid 3-byte prefix (2 bytes)
            unsigned char c2 = static_cast<unsigned char>(utf8_carry[i + 2]);
            if (c2 >= 0x80u && c2 <= 0xBFu) {
                emit.append(utf8_carry.data() + i, 3);
                i += 3;
            } else {
                emit += "\xEF\xBF\xBD";
                i += 2;
            }
            continue;
        }
        if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 1 >= n) break;  // Incomplete valid 4-byte prefix (1 byte)
            unsigned char c1 = static_cast<unsigned char>(utf8_carry[i + 1]);
            bool c1_ok = (c == 0xF0u) ? (c1 >= 0x90u && c1 <= 0xBFu)
                       : (c == 0xF4u) ? (c1 >= 0x80u && c1 <= 0x8Fu)
                                      : (c1 >= 0x80u && c1 <= 0xBFu);
            if (!c1_ok) {
                emit += "\xEF\xBF\xBD";
                ++i;
                continue;
            }
            if (i + 2 >= n) break;  // Incomplete valid 4-byte prefix (2 bytes)
            unsigned char c2 = static_cast<unsigned char>(utf8_carry[i + 2]);
            if (!(c2 >= 0x80u && c2 <= 0xBFu)) {
                emit += "\xEF\xBF\xBD";
                i += 2;
                continue;
            }
            if (i + 3 >= n) break;  // Incomplete valid 4-byte prefix (3 bytes)
            unsigned char c3 = static_cast<unsigned char>(utf8_carry[i + 3]);
            if (c3 >= 0x80u && c3 <= 0xBFu) {
                emit.append(utf8_carry.data() + i, 4);
                i += 4;
            } else {
                emit += "\xEF\xBF\xBD";
                i += 3;
            }
            continue;
        }
        // Invalid lead/continuation byte (0x80..0xC1, 0xF5..0xFF)
        emit += "\xEF\xBF\xBD";
        ++i;
    }
    if (i > 0) {
        utf8_carry.erase(0, i);
    }
    return emit;
}

}  // namespace spark
