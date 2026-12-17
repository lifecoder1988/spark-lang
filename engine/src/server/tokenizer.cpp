#include "spark/tokenizer.hpp"
#include "spark/json_lite.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string_view>
#include <unordered_map>

namespace spark {

namespace {

// Standard GPT-2 / DeepSeek byte-level BPE reversible byte <-> UTF-8 codepoint tables
struct ByteBpeTables {
    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    static std::string encode_utf8(uint32_t cp) {
        std::string s;
        append_utf8_codepoint(s, cp);
        return s;
    }

    ByteBpeTables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
            byte_to_utf8[b] = encode_utf8(cp);
            cp_to_byte[cp] = static_cast<uint8_t>(b);
        }
    }

    std::string bytes_to_bpe_str(std::string_view raw) const {
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char c : raw) out += byte_to_utf8[c];
        return out;
    }

    std::string bpe_str_to_bytes(std::string_view bpe) const {
        std::string out;
        out.reserve(bpe.size());
        size_t i = 0;
        while (i < bpe.size()) {
            unsigned char c = static_cast<unsigned char>(bpe[i]);
            uint32_t cp = 0;
            size_t len = 1;
            if ((c & 0x80) == 0) {
                cp = c;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < bpe.size()) {
                cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(bpe[i + 1]) & 0x3F);
                len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < bpe.size()) {
                cp = ((c & 0x0F) << 12) |
                     ((static_cast<unsigned char>(bpe[i + 1]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(bpe[i + 2]) & 0x3F);
                len = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < bpe.size()) {
                cp = ((c & 0x07) << 18) |
                     ((static_cast<unsigned char>(bpe[i + 1]) & 0x3F) << 12) |
                     ((static_cast<unsigned char>(bpe[i + 2]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(bpe[i + 3]) & 0x3F);
                len = 4;
            } else {
                out.push_back(static_cast<char>(c));
                ++i;
                continue;
            }
            auto it = cp_to_byte.find(cp);
            if (it != cp_to_byte.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(bpe.data() + i, len);
            }
            i += len;
        }
        return out;
    }
};

const ByteBpeTables& bpe_tables() {
    static const ByteBpeTables tbl;
    return tbl;
}

inline uint64_t pack_pair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

// Decode one UTF-8 codepoint at s[pos], returning byte length (1..4).
inline size_t decode_utf8_cp(std::string_view s, size_t pos, uint32_t& cp) {
    unsigned char c = static_cast<unsigned char>(s[pos]);
    if ((c & 0x80) == 0) { cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        cp = ((c & 0x0Fu) << 12) |
             ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        cp = ((c & 0x07u) << 18) |
             ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
             ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
        return 4;
    }
    cp = c;
    return 1;
}

inline bool is_cjk_cp(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu) ||
           (cp >= 0x20000u && cp <= 0x2A6DFu);
}

inline bool is_letter_cp(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0xC0u && cp <= 0x024Fu && cp != 0xD7u && cp != 0xF7u) return true;  // Latin Extended
    if (cp >= 0x0400u && cp <= 0x04FFu) return true;  // Cyrillic
    if (cp >= 0x0370u && cp <= 0x03FFu) return true;  // Greek
    if (cp >= 0x3040u && cp <= 0x30FFu) return true;  // Hiragana/Katakana
    if (cp >= 0xAC00u && cp <= 0xD7AFu) return true;  // Hangul
    return false;
}

inline bool is_digit_cp(uint32_t cp) { return cp >= '0' && cp <= '9'; }
inline bool is_newline_cp(uint32_t cp) { return cp == '\n' || cp == '\r'; }
inline bool is_horiz_ws_cp(uint32_t cp) { return cp == ' ' || cp == '\t'; }

// DeepSeek-V3/V4 Byte-Level BPE pre-tokenizer matching official tokenizer.json Split stages:
//   1. Digits grouped 1..3 (DeepSeek splits digits individually or <=3; DeepSeek-V3 uses \p{N}{1,3})
//   2. CJK ideographs split cleanly
//   3. English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
//   4. Optional single leading space + letters, or punctuation/symbols, or whitespace/newlines
void pretokenize_deepseek(std::string_view text, std::vector<std::string_view>& out) {
    out.clear();
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        uint32_t cp = 0;
        size_t len = decode_utf8_cp(text, i, cp);

        // 1. Newlines (\r\n or consecutive \n)
        if (is_newline_cp(cp)) {
            size_t j = i + len;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = decode_utf8_cp(text, j, c2);
                if (!is_newline_cp(c2)) break;
                j += l2;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 2. English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if (cp == '\'' && i + 1 < n) {
            char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                out.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2])));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    out.push_back(text.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }

        // 3. Digits (DeepSeek splits each digit / 1-digit groups in V3/V4 tokenizer)
        if (is_digit_cp(cp)) {
            out.push_back(text.substr(i, len));
            i += len;
            continue;
        }

        // 4. CJK Han ideographs (contiguous Han runs let BPE merge multi-char Chinese words!)
        if (is_cjk_cp(cp)) {
            size_t j = i + len;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = decode_utf8_cp(text, j, c2);
                if (!is_cjk_cp(c2)) break;
                j += l2;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 5. Letters (with no leading space)
        if (is_letter_cp(cp)) {
            size_t j = i + len;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = decode_utf8_cp(text, j, c2);
                if (!is_letter_cp(c2)) break;
                j += l2;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 6. Horizontal whitespace: single space before letters/punct attaches to the word; runs stay grouped
        if (is_horiz_ws_cp(cp)) {
            size_t j = i + len;
            if (cp == ' ' && j < n) {
                uint32_t next_cp = 0;
                size_t next_len = decode_utf8_cp(text, j, next_cp);
                if (is_letter_cp(next_cp)) {
                    size_t k = j + next_len;
                    while (k < n) {
                        uint32_t c2 = 0;
                        size_t l2 = decode_utf8_cp(text, k, c2);
                        if (!is_letter_cp(c2)) break;
                        k += l2;
                    }
                    out.push_back(text.substr(i, k - i));
                    i = k;
                    continue;
                }
            }
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = decode_utf8_cp(text, j, c2);
                if (!is_horiz_ws_cp(c2)) break;
                // Keep final space before a letter attached to the following word
                if (c2 == ' ' && j + l2 < n) {
                    uint32_t c3 = 0;
                    decode_utf8_cp(text, j + l2, c3);
                    if (is_letter_cp(c3)) break;
                }
                j += l2;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 7. Punctuation / symbols (group contiguous identical/non-letter/non-digit/non-ws punctuation)
        {
            size_t j = i + len;
            while (j < n) {
                uint32_t c2 = 0;
                size_t l2 = decode_utf8_cp(text, j, c2);
                if (is_letter_cp(c2) || is_digit_cp(c2) || is_cjk_cp(c2) ||
                    is_horiz_ws_cp(c2) || is_newline_cp(c2) || c2 == '\'') {
                    break;
                }
                j += l2;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
        }
    }
}

// Fast key-finder inside a JSON object at top level (respects strings & nested braces/brackets)
bool find_json_field_value(std::string_view data, size_t obj_start, size_t obj_end,
                           std::string_view target_key, size_t& val_start, size_t& val_end) {
    auto skip_ws = [&](size_t& p) {
        while (p < obj_end && (data[p] == ' ' || data[p] == '\t' || data[p] == '\r' || data[p] == '\n')) ++p;
    };
    auto skip_value = [&](size_t& p) -> bool {
        skip_ws(p);
        if (p >= obj_end) return false;
        char c = data[p];
        if (c == '"') {
            std::string dummy;
            return JsonParser::parse_string_at(data, p, dummy);
        }
        if (c == '{' || c == '[') {
            int depth = 0;
            bool in_str = false;
            while (p < obj_end) {
                char ch = data[p++];
                if (in_str) {
                    if (ch == '\\' && p < obj_end) ++p;
                    else if (ch == '"') in_str = false;
                } else {
                    if (ch == '"') in_str = true;
                    else if (ch == '{' || ch == '[') ++depth;
                    else if (ch == '}' || ch == ']') {
                        if (--depth == 0) return true;
                    }
                }
            }
            return false;
        }
        while (p < obj_end && data[p] != ',' && data[p] != '}' && data[p] != ']' &&
               data[p] != ' ' && data[p] != '\t' && data[p] != '\r' && data[p] != '\n') {
            ++p;
        }
        return true;
    };

    size_t p = obj_start;
    skip_ws(p);
    if (p >= obj_end || data[p] != '{') return false;
    ++p;
    while (p < obj_end) {
        skip_ws(p);
        if (p >= obj_end || data[p] == '}') return false;
        std::string key;
        if (!JsonParser::parse_string_at(data, p, key)) return false;
        skip_ws(p);
        if (p >= obj_end || data[p] != ':') return false;
        ++p;
        skip_ws(p);
        size_t vs = p;
        if (!skip_value(p)) return false;
        size_t ve = p;
        if (key == target_key) {
            val_start = vs;
            val_end = ve;
            return true;
        }
        skip_ws(p);
        if (p < obj_end && data[p] == ',') ++p;
    }
    return false;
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

    int max_id = -1;
    std::vector<std::pair<std::string, int32_t>> pairs;
    pairs.reserve(131072);

    // 1. Locate "model": { "vocab": {...}, "merges": [...] } cleanly without raw substring hacks
    size_t model_s = 0, model_e = sv.size();
    size_t ms = 0, me = 0;
    if (find_json_field_value(sv, 0, sv.size(), "model", ms, me)) {
        model_s = ms;
        model_e = me;
    }

    size_t vs = 0, ve = 0;
    if (!find_json_field_value(sv, model_s, model_e, "vocab", vs, ve)) {
        // Fallback: top-level "vocab" for minimal test fixtures
        if (!find_json_field_value(sv, 0, sv.size(), "vocab", vs, ve)) {
            return false;
        }
    }

    // Parse vocab object { "token": id, ... } using RFC 8259 string parser (with UTF-16 surrogate pairs)
    {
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
            long id = std::strtol(data.c_str() + p, &ep, 10);
            if (ep == data.c_str() + p) return false;
            p = static_cast<size_t>(ep - data.c_str());
            if (id >= 0 && id < 2000000) {
                pairs.emplace_back(std::move(tok), static_cast<int32_t>(id));
                if (id > max_id) max_id = static_cast<int>(id);
            }
        }
    }

    // 2. Parse top-level "added_tokens": [ { "id": N, "content": "...", "special": bool }, ... ]
    struct AddedTok {
        std::string content;
        int32_t id = -1;
        bool special = true;
    };
    std::vector<AddedTok> added_tokens;
    size_t as = 0, ae = 0;
    if (find_json_field_value(sv, 0, sv.size(), "added_tokens", as, ae)) {
        JsonValue arr;
        if (JsonParser::parse(sv.substr(as, ae - as), arr) && arr.is_array()) {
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
    }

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

    // Populate single-byte BPE symbol ID lookup table
    const auto& tbl = bpe_tables();
    for (int b = 0; b < 256; ++b) {
        auto it = token_to_id_.find(tbl.byte_to_utf8[b]);
        if (it != token_to_id_.end()) byte_token_id_[b] = it->second;
    }

    // 3. Parse "merges": supports both ["a b", ...] and [["a", "b"], ...] HF tokenizer.json formats!
    size_t mgs = 0, mge = 0;
    if (find_json_field_value(sv, model_s, model_e, "merges", mgs, mge) ||
        find_json_field_value(sv, 0, sv.size(), "merges", mgs, mge)) {
        size_t p = mgs;
        while (p < mge && sv[p] != '[') ++p;
        if (p < mge) {
            ++p;
            uint32_t rank = 0;
            std::string left, right, merged;
            merge_map_.reserve(131072);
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
                    auto it_l = token_to_id_.find(left);
                    auto it_r = token_to_id_.find(right);
                    if (it_l != token_to_id_.end() && it_r != token_to_id_.end()) {
                        merged = left + right;
                        auto it_m = token_to_id_.find(merged);
                        if (it_m != token_to_id_.end()) {
                            merge_map_.emplace(pack_pair(it_l->second, it_r->second),
                                               MergeEntry{rank, it_m->second});
                        }
                    }
                }
                ++rank;
            }
        }
    }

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
    // Fast direct lookup if the entire pre-token is already a single vocab entry and merges exist
    if (!merge_map_.empty()) {
        std::vector<int32_t> syms;
        syms.reserve(chunk.size());
        bool all_bytes_mapped = true;
        for (unsigned char c : chunk) {
            int32_t bid = byte_token_id_[c];
            if (bid < 0) {
                all_bytes_mapped = false;
                break;
            }
            syms.push_back(bid);
        }
        if (all_bytes_mapped) {
            // Exact priority-ordered Byte-Level BPE merge loop (zero string allocations!)
            while (syms.size() >= 2) {
                uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                int32_t best_merged = -1;
                size_t best_idx = 0;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    auto it = merge_map_.find(pack_pair(syms[i], syms[i + 1]));
                    if (it != merge_map_.end() && it->second.rank < best_rank) {
                        best_rank = it->second.rank;
                        best_merged = it->second.merged_id;
                        best_idx = i;
                    }
                }
                if (best_merged < 0) break;
                // Merge all non-overlapping occurrences of the winning pair left-to-right (exact BPE semantics)
                int32_t left_sym = syms[best_idx];
                int32_t right_sym = syms[best_idx + 1];
                size_t write = 0;
                for (size_t r = 0; r < syms.size(); ) {
                    if (r + 1 < syms.size() && syms[r] == left_sym && syms[r + 1] == right_sym) {
                        syms[write++] = best_merged;
                        r += 2;
                    } else {
                        syms[write++] = syms[r++];
                    }
                }
                syms.resize(write);
            }
            out.insert(out.end(), syms.begin(), syms.end());
            return;
        }
    }

    // Fallback (only for synthetic vocab-only fixtures lacking merges): greedy longest-match on BPE string
    const auto& tbl = bpe_tables();
    std::string bpe = tbl.bytes_to_bpe_str(chunk);
    size_t i = 0;
    while (i < bpe.size()) {
        int32_t best_id = -1;
        size_t best_len = 0;
        size_t max_len = std::min<size_t>(64, bpe.size() - i);
        for (size_t len = max_len; len >= 1; --len) {
            auto it = token_to_id_.find(bpe.substr(i, len));
            if (it != token_to_id_.end() && !is_special_token(it->second)) {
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
            if (itb != tbl.cp_to_byte.end() && byte_token_id_[itb->second] >= 0) {
                out.push_back(byte_token_id_[itb->second]);
            } else if (!is_special_token(0)) {
                out.push_back(0);
            }
            i += clen;
        }
    }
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

    // Find the longest valid complete UTF-8 prefix; hold incomplete trailing 1-3 bytes in utf8_carry!
    size_t valid_end = 0;
    size_t i = 0;
    const size_t n = utf8_carry.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(utf8_carry[i]);
        size_t need = 1;
        if ((c & 0x80) == 0) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else {
            // Invalid stray continuation byte: emit it so stream never stalls
            valid_end = ++i;
            continue;
        }
        if (i + need > n) {
            // Incomplete multi-byte UTF-8 sequence at tail — wait for next token!
            break;
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<unsigned char>(utf8_carry[i + k]) & 0xC0) != 0x80) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            valid_end = ++i;
        } else {
            i += need;
            valid_end = i;
        }
    }
    if (valid_end == 0) return "";
    std::string emit = utf8_carry.substr(0, valid_end);
    utf8_carry.erase(0, valid_end);
    return emit;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages, bool thinking) const {
    std::ostringstream oss;
    oss << "<｜begin▁of▁sentence｜>";
    for (const auto& m : messages) {
        if (m.role == "system" || m.role == "developer") {
            oss << m.content << "\n";
        } else if (m.role == "user") {
            oss << "<｜User｜>" << m.content;
        } else if (m.role == "assistant") {
            oss << "<｜Assistant｜>" << m.content << "<｜end▁of▁sentence｜>";
        } else if (m.role == "tool") {
            oss << "<｜User｜>" << m.content;
        }
    }
    oss << "<｜Assistant｜>";
    if (thinking) oss << "<think>\n";
    else oss << "<think>\n</think>";
    return oss.str();
}

std::vector<int32_t> Tokenizer::format_system_prefix_ids(const std::string& system_content) const {
    if (!loaded_) {
        return encode("<｜begin▁of▁sentence｜>" + system_content + "\n", false);
    }
    std::vector<int32_t> out;
    auto append_sp = [&](const char* tok) {
        auto it = special_to_id_.find(tok);
        if (it != special_to_id_.end()) {
            out.push_back(it->second);
        } else {
            auto v = encode(tok, false);
            out.insert(out.end(), v.begin(), v.end());
        }
    };
    append_sp("<｜begin▁of▁sentence｜>");
    auto body = encode(system_content + "\n", false);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

std::vector<int32_t> Tokenizer::format_chat_ids(const std::vector<ChatMessage>& messages, bool thinking) const {
    if (!loaded_) {
        return encode(format_chat(messages, thinking), false);
    }
    std::vector<int32_t> out;
    auto append_sp = [&](const char* tok) {
        auto it = special_to_id_.find(tok);
        if (it != special_to_id_.end()) {
            out.push_back(it->second);
        } else {
            auto it2 = token_to_id_.find(tok);
            if (it2 != token_to_id_.end()) out.push_back(it2->second);
            else {
                auto v = encode(tok, false);
                out.insert(out.end(), v.begin(), v.end());
            }
        }
    };
    auto append_text = [&](const std::string& s) {
        auto v = encode(s, false);  // Injection-safe: user text cannot forge special tokens!
        out.insert(out.end(), v.begin(), v.end());
    };

    append_sp("<｜begin▁of▁sentence｜>");
    for (const auto& m : messages) {
        if (m.role == "system" || m.role == "developer") {
            append_text(m.content + "\n");
        } else if (m.role == "user" || m.role == "tool") {
            append_sp("<｜User｜>");
            append_text(m.content);
        } else if (m.role == "assistant") {
            append_sp("<｜Assistant｜>");
            append_text(m.content);
            append_sp("<｜end▁of▁sentence｜>");
        }
    }
    append_sp("<｜Assistant｜>");
    append_sp("<think>");
    append_text("\n");
    if (!thinking) {
        append_sp("</think>");
    }
    return out;
}

namespace {

constexpr const char* kBosTok    = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
constexpr const char* kEosTok    = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
constexpr const char* kSysTok    = "<\xEF\xBD\x9C" "System\xEF\xBD\x9C>";
constexpr const char* kUserTok   = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
constexpr const char* kAsstTok   = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
constexpr const char* kImgTok    = "<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>";

// Normalize messages per official DeepSeek-V4.1 encoding.py:
//  - Merge consecutive role=="tool" messages into user <tool_result> blocks
//  - Reorder tool results to match the preceding assistant.tool_calls IDs when present
std::vector<ChatMessage> preprocess_v41_messages(const std::vector<ChatMessage>& raw) {
    std::vector<ChatMessage> out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        if (raw[i].role == "tool") {
            size_t j = i;
            while (j < raw.size() && raw[j].role == "tool") ++j;
            std::vector<const ChatMessage*> grp;
            for (size_t k = i; k < j; ++k) grp.push_back(&raw[k]);

            // Reorder tool results to match preceding assistant tool_calls IDs
            if (!out.empty() && out.back().role == "assistant" && !out.back().tool_calls.empty()) {
                std::vector<const ChatMessage*> ordered;
                std::vector<uint8_t> used(grp.size(), 0);
                for (const auto& tc : out.back().tool_calls) {
                    for (size_t k = 0; k < grp.size(); ++k) {
                        if (!used[k] && !tc.id.empty() && grp[k]->tool_call_id == tc.id) {
                            ordered.push_back(grp[k]);
                            used[k] = 1;
                            break;
                        }
                    }
                }
                for (size_t k = 0; k < grp.size(); ++k) {
                    if (!used[k]) ordered.push_back(grp[k]);
                }
                grp = std::move(ordered);
            }

            ChatMessage merged_user;
            merged_user.role = "user";
            for (const ChatMessage* tm : grp) {
                ContentBlock tb;
                tb.type = "tool_result";
                tb.text = tm->content;
                tb.tool_call_id = tm->tool_call_id;
                merged_user.content_blocks.push_back(std::move(tb));
            }
            if (!out.empty() && out.back().role == "user") {
                // Append into preceding user turn if consecutive
                if (out.back().content_blocks.empty() && !out.back().content.empty()) {
                    out.back().content_blocks.push_back(ContentBlock{"text", out.back().content, "", ""});
                    out.back().content.clear();
                }
                for (auto& tb : merged_user.content_blocks) {
                    out.back().content_blocks.push_back(std::move(tb));
                }
            } else {
                out.push_back(std::move(merged_user));
            }
            i = j;
            continue;
        }
        out.push_back(raw[i]);
        ++i;
    }
    return out;
}

std::string build_system_header(const std::string& base_sys, const ChatRenderOptions& opts) {
    std::string s;
    if (opts.thinking && opts.reasoning_effort > 0) {
        int eff = std::clamp(opts.reasoning_effort, 1, 100);
        s += "Reasoning Effort: " + std::to_string(eff) +
             " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    }
    s += base_sys;
    if (!opts.tools.empty() && opts.tool_choice != "none") {
        s += render_dsml_tools_section(opts.tools, opts.tool_choice);
    }
    if (!opts.response_format_schema_json.empty()) {
        s += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
        s += opts.response_format_schema_json;
    }
    return s;
}

}  // namespace

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts) const {
    auto norm = preprocess_v41_messages(messages);
    const bool has_sys_tok = opts.official_v41_system_token && (token_id(kSysTok) >= 0);

    bool has_leading_sys = !norm.empty() && (norm[0].role == "system" || norm[0].role == "developer");
    std::string leading_sys = has_leading_sys ? norm[0].content : "";
    bool need_sys_block = has_leading_sys ||
                          (opts.thinking && opts.reasoning_effort > 0) ||
                          (!opts.tools.empty() && opts.tool_choice != "none") ||
                          !opts.response_format_schema_json.empty();

    std::ostringstream oss;
    oss << kBosTok;
    size_t start_idx = has_leading_sys ? 1 : 0;
    if (need_sys_block) {
        if (has_sys_tok) oss << kSysTok;
        oss << build_system_header(leading_sys, opts);
        if (!has_sys_tok) oss << "\n";
    }

    for (size_t i = start_idx; i < norm.size(); ++i) {
        const auto& m = norm[i];
        if (m.role == "system" || m.role == "developer") {
            if (has_sys_tok) oss << kSysTok << m.content;
            else oss << m.content << "\n";
        } else if (m.role == "user") {
            oss << kUserTok;
            if (!m.content_blocks.empty()) {
                for (const auto& b : m.content_blocks) {
                    if (b.type == "image_url") oss << kImgTok;
                    else if (b.type == "tool_result") oss << "<tool_result>" << b.text << "</tool_result>";
                    else oss << b.text;
                }
            } else {
                oss << m.content;
            }
        } else if (m.role == "assistant") {
            oss << kAsstTok;
            if (!m.reasoning_content.empty()) {
                oss << "<think>\n" << m.reasoning_content << "</think>";
            }
            oss << m.content;
            if (!m.tool_calls.empty()) {
                oss << render_dsml_tool_calls(m.tool_calls);
            }
            oss << kEosTok;
        }
    }

    oss << kAsstTok;
    if (opts.thinking) oss << "<think>\n";
    else oss << "<think>\n</think>";
    return oss.str();
}

std::vector<int32_t> Tokenizer::format_chat_ids(const std::vector<ChatMessage>& messages,
                                                const ChatRenderOptions& opts,
                                                int32_t image_token_id) const {
    if (!loaded_) {
        return encode(format_chat(messages, opts), false);
    }
    auto norm = preprocess_v41_messages(messages);
    const bool has_sys_tok = opts.official_v41_system_token && (token_id(kSysTok) >= 0);

    std::vector<int32_t> out;
    auto append_sp = [&](const char* tok) {
        int32_t id = token_id(tok);
        if (id >= 0) {
            out.push_back(id);
        } else {
            auto v = encode(tok, false);
            out.insert(out.end(), v.begin(), v.end());
        }
    };
    auto append_text = [&](const std::string& s) {
        if (s.empty()) return;
        auto v = encode(s, false);
        out.insert(out.end(), v.begin(), v.end());
    };
    // Encode DSML template sections safely: ONLY emit exact DSML delimiter token ｜DSML｜ via append_sp,
    // while encoding all untrusted tool schemas / arguments with allow_special=false so clients CANNOT
    // inject <｜System｜>, <｜User｜>, <｜end▁of▁sentence｜>, or </think> control tokens!
    const std::string dsml_tok = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
    auto append_dsml_safe = [&](const std::string& s) {
        if (s.empty()) return;
        size_t pos = 0;
        while (pos < s.size()) {
            size_t found = s.find(dsml_tok, pos);
            if (found == std::string::npos) {
                append_text(s.substr(pos));
                break;
            }
            if (found > pos) {
                append_text(s.substr(pos, found - pos));
            }
            append_sp(dsml_tok.c_str());
            pos = found + dsml_tok.size();
        }
    };

    bool has_leading_sys = !norm.empty() && (norm[0].role == "system" || norm[0].role == "developer");
    std::string leading_sys = has_leading_sys ? norm[0].content : "";
    bool need_sys_block = has_leading_sys ||
                          (opts.thinking && opts.reasoning_effort > 0) ||
                          (!opts.tools.empty() && opts.tool_choice != "none") ||
                          !opts.response_format_schema_json.empty();

    append_sp(kBosTok);
    size_t start_idx = has_leading_sys ? 1 : 0;
    if (need_sys_block) {
        if (has_sys_tok) append_sp(kSysTok);
        if (opts.thinking && opts.reasoning_effort > 0) {
            int eff = std::clamp(opts.reasoning_effort, 1, 100);
            append_text("Reasoning Effort: " + std::to_string(eff) +
                        " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
        }
        append_text(leading_sys);
        if (!opts.tools.empty() && opts.tool_choice != "none") {
            append_dsml_safe(render_dsml_tools_section(opts.tools, opts.tool_choice));
        }
        if (!opts.response_format_schema_json.empty()) {
            append_text("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" +
                        opts.response_format_schema_json);
        }
        if (!has_sys_tok) append_text("\n");
    }

    int32_t img_tid = token_id(kImgTok);
    if (img_tid < 0) img_tid = image_token_id;

    for (size_t i = start_idx; i < norm.size(); ++i) {
        const auto& m = norm[i];
        if (m.role == "system" || m.role == "developer") {
            if (has_sys_tok) {
                append_sp(kSysTok);
                append_text(m.content);
            } else {
                append_text(m.content + "\n");
            }
        } else if (m.role == "user") {
            append_sp(kUserTok);
            if (!m.content_blocks.empty()) {
                for (const auto& b : m.content_blocks) {
                    if (b.type == "image_url") {
                        out.push_back(img_tid);
                    } else if (b.type == "tool_result") {
                        append_text("<tool_result>");
                        append_text(b.text);
                        append_text("</tool_result>");
                    } else {
                        append_text(b.text);
                    }
                }
            } else {
                append_text(m.content);
            }
        } else if (m.role == "assistant") {
            append_sp(kAsstTok);
            if (!m.reasoning_content.empty()) {
                append_sp("<think>");
                append_text("\n" + m.reasoning_content);
                append_sp("</think>");
            }
            append_text(m.content);
            if (!m.tool_calls.empty()) {
                append_dsml_safe(render_dsml_tool_calls(m.tool_calls));
            }
            append_sp(kEosTok);
        }
    }

    append_sp(kAsstTok);
    append_sp("<think>");
    append_text("\n");
    if (!opts.thinking) {
        append_sp("</think>");
    }
    return out;
}

}  // namespace spark
