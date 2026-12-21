#pragma once

#include "spark/json_lite.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace spark {
namespace tok_internal {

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

inline const ByteBpeTables& bpe_tables() {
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

inline bool is_cjk_han_cp(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu) ||
           (cp >= 0x20000u && cp <= 0x2FA1Fu);
}

inline bool is_kana_cp(uint32_t cp) {
    return (cp >= 0x3040u && cp <= 0x30FFu) ||  // Hiragana (3040..309F) + Katakana (30A0..30FF)
           (cp >= 0x31F0u && cp <= 0x31FFu);    // Katakana Phonetic Extensions
}

inline bool is_cjk_or_kana_cp(uint32_t cp) {
    return is_cjk_han_cp(cp) || is_kana_cp(cp);
}

inline bool is_ascii_alpha_cp(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

inline bool is_ascii_punct_cp(uint32_t cp) {
    return (cp >= 0x21u && cp <= 0x2Fu) ||
           (cp >= 0x3Au && cp <= 0x40u) ||
           (cp >= 0x5Bu && cp <= 0x60u) ||
           (cp >= 0x7Bu && cp <= 0x7Eu);
}

inline bool is_newline_cp(uint32_t cp) {
    return cp == '\n' || cp == '\r';
}

inline bool is_whitespace_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
           cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

inline bool is_unicode_number_cp(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u) return true;
    if (cp >= 0x00BCu && cp <= 0x00BEu) return true;
    if (cp >= 0x0660u && cp <= 0x0669u) return true;
    if (cp >= 0x06F0u && cp <= 0x06F9u) return true;
    if (cp >= 0x0966u && cp <= 0x096Fu) return true;
    if (cp >= 0x2150u && cp <= 0x218Fu) return true;
    if (cp >= 0x2460u && cp <= 0x249Bu) return true;
    if (cp >= 0x24EAu && cp <= 0x24FFu) return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
    return false;
}

inline bool is_combining_mark_cp(uint32_t cp) {
    return (cp >= 0x0300u && cp <= 0x036Fu) ||
           (cp >= 0x0483u && cp <= 0x0489u) ||
           (cp >= 0x0591u && cp <= 0x05BDu) ||
           (cp >= 0x064Bu && cp <= 0x065Fu) ||
           (cp >= 0x0900u && cp <= 0x0903u) ||
           (cp >= 0x093Au && cp <= 0x094Fu) ||
           (cp >= 0x0E31u && cp <= 0x0E3Au) ||
           (cp >= 0x0E47u && cp <= 0x0E4Eu) ||
           (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
           (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE00u && cp <= 0xFE0Fu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

inline bool is_punct_or_symbol_cp(uint32_t cp) {
    if (is_ascii_punct_cp(cp)) return true;
    if (cp < 0x80u) return false;
    if (cp >= 0x00A1u && cp <= 0x00BFu) {
        if (cp == 0x00AAu || cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B5u ||
            cp == 0x00B9u || cp == 0x00BAu || (cp >= 0x00BCu && cp <= 0x00BEu)) {
            return false;
        }
        return true;
    }
    if (cp == 0x00D7u || cp == 0x00F7u) return true;
    if (cp == 0x037Eu || cp == 0x0387u || cp == 0x0589u || cp == 0x058Au) return true;
    if ((cp >= 0x2010u && cp <= 0x2027u) || (cp >= 0x2030u && cp <= 0x205Eu)) return true;
    if (cp >= 0x20A0u && cp <= 0x20CFu) return true;
    if (cp >= 0x2100u && cp <= 0x214Fu) return true;
    if (cp >= 0x2190u && cp <= 0x2BFFu) return true;
    if (cp >= 0x3001u && cp <= 0x303Fu) return true;
    if ((cp >= 0xFE10u && cp <= 0xFE19u) || (cp >= 0xFE30u && cp <= 0xFE6Fu)) return true;
    if ((cp >= 0xFF01u && cp <= 0xFF0Fu) || (cp >= 0xFF1Au && cp <= 0xFF20u) ||
        (cp >= 0xFF3Bu && cp <= 0xFF40u) || (cp >= 0xFF5Bu && cp <= 0xFF65u) ||
        (cp >= 0xFFE0u && cp <= 0xFFEEu)) {
        return true;
    }
    if (cp == 0xFFFDu) return true;
    if (cp >= 0x1F000u && cp <= 0x1FAFFu) return true;
    return false;
}

inline bool is_unicode_letter_cp(uint32_t cp) {
    if (is_ascii_alpha_cp(cp)) return true;
    if (cp < 0x80u) return false;
    if (is_cjk_or_kana_cp(cp)) return true;
    if ((cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au)) return true;
    if ((cp >= 0xFF66u && cp <= 0xFF9Fu)) return true;  // Halfwidth Katakana
    if (cp < 0x00A0u || (cp >= 0xE000u && cp <= 0xF8FFu) || cp >= 0xF0000u) return false;
    if (is_whitespace_cp(cp) || is_unicode_number_cp(cp) ||
        is_combining_mark_cp(cp) || is_punct_or_symbol_cp(cp)) {
        return false;
    }
    if (cp >= 0x2000u && cp <= 0x206Fu) return false;  // Format / general punctuation controls
    return true;
}

inline bool is_letter_or_mark_cp(uint32_t cp) {
    return is_unicode_letter_cp(cp) || is_combining_mark_cp(cp);
}

// Fast key-finder inside a JSON object at top level (respects strings & nested braces/brackets)
inline bool find_json_field_value(std::string_view data, size_t obj_start, size_t obj_end,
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

}  // namespace tok_internal
}  // namespace spark
