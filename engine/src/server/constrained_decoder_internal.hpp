#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace spark {
namespace cd_internal {

constexpr int kMaxSchemaDepth = 32;
constexpr size_t kMaxActivePdaStates = 64;
constexpr size_t kMaxCompiledNodes = 4096;

inline bool is_json_ws(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\r' || b == '\n';
}

// Returns true if `s` is valid RFC 3629 UTF-8 containing no control bytes (< 0x20), no '"', and no '\\'.
inline bool check_plain_utf8_json_str_safe(std::string_view s) {
    if (s.empty()) return false;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80u) {
            if (c < 0x20u || c == '"' || c == '\\') return false;
            ++i;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 2 > n) return false;
            uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            if (c1 < 0x80u || c1 > 0xBFu) return false;
            i += 2;
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 3 > n) return false;
            uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            bool c1_ok = (c == 0xE0u) ? (c1 >= 0xA0u && c1 <= 0xBFu)
                       : (c == 0xEDu) ? (c1 >= 0x80u && c1 <= 0x9Fu)
                                      : (c1 >= 0x80u && c1 <= 0xBFu);
            if (!c1_ok || c2 < 0x80u || c2 > 0xBFu) return false;
            i += 3;
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 4 > n) return false;
            uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            uint8_t c3 = static_cast<uint8_t>(s[i + 3]);
            bool c1_ok = (c == 0xF0u) ? (c1 >= 0x90u && c1 <= 0xBFu)
                       : (c == 0xF4u) ? (c1 >= 0x80u && c1 <= 0x8Fu)
                                      : (c1 >= 0x80u && c1 <= 0xBFu);
            if (!c1_ok || c2 < 0x80u || c2 > 0xBFu || c3 < 0x80u || c3 > 0xBFu) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

inline int hex_nibble(uint8_t b) {
    if (b >= '0' && b <= '9') return static_cast<int>(b - '0');
    if (b >= 'a' && b <= 'f') return 10 + static_cast<int>(b - 'a');
    if (b >= 'A' && b <= 'F') return 10 + static_cast<int>(b - 'A');
    return -1;
}

// Incremental RFC 3629 UTF-8 continuation states stored in Frame::utf8_rem
enum Utf8State : uint8_t {
    kUtf8None        = 0,
    kUtf8Need1_80_BF = 1,
    kUtf8Need2_80_BF = 2,
    kUtf8Need2_A0_BF = 3,  // after 0xE0
    kUtf8Need2_80_9F = 4,  // after 0xED (forbids UTF-8 surrogates U+D800..U+DFFF)
    kUtf8Need3_80_BF = 5,  // after 0xF1..0xF3
    kUtf8Need3_90_BF = 6,  // after 0xF0
    kUtf8Need3_80_8F = 7,  // after 0xF4 (forbids > U+10FFFF)
};

inline bool utf8_start_lead(uint8_t b, uint8_t& next_state) {
    if (b < 0x80u) { next_state = kUtf8None; return true; }
    if (b >= 0xC2u && b <= 0xDFu) { next_state = kUtf8Need1_80_BF; return true; }
    if (b == 0xE0u) { next_state = kUtf8Need2_A0_BF; return true; }
    if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) { next_state = kUtf8Need2_80_BF; return true; }
    if (b == 0xEDu) { next_state = kUtf8Need2_80_9F; return true; }
    if (b == 0xF0u) { next_state = kUtf8Need3_90_BF; return true; }
    if (b >= 0xF1u && b <= 0xF3u) { next_state = kUtf8Need3_80_BF; return true; }
    if (b == 0xF4u) { next_state = kUtf8Need3_80_8F; return true; }
    return false;
}

inline bool utf8_step_cont(uint8_t cur_state, uint8_t b, uint8_t& next_state) {
    switch (cur_state) {
        case kUtf8Need1_80_BF:
            if (b >= 0x80u && b <= 0xBFu) { next_state = kUtf8None; return true; }
            return false;
        case kUtf8Need2_80_BF:
            if (b >= 0x80u && b <= 0xBFu) { next_state = kUtf8Need1_80_BF; return true; }
            return false;
        case kUtf8Need2_A0_BF:
            if (b >= 0xA0u && b <= 0xBFu) { next_state = kUtf8Need1_80_BF; return true; }
            return false;
        case kUtf8Need2_80_9F:
            if (b >= 0x80u && b <= 0x9Fu) { next_state = kUtf8Need1_80_BF; return true; }
            return false;
        case kUtf8Need3_80_BF:
            if (b >= 0x80u && b <= 0xBFu) { next_state = kUtf8Need2_80_BF; return true; }
            return false;
        case kUtf8Need3_90_BF:
            if (b >= 0x90u && b <= 0xBFu) { next_state = kUtf8Need2_80_BF; return true; }
            return false;
        case kUtf8Need3_80_8F:
            if (b >= 0x80u && b <= 0x8Fu) { next_state = kUtf8Need2_80_BF; return true; }
            return false;
        default:
            return false;
    }
}

inline uint32_t decode_one_utf8_cp(std::string_view s, size_t pos) {
    uint8_t c = static_cast<uint8_t>(s[pos]);
    if (c < 0x80u) return c;
    if ((c & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        return ((static_cast<uint32_t>(c) & 0x1Fu) << 6) |
               (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu);
    }
    if ((c & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        return ((static_cast<uint32_t>(c) & 0x0Fu) << 12) |
               ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu) << 6) |
               (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2])) & 0x3Fu);
    }
    if ((c & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        return ((static_cast<uint32_t>(c) & 0x07u) << 18) |
               ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1])) & 0x3Fu) << 12) |
               ((static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2])) & 0x3Fu) << 6) |
               (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 3])) & 0x3Fu);
    }
    return c;
}

// Sentinel Literal sub-states capping root trailing whitespace so completed JSON immediately emits EOS
constexpr uint8_t kLitTrailingCr   = 254;
constexpr uint8_t kLitTrailingDone = 255;

// String sub-states (including UTF-16 surrogate pair tracking)
enum StrSub : uint8_t {
    kStrNormal       = 0,
    kStrEscape       = 1,
    kStrHex1         = 2,
    kStrHex2         = 3,
    kStrHex3         = 4,
    kStrHex4         = 5,
    kStrNeedLowSlash = 6,
    kStrNeedLowU     = 7,
    kStrLowHex1      = 8,
    kStrLowHex2      = 9,
    kStrLowHex3      = 10,
    kStrLowHex4      = 11,
};

// Number sub-states
enum NumSub : uint8_t {
    kNumAfterMinus = 0,
    kNumZero       = 1,
    kNumIntDigits  = 2,
    kNumDot        = 3,
    kNumFracDigits = 4,
    kNumExpSign    = 5,
    kNumExpNeedDig = 6,
    kNumExpDigits  = 7,
};

// Array sub-states
enum ArrSub : uint8_t {
    kArrAfterOpen  = 0,
    kArrAfterValue = 1,
    kArrAfterComma = 2,
};

// Object sub-states (with full escape + \uXXXX + surrogate pair decoding into key_buf)
enum ObjSub : uint8_t {
    kObjAfterOpen       = 0,
    kObjAfterComma      = 1,
    kObjInKey           = 2,
    kObjKeyEscape       = 3,
    kObjKeyHex1         = 4,
    kObjKeyHex2         = 5,
    kObjKeyHex3         = 6,
    kObjKeyHex4         = 7,
    kObjKeyNeedLowSlash = 8,
    kObjKeyNeedLowU     = 9,
    kObjKeyLowHex1      = 10,
    kObjKeyLowHex2      = 11,
    kObjKeyLowHex3      = 12,
    kObjKeyLowHex4      = 13,
    kObjAfterKey        = 14,
    kObjAfterColon      = 15,
    kObjAfterValue      = 16,
};

struct UnionVisited {
    uint64_t words[64] = {};
    bool try_visit(int nid) {
        if (nid < 0 || nid >= 4096) return false;
        uint64_t bit = 1ULL << (nid & 63);
        if ((words[nid >> 6] & bit) != 0) return false;
        words[nid >> 6] |= bit;
        return true;
    }
};

}  // namespace cd_internal
}  // namespace spark
