#pragma once

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace spark {

// Strict RFC 8259 + RFC 3629 UTF-8 JSON string escaping (escapes control bytes 0x00..0x1F as \u00XX
// and replaces any ill-formed UTF-8 byte sequences with U+FFFD so emitted JSON is always valid UTF-8).
inline std::string json_escape(std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 16);
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            ++i;
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        out += "\\u00";
                        out.push_back(kHex[(c >> 4) & 0x0F]);
                        out.push_back(kHex[c & 0x0F]);
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
            continue;
        }
        // Validate multi-byte UTF-8 sequence per RFC 3629
        size_t need = 0;
        bool ok = false;
        if (c >= 0xC2u && c <= 0xDFu && i + 2 <= n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            ok = (c1 >= 0x80u && c1 <= 0xBFu);
            need = 2;
        } else if (c >= 0xE0u && c <= 0xEFu && i + 3 <= n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            bool c1_ok = (c == 0xE0u) ? (c1 >= 0xA0u && c1 <= 0xBFu)
                       : (c == 0xEDu) ? (c1 >= 0x80u && c1 <= 0x9Fu)
                                      : (c1 >= 0x80u && c1 <= 0xBFu);
            ok = c1_ok && (c2 >= 0x80u && c2 <= 0xBFu);
            need = 3;
        } else if (c >= 0xF0u && c <= 0xF4u && i + 4 <= n) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            bool c1_ok = (c == 0xF0u) ? (c1 >= 0x90u && c1 <= 0xBFu)
                       : (c == 0xF4u) ? (c1 >= 0x80u && c1 <= 0x8Fu)
                                      : (c1 >= 0x80u && c1 <= 0xBFu);
            ok = c1_ok && (c2 >= 0x80u && c2 <= 0xBFu) && (c3 >= 0x80u && c3 <= 0xBFu);
            need = 4;
        }
        if (ok) {
            out.append(s.data() + i, need);
            i += need;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

inline void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        // Replacement character U+FFFD
        out += "\xEF\xBF\xBD";
    }
}

struct JsonValue {
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    double double_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Int || type == Type::Double; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    bool is_strict_int(int64_t& out) const {
        if (type == Type::Int) {
            out = int_val;
            return true;
        }
        if (type == Type::Double && std::isfinite(double_val) &&
            std::trunc(double_val) == double_val &&
            double_val >= -9223372036854775808.0 && double_val < 9223372036854775808.0) {
            out = static_cast<int64_t>(double_val);
            return true;
        }
        return false;
    }

    int64_t as_int(int64_t def = 0) const {
        if (type == Type::Int) return int_val;
        if (type == Type::Double && std::isfinite(double_val) &&
            double_val >= -9223372036854775808.0 && double_val < 9223372036854775808.0) {
            return static_cast<int64_t>(double_val);
        }
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type == Type::Double) return double_val;
        if (type == Type::Int) return static_cast<double>(int_val);
        return def;
    }
    bool as_bool(bool def = false) const {
        return (type == Type::Bool) ? bool_val : def;
    }
    const std::string& as_string() const { return str_val; }

    const JsonValue* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = obj_val.find(key);
        return (it == obj_val.end()) ? nullptr : &it->second;
    }
};

// Serialize a JsonValue back to compact RFC 8259 JSON.
inline std::string json_stringify(const JsonValue& v) {
    switch (v.type) {
        case JsonValue::Type::Null:
            return "null";
        case JsonValue::Type::Bool:
            return v.bool_val ? "true" : "false";
        case JsonValue::Type::Int:
            return std::to_string(v.int_val);
        case JsonValue::Type::Double: {
            if (!std::isfinite(v.double_val)) return "null";
            std::ostringstream oss;
            oss.imbue(std::locale::classic());
            oss << std::setprecision(17) << v.double_val;
            return oss.str();
        }
        case JsonValue::Type::String:
            return "\"" + json_escape(v.str_val) + "\"";
        case JsonValue::Type::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i) out.push_back(',');
                out += json_stringify(v.arr_val[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonValue::Type::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& [k, val] : v.obj_val) {
                if (!first) out.push_back(',');
                first = false;
                out.push_back('"');
                out += json_escape(k);
                out += "\":";
                out += json_stringify(val);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

class JsonParser {
public:
    static constexpr int kMaxDepth = 64;
    static constexpr size_t kMaxNodes = 262144;

    static bool parse(std::string_view src, JsonValue& out, std::string* err = nullptr) {
        JsonParser p(src);
        p.skip_ws();
        if (!p.parse_value(out, 0)) {
            if (err) *err = p.error_;
            return false;
        }
        p.skip_ws();
        if (p.pos_ != p.src_.size()) {
            if (err) *err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

    // Parse a single JSON string starting at src[pos] == '"', advancing pos past the closing '"'.
    static bool parse_string_at(std::string_view src, size_t& pos, std::string& out, std::string* err = nullptr) {
        JsonParser p(src);
        p.pos_ = pos;
        if (!p.parse_string(out)) {
            if (err) *err = p.error_;
            return false;
        }
        pos = p.pos_;
        return true;
    }

private:
    explicit JsonParser(std::string_view s) : src_(s) {}

    void skip_ws() {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    bool fail(const char* msg) {
        error_ = msg;
        return false;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > src_.size()) return fail("truncated \\uXXXX escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(src_[pos_ + i]);
            if (h < 0) return fail("invalid hex digit in \\uXXXX escape");
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        pos_ += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return fail("expected '\"'");
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) return fail("unescaped control character in JSON string");
            if (c == '\\') {
                if (pos_ >= src_.size()) return fail("truncated escape sequence");
                char esc = src_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        // Decode UTF-16 surrogate pair into 4-byte UTF-8 codepoint without consuming non-low surrogates
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                size_t saved_pos = pos_;
                                pos_ += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low)) return false;
                                if (low >= 0xDC00u && low <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                                } else {
                                    pos_ = saved_pos;
                                    cp = 0xFFFDu;
                                }
                            } else {
                                cp = 0xFFFDu;
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            cp = 0xFFFDu;
                        }
                        append_utf8_codepoint(out, cp);
                        break;
                    }
                    default:
                        return fail("invalid JSON escape sequence");
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        return fail("unterminated JSON string");
    }

    bool parse_number(JsonValue& out) {
        size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) return fail("invalid number");
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            return fail("invalid number");
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return fail("invalid fractional number");
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return fail("invalid exponent");
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        std::string tmp(src_.substr(start, pos_ - start));
        if (!is_float) {
            char* ep = nullptr;
            errno = 0;
            long long iv = std::strtoll(tmp.c_str(), &ep, 10);
            if (errno == 0 && ep == tmp.c_str() + tmp.size()) {
                out.type = JsonValue::Type::Int;
                out.int_val = static_cast<int64_t>(iv);
                out.double_val = static_cast<double>(iv);
                return true;
            }
        }
        char* ep = nullptr;
        double dv = std::strtod(tmp.c_str(), &ep);
        if (ep != tmp.c_str() + tmp.size() || !std::isfinite(dv)) return fail("number out of range");
        out.type = JsonValue::Type::Double;
        out.double_val = dv;
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kMaxDepth) return fail("JSON nesting depth exceeded");
        if (++node_count_ > kMaxNodes) return fail("JSON value count limit exceeded");
        skip_ws();
        if (pos_ >= src_.size()) return fail("unexpected end of JSON input");
        char c = src_[pos_];
        if (c == 'n') {
            if (src_.substr(pos_, 4) == "null") {
                pos_ += 4;
                out.type = JsonValue::Type::Null;
                return true;
            }
            return fail("invalid literal");
        }
        if (c == 't') {
            if (src_.substr(pos_, 4) == "true") {
                pos_ += 4;
                out.type = JsonValue::Type::Bool;
                out.bool_val = true;
                return true;
            }
            return fail("invalid literal");
        }
        if (c == 'f') {
            if (src_.substr(pos_, 5) == "false") {
                pos_ += 5;
                out.type = JsonValue::Type::Bool;
                out.bool_val = false;
                return true;
            }
            return fail("invalid literal");
        }
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val);
        }
        if (c == '[') {
            ++pos_;
            out.type = JsonValue::Type::Array;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            while (pos_ < src_.size()) {
                JsonValue elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.arr_val.push_back(std::move(elem));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < src_.size() && src_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                return fail("expected ',' or ']' in array");
            }
            return fail("unterminated JSON array");
        }
        if (c == '{') {
            ++pos_;
            out.type = JsonValue::Type::Object;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            while (pos_ < src_.size()) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') return fail("expected ':' after object key");
                ++pos_;
                JsonValue val;
                if (!parse_value(val, depth + 1)) return false;
                out.obj_val[std::move(key)] = std::move(val);
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < src_.size() && src_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                return fail("expected ',' or '}' in object");
            }
            return fail("unterminated JSON object");
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        return fail("unexpected character in JSON");
    }

    std::string_view src_;
    size_t pos_ = 0;
    size_t node_count_ = 0;
    std::string error_;
};

}  // namespace spark
