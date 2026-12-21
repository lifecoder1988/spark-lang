#include "spark/constrained_decoder.hpp"
#include "constrained_decoder_internal.hpp"

#include <algorithm>

namespace spark {

using namespace cd_internal;

void JsonSchemaConstrainedDecoder::start_value_kind(
    const PdaState& cur_st, NodeKind k, int nid, uint8_t ch, std::vector<PdaState>& out) const {
    PdaState ns = cur_st;
    ns.stack.pop_back();
    if (k == NodeKind::Null) {
        if (ch == 'n') {
            Frame f;
            f.kind = FrameKind::Literal;
            f.node_id = nid;
            f.count = 1;
            f.key_buf = "null";
            ns.stack.push_back(std::move(f));
            push_unique_state(out, std::move(ns));
        }
    } else if (k == NodeKind::Boolean) {
        if (ch == 't' || ch == 'f') {
            Frame f;
            f.kind = FrameKind::Literal;
            f.node_id = nid;
            f.count = 1;
            f.key_buf = (ch == 't') ? "true" : "false";
            ns.stack.push_back(std::move(f));
            push_unique_state(out, std::move(ns));
        }
    } else if (k == NodeKind::Integer || k == NodeKind::Number) {
        Frame f;
        f.kind = FrameKind::Number;
        f.node_id = nid;
        if (ch == '-') {
            f.sub = kNumAfterMinus;
            ns.stack.push_back(std::move(f));
            push_unique_state(out, std::move(ns));
        } else if (ch == '0') {
            f.sub = kNumZero;
            ns.stack.push_back(std::move(f));
            push_unique_state(out, std::move(ns));
        } else if (ch >= '1' && ch <= '9') {
            f.sub = kNumIntDigits;
            ns.stack.push_back(std::move(f));
            push_unique_state(out, std::move(ns));
        }
    } else if (k == NodeKind::String && ch == '"') {
        Frame f;
        f.kind = FrameKind::String;
        f.node_id = nid;
        f.sub = kStrNormal;
        ns.stack.push_back(std::move(f));
        push_unique_state(out, std::move(ns));
    } else if (k == NodeKind::Array && ch == '[') {
        Frame f;
        f.kind = FrameKind::Array;
        f.node_id = nid;
        f.sub = kArrAfterOpen;
        ns.stack.push_back(std::move(f));
        push_unique_state(out, std::move(ns));
    } else if (k == NodeKind::Object && ch == '{') {
        Frame f;
        f.kind = FrameKind::Object;
        f.node_id = nid;
        f.sub = kObjAfterOpen;
        ns.stack.push_back(std::move(f));
        push_unique_state(out, std::move(ns));
    } else if (k == NodeKind::ConstLiteral) {
        const std::string& lit = nodes_[nid].literal;
        if (!lit.empty() && static_cast<uint8_t>(lit[0]) == ch) {
            if (lit.size() == 1) {
                push_unique_state(out, std::move(ns));
            } else {
                Frame f;
                f.kind = FrameKind::Literal;
                f.node_id = nid;
                f.count = 1;
                f.key_buf = lit;
                ns.stack.push_back(std::move(f));
                push_unique_state(out, std::move(ns));
            }
        }
    }
}

void JsonSchemaConstrainedDecoder::step_value_frame(
    const PdaState& cur_st, uint8_t ch, void* uvis_ptr, std::vector<PdaState>& out) const {
    if (is_json_ws(ch)) {
        push_unique_state(out, PdaState{cur_st});
        return;
    }
    const Frame& top = cur_st.stack.back();
    const SchemaNode& sn = nodes_[top.node_id];
    if (sn.kind == NodeKind::Any) {
        if (ch == 'n') start_value_kind(cur_st, NodeKind::Null, top.node_id, ch, out);
        else if (ch == 't' || ch == 'f') start_value_kind(cur_st, NodeKind::Boolean, top.node_id, ch, out);
        else if (ch == '-' || (ch >= '0' && ch <= '9')) start_value_kind(cur_st, NodeKind::Number, top.node_id, ch, out);
        else if (ch == '"') start_value_kind(cur_st, NodeKind::String, top.node_id, ch, out);
        else if (ch == '[') start_value_kind(cur_st, NodeKind::Array, top.node_id, ch, out);
        else if (ch == '{') start_value_kind(cur_st, NodeKind::Object, top.node_id, ch, out);
        return;
    }
    if (sn.kind == NodeKind::Union) {
        UnionVisited local_vis;
        UnionVisited* vis = uvis_ptr ? static_cast<UnionVisited*>(uvis_ptr) : &local_vis;
        if (!vis->try_visit(top.node_id)) return;
        for (int cid : sn.children) {
            PdaState sub_st = cur_st;
            sub_st.stack.back().node_id = cid;
            step_state_impl(sub_st, ch, vis, out);
        }
        return;
    }
    start_value_kind(cur_st, sn.kind, top.node_id, ch, out);
}

void JsonSchemaConstrainedDecoder::step_literal_frame(
    const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    if (top.sub == kLitTrailingDone) {
        return;
    }
    if (top.sub == kLitTrailingCr) {
        if (ch == '\n') {
            PdaState ns = cur_st;
            ns.stack.back().sub = kLitTrailingDone;
            push_unique_state(out, std::move(ns));
        }
        return;
    }
    if (top.count < top.key_buf.size() && static_cast<uint8_t>(top.key_buf[top.count]) == ch) {
        PdaState ns = cur_st;
        auto& f = ns.stack.back();
        ++f.count;
        if (f.count == f.key_buf.size()) {
            ns.stack.pop_back();
        }
        push_unique_state(out, std::move(ns));
    }
}

void JsonSchemaConstrainedDecoder::step_string_enum_frame(
    const PdaState& cur_st, const SchemaNode& sn, uint8_t ch, std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    size_t bs = 0;
    for (size_t k = top.key_buf.size(); k > 0 && top.key_buf[k - 1] == '\\'; --k) ++bs;
    const bool escaped_quote = (ch == '"' && (bs & 1u) != 0u);
    if (ch == '"' && !escaped_quote) {
        for (const auto& cand : sn.string_enum) {
            if (cand == top.key_buf) {
                PdaState ns = cur_st;
                ns.stack.pop_back();
                push_unique_state(out, std::move(ns));
                return;
            }
        }
        return;
    }
    std::string next_pfx = top.key_buf;
    next_pfx.push_back(static_cast<char>(ch));
    for (const auto& cand : sn.string_enum) {
        if (cand.size() >= next_pfx.size() && cand.compare(0, next_pfx.size(), next_pfx) == 0) {
            PdaState ns = cur_st;
            ns.stack.back().key_buf = std::move(next_pfx);
            push_unique_state(out, std::move(ns));
            return;
        }
    }
}

void JsonSchemaConstrainedDecoder::step_string_escape_frame(
    const PdaState& cur_st, const SchemaNode& sn, uint8_t ch, std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    if (top.sub == kStrEscape) {
        if (ch == '"' || ch == '\\' || ch == '/' || ch == 'b' ||
            ch == 'f' || ch == 'n' || ch == 'r' || ch == 't') {
            PdaState ns = cur_st;
            auto& f = ns.stack.back();
            f.sub = kStrNormal;
            ++f.count;
            if (sn.max_length < 0 || static_cast<int>(f.count) <= sn.max_length) {
                push_unique_state(out, std::move(ns));
            }
        } else if (ch == 'u') {
            PdaState ns = cur_st;
            auto& f = ns.stack.back();
            f.sub = kStrHex1;
            f.matched_prop = 0;
            push_unique_state(out, std::move(ns));
        }
        return;
    }
    if (top.sub >= kStrHex1 && top.sub <= kStrHex4) {
        int h = hex_nibble(ch);
        if (h < 0) return;
        uint16_t acc = static_cast<uint16_t>(
            (static_cast<uint16_t>(top.matched_prop) << 4) | static_cast<uint16_t>(h));
        if (top.sub == kStrHex2 && acc >= 0xDCu && acc <= 0xDFu) {
            return;  // Reject lone low surrogate U+DC00..U+DFFF immediately!
        }
        PdaState ns = cur_st;
        auto& f = ns.stack.back();
        if (top.sub == kStrHex4) {
            if (acc >= 0xD800u && acc <= 0xDBFFu) {
                // High surrogate MUST be followed by \uDC00..\uDFFF (1 combined codepoint)
                f.matched_prop = -1;
                f.sub = kStrNeedLowSlash;
            } else if (acc >= 0xDC00u && acc <= 0xDFFFu) {
                return;
            } else {
                f.matched_prop = -1;
                f.sub = kStrNormal;
                ++f.count;
                if (sn.max_length >= 0 && static_cast<int>(f.count) > sn.max_length) return;
            }
        } else {
            f.matched_prop = static_cast<int16_t>(acc);
            ++f.sub;
        }
        push_unique_state(out, std::move(ns));
        return;
    }
    if (top.sub == kStrNeedLowSlash) {
        if (ch != '\\') return;
        PdaState ns = cur_st;
        ns.stack.back().sub = kStrNeedLowU;
        push_unique_state(out, std::move(ns));
        return;
    }
    if (top.sub == kStrNeedLowU) {
        if (ch != 'u') return;
        PdaState ns = cur_st;
        ns.stack.back().sub = kStrLowHex1;
        push_unique_state(out, std::move(ns));
        return;
    }
    if (top.sub == kStrLowHex1) {
        if (ch != 'd' && ch != 'D') return;
        PdaState ns = cur_st;
        ns.stack.back().sub = kStrLowHex2;
        push_unique_state(out, std::move(ns));
        return;
    }
    if (top.sub == kStrLowHex2) {
        int h = hex_nibble(ch);
        if (h < 12 || h > 15) return;  // Must be 0xDC..0xDF
        PdaState ns = cur_st;
        ns.stack.back().sub = kStrLowHex3;
        push_unique_state(out, std::move(ns));
        return;
    }
    if (top.sub == kStrLowHex3) {
        if (hex_nibble(ch) < 0) return;
        PdaState ns = cur_st;
        ns.stack.back().sub = kStrLowHex4;
        push_unique_state(out, std::move(ns));
        return;
    }
    if (top.sub == kStrLowHex4) {
        if (hex_nibble(ch) < 0) return;
        PdaState ns = cur_st;
        auto& f = ns.stack.back();
        f.sub = kStrNormal;
        ++f.count;  // Entire UTF-16 surrogate pair counts as 1 Unicode codepoint!
        if (sn.max_length >= 0 && static_cast<int>(f.count) > sn.max_length) return;
        push_unique_state(out, std::move(ns));
    }
}

void JsonSchemaConstrainedDecoder::step_string_frame(
    const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    const SchemaNode& sn = nodes_[top.node_id];
    if (!sn.string_enum.empty()) {
        step_string_enum_frame(cur_st, sn, ch, out);
        return;
    }
    if (top.sub != kStrNormal) {
        step_string_escape_frame(cur_st, sn, ch, out);
        return;
    }
    if (top.utf8_rem > 0) {
        uint8_t next_u8 = 0;
        if (utf8_step_cont(top.utf8_rem, ch, next_u8)) {
            PdaState ns = cur_st;
            ns.stack.back().utf8_rem = next_u8;
            push_unique_state(out, std::move(ns));
        }
        return;
    }
    if (ch == '"') {
        if (static_cast<int>(top.count) >= sn.min_length) {
            PdaState ns = cur_st;
            ns.stack.pop_back();
            push_unique_state(out, std::move(ns));
        }
        return;
    }
    if (ch < 0x20u) return;  // Unescaped control char forbidden by RFC 8259
    if (sn.max_length >= 0 && static_cast<int>(top.count) >= sn.max_length) return;
    if (ch == '\\') {
        PdaState ns = cur_st;
        ns.stack.back().sub = kStrEscape;
        push_unique_state(out, std::move(ns));
        return;
    }
    uint8_t next_u8 = 0;
    if (utf8_start_lead(ch, next_u8)) {
        PdaState ns = cur_st;
        ns.stack.back().utf8_rem = next_u8;
        ++ns.stack.back().count;
        push_unique_state(out, std::move(ns));
    }
}

void JsonSchemaConstrainedDecoder::step_number_frame(
    const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    const bool is_int = (nodes_[top.node_id].kind == NodeKind::Integer);
    bool can_end = (top.sub == kNumZero || top.sub == kNumIntDigits ||
                    top.sub == kNumFracDigits || top.sub == kNumExpDigits);
    bool stayed = false;
    PdaState ns = cur_st;
    auto& f = ns.stack.back();

    if (top.sub == kNumAfterMinus) {
        if (ch == '0') { f.sub = kNumZero; stayed = true; }
        else if (ch >= '1' && ch <= '9') { f.sub = kNumIntDigits; stayed = true; }
    } else if (top.sub == kNumZero) {
        if (!is_int && ch == '.') { f.sub = kNumDot; stayed = true; }
        else if (!is_int && (ch == 'e' || ch == 'E')) { f.sub = kNumExpSign; stayed = true; }
    } else if (top.sub == kNumIntDigits) {
        if (ch >= '0' && ch <= '9') { stayed = true; }
        else if (!is_int && ch == '.') { f.sub = kNumDot; stayed = true; }
        else if (!is_int && (ch == 'e' || ch == 'E')) { f.sub = kNumExpSign; stayed = true; }
    } else if (top.sub == kNumDot) {
        if (ch >= '0' && ch <= '9') { f.sub = kNumFracDigits; stayed = true; }
    } else if (top.sub == kNumFracDigits) {
        if (ch >= '0' && ch <= '9') { stayed = true; }
        else if (ch == 'e' || ch == 'E') { f.sub = kNumExpSign; stayed = true; }
    } else if (top.sub == kNumExpSign) {
        if (ch == '+' || ch == '-') { f.sub = kNumExpNeedDig; stayed = true; }
        else if (ch >= '0' && ch <= '9') { f.sub = kNumExpDigits; stayed = true; }
    } else if (top.sub == kNumExpNeedDig) {
        if (ch >= '0' && ch <= '9') { f.sub = kNumExpDigits; stayed = true; }
    } else if (top.sub == kNumExpDigits) {
        if (ch >= '0' && ch <= '9') { stayed = true; }
    }

    if (stayed) {
        push_unique_state(out, std::move(ns));
        return;
    }
    if (can_end && (is_json_ws(ch) || ch == ',' || ch == '}' || ch == ']')) {
        PdaState popped = cur_st;
        popped.stack.pop_back();
        step_state_impl(popped, ch, nullptr, out);
    }
}

void JsonSchemaConstrainedDecoder::step_array_frame(
    const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    const SchemaNode& sn = nodes_[top.node_id];
    int items_nid = (sn.kind == NodeKind::Array && sn.items_node >= 0) ? sn.items_node : top.node_id;
    int min_items = (sn.kind == NodeKind::Array) ? sn.min_items : 0;
    int max_items = (sn.kind == NodeKind::Array) ? sn.max_items : -1;

    if (is_json_ws(ch)) {
        push_unique_state(out, PdaState{cur_st});
        return;
    }
    if (top.sub == kArrAfterOpen) {
        if (ch == ']') {
            if (static_cast<int>(top.count) >= min_items) {
                PdaState ns = cur_st;
                ns.stack.pop_back();
                push_unique_state(out, std::move(ns));
            }
            return;
        }
        if (max_items >= 0 && static_cast<int>(top.count) >= max_items) return;
        PdaState ns = cur_st;
        ns.stack.back().sub = kArrAfterValue;
        ++ns.stack.back().count;
        Frame vf;
        vf.kind = FrameKind::Value;
        vf.node_id = items_nid;
        ns.stack.push_back(std::move(vf));
        step_state_impl(ns, ch, nullptr, out);
        return;
    }
    if (top.sub == kArrAfterValue) {
        if (ch == ']') {
            if (static_cast<int>(top.count) >= min_items) {
                PdaState ns = cur_st;
                ns.stack.pop_back();
                push_unique_state(out, std::move(ns));
            }
            return;
        }
        if (ch == ',') {
            if (max_items >= 0 && static_cast<int>(top.count) >= max_items) return;
            PdaState ns = cur_st;
            ns.stack.back().sub = kArrAfterComma;
            push_unique_state(out, std::move(ns));
        }
        return;
    }
    if (top.sub == kArrAfterComma) {
        PdaState ns = cur_st;
        ns.stack.back().sub = kArrAfterValue;
        ++ns.stack.back().count;
        Frame vf;
        vf.kind = FrameKind::Value;
        vf.node_id = items_nid;
        ns.stack.push_back(std::move(vf));
        step_state_impl(ns, ch, nullptr, out);
    }
}

void JsonSchemaConstrainedDecoder::step_object_in_key(
    const PdaState& cur_st, const SchemaNode& sn, size_t max_key_bytes, uint8_t ch, std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    const bool is_any_obj = (sn.kind != NodeKind::Object);
    const bool allow_add = is_any_obj ? true : sn.allow_additional;

    if (top.utf8_rem > 0) {
        uint8_t next_u8 = 0;
        if (!utf8_step_cont(top.utf8_rem, ch, next_u8)) return;
        if (top.key_buf.size() >= max_key_bytes) return;
        PdaState ns = cur_st;
        auto& f = ns.stack.back();
        f.utf8_rem = next_u8;
        f.key_buf.push_back(static_cast<char>(ch));
        if (!allow_add && !is_any_obj && !obj_closed_prefix_ok(sn, f.seen_mask, f.key_buf)) return;
        push_unique_state(out, std::move(ns));
        return;
    }
    if (ch == '"') {
        PdaState ns = cur_st;
        auto& f = ns.stack.back();
        f.sub = kObjAfterKey;
        f.count = 0;
        f.matched_prop = -1;
        if (!is_any_obj) {
            bool matched = false;
            for (size_t i = 0; i < sn.props.size() && i < 64; ++i) {
                if (sn.props[i].name == f.key_buf) {
                    if ((f.seen_mask & (1ULL << i)) != 0) return;  // Duplicate declared key forbidden!
                    f.seen_mask |= (1ULL << i);
                    f.matched_prop = static_cast<int16_t>(i);
                    matched = true;
                    break;
                }
            }
            if (!allow_add && !matched) return;
        }
        f.key_buf.clear();
        push_unique_state(out, std::move(ns));
        return;
    }
    if (ch < 0x20u) return;
    if (ch == '\\') {
        if (top.key_buf.size() >= max_key_bytes) return;
        if (!allow_add && !is_any_obj &&
            !obj_closed_u16_prefix_ok(sn, top.seen_mask, top.key_buf, 0, 0, false, 0)) {
            return;
        }
        PdaState ns = cur_st;
        ns.stack.back().sub = kObjKeyEscape;
        ns.stack.back().count = 0;
        push_unique_state(out, std::move(ns));
        return;
    }
    uint8_t next_u8 = 0;
    if (utf8_start_lead(ch, next_u8)) {
        if (top.key_buf.size() >= max_key_bytes) return;
        PdaState ns = cur_st;
        auto& f = ns.stack.back();
        f.utf8_rem = next_u8;
        f.key_buf.push_back(static_cast<char>(ch));
        if (!allow_add && !is_any_obj && !obj_closed_prefix_ok(sn, f.seen_mask, f.key_buf)) return;
        push_unique_state(out, std::move(ns));
    }
}

void JsonSchemaConstrainedDecoder::step_object_key_escape(const PdaState& cur_st,
                                                          const SchemaNode& sn,
                                                          size_t max_key_bytes,
                                                          uint8_t ch,
                                                          std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    const bool is_any_obj = (sn.kind != NodeKind::Object);
    const bool allow_add = is_any_obj ? true : sn.allow_additional;

    if (top.sub == kObjKeyEscape) {
        char decoded = 0;
        bool is_single_esc = true;
        switch (ch) {
            case '"':  decoded = '"'; break;
            case '\\': decoded = '\\'; break;
            case '/':  decoded = '/'; break;
            case 'b':  decoded = '\b'; break;
            case 'f':  decoded = '\f'; break;
            case 'n':  decoded = '\n'; break;
            case 'r':  decoded = '\r'; break;
            case 't':  decoded = '\t'; break;
            case 'u':  is_single_esc = false; break;
            default:   return;
        }
        if (is_single_esc) {
            if (top.key_buf.size() >= max_key_bytes) return;
            PdaState ns = cur_st;
            auto& f = ns.stack.back();
            f.sub = kObjInKey;
            f.key_buf.push_back(decoded);
            if (!allow_add && !is_any_obj && !obj_closed_prefix_ok(sn, f.seen_mask, f.key_buf)) return;
            push_unique_state(out, std::move(ns));
        } else {
            if (!allow_add && !is_any_obj &&
                !obj_closed_u16_prefix_ok(sn, top.seen_mask, top.key_buf, 0, 0, false, 0)) {
                return;
            }
            PdaState ns = cur_st;
            ns.stack.back().sub = kObjKeyHex1;
            ns.stack.back().count = 0;
            push_unique_state(out, std::move(ns));
        }
        return;
    }

    int h = hex_nibble(ch);
    if (h < 0) return;
    int nibbles = static_cast<int>(top.sub - kObjKeyHex1) + 1;
    uint16_t acc = static_cast<uint16_t>(((top.count & 0xFFFFu) << 4) | static_cast<uint32_t>(h));
    if (top.sub == kObjKeyHex2 && acc >= 0xDCu && acc <= 0xDFu) {
        return;  // Reject lone low surrogate U+DC00..U+DFFF
    }
    if (!allow_add && !is_any_obj &&
        !obj_closed_u16_prefix_ok(sn, top.seen_mask, top.key_buf, acc, nibbles, false, 0)) {
        return;
    }
    PdaState ns = cur_st;
    auto& f = ns.stack.back();
    if (top.sub == kObjKeyHex4) {
        if (acc >= 0xD800u && acc <= 0xDBFFu) {
            f.count = static_cast<uint32_t>(acc - 0xD800u) << 16;
            f.sub = kObjKeyNeedLowSlash;
        } else if (acc >= 0xDC00u && acc <= 0xDFFFu) {
            return;
        } else {
            append_utf8_codepoint(f.key_buf, acc);
            if (f.key_buf.size() > max_key_bytes) return;
            if (!allow_add && !is_any_obj && !obj_closed_prefix_ok(sn, f.seen_mask, f.key_buf)) return;
            f.count = 0;
            f.sub = kObjInKey;
        }
    } else {
        f.count = acc;
        ++f.sub;
    }
    push_unique_state(out, std::move(ns));
}

void JsonSchemaConstrainedDecoder::step_object_key_low_surr(const PdaState& cur_st,
                                                            const SchemaNode& sn,
                                                            size_t max_key_bytes,
                                                            uint8_t ch,
                                                            std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    const bool is_any_obj = (sn.kind != NodeKind::Object);
    const bool allow_add = is_any_obj ? true : sn.allow_additional;

    if (top.sub == kObjKeyNeedLowSlash) {
        if (ch != '\\') return;
        PdaState ns = cur_st;
        ns.stack.back().sub = kObjKeyNeedLowU;
        push_unique_state(out, std::move(ns));
        return;
    }
    if (top.sub == kObjKeyNeedLowU) {
        if (ch != 'u') return;
        PdaState ns = cur_st;
        ns.stack.back().sub = kObjKeyLowHex1;
        ns.stack.back().count &= 0xFFFF0000u;
        push_unique_state(out, std::move(ns));
        return;
    }
    int h = hex_nibble(ch);
    if (h < 0) return;
    if (top.sub == kObjKeyLowHex1 && h != 13) return;
    if (top.sub == kObjKeyLowHex2 && (h < 12 || h > 15)) return;
    int nibbles = static_cast<int>(top.sub - kObjKeyLowHex1) + 1;
    uint16_t high_ten = static_cast<uint16_t>((top.count >> 16) & 0x3FFu);
    uint16_t acc = static_cast<uint16_t>(((top.count & 0xFFFFu) << 4) | static_cast<uint32_t>(h));
    if (!allow_add && !is_any_obj &&
        !obj_closed_u16_prefix_ok(sn, top.seen_mask, top.key_buf, acc, nibbles, true, high_ten)) {
        return;
    }
    PdaState ns = cur_st;
    auto& f = ns.stack.back();
    if (top.sub == kObjKeyLowHex4) {
        uint32_t cp = 0x10000u + (static_cast<uint32_t>(high_ten) << 10) +
                      static_cast<uint32_t>(acc - 0xDC00u);
        append_utf8_codepoint(f.key_buf, cp);
        if (f.key_buf.size() > max_key_bytes) return;
        if (!allow_add && !is_any_obj && !obj_closed_prefix_ok(sn, f.seen_mask, f.key_buf)) return;
        f.count = 0;
        f.sub = kObjInKey;
    } else {
        f.count = (f.count & 0xFFFF0000u) | acc;
        ++f.sub;
    }
    push_unique_state(out, std::move(ns));
}

void JsonSchemaConstrainedDecoder::step_object_frame(const PdaState& cur_st,
                                                     uint8_t ch,
                                                     std::vector<PdaState>& out) const {
    const Frame& top = cur_st.stack.back();
    const SchemaNode& sn = nodes_[top.node_id];
    const bool is_any_obj = (sn.kind != NodeKind::Object);
    const bool allow_add = is_any_obj ? true : sn.allow_additional;

    size_t max_prop_len = 0;
    if (!is_any_obj) {
        for (const auto& p : sn.props) {
            if (p.name.size() > max_prop_len) max_prop_len = p.name.size();
        }
    }
    const size_t max_key_bytes = std::max<size_t>(4096, max_prop_len + 16);

    if (top.sub == kObjAfterOpen || top.sub == kObjAfterComma) {
        if (is_json_ws(ch)) {
            push_unique_state(out, PdaState{cur_st});
            return;
        }
        if (ch == '}' && top.sub == kObjAfterOpen) {
            if (obj_all_required_seen(sn, is_any_obj, top.seen_mask)) {
                PdaState ns = cur_st;
                ns.stack.pop_back();
                push_unique_state(out, std::move(ns));
            }
            return;
        }
        if (ch == '"') {
            if (!allow_add && !obj_has_unseen_known_prop(sn, is_any_obj, top.seen_mask)) return;
            PdaState ns = cur_st;
            auto& f = ns.stack.back();
            f.sub = kObjInKey;
            f.utf8_rem = kUtf8None;
            f.count = 0;
            f.matched_prop = -1;
            f.key_buf.clear();
            push_unique_state(out, std::move(ns));
        }
        return;
    }

    if (top.sub == kObjInKey) {
        step_object_in_key(cur_st, sn, max_key_bytes, ch, out);
        return;
    }
    if (top.sub >= kObjKeyEscape && top.sub <= kObjKeyHex4) {
        step_object_key_escape(cur_st, sn, max_key_bytes, ch, out);
        return;
    }
    if (top.sub >= kObjKeyNeedLowSlash && top.sub <= kObjKeyLowHex4) {
        step_object_key_low_surr(cur_st, sn, max_key_bytes, ch, out);
        return;
    }

    if (top.sub == kObjAfterKey) {
        if (is_json_ws(ch)) {
            push_unique_state(out, PdaState{cur_st});
            return;
        }
        if (ch == ':') {
            PdaState ns = cur_st;
            auto& f = ns.stack.back();
            f.sub = kObjAfterValue;
            int val_nid = top.node_id;
            if (!is_any_obj) {
                if (f.matched_prop >= 0 && static_cast<size_t>(f.matched_prop) < sn.props.size()) {
                    val_nid = sn.props[f.matched_prop].node_id;
                } else if (sn.additional_node >= 0) {
                    val_nid = sn.additional_node;
                }
            }
            Frame vf;
            vf.kind = FrameKind::Value;
            vf.node_id = val_nid;
            ns.stack.push_back(std::move(vf));
            push_unique_state(out, std::move(ns));
        }
        return;
    }

    if (top.sub == kObjAfterValue) {
        if (is_json_ws(ch)) {
            push_unique_state(out, PdaState{cur_st});
            return;
        }
        if (ch == '}') {
            if (obj_all_required_seen(sn, is_any_obj, top.seen_mask)) {
                PdaState ns = cur_st;
                ns.stack.pop_back();
                push_unique_state(out, std::move(ns));
            }
            return;
        }
        if (ch == ',') {
            if (!allow_add && !obj_has_unseen_known_prop(sn, is_any_obj, top.seen_mask)) return;
            PdaState ns = cur_st;
            ns.stack.back().sub = kObjAfterComma;
            push_unique_state(out, std::move(ns));
        }
    }
}

void JsonSchemaConstrainedDecoder::step_state_impl(
    const PdaState& cur_st, uint8_t ch, void* uvis_ptr, std::vector<PdaState>& out) const {
    // Completed root JSON value: cap trailing whitespace to at most 1 newline (or CRLF / single space/tab)
    if (cur_st.stack.empty()) {
        if (ch == '\r') {
            PdaState ns = cur_st;
            Frame tf;
            tf.kind = FrameKind::Literal;
            tf.node_id = -1;
            tf.sub = kLitTrailingCr;
            ns.stack.push_back(std::move(tf));
            push_unique_state(out, std::move(ns));
        } else if (is_json_ws(ch)) {
            PdaState ns = cur_st;
            Frame tf;
            tf.kind = FrameKind::Literal;
            tf.node_id = -1;
            tf.sub = kLitTrailingDone;
            ns.stack.push_back(std::move(tf));
            push_unique_state(out, std::move(ns));
        }
        return;
    }

    switch (cur_st.stack.back().kind) {
        case FrameKind::Value:   step_value_frame(cur_st, ch, uvis_ptr, out); break;
        case FrameKind::Literal: step_literal_frame(cur_st, ch, out); break;
        case FrameKind::String:  step_string_frame(cur_st, ch, out); break;
        case FrameKind::Number:  step_number_frame(cur_st, ch, out); break;
        case FrameKind::Array:   step_array_frame(cur_st, ch, out); break;
        case FrameKind::Object:  step_object_frame(cur_st, ch, out); break;
    }
}

void JsonSchemaConstrainedDecoder::step_byte_state(
    const PdaState& st, uint8_t b, std::vector<PdaState>& out) const {
    step_state_impl(st, b, nullptr, out);
}

bool JsonSchemaConstrainedDecoder::step_bytes_all(
    const std::vector<PdaState>& cur, std::string_view bytes, std::vector<PdaState>& next) const {
    if (cur.empty()) return false;
    std::vector<PdaState> a = cur;
    std::vector<PdaState> b_vec;
    for (unsigned char ch : bytes) {
        b_vec.clear();
        for (const auto& st : a) {
            step_byte_state(st, ch, b_vec);
            if (b_vec.size() >= kMaxActivePdaStates) break;
        }
        if (b_vec.empty()) return false;
        a.swap(b_vec);
    }
    next = std::move(a);
    return !next.empty();
}

}  // namespace spark
