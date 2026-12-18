#include "spark/constrained_decoder.hpp"
#include "spark/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace spark {

namespace {

constexpr int kMaxSchemaDepth = 32;
constexpr size_t kMaxActivePdaStates = 64;

inline bool is_json_ws(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\r' || b == '\n';
}

// Returns true if `s` is valid RFC 3629 UTF-8 containing no control bytes (< 0x20), no '"', and no '\\'.
bool check_plain_utf8_json_str_safe(std::string_view s) {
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

}  // namespace

std::shared_ptr<VocabByteIndex> VocabByteIndex::build(const Tokenizer& tokenizer, int model_vocab_size) {
    auto idx = std::make_shared<VocabByteIndex>();
    int v = std::max(model_vocab_size, tokenizer.vocab_size());
    idx->vocab_size = v;
    idx->token_bytes.resize(static_cast<size_t>(v));
    idx->is_special.assign(static_cast<size_t>(v), 0);
    idx->is_plain_utf8_str_safe.assign(static_cast<size_t>(v), 0);
    idx->utf8_char_len.assign(static_cast<size_t>(v), 0);

    for (int32_t id = 0; id < v; ++id) {
        if (tokenizer.is_special_token(id)) {
            idx->is_special[id] = 1;
            continue;
        }
        std::string b = tokenizer.decode_token(id, true);
        if (b.empty()) continue;
        uint8_t first = static_cast<uint8_t>(b[0]);
        idx->by_first_byte[first].push_back(id);
        if (check_plain_utf8_json_str_safe(b)) {
            idx->is_plain_utf8_str_safe[id] = 1;
            uint32_t cp_cnt = 0;
            for (unsigned char ch : b) {
                if ((ch & 0xC0u) != 0x80u) ++cp_cnt;
            }
            idx->utf8_char_len[id] = static_cast<uint16_t>(std::min<uint32_t>(cp_cnt, 65535u));
        }
        idx->token_bytes[id] = std::move(b);
    }
    return idx;
}

const JsonValue* JsonSchemaConstrainedDecoder::resolve_ref(const std::string& ref, const JsonValue& root_doc) const {
    if (ref.rfind("#/", 0) != 0) return nullptr;
    const JsonValue* cur = &root_doc;
    size_t pos = 2;
    while (pos <= ref.size() && cur != nullptr) {
        size_t slash = ref.find('/', pos);
        std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
        // Unescape JSON Pointer tokens (~1 -> /, ~0 -> ~)
        std::string key;
        key.reserve(seg.size());
        for (size_t i = 0; i < seg.size(); ++i) {
            if (seg[i] == '~' && i + 1 < seg.size()) {
                if (seg[i + 1] == '1') { key.push_back('/'); ++i; continue; }
                if (seg[i + 1] == '0') { key.push_back('~'); ++i; continue; }
            }
            key.push_back(seg[i]);
        }
        cur = cur->find(key);
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return cur;
}

int JsonSchemaConstrainedDecoder::compile_node(const JsonValue& node,
                                               const JsonValue& root_doc,
                                               int depth,
                                               std::unordered_map<const JsonValue*, int>& ref_memo,
                                               std::string* err) {
    static constexpr size_t kMaxCompiledNodes = 4096;
    std::unordered_map<int, const JsonValue*> active_placeholders;

    std::function<int(const JsonValue&, int, const std::vector<const JsonValue*>&)> compile_rec =
        [&](const JsonValue& cur_node,
            int cur_depth,
            const std::vector<const JsonValue*>& unguarded_refs) -> int {
        if (cur_depth > kMaxSchemaDepth) {
            if (err) *err = "JSON Schema nesting depth exceeded";
            return -1;
        }
        if (nodes_.size() >= kMaxCompiledNodes) {
            if (err) *err = "JSON Schema node limit exceeded (max 4096)";
            return -1;
        }
        if (!cur_node.is_object()) {
            int id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Any});
            return id;
        }

        // Handle $ref with pointer memoization AND unguarded left-recursion cycle detection!
        if (const auto* ref_v = cur_node.find("$ref"); ref_v && ref_v->is_string()) {
            const JsonValue* target = resolve_ref(ref_v->str_val, root_doc);
            if (!target) {
                if (err) *err = "Unresolvable JSON Schema $ref: " + ref_v->str_val;
                return -1;
            }
            if (std::find(unguarded_refs.begin(), unguarded_refs.end(), target) != unguarded_refs.end()) {
                if (err) *err = "Unguarded left-recursive JSON Schema $ref cycle: " + ref_v->str_val;
                return -1;
            }
            auto it = ref_memo.find(target);
            if (it != ref_memo.end()) {
                return it->second;
            }
            int placeholder_id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Union});
            ref_memo[target] = placeholder_id;
            active_placeholders[placeholder_id] = target;

            std::vector<const JsonValue*> next_unguarded = unguarded_refs;
            next_unguarded.push_back(target);
            int compiled_id = compile_rec(*target, cur_depth, next_unguarded);
            active_placeholders.erase(placeholder_id);
            if (compiled_id < 0) return -1;

            if (active_placeholders.find(compiled_id) != active_placeholders.end()) {
                nodes_[placeholder_id].kind = NodeKind::Union;
                nodes_[placeholder_id].children = {compiled_id};
            } else {
                nodes_[placeholder_id] = nodes_[compiled_id];
            }
            return placeholder_id;
        }

        // Handle const
        if (const auto* const_v = cur_node.find("const")) {
            int id = static_cast<int>(nodes_.size());
            SchemaNode sn;
            sn.kind = NodeKind::ConstLiteral;
            sn.literal = json_stringify(*const_v);
            nodes_.push_back(std::move(sn));
            return id;
        }

        // Handle enum (reject empty or non-array "enum")
        if (const auto* enum_v = cur_node.find("enum")) {
            if (!enum_v->is_array() || enum_v->arr_val.empty()) {
                if (err) *err = "JSON Schema 'enum' must be a non-empty array";
                return -1;
            }
            bool all_strings = true;
            for (const auto& ev : enum_v->arr_val) {
                if (!ev.is_string()) { all_strings = false; break; }
            }
            if (all_strings) {
                int id = static_cast<int>(nodes_.size());
                SchemaNode sn;
                sn.kind = NodeKind::String;
                for (const auto& ev : enum_v->arr_val) {
                    sn.string_enum.push_back(json_escape(ev.str_val));
                }
                nodes_.push_back(std::move(sn));
                return id;
            }
            int uid = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Union});
            std::vector<int> kids;
            for (const auto& ev : enum_v->arr_val) {
                if (nodes_.size() >= kMaxCompiledNodes) {
                    if (err) *err = "JSON Schema node limit exceeded (max 4096)";
                    return -1;
                }
                int cid = static_cast<int>(nodes_.size());
                SchemaNode c;
                c.kind = NodeKind::ConstLiteral;
                c.literal = json_stringify(ev);
                nodes_.push_back(std::move(c));
                kids.push_back(cid);
            }
            nodes_[uid].children = std::move(kids);
            return uid;
        }

        // Handle anyOf / oneOf (preserve unguarded_refs since combinators consume zero input bytes)
        const JsonValue* union_v = cur_node.find("anyOf");
        if (!union_v) union_v = cur_node.find("oneOf");
        if (union_v) {
            if (!union_v->is_array() || union_v->arr_val.empty()) {
                if (err) *err = "JSON Schema 'anyOf'/'oneOf' must be a non-empty array";
                return -1;
            }
            int uid = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Union});
            std::vector<int> kids;
            for (const auto& sub : union_v->arr_val) {
                int cid = compile_rec(sub, cur_depth + 1, unguarded_refs);
                if (cid < 0) return -1;
                kids.push_back(cid);
            }
            nodes_[uid].children = std::move(kids);
            return uid;
        }

        // Handle type (single string or array of strings like ["string", "null"])
        const JsonValue* type_v = cur_node.find("type");
        if (type_v && type_v->is_array()) {
            if (type_v->arr_val.empty()) {
                if (err) *err = "JSON Schema 'type' array must not be empty";
                return -1;
            }
            int uid = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Union});
            std::vector<int> kids;
            for (const auto& tv : type_v->arr_val) {
                if (!tv.is_string()) continue;
                JsonValue clone = cur_node;
                clone.obj_val["type"] = tv;
                int cid = compile_rec(clone, cur_depth + 1, unguarded_refs);
                if (cid < 0) return -1;
                kids.push_back(cid);
            }
            if (kids.empty()) {
                if (err) *err = "JSON Schema 'type' array contains no valid type strings";
                return -1;
            }
            nodes_[uid].children = std::move(kids);
            return uid;
        }

        std::string tstr;
        if (type_v && type_v->is_string()) {
            tstr = type_v->str_val;
        } else if (cur_node.find("properties") != nullptr) {
            tstr = "object";
        } else if (cur_node.find("items") != nullptr) {
            tstr = "array";
        }

        if (tstr.empty()) {
            int id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Any});
            return id;
        }
        if (tstr == "null") {
            int id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Null});
            return id;
        }
        if (tstr == "boolean") {
            int id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Boolean});
            return id;
        }
        if (tstr == "integer") {
            int id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Integer});
            return id;
        }
        if (tstr == "number") {
            int id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Number});
            return id;
        }
        if (tstr == "string") {
            int id = static_cast<int>(nodes_.size());
            SchemaNode sn;
            sn.kind = NodeKind::String;
            if (const auto* ml = cur_node.find("minLength"); ml && ml->is_number()) {
                sn.min_length = std::max(0, static_cast<int>(ml->as_int(0)));
            }
            if (const auto* xl = cur_node.find("maxLength"); xl && xl->is_number()) {
                sn.max_length = std::max(0, static_cast<int>(xl->as_int(-1)));
            }
            if (sn.max_length >= 0 && sn.min_length > sn.max_length) {
                if (err) *err = "Unsatisfiable JSON Schema string: minLength > maxLength";
                return -1;
            }
            nodes_.push_back(std::move(sn));
            return id;
        }
        if (tstr == "array") {
            int id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Array});
            int items_id = -1;
            // Descending into Array items consumes '[', clearing unguarded left-recursion tracking!
            const std::vector<const JsonValue*> guarded_empty;
            if (const auto* iv = cur_node.find("items"); iv && iv->is_object()) {
                items_id = compile_rec(*iv, cur_depth + 1, guarded_empty);
                if (items_id < 0) return -1;
            } else {
                items_id = static_cast<int>(nodes_.size());
                nodes_.push_back(SchemaNode{NodeKind::Any});
            }
            nodes_[id].items_node = items_id;
            if (const auto* mi = cur_node.find("minItems"); mi && mi->is_number()) {
                nodes_[id].min_items = std::max(0, static_cast<int>(mi->as_int(0)));
            }
            if (const auto* xi = cur_node.find("maxItems"); xi && xi->is_number()) {
                nodes_[id].max_items = std::max(0, static_cast<int>(xi->as_int(-1)));
            }
            if (nodes_[id].max_items >= 0 && nodes_[id].min_items > nodes_[id].max_items) {
                if (err) *err = "Unsatisfiable JSON Schema array: minItems > maxItems";
                return -1;
            }
            return id;
        }
        if (tstr == "object") {
            int id = static_cast<int>(nodes_.size());
            nodes_.push_back(SchemaNode{NodeKind::Object});

            std::vector<std::string> req_names;
            if (const auto* rv = cur_node.find("required"); rv && rv->is_array()) {
                for (const auto& rn : rv->arr_val) {
                    if (rn.is_string()) req_names.push_back(rn.str_val);
                }
            }

            // Descending into Object properties/additionalProperties consumes '{"key":', clearing unguarded set!
            const std::vector<const JsonValue*> guarded_empty;
            std::vector<PropSpec> props;
            if (const auto* pv = cur_node.find("properties"); pv && pv->is_object()) {
                for (const auto& [pname, pschema] : pv->obj_val) {
                    int pnode = compile_rec(pschema, cur_depth + 1, guarded_empty);
                    if (pnode < 0) return -1;
                    bool is_req = std::find(req_names.begin(), req_names.end(), pname) != req_names.end();
                    props.push_back(PropSpec{pname, json_escape(pname), pnode, is_req});
                }
            }
            for (const auto& rn : req_names) {
                bool found = false;
                for (const auto& p : props) {
                    if (p.name == rn) { found = true; break; }
                }
                if (!found) {
                    int any_id = static_cast<int>(nodes_.size());
                    nodes_.push_back(SchemaNode{NodeKind::Any});
                    props.push_back(PropSpec{rn, json_escape(rn), any_id, true});
                }
            }
            if (props.size() > 64) {
                if (err) *err = "JSON Schema object exceeds maximum 64 declared properties";
                return -1;
            }

            bool allow_add = true;
            int add_node = -1;
            if (const auto* av = cur_node.find("additionalProperties")) {
                if (av->is_bool()) {
                    allow_add = av->bool_val;
                } else if (av->is_object()) {
                    allow_add = true;
                    add_node = compile_rec(*av, cur_depth + 1, guarded_empty);
                    if (add_node < 0) return -1;
                }
            }
            if (allow_add && add_node < 0) {
                add_node = static_cast<int>(nodes_.size());
                nodes_.push_back(SchemaNode{NodeKind::Any});
            }

            nodes_[id].props = std::move(props);
            nodes_[id].allow_additional = allow_add;
            nodes_[id].additional_node = add_node;
            return id;
        }

        if (err) *err = "Unsupported JSON Schema type: " + tstr;
        return -1;
    };

    std::vector<const JsonValue*> root_unguarded;
    int root_id = compile_rec(node, depth, root_unguarded);
    if (root_id < 0) return -1;

    // Verify no cyclic Union chains exist anywhere in the compiled graph (catches indirect/mutual cycles too!)
    if (depth == 0) {
        std::vector<uint8_t> color(nodes_.size(), 0);
        std::function<bool(int)> has_union_cycle = [&](int u) -> bool {
            if (u < 0 || static_cast<size_t>(u) >= nodes_.size()) return false;
            if (nodes_[u].kind != NodeKind::Union) return false;
            if (color[u] == 1) return true;
            if (color[u] == 2) return false;
            color[u] = 1;
            for (int c : nodes_[u].children) {
                if (has_union_cycle(c)) return true;
            }
            color[u] = 2;
            return false;
        };
        for (size_t i = 0; i < nodes_.size(); ++i) {
            if (nodes_[i].kind == NodeKind::Union && color[i] == 0) {
                if (has_union_cycle(static_cast<int>(i))) {
                    if (err) *err = "Unguarded left-recursive JSON Schema $ref/combinator cycle";
                    return -1;
                }
            }
        }
    }
    return root_id;
}

bool JsonSchemaConstrainedDecoder::init_json_object(std::shared_ptr<VocabByteIndex> vocab_index,
                                                    int32_t eos_token_id,
                                                    bool wait_for_think_end,
                                                    int32_t think_end_token_id) {
    JsonValue obj;
    obj.type = JsonValue::Type::Object;
    JsonValue t;
    t.type = JsonValue::Type::String;
    t.str_val = "object";
    obj.obj_val["type"] = std::move(t);
    return init_json_schema(obj, std::move(vocab_index), eos_token_id,
                            wait_for_think_end, think_end_token_id, nullptr);
}

bool JsonSchemaConstrainedDecoder::init_json_schema(const JsonValue& schema_root,
                                                    std::shared_ptr<VocabByteIndex> vocab_index,
                                                    int32_t eos_token_id,
                                                    bool wait_for_think_end,
                                                    int32_t think_end_token_id,
                                                    std::string* err) {
    nodes_.clear();
    std::unordered_map<const JsonValue*, int> ref_memo;
    root_node_ = compile_node(schema_root, schema_root, 0, ref_memo, err);
    if (root_node_ < 0) {
        active_ = false;
        return false;
    }
    vocab_ = std::move(vocab_index);
    eos_token_id_ = eos_token_id;
    think_end_token_id_ = think_end_token_id;
    initial_wait_for_think_ = wait_for_think_end && (think_end_token_id >= 0);
    active_ = true;
    reset();
    return true;
}

void JsonSchemaConstrainedDecoder::reset() {
    states_.clear();
    waiting_for_think_end_ = initial_wait_for_think_;
    think_tail_buf_.clear();
    if (!active_) return;
    PdaState init;
    Frame f;
    f.kind = FrameKind::Value;
    f.node_id = root_node_;
    init.stack.push_back(std::move(f));
    states_.push_back(std::move(init));
}

void JsonSchemaConstrainedDecoder::step_byte_state(const PdaState& st,
                                                   uint8_t b,
                                                   std::vector<PdaState>& out) const {
    auto push_unique = [&](PdaState&& ns) {
        if (out.size() >= kMaxActivePdaStates) return;
        for (const auto& ex : out) {
            if (ex == ns) return;
        }
        out.push_back(std::move(ns));
    };

    auto step_impl = [&](auto& self, const PdaState& cur_st, uint8_t ch, UnionVisited* uvis) -> void {
        // Completed root JSON value: cap trailing whitespace to at most 1 newline (or CRLF / single space/tab)
        if (cur_st.stack.empty()) {
            if (ch == '\r') {
                PdaState ns = cur_st;
                Frame tf;
                tf.kind = FrameKind::Literal;
                tf.node_id = -1;
                tf.sub = kLitTrailingCr;
                ns.stack.push_back(std::move(tf));
                push_unique(std::move(ns));
            } else if (is_json_ws(ch)) {
                PdaState ns = cur_st;
                Frame tf;
                tf.kind = FrameKind::Literal;
                tf.node_id = -1;
                tf.sub = kLitTrailingDone;
                ns.stack.push_back(std::move(tf));
                push_unique(std::move(ns));
            }
            return;
        }

        const Frame& top = cur_st.stack.back();

        // ---- Value dispatch ----
        if (top.kind == FrameKind::Value) {
            if (is_json_ws(ch)) {
                push_unique(PdaState{cur_st});
                return;
            }
            const SchemaNode& sn = nodes_[top.node_id];

            auto start_any_or_kind = [&](NodeKind k, int nid) {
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
                        push_unique(std::move(ns));
                    }
                } else if (k == NodeKind::Boolean) {
                    if (ch == 't') {
                        Frame f;
                        f.kind = FrameKind::Literal;
                        f.node_id = nid;
                        f.count = 1;
                        f.key_buf = "true";
                        ns.stack.push_back(std::move(f));
                        push_unique(std::move(ns));
                    } else if (ch == 'f') {
                        Frame f;
                        f.kind = FrameKind::Literal;
                        f.node_id = nid;
                        f.count = 1;
                        f.key_buf = "false";
                        ns.stack.push_back(std::move(f));
                        push_unique(std::move(ns));
                    }
                } else if (k == NodeKind::Integer || k == NodeKind::Number) {
                    Frame f;
                    f.kind = FrameKind::Number;
                    f.node_id = nid;
                    if (ch == '-') {
                        f.sub = kNumAfterMinus;
                        ns.stack.push_back(std::move(f));
                        push_unique(std::move(ns));
                    } else if (ch == '0') {
                        f.sub = kNumZero;
                        ns.stack.push_back(std::move(f));
                        push_unique(std::move(ns));
                    } else if (ch >= '1' && ch <= '9') {
                        f.sub = kNumIntDigits;
                        ns.stack.push_back(std::move(f));
                        push_unique(std::move(ns));
                    }
                } else if (k == NodeKind::String) {
                    if (ch == '"') {
                        Frame f;
                        f.kind = FrameKind::String;
                        f.node_id = nid;
                        f.sub = kStrNormal;
                        ns.stack.push_back(std::move(f));
                        push_unique(std::move(ns));
                    }
                } else if (k == NodeKind::Array) {
                    if (ch == '[') {
                        Frame f;
                        f.kind = FrameKind::Array;
                        f.node_id = nid;
                        f.sub = kArrAfterOpen;
                        ns.stack.push_back(std::move(f));
                        push_unique(std::move(ns));
                    }
                } else if (k == NodeKind::Object) {
                    if (ch == '{') {
                        Frame f;
                        f.kind = FrameKind::Object;
                        f.node_id = nid;
                        f.sub = kObjAfterOpen;
                        ns.stack.push_back(std::move(f));
                        push_unique(std::move(ns));
                    }
                } else if (k == NodeKind::ConstLiteral) {
                    const std::string& lit = nodes_[nid].literal;
                    if (!lit.empty() && static_cast<uint8_t>(lit[0]) == ch) {
                        if (lit.size() == 1) {
                            push_unique(std::move(ns));
                        } else {
                            Frame f;
                            f.kind = FrameKind::Literal;
                            f.node_id = nid;
                            f.count = 1;
                            f.key_buf = lit;
                            ns.stack.push_back(std::move(f));
                            push_unique(std::move(ns));
                        }
                    }
                }
            };

            if (sn.kind == NodeKind::Any) {
                if (ch == 'n') start_any_or_kind(NodeKind::Null, top.node_id);
                else if (ch == 't' || ch == 'f') start_any_or_kind(NodeKind::Boolean, top.node_id);
                else if (ch == '-' || (ch >= '0' && ch <= '9')) start_any_or_kind(NodeKind::Number, top.node_id);
                else if (ch == '"') start_any_or_kind(NodeKind::String, top.node_id);
                else if (ch == '[') start_any_or_kind(NodeKind::Array, top.node_id);
                else if (ch == '{') start_any_or_kind(NodeKind::Object, top.node_id);
                return;
            }
            if (sn.kind == NodeKind::Union) {
                UnionVisited local_vis;
                UnionVisited* vis = uvis ? uvis : &local_vis;
                if (!vis->try_visit(top.node_id)) return;
                for (int cid : sn.children) {
                    PdaState sub_st = cur_st;
                    sub_st.stack.back().node_id = cid;
                    self(self, sub_st, ch, vis);
                }
                return;
            }
            start_any_or_kind(sn.kind, top.node_id);
            return;
        }

        // ---- Literal (true/false/null/const + root trailing-whitespace sentinels) ----
        if (top.kind == FrameKind::Literal) {
            if (top.sub == kLitTrailingDone) {
                return;
            }
            if (top.sub == kLitTrailingCr) {
                if (ch == '\n') {
                    PdaState ns = cur_st;
                    ns.stack.back().sub = kLitTrailingDone;
                    push_unique(std::move(ns));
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
                push_unique(std::move(ns));
            }
            return;
        }

        // ---- String ----
        if (top.kind == FrameKind::String) {
            const SchemaNode& sn = nodes_[top.node_id];
            const bool has_enum = !sn.string_enum.empty();

            if (has_enum) {
                size_t bs = 0;
                for (size_t k = top.key_buf.size(); k > 0 && top.key_buf[k - 1] == '\\'; --k) ++bs;
                const bool escaped_quote = (ch == '"' && (bs & 1u) != 0u);
                if (ch == '"' && !escaped_quote) {
                    for (const auto& cand : sn.string_enum) {
                        if (cand == top.key_buf) {
                            PdaState ns = cur_st;
                            ns.stack.pop_back();
                            push_unique(std::move(ns));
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
                        push_unique(std::move(ns));
                        return;
                    }
                }
                return;
            }

            if (top.sub == kStrEscape) {
                if (ch == '"' || ch == '\\' || ch == '/' || ch == 'b' ||
                    ch == 'f' || ch == 'n' || ch == 'r' || ch == 't') {
                    PdaState ns = cur_st;
                    auto& f = ns.stack.back();
                    f.sub = kStrNormal;
                    ++f.count;
                    if (sn.max_length < 0 || static_cast<int>(f.count) <= sn.max_length) {
                        push_unique(std::move(ns));
                    }
                } else if (ch == 'u') {
                    PdaState ns = cur_st;
                    auto& f = ns.stack.back();
                    f.sub = kStrHex1;
                    f.matched_prop = 0;
                    push_unique(std::move(ns));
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
                push_unique(std::move(ns));
                return;
            }
            if (top.sub == kStrNeedLowSlash) {
                if (ch != '\\') return;
                PdaState ns = cur_st;
                ns.stack.back().sub = kStrNeedLowU;
                push_unique(std::move(ns));
                return;
            }
            if (top.sub == kStrNeedLowU) {
                if (ch != 'u') return;
                PdaState ns = cur_st;
                ns.stack.back().sub = kStrLowHex1;
                push_unique(std::move(ns));
                return;
            }
            if (top.sub == kStrLowHex1) {
                if (ch != 'd' && ch != 'D') return;
                PdaState ns = cur_st;
                ns.stack.back().sub = kStrLowHex2;
                push_unique(std::move(ns));
                return;
            }
            if (top.sub == kStrLowHex2) {
                int h = hex_nibble(ch);
                if (h < 12 || h > 15) return;  // Must be 0xDC..0xDF
                PdaState ns = cur_st;
                ns.stack.back().sub = kStrLowHex3;
                push_unique(std::move(ns));
                return;
            }
            if (top.sub == kStrLowHex3) {
                if (hex_nibble(ch) < 0) return;
                PdaState ns = cur_st;
                ns.stack.back().sub = kStrLowHex4;
                push_unique(std::move(ns));
                return;
            }
            if (top.sub == kStrLowHex4) {
                if (hex_nibble(ch) < 0) return;
                PdaState ns = cur_st;
                auto& f = ns.stack.back();
                f.sub = kStrNormal;
                ++f.count;  // Entire UTF-16 surrogate pair counts as 1 Unicode codepoint!
                if (sn.max_length >= 0 && static_cast<int>(f.count) > sn.max_length) return;
                push_unique(std::move(ns));
                return;
            }

            // kStrNormal
            if (top.utf8_rem > 0) {
                uint8_t next_u8 = 0;
                if (utf8_step_cont(top.utf8_rem, ch, next_u8)) {
                    PdaState ns = cur_st;
                    ns.stack.back().utf8_rem = next_u8;
                    push_unique(std::move(ns));
                }
                return;
            }
            if (ch == '"') {
                if (static_cast<int>(top.count) >= sn.min_length) {
                    PdaState ns = cur_st;
                    ns.stack.pop_back();
                    push_unique(std::move(ns));
                }
                return;
            }
            if (ch < 0x20u) return;  // Unescaped control char forbidden by RFC 8259
            if (sn.max_length >= 0 && static_cast<int>(top.count) >= sn.max_length) return;
            if (ch == '\\') {
                PdaState ns = cur_st;
                ns.stack.back().sub = kStrEscape;
                push_unique(std::move(ns));
                return;
            }
            uint8_t next_u8 = 0;
            if (utf8_start_lead(ch, next_u8)) {
                PdaState ns = cur_st;
                ns.stack.back().utf8_rem = next_u8;
                ++ns.stack.back().count;
                push_unique(std::move(ns));
            }
            return;
        }

        // ---- Number / Integer ----
        if (top.kind == FrameKind::Number) {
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
                push_unique(std::move(ns));
                return;
            }
            if (can_end && (is_json_ws(ch) || ch == ',' || ch == '}' || ch == ']')) {
                PdaState popped = cur_st;
                popped.stack.pop_back();
                self(self, popped, ch, nullptr);
            }
            return;
        }

        // ---- Array ----
        if (top.kind == FrameKind::Array) {
            const SchemaNode& sn = nodes_[top.node_id];
            int items_nid = (sn.kind == NodeKind::Array && sn.items_node >= 0) ? sn.items_node : top.node_id;
            int min_items = (sn.kind == NodeKind::Array) ? sn.min_items : 0;
            int max_items = (sn.kind == NodeKind::Array) ? sn.max_items : -1;

            if (is_json_ws(ch)) {
                push_unique(PdaState{cur_st});
                return;
            }
            if (top.sub == kArrAfterOpen) {
                if (ch == ']') {
                    if (static_cast<int>(top.count) >= min_items) {
                        PdaState ns = cur_st;
                        ns.stack.pop_back();
                        push_unique(std::move(ns));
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
                self(self, ns, ch, nullptr);
                return;
            }
            if (top.sub == kArrAfterValue) {
                if (ch == ']') {
                    if (static_cast<int>(top.count) >= min_items) {
                        PdaState ns = cur_st;
                        ns.stack.pop_back();
                        push_unique(std::move(ns));
                    }
                    return;
                }
                if (ch == ',') {
                    if (max_items >= 0 && static_cast<int>(top.count) >= max_items) return;
                    PdaState ns = cur_st;
                    ns.stack.back().sub = kArrAfterComma;
                    push_unique(std::move(ns));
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
                self(self, ns, ch, nullptr);
                return;
            }
            return;
        }

        // ---- Object ----
        if (top.kind == FrameKind::Object) {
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

            auto all_required_seen = [&](uint64_t mask) -> bool {
                if (is_any_obj) return true;
                for (size_t i = 0; i < sn.props.size() && i < 64; ++i) {
                    if (sn.props[i].required && ((mask & (1ULL << i)) == 0)) return false;
                }
                return true;
            };
            auto has_unseen_known_prop = [&](uint64_t mask) -> bool {
                if (is_any_obj) return true;
                for (size_t i = 0; i < sn.props.size() && i < 64; ++i) {
                    if ((mask & (1ULL << i)) == 0) return true;
                }
                return false;
            };
            auto closed_prefix_ok = [&](uint64_t mask, std::string_view pfx) -> bool {
                for (size_t i = 0; i < sn.props.size() && i < 64; ++i) {
                    if ((mask & (1ULL << i)) != 0) continue;
                    const std::string& nm = sn.props[i].name;
                    if (nm.size() >= pfx.size() && nm.compare(0, pfx.size(), pfx) == 0) return true;
                }
                return false;
            };
            auto closed_u16_prefix_ok = [&](uint64_t mask, std::string_view pfx,
                                            uint16_t acc, int nibbles,
                                            bool is_low_surr, uint16_t high_ten) -> bool {
                for (size_t i = 0; i < sn.props.size() && i < 64; ++i) {
                    if ((mask & (1ULL << i)) != 0) continue;
                    const std::string& nm = sn.props[i].name;
                    if (nm.size() <= pfx.size() || nm.compare(0, pfx.size(), pfx) != 0) continue;
                    uint32_t ncp = decode_one_utf8_cp(nm, pfx.size());
                    if (!is_low_surr) {
                        uint16_t t16 = (ncp <= 0xFFFFu)
                            ? static_cast<uint16_t>(ncp)
                            : static_cast<uint16_t>(0xD800u + ((ncp - 0x10000u) >> 10));
                        if (nibbles == 0 || (t16 >> (16 - 4 * nibbles)) == acc) return true;
                    } else {
                        if (ncp < 0x10000u) continue;
                        if (((ncp - 0x10000u) >> 10) != high_ten) continue;
                        uint16_t t16 = static_cast<uint16_t>(0xDC00u + ((ncp - 0x10000u) & 0x3FFu));
                        if (nibbles == 0 || (t16 >> (16 - 4 * nibbles)) == acc) return true;
                    }
                }
                return false;
            };

            if (top.sub == kObjAfterOpen || top.sub == kObjAfterComma) {
                if (is_json_ws(ch)) {
                    push_unique(PdaState{cur_st});
                    return;
                }
                if (ch == '}' && top.sub == kObjAfterOpen) {
                    if (all_required_seen(top.seen_mask)) {
                        PdaState ns = cur_st;
                        ns.stack.pop_back();
                        push_unique(std::move(ns));
                    }
                    return;
                }
                if (ch == '"') {
                    if (!allow_add && !has_unseen_known_prop(top.seen_mask)) return;
                    PdaState ns = cur_st;
                    auto& f = ns.stack.back();
                    f.sub = kObjInKey;
                    f.utf8_rem = kUtf8None;
                    f.count = 0;
                    f.matched_prop = -1;
                    f.key_buf.clear();
                    push_unique(std::move(ns));
                }
                return;
            }

            if (top.sub == kObjInKey) {
                if (top.utf8_rem > 0) {
                    uint8_t next_u8 = 0;
                    if (!utf8_step_cont(top.utf8_rem, ch, next_u8)) return;
                    if (top.key_buf.size() >= max_key_bytes) return;
                    PdaState ns = cur_st;
                    auto& f = ns.stack.back();
                    f.utf8_rem = next_u8;
                    f.key_buf.push_back(static_cast<char>(ch));
                    if (!allow_add && !is_any_obj && !closed_prefix_ok(f.seen_mask, f.key_buf)) return;
                    push_unique(std::move(ns));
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
                    push_unique(std::move(ns));
                    return;
                }
                if (ch < 0x20u) return;
                if (ch == '\\') {
                    if (top.key_buf.size() >= max_key_bytes) return;
                    if (!allow_add && !is_any_obj &&
                        !closed_u16_prefix_ok(top.seen_mask, top.key_buf, 0, 0, false, 0)) {
                        return;
                    }
                    PdaState ns = cur_st;
                    ns.stack.back().sub = kObjKeyEscape;
                    ns.stack.back().count = 0;
                    push_unique(std::move(ns));
                    return;
                }
                uint8_t next_u8 = 0;
                if (utf8_start_lead(ch, next_u8)) {
                    if (top.key_buf.size() >= max_key_bytes) return;
                    PdaState ns = cur_st;
                    auto& f = ns.stack.back();
                    f.utf8_rem = next_u8;
                    f.key_buf.push_back(static_cast<char>(ch));
                    if (!allow_add && !is_any_obj && !closed_prefix_ok(f.seen_mask, f.key_buf)) return;
                    push_unique(std::move(ns));
                }
                return;
            }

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
                    if (!allow_add && !is_any_obj && !closed_prefix_ok(f.seen_mask, f.key_buf)) return;
                    push_unique(std::move(ns));
                } else {
                    if (!allow_add && !is_any_obj &&
                        !closed_u16_prefix_ok(top.seen_mask, top.key_buf, 0, 0, false, 0)) {
                        return;
                    }
                    PdaState ns = cur_st;
                    ns.stack.back().sub = kObjKeyHex1;
                    ns.stack.back().count = 0;
                    push_unique(std::move(ns));
                }
                return;
            }

            if (top.sub >= kObjKeyHex1 && top.sub <= kObjKeyHex4) {
                int h = hex_nibble(ch);
                if (h < 0) return;
                int nibbles = static_cast<int>(top.sub - kObjKeyHex1) + 1;
                uint16_t acc = static_cast<uint16_t>(((top.count & 0xFFFFu) << 4) | static_cast<uint32_t>(h));
                if (top.sub == kObjKeyHex2 && acc >= 0xDCu && acc <= 0xDFu) {
                    return;  // Reject lone low surrogate U+DC00..U+DFFF
                }
                if (!allow_add && !is_any_obj &&
                    !closed_u16_prefix_ok(top.seen_mask, top.key_buf, acc, nibbles, false, 0)) {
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
                        if (!allow_add && !is_any_obj && !closed_prefix_ok(f.seen_mask, f.key_buf)) return;
                        f.count = 0;
                        f.sub = kObjInKey;
                    }
                } else {
                    f.count = acc;
                    ++f.sub;
                }
                push_unique(std::move(ns));
                return;
            }

            if (top.sub == kObjKeyNeedLowSlash) {
                if (ch != '\\') return;
                PdaState ns = cur_st;
                ns.stack.back().sub = kObjKeyNeedLowU;
                push_unique(std::move(ns));
                return;
            }
            if (top.sub == kObjKeyNeedLowU) {
                if (ch != 'u') return;
                PdaState ns = cur_st;
                ns.stack.back().sub = kObjKeyLowHex1;
                ns.stack.back().count &= 0xFFFF0000u;
                push_unique(std::move(ns));
                return;
            }
            if (top.sub >= kObjKeyLowHex1 && top.sub <= kObjKeyLowHex4) {
                int h = hex_nibble(ch);
                if (h < 0) return;
                if (top.sub == kObjKeyLowHex1 && h != 13) return;
                if (top.sub == kObjKeyLowHex2 && (h < 12 || h > 15)) return;
                int nibbles = static_cast<int>(top.sub - kObjKeyLowHex1) + 1;
                uint16_t high_ten = static_cast<uint16_t>((top.count >> 16) & 0x3FFu);
                uint16_t acc = static_cast<uint16_t>(((top.count & 0xFFFFu) << 4) | static_cast<uint32_t>(h));
                if (!allow_add && !is_any_obj &&
                    !closed_u16_prefix_ok(top.seen_mask, top.key_buf, acc, nibbles, true, high_ten)) {
                    return;
                }
                PdaState ns = cur_st;
                auto& f = ns.stack.back();
                if (top.sub == kObjKeyLowHex4) {
                    uint32_t cp = 0x10000u + (static_cast<uint32_t>(high_ten) << 10) +
                                  static_cast<uint32_t>(acc - 0xDC00u);
                    append_utf8_codepoint(f.key_buf, cp);
                    if (f.key_buf.size() > max_key_bytes) return;
                    if (!allow_add && !is_any_obj && !closed_prefix_ok(f.seen_mask, f.key_buf)) return;
                    f.count = 0;
                    f.sub = kObjInKey;
                } else {
                    f.count = (f.count & 0xFFFF0000u) | acc;
                    ++f.sub;
                }
                push_unique(std::move(ns));
                return;
            }

            if (top.sub == kObjAfterKey) {
                if (is_json_ws(ch)) {
                    push_unique(PdaState{cur_st});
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
                    push_unique(std::move(ns));
                }
                return;
            }

            if (top.sub == kObjAfterValue) {
                if (is_json_ws(ch)) {
                    push_unique(PdaState{cur_st});
                    return;
                }
                if (ch == '}') {
                    if (all_required_seen(top.seen_mask)) {
                        PdaState ns = cur_st;
                        ns.stack.pop_back();
                        push_unique(std::move(ns));
                    }
                    return;
                }
                if (ch == ',') {
                    if (!allow_add && !has_unseen_known_prop(top.seen_mask)) return;
                    PdaState ns = cur_st;
                    ns.stack.back().sub = kObjAfterComma;
                    push_unique(std::move(ns));
                }
                return;
            }
        }
    };

    step_impl(step_impl, st, b, nullptr);
}

bool JsonSchemaConstrainedDecoder::step_bytes_all(const std::vector<PdaState>& cur,
                                                  std::string_view bytes,
                                                  std::vector<PdaState>& next) const {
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

bool JsonSchemaConstrainedDecoder::can_accept_bytes(std::string_view bytes) const {
    if (!active_ || waiting_for_think_end_) return true;
    std::vector<PdaState> tmp;
    return step_bytes_all(states_, bytes, tmp);
}

bool JsonSchemaConstrainedDecoder::advance_bytes(std::string_view bytes) {
    if (!active_ || waiting_for_think_end_) return true;
    std::vector<PdaState> next;
    if (!step_bytes_all(states_, bytes, next)) return false;
    states_ = std::move(next);
    return true;
}

bool JsonSchemaConstrainedDecoder::is_complete() const {
    if (!active_ || waiting_for_think_end_) return true;
    for (const auto& st : states_) {
        if (st.stack.empty()) return true;
        if (st.stack.size() == 1 && st.stack[0].kind == FrameKind::Literal &&
            (st.stack[0].sub == kLitTrailingCr || st.stack[0].sub == kLitTrailingDone)) {
            return true;
        }
        // Also complete if root is a single valid Number at end of input!
        if (st.stack.size() == 1 && st.stack[0].kind == FrameKind::Number) {
            uint8_t s = st.stack[0].sub;
            if (s == kNumZero || s == kNumIntDigits || s == kNumFracDigits || s == kNumExpDigits) {
                return true;
            }
        }
    }
    return false;
}

int JsonSchemaConstrainedDecoder::fast_plain_string_char_budget() const {
    if (states_.size() != 1 || states_[0].stack.empty()) return -1;
    const Frame& top = states_[0].stack.back();
    if (top.utf8_rem != 0) return -1;
    if (top.kind == FrameKind::String && top.sub == kStrNormal) {
        const SchemaNode& sn = nodes_[top.node_id];
        if (!sn.string_enum.empty()) return -1;
        if (sn.max_length < 0) return 0;  // unbounded plain UTF-8 string
        if (static_cast<int>(top.count) >= sn.max_length) return -1;
        return sn.max_length - static_cast<int>(top.count);
    }
    if (top.kind == FrameKind::Object && top.sub == kObjInKey) {
        const SchemaNode& sn = nodes_[top.node_id];
        // Open json_object key (no declared props to disambiguate) -> O(1) plain UTF-8 fast path bounded by 4096B!
        if ((sn.kind == NodeKind::Any || sn.allow_additional) && sn.props.empty()) {
            if (top.key_buf.size() + 4 > 4096) return -1;
            return static_cast<int>((4096 - top.key_buf.size()) / 4);
        }
    }
    return -1;
}

void JsonSchemaConstrainedDecoder::mask_logits(float* logits, int vocab_size) const {
    if (!active_ || !vocab_ || states_.empty()) return;
    if (waiting_for_think_end_) {
        // Prevent premature EOS inside <think> before outputting the required JSON response!
        if (eos_token_id_ >= 0 && eos_token_id_ < vocab_size) {
            logits[eos_token_id_] = -std::numeric_limits<float>::infinity();
        }
        return;
    }
    const int V = std::min(vocab_size, vocab_->vocab_size);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    std::vector<uint8_t> allowed(static_cast<size_t>(V), 0);
    int allowed_cnt = 0;

    if (is_complete() && eos_token_id_ >= 0 && eos_token_id_ < V) {
        allowed[eos_token_id_] = 1;
        ++allowed_cnt;
    }

    // Pre-filter by allowed first byte (< 2 us!) so >98% of vocab is skipped immediately!
    std::array<std::vector<PdaState>, 256> after_first;
    std::array<uint8_t, 256> first_ok{};
    for (int b = 0; b < 256; ++b) {
        for (const auto& st : states_) {
            step_byte_state(st, static_cast<uint8_t>(b), after_first[b]);
            if (after_first[b].size() >= kMaxActivePdaStates) break;
        }
        if (!after_first[b].empty()) first_ok[b] = 1;
    }

    const int fast_str_budget = fast_plain_string_char_budget();
    std::vector<PdaState> tmp;

    for (int b = 0; b < 256; ++b) {
        if (!first_ok[b]) continue;
        const auto& bucket = vocab_->by_first_byte[b];
        for (int32_t id : bucket) {
            if (id < 0 || id >= V) continue;
            const std::string& bytes = vocab_->token_bytes[id];
            if (bytes.size() == 1) {
                allowed[id] = 1;
                ++allowed_cnt;
                continue;
            }
            if (fast_str_budget >= 0 && vocab_->is_plain_utf8_str_safe[id]) {
                if (fast_str_budget == 0 || static_cast<int>(vocab_->utf8_char_len[id]) <= fast_str_budget) {
                    allowed[id] = 1;
                    ++allowed_cnt;
                    continue;
                }
            }
            if (step_bytes_all(after_first[b], std::string_view(bytes).substr(1), tmp)) {
                allowed[id] = 1;
                ++allowed_cnt;
            }
        }
    }

    // Guardrail: never produce all -inf logits if a synthetic tiny vocab lacks valid next bytes
    if (allowed_cnt == 0) return;

    for (int i = 0; i < V; ++i) {
        if (!allowed[i]) logits[i] = neg_inf;
    }
    for (int i = V; i < vocab_size; ++i) {
        logits[i] = neg_inf;
    }
}

void JsonSchemaConstrainedDecoder::accept_token(int32_t token_id) {
    if (!active_) return;
    if (waiting_for_think_end_) {
        if (think_end_token_id_ >= 0 && token_id == think_end_token_id_) {
            waiting_for_think_end_ = false;
            think_tail_buf_.clear();
            return;
        }
        if (vocab_ && token_id >= 0 && token_id < vocab_->vocab_size && !vocab_->is_special[token_id]) {
            think_tail_buf_ += vocab_->token_bytes[token_id];
            size_t pos = think_tail_buf_.find("</think>");
            if (pos != std::string::npos) {
                waiting_for_think_end_ = false;
                std::string rem = think_tail_buf_.substr(pos + 8);
                think_tail_buf_.clear();
                if (!rem.empty()) advance_bytes(rem);
                return;
            }
            if (think_tail_buf_.size() > 32) {
                think_tail_buf_.erase(0, think_tail_buf_.size() - 16);
            }
        }
        return;
    }
    if (token_id == eos_token_id_) return;
    if (!vocab_ || token_id < 0 || token_id >= vocab_->vocab_size) return;
    if (vocab_->is_special[token_id]) return;
    const std::string& bytes = vocab_->token_bytes[token_id];
    if (!bytes.empty()) {
        advance_bytes(bytes);
    }
}

}  // namespace spark
