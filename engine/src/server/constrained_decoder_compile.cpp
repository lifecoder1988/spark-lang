#include "spark/constrained_decoder.hpp"
#include "constrained_decoder_internal.hpp"

#include <algorithm>
#include <functional>

namespace spark {

using namespace cd_internal;

struct JsonSchemaConstrainedDecoder::CompileCtx {
    const JsonValue& root_doc;
    std::unordered_map<const JsonValue*, int>& ref_memo;
    std::unordered_map<int, const JsonValue*> active_placeholders;
    std::string* err = nullptr;
};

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

int JsonSchemaConstrainedDecoder::compile_ref_node(const std::string& ref_str,
                                                   int cur_depth,
                                                   const std::vector<const JsonValue*>& unguarded_refs,
                                                   CompileCtx& ctx) {
    const JsonValue* target = resolve_ref(ref_str, ctx.root_doc);
    if (!target) {
        if (ctx.err) *ctx.err = "Unresolvable JSON Schema $ref: " + ref_str;
        return -1;
    }
    if (std::find(unguarded_refs.begin(), unguarded_refs.end(), target) != unguarded_refs.end()) {
        if (ctx.err) *ctx.err = "Unguarded left-recursive JSON Schema $ref cycle: " + ref_str;
        return -1;
    }
    auto it = ctx.ref_memo.find(target);
    if (it != ctx.ref_memo.end()) {
        return it->second;
    }
    int placeholder_id = static_cast<int>(nodes_.size());
    nodes_.push_back(SchemaNode{NodeKind::Union});
    ctx.ref_memo[target] = placeholder_id;
    ctx.active_placeholders[placeholder_id] = target;

    std::vector<const JsonValue*> next_unguarded = unguarded_refs;
    next_unguarded.push_back(target);
    int compiled_id = compile_rec(*target, cur_depth, next_unguarded, ctx);
    ctx.active_placeholders.erase(placeholder_id);
    if (compiled_id < 0) return -1;

    if (ctx.active_placeholders.find(compiled_id) != ctx.active_placeholders.end()) {
        nodes_[placeholder_id].kind = NodeKind::Union;
        nodes_[placeholder_id].children = {compiled_id};
    } else {
        nodes_[placeholder_id] = nodes_[compiled_id];
    }
    return placeholder_id;
}

int JsonSchemaConstrainedDecoder::compile_enum_node(const JsonValue& enum_v, CompileCtx& ctx) {
    if (!enum_v.is_array() || enum_v.arr_val.empty()) {
        if (ctx.err) *ctx.err = "JSON Schema 'enum' must be a non-empty array";
        return -1;
    }
    bool all_strings = true;
    for (const auto& ev : enum_v.arr_val) {
        if (!ev.is_string()) { all_strings = false; break; }
    }
    if (all_strings) {
        int id = static_cast<int>(nodes_.size());
        SchemaNode sn;
        sn.kind = NodeKind::String;
        for (const auto& ev : enum_v.arr_val) {
            sn.string_enum.push_back(json_escape(ev.str_val));
        }
        nodes_.push_back(std::move(sn));
        return id;
    }
    int uid = static_cast<int>(nodes_.size());
    nodes_.push_back(SchemaNode{NodeKind::Union});
    std::vector<int> kids;
    for (const auto& ev : enum_v.arr_val) {
        if (nodes_.size() >= kMaxCompiledNodes) {
            if (ctx.err) *ctx.err = "JSON Schema node limit exceeded (max 4096)";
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

int JsonSchemaConstrainedDecoder::compile_object_node(const JsonValue& cur_node, int cur_depth, CompileCtx& ctx) {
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
            int pnode = compile_rec(pschema, cur_depth + 1, guarded_empty, ctx);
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
        if (ctx.err) *ctx.err = "JSON Schema object exceeds maximum 64 declared properties";
        return -1;
    }

    bool allow_add = true;
    int add_node = -1;
    if (const auto* av = cur_node.find("additionalProperties")) {
        if (av->is_bool()) {
            allow_add = av->bool_val;
        } else if (av->is_object()) {
            allow_add = true;
            add_node = compile_rec(*av, cur_depth + 1, guarded_empty, ctx);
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

int JsonSchemaConstrainedDecoder::compile_typed_node(const JsonValue& cur_node,
                                                     const std::string& tstr,
                                                     int cur_depth,
                                                     CompileCtx& ctx) {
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
            if (ctx.err) *ctx.err = "Unsatisfiable JSON Schema string: minLength > maxLength";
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
            items_id = compile_rec(*iv, cur_depth + 1, guarded_empty, ctx);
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
            if (ctx.err) *ctx.err = "Unsatisfiable JSON Schema array: minItems > maxItems";
            return -1;
        }
        return id;
    }
    if (tstr == "object") {
        return compile_object_node(cur_node, cur_depth, ctx);
    }
    if (ctx.err) *ctx.err = "Unsupported JSON Schema type: " + tstr;
    return -1;
}

int JsonSchemaConstrainedDecoder::compile_rec(const JsonValue& cur_node,
                                              int cur_depth,
                                              const std::vector<const JsonValue*>& unguarded_refs,
                                              CompileCtx& ctx) {
    if (cur_depth > kMaxSchemaDepth) {
        if (ctx.err) *ctx.err = "JSON Schema nesting depth exceeded";
        return -1;
    }
    if (nodes_.size() >= kMaxCompiledNodes) {
        if (ctx.err) *ctx.err = "JSON Schema node limit exceeded (max 4096)";
        return -1;
    }
    if (!cur_node.is_object()) {
        int id = static_cast<int>(nodes_.size());
        nodes_.push_back(SchemaNode{NodeKind::Any});
        return id;
    }

    // Handle $ref with pointer memoization AND unguarded left-recursion cycle detection!
    if (const auto* ref_v = cur_node.find("$ref"); ref_v && ref_v->is_string()) {
        return compile_ref_node(ref_v->str_val, cur_depth, unguarded_refs, ctx);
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
        return compile_enum_node(*enum_v, ctx);
    }

    // Handle anyOf / oneOf (preserve unguarded_refs since combinators consume zero input bytes)
    const JsonValue* union_v = cur_node.find("anyOf");
    if (!union_v) union_v = cur_node.find("oneOf");
    if (union_v) {
        if (!union_v->is_array() || union_v->arr_val.empty()) {
            if (ctx.err) *ctx.err = "JSON Schema 'anyOf'/'oneOf' must be a non-empty array";
            return -1;
        }
        int uid = static_cast<int>(nodes_.size());
        nodes_.push_back(SchemaNode{NodeKind::Union});
        std::vector<int> kids;
        for (const auto& sub : union_v->arr_val) {
            int cid = compile_rec(sub, cur_depth + 1, unguarded_refs, ctx);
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
            if (ctx.err) *ctx.err = "JSON Schema 'type' array must not be empty";
            return -1;
        }
        int uid = static_cast<int>(nodes_.size());
        nodes_.push_back(SchemaNode{NodeKind::Union});
        std::vector<int> kids;
        for (const auto& tv : type_v->arr_val) {
            if (!tv.is_string()) continue;
            JsonValue clone = cur_node;
            clone.obj_val["type"] = tv;
            int cid = compile_rec(clone, cur_depth + 1, unguarded_refs, ctx);
            if (cid < 0) return -1;
            kids.push_back(cid);
        }
        if (kids.empty()) {
            if (ctx.err) *ctx.err = "JSON Schema 'type' array contains no valid type strings";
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
    return compile_typed_node(cur_node, tstr, cur_depth, ctx);
}

bool JsonSchemaConstrainedDecoder::has_compiled_union_cycle() const {
    std::vector<uint8_t> color(nodes_.size(), 0);
    std::function<bool(int)> dfs = [&](int u) -> bool {
        if (u < 0 || static_cast<size_t>(u) >= nodes_.size()) return false;
        if (nodes_[u].kind != NodeKind::Union) return false;
        if (color[u] == 1) return true;
        if (color[u] == 2) return false;
        color[u] = 1;
        for (int c : nodes_[u].children) {
            if (dfs(c)) return true;
        }
        color[u] = 2;
        return false;
    };
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].kind == NodeKind::Union && color[i] == 0) {
            if (dfs(static_cast<int>(i))) return true;
        }
    }
    return false;
}

int JsonSchemaConstrainedDecoder::compile_node(const JsonValue& node,
                                               const JsonValue& root_doc,
                                               int depth,
                                               std::unordered_map<const JsonValue*, int>& ref_memo,
                                               std::string* err) {
    CompileCtx ctx{root_doc, ref_memo, {}, err};
    std::vector<const JsonValue*> root_unguarded;
    int root_id = compile_rec(node, depth, root_unguarded, ctx);
    if (root_id < 0) return -1;

    // Verify no cyclic Union chains exist anywhere in the compiled graph (catches indirect/mutual cycles too!)
    if (depth == 0 && has_compiled_union_cycle()) {
        if (err) *err = "Unguarded left-recursive JSON Schema $ref/combinator cycle";
        return -1;
    }
    return root_id;
}

}  // namespace spark
