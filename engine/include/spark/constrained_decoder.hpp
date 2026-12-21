#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "spark/json_lite.hpp"

namespace spark {

class Tokenizer;

// Precomputed vocabulary byte table & first-byte bucket index (built once per Tokenizer).
struct VocabByteIndex {
    int vocab_size = 0;
    std::vector<std::string> token_bytes;
    std::vector<uint8_t> is_special;
    std::vector<uint8_t> is_plain_utf8_str_safe;  // Safe inside unconstrained JSON string (no ", \, or < 0x20, valid UTF-8)
    std::vector<uint16_t> utf8_char_len;          // Number of UTF-8 codepoints in token_bytes[id] (for fast maxLength checks)
    std::array<std::vector<int32_t>, 256> by_first_byte;

    static std::shared_ptr<VocabByteIndex> build(const Tokenizer& tokenizer, int model_vocab_size);
};

// Incremental RFC 8259 JSON + JSON Schema constrained decoder for OpenAI `response_format`.
// Supports:
//   - {"type": "json_object"}
//   - {"type": "json_schema", "json_schema": {"name": "...", "schema": {...}, "strict": true}}
// Features:
//   - types: object, array, string, number, integer, boolean, null, and union type arrays
//   - object: properties, required, additionalProperties (false / true / sub-schema)
//   - array: items, minItems, maxItems
//   - string: minLength, maxLength, enum, const
//   - combinators & refs: anyOf, oneOf, $ref (#/$defs/... and #/definitions/...)
//   - thinking-mode handoff: optionally stays inactive until </think> is emitted
class JsonSchemaConstrainedDecoder {
public:
    JsonSchemaConstrainedDecoder() = default;

    // Compile a generic JSON object constraint (response_format.type == "json_object").
    bool init_json_object(std::shared_ptr<VocabByteIndex> vocab_index,
                          int32_t eos_token_id,
                          bool wait_for_think_end = false,
                          int32_t think_end_token_id = -1);

    // Compile a JSON Schema object into the incremental PDA. Returns false with `err` on invalid schema.
    bool init_json_schema(const JsonValue& schema_root,
                          std::shared_ptr<VocabByteIndex> vocab_index,
                          int32_t eos_token_id,
                          bool wait_for_think_end = false,
                          int32_t think_end_token_id = -1,
                          std::string* err = nullptr);

    // Mask all disallowed tokens to -INFINITY in-place before sampling.
    void mask_logits(float* logits, int vocab_size) const;

    // Advance PDA state after a token is sampled/selected.
    void accept_token(int32_t token_id);

    // Low-level byte-level helpers (also used directly in unit tests).
    bool can_accept_bytes(std::string_view bytes) const;
    bool advance_bytes(std::string_view bytes);
    bool is_complete() const;
    bool is_active() const { return active_; }
    bool is_waiting_for_think_end() const { return waiting_for_think_end_; }

    void reset();

private:
    enum class NodeKind : uint8_t {
        Any,
        Null,
        Boolean,
        Integer,
        Number,
        String,
        Array,
        Object,
        Union,
        ConstLiteral,  // Exact pre-serialized JSON literal (const or non-string enum)
    };

    struct PropSpec {
        std::string name;
        std::string escaped_name;  // Precomputed json_escape(name) (zero per-byte heap allocs in PDA)
        int node_id = -1;
        bool required = false;
    };

    struct SchemaNode {
        NodeKind kind = NodeKind::Any;
        // String constraints
        int min_length = 0;
        int max_length = -1;  // -1 = unbounded
        std::vector<std::string> string_enum;  // JSON-escaped inner string values (without quotes)
        // Array constraints
        int items_node = -1;
        int min_items = 0;
        int max_items = -1;
        // Object constraints
        std::vector<PropSpec> props;
        bool allow_additional = true;
        int additional_node = -1;  // -1 means Any when allow_additional==true
        // Union / Const
        std::vector<int> children;
        std::string literal;  // Exact JSON bytes for ConstLiteral

        SchemaNode() = default;
        explicit SchemaNode(NodeKind k) : kind(k) {}
    };

    enum class FrameKind : uint8_t {
        Value,
        String,
        Number,
        Literal,
        Array,
        Object,
    };

    struct Frame {
        FrameKind kind = FrameKind::Value;
        int node_id = 0;
        uint8_t sub = 0;         // Sub-state inside FrameKind
        uint8_t utf8_rem = 0;    // Remaining UTF-8 continuation bytes inside String/ObjectKey
        uint32_t count = 0;      // String char length / array item count / literal offset (no 65K wrap!)
        uint64_t seen_mask = 0;  // Seen property bitmask for props[0..63]
        int16_t matched_prop = -1;
        std::string key_buf;     // Current key buffer in Object::InKey or String::enum check

        bool operator==(const Frame& o) const {
            return kind == o.kind && node_id == o.node_id && sub == o.sub &&
                   utf8_rem == o.utf8_rem && count == o.count && seen_mask == o.seen_mask &&
                   matched_prop == o.matched_prop && key_buf == o.key_buf;
        }
    };

    struct PdaState {
        std::vector<Frame> stack;  // Empty stack => root JSON value is complete!

        bool is_done() const { return stack.empty(); }
        bool operator==(const PdaState& o) const { return stack == o.stack; }
    };

    struct CompileCtx;
    int compile_node(const JsonValue& node,
                     const JsonValue& root_doc,
                     int depth,
                     std::unordered_map<const JsonValue*, int>& ref_memo,
                     std::string* err);
    int compile_ref_node(const std::string& ref_str,
                         int cur_depth,
                         const std::vector<const JsonValue*>& unguarded_refs,
                         CompileCtx& ctx);
    int compile_enum_node(const JsonValue& enum_v, CompileCtx& ctx);
    int compile_object_node(const JsonValue& cur_node, int cur_depth, CompileCtx& ctx);
    int compile_typed_node(const JsonValue& cur_node, const std::string& tstr, int cur_depth, CompileCtx& ctx);
    int compile_rec(const JsonValue& cur_node,
                    int cur_depth,
                    const std::vector<const JsonValue*>& unguarded_refs,
                    CompileCtx& ctx);
    bool has_compiled_union_cycle() const;
    const JsonValue* resolve_ref(const std::string& ref, const JsonValue& root_doc) const;

    static void push_unique_state(std::vector<PdaState>& out, PdaState&& ns);
    static bool obj_all_required_seen(const SchemaNode& sn, bool is_any_obj, uint64_t mask);
    static bool obj_has_unseen_known_prop(const SchemaNode& sn, bool is_any_obj, uint64_t mask);
    static bool obj_closed_prefix_ok(const SchemaNode& sn, uint64_t mask, std::string_view pfx);
    static bool obj_closed_u16_prefix_ok(const SchemaNode& sn,
                                         uint64_t mask,
                                         std::string_view pfx,
                                         uint16_t acc,
                                         int nibbles,
                                         bool is_low_surr,
                                         uint16_t high_ten);

    void step_state_impl(const PdaState& cur_st, uint8_t ch, void* uvis_ptr, std::vector<PdaState>& out) const;
    void start_value_kind(const PdaState& cur_st, NodeKind k, int nid, uint8_t ch, std::vector<PdaState>& out) const;
    void step_value_frame(const PdaState& cur_st, uint8_t ch, void* uvis_ptr, std::vector<PdaState>& out) const;
    void step_literal_frame(const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const;
    void step_string_enum_frame(const PdaState& cur_st,
                                const SchemaNode& sn,
                                uint8_t ch,
                                std::vector<PdaState>& out) const;
    void step_string_escape_frame(const PdaState& cur_st,
                                  const SchemaNode& sn,
                                  uint8_t ch,
                                  std::vector<PdaState>& out) const;
    void step_string_frame(const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const;
    void step_number_frame(const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const;
    void step_array_frame(const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const;
    void step_object_in_key(const PdaState& cur_st,
                            const SchemaNode& sn,
                            size_t max_key_bytes,
                            uint8_t ch,
                            std::vector<PdaState>& out) const;
    void step_object_key_escape(const PdaState& cur_st,
                                const SchemaNode& sn,
                                size_t max_key_bytes,
                                uint8_t ch,
                                std::vector<PdaState>& out) const;
    void step_object_key_low_surr(const PdaState& cur_st,
                                  const SchemaNode& sn,
                                  size_t max_key_bytes,
                                  uint8_t ch,
                                  std::vector<PdaState>& out) const;
    void step_object_frame(const PdaState& cur_st, uint8_t ch, std::vector<PdaState>& out) const;

    void step_byte_state(const PdaState& st, uint8_t b, std::vector<PdaState>& out) const;
    bool step_bytes_all(const std::vector<PdaState>& cur, std::string_view bytes, std::vector<PdaState>& next) const;
    // Returns max additional plain-UTF8 characters allowed via O(1) fast path:
    //  -1 = fast path not applicable, 0 = unbounded plain UTF-8 string/key allowed, >0 = bounded by returned char budget.
    int fast_plain_string_char_budget() const;

    std::vector<SchemaNode> nodes_;
    int root_node_ = 0;
    std::vector<PdaState> states_;
    std::shared_ptr<VocabByteIndex> vocab_;
    int32_t eos_token_id_ = 1;
    bool initial_wait_for_think_ = false;
    bool waiting_for_think_end_ = false;
    int32_t think_end_token_id_ = -1;
    std::string think_tail_buf_;
    bool active_ = false;
};

}  // namespace spark
