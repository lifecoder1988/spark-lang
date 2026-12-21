#include "spark/constrained_decoder.hpp"
#include "spark/tokenizer.hpp"
#include "constrained_decoder_internal.hpp"

#include <algorithm>
#include <limits>

namespace spark {

using namespace cd_internal;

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

void JsonSchemaConstrainedDecoder::push_unique_state(std::vector<PdaState>& out, PdaState&& ns) {
    if (out.size() >= kMaxActivePdaStates) return;
    for (const auto& ex : out) {
        if (ex == ns) return;
    }
    out.push_back(std::move(ns));
}

bool JsonSchemaConstrainedDecoder::obj_all_required_seen(const SchemaNode& sn, bool is_any_obj, uint64_t mask) {
    if (is_any_obj) return true;
    for (size_t i = 0; i < sn.props.size() && i < 64; ++i) {
        if (sn.props[i].required && ((mask & (1ULL << i)) == 0)) return false;
    }
    return true;
}

bool JsonSchemaConstrainedDecoder::obj_has_unseen_known_prop(const SchemaNode& sn, bool is_any_obj, uint64_t mask) {
    if (is_any_obj) return true;
    for (size_t i = 0; i < sn.props.size() && i < 64; ++i) {
        if ((mask & (1ULL << i)) == 0) return true;
    }
    return false;
}

bool JsonSchemaConstrainedDecoder::obj_closed_prefix_ok(const SchemaNode& sn, uint64_t mask, std::string_view pfx) {
    for (size_t i = 0; i < sn.props.size() && i < 64; ++i) {
        if ((mask & (1ULL << i)) != 0) continue;
        const std::string& nm = sn.props[i].name;
        if (nm.size() >= pfx.size() && nm.compare(0, pfx.size(), pfx) == 0) return true;
    }
    return false;
}

bool JsonSchemaConstrainedDecoder::obj_closed_u16_prefix_ok(const SchemaNode& sn,
                                                            uint64_t mask,
                                                            std::string_view pfx,
                                                            uint16_t acc,
                                                            int nibbles,
                                                            bool is_low_surr,
                                                            uint16_t high_ten) {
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
