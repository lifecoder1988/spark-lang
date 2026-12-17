#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "spark/tool_parser.hpp"

namespace spark {

struct ChatMessage {
    std::string role{};
    std::string content{};
    std::string reasoning_content{};
    std::string tool_call_id{};
    std::vector<ToolCall> tool_calls{};
    std::vector<ContentBlock> content_blocks{};
};

// HuggingFace Byte-Level BPE tokenizer (parses model.vocab, model.merges, added_tokens)
// with special-token injection protection and stateful streaming UTF-8 decoding.
// Pure CPU component (zero CUDA/model dependencies).
class Tokenizer {
public:
    bool load(const std::string& tokenizer_json_path);

    // Encode text into token IDs. When allow_special=false (default for untrusted user content),
    // special tokens like <｜end▁of▁sentence｜> or </think> are encoded as ordinary text.
    std::vector<int32_t> encode(const std::string& text, bool allow_special = false) const;

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id, bool skip_special = false) const;

    // Stateful UTF-8 streaming decoder: appends token's raw bytes to `utf8_carry` and returns
    // only the longest complete valid UTF-8 prefix (retaining incomplete trailing 1-3 bytes).
    std::string decode_token_stream(int32_t id, std::string& utf8_carry, bool skip_special = true) const;

    // Format DeepSeek-V4.1 chat prompt with optional thinking mode (supports system/developer/user/assistant/tool).
    std::string format_chat(const std::vector<ChatMessage>& messages, bool thinking = true) const;
    std::string format_chat(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts) const;

    // Injection-safe chat encoder: inserts template delimiters via exact special token IDs and encodes
    // message bodies with allow_special=false so user text cannot forge control tokens.
    std::vector<int32_t> format_chat_ids(const std::vector<ChatMessage>& messages, bool thinking = true) const;
    std::vector<int32_t> format_chat_ids(const std::vector<ChatMessage>& messages,
                                         const ChatRenderOptions& opts,
                                         int32_t image_token_id = 129264) const;

    // Exact system-prompt prefix token IDs (<｜begin▁of▁sentence｜> + sys + "\n") for Radix Cache prefix_hint_len.
    std::vector<int32_t> format_system_prefix_ids(const std::string& system_content) const;

    // Look up an exact special or vocab token ID (-1 if absent).
    int32_t token_id(const std::string& tok) const;

    bool is_special_token(int32_t id) const;
    int vocab_size() const { return static_cast<int>(id_to_token_.size()); }
    bool is_loaded() const { return loaded_; }
    bool has_merges() const { return !merge_map_.empty(); }

private:
    struct MergeEntry {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };

    void encode_plain_span(const std::string& seg, std::vector<int32_t>& out) const;
    void encode_bpe_chunk(const std::string& chunk, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    std::vector<std::string> id_to_token_;
    std::vector<uint8_t> is_special_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    size_t max_special_len_ = 0;
    uint8_t special_first_char_[256] = {};
    int32_t byte_token_id_[256] = {};
    std::unordered_map<uint64_t, MergeEntry> merge_map_;
};

}  // namespace spark
