#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "spark/model.hpp"
#include "spark/tool_parser.hpp"

namespace spark {

class JsonSchemaConstrainedDecoder;

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<ToolCall> tool_calls;
    std::vector<ContentBlock> content_blocks;
};

// HuggingFace Byte-Level BPE tokenizer (parses model.vocab, model.merges, added_tokens)
// with special-token injection protection and stateful streaming UTF-8 decoding.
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

// Zero-dependency OpenAI-compatible HTTP/1.1 + true token-by-token SSE server.
class OpenAIServer {
public:
    OpenAIServer(DeepSeekV41Model& model,
                 Tokenizer& tokenizer,
                 std::shared_ptr<Communicator> comm = nullptr,
                 std::string served_model_name = "DeepSeek-V4.1-Flash-1214");

    // Blocking listen loop on host:port (rank 0). Pass port=0 for OS-assigned ephemeral port.
    // Supports SIGINT/SIGTERM graceful shutdown.
    void serve(const std::string& host, int port);

    // Request graceful shutdown (safe from another thread).
    void request_stop();

    // Actual bound TCP port (useful when port=0 is passed in tests; 0 until listening).
    int bound_port() const { return bound_port_.load(); }

    // Blocking worker loop on rank > 0 receiving broadcast generation requests from rank 0.
    static void run_worker_loop(DeepSeekV41Model& model, Communicator& comm);

private:
    struct PendingResult {
        std::vector<int32_t> out_ids;
        GenerationStats stats;
    };

    struct PendingChatReq {
        std::vector<int32_t> prompt_ids;
        GenerationParams params;
        bool is_completion = false;
        bool stream = false;
        bool thinking = true;
        bool has_tools = false;
        std::string request_id;
        int64_t created_ts = 0;
        std::shared_ptr<JsonSchemaConstrainedDecoder> constrained;
        std::vector<ImageInput> images;
        // Optional streaming callback invoked per generated token (single-request fast path)
        std::function<void(int32_t)> on_token;
        std::promise<PendingResult> promise;
    };

    void handle_client(int client_fd);
    std::shared_ptr<struct VocabByteIndex> get_or_build_vocab_index();
    std::string build_chat_json(const std::string& req_id, int64_t created_ts,
                                const std::vector<int32_t>& out_ids, const GenerationStats& st,
                                int max_new_tokens, bool is_completion,
                                bool thinking, bool has_tools) const;
    std::string handle_models() const;
    std::string handle_metrics() const;

    DeepSeekV41Model& model_;
    Tokenizer& tokenizer_;
    std::shared_ptr<Communicator> comm_;
    std::string served_model_name_;
    std::string api_key_;
    int max_batch_ = 4;
    int max_concurrent_conns_ = 64;
    size_t max_pending_reqs_ = 128;
    std::atomic<bool> stop_requested_{false};
    std::atomic<int> bound_port_{0};
    std::atomic<int> active_conns_{0};
    std::atomic<uint64_t> req_seq_{1};
    std::mutex vocab_idx_mu_;
    std::shared_ptr<struct VocabByteIndex> vocab_index_;
    // Prometheus telemetry counters
    std::atomic<uint64_t> metrics_requests_total_{0};
    std::atomic<uint64_t> metrics_requests_errors_{0};
    std::atomic<uint64_t> metrics_prompt_tokens_{0};
    std::atomic<uint64_t> metrics_generated_tokens_{0};
    std::atomic<uint64_t> metrics_dspark_drafted_{0};
    std::atomic<uint64_t> metrics_dspark_accepted_{0};
    int listen_fd_ = -1;
    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<PendingChatReq>> pending_;
};

}  // namespace spark
