#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "spark/model.hpp"
#include "spark/tokenizer.hpp"

namespace spark {

class JsonSchemaConstrainedDecoder;
struct JsonValue;
struct ChatRenderOptions;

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
        bool include_usage = false;
        bool thinking = true;
        bool has_tools = false;
        int client_fd = -1;
        std::shared_ptr<std::atomic<bool>> client_disconnected;
        std::string request_id;
        int64_t created_ts = 0;
        std::shared_ptr<JsonSchemaConstrainedDecoder> constrained;
        std::vector<ImageInput> images;
        // Optional streaming callback invoked per generated token (non-blocking enqueue to client writer)
        std::function<void(int32_t)> on_token;
        std::function<void()> on_done;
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

    static bool is_req_abandoned(const std::shared_ptr<PendingChatReq>& r) noexcept;
    bool enqueue_inference_request(int client_fd, const std::shared_ptr<PendingChatReq>& pr);
    void dispatch_inference_and_respond(int client_fd, const std::shared_ptr<PendingChatReq>& pr);
    void run_accept_loop(int sfd);
    void collect_next_batch(std::vector<std::shared_ptr<PendingChatReq>>& batch);
    void execute_single_request(const std::shared_ptr<PendingChatReq>& r);
    void execute_batch_requests(std::vector<std::shared_ptr<PendingChatReq>>& batch);
    void drain_pending_and_clients(bool fatal_cluster_error);

    void send_error_resp(int client_fd,
                         const std::string& status,
                         const std::string& message,
                         const std::string& type = "invalid_request_error",
                         const std::string& code = "");
    bool check_bearer_auth(const std::unordered_map<std::string, std::string>& headers) const;
    bool parse_common_sampling_params(int client_fd,
                                      const JsonValue& root,
                                      uint64_t seq,
                                      PendingChatReq& pr);
    bool setup_response_format_and_images(int client_fd,
                                          const JsonValue& root,
                                          bool thinking,
                                          const std::vector<std::string>& raw_image_urls,
                                          ChatRenderOptions& render_opts,
                                          PendingChatReq& pr);
    bool build_chat_prompt_ids(int client_fd,
                               const std::vector<ChatMessage>& messages,
                               const ChatRenderOptions& render_opts,
                               bool has_v41_sys,
                               bool has_raw_images,
                               PendingChatReq& pr);
    bool parse_inference_request(int client_fd,
                                 const JsonValue& root,
                                 bool is_chat,
                                 uint64_t seq,
                                 PendingChatReq& pr);

    DeepSeekV41Model& model_;
    Tokenizer& tokenizer_;
    std::shared_ptr<Communicator> comm_;
    std::string served_model_name_;
    std::string api_key_;
    float default_expert_topp_ = 1.0f;
    int max_batch_ = 4;
    int max_concurrent_conns_ = 160;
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
    std::atomic<uint64_t> metrics_http_errors_{0};
    std::atomic<uint64_t> metrics_prompt_tokens_{0};
    std::atomic<uint64_t> metrics_generated_tokens_{0};
    std::atomic<uint64_t> metrics_dspark_drafted_{0};
    std::atomic<uint64_t> metrics_dspark_accepted_{0};
    std::atomic<uint64_t> metrics_copy_drafted_{0};
    std::atomic<uint64_t> metrics_copy_accepted_{0};
    int listen_fd_ = -1;
    std::mutex conns_mu_;
    std::condition_variable conns_cv_;
    std::unordered_set<int> active_client_fds_;
    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<PendingChatReq>> pending_;
};

}  // namespace spark
