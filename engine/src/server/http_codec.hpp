#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "spark/tool_parser.hpp"

namespace spark {

struct JsonValue;

namespace http {

constexpr size_t kMaxHttpHeaderBytes = 64ULL * 1024;
constexpr size_t kMaxHttpBodyBytes   = 32ULL * 1024 * 1024;  // 32 MiB (accommodates base64 VL images)
constexpr int kClientRecvTimeoutSec  = 10;
constexpr int kClientSendTimeoutSec  = 30;

struct HttpRequest {
    std::string method;
    std::string path;
    std::string version;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

std::string to_lower_ascii(std::string_view sv);
std::string trim_ascii(std::string_view sv);

bool send_all_fd(int fd, const char* data, size_t len);
bool send_all_str(int fd, const std::string& s);

void send_http_response(int fd,
                        const std::string& status,
                        const std::string& content_type,
                        const std::string& body,
                        const std::string& extra_headers = "");

std::string build_sse_http_headers();

void send_openai_error(int fd,
                       const std::string& status,
                       const std::string& message,
                       const std::string& type = "invalid_request_error",
                       const std::string& code = "");

bool read_http_request(int fd, HttpRequest& out, std::string& err_status, std::string& err_msg);

bool extract_content_string(const JsonValue& val, std::string& out_text, std::string& err);
bool extract_content_blocks(const JsonValue& val,
                            std::string& out_text,
                            std::vector<ContentBlock>& out_blocks,
                            std::string& err);

std::string build_sse_chunk_json(const std::string& req_id,
                                 int64_t created_ts,
                                 const std::string& model_name,
                                 bool is_completion,
                                 const std::string* role_delta,
                                 const std::string* content_delta,
                                 const std::string* finish_reason,
                                 const std::string* reasoning_delta = nullptr,
                                 const std::string* tool_calls_json_delta = nullptr);

std::string build_sse_usage_chunk_json(const std::string& req_id,
                                       int64_t created_ts,
                                       const std::string& model_name,
                                       bool is_completion,
                                       int prompt_tokens,
                                       int completion_tokens,
                                       int cached_tokens);

}  // namespace http
}  // namespace spark
