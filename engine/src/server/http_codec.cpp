#include "http_codec.hpp"
#include "spark/json_lite.hpp"

#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <sstream>

namespace spark {
namespace http {

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
    }
    return out;
}

std::string trim_ascii(std::string_view sv) {
    size_t s = 0, e = sv.size();
    while (s < e && (sv[s] == ' ' || sv[s] == '\t' || sv[s] == '\r' || sv[s] == '\n')) ++s;
    while (e > s && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(s, e - s));
}

bool send_all_fd(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all_str(int fd, const std::string& s) {
    return send_all_fd(fd, s.data(), s.size());
}

void send_http_response(int fd,
                        const std::string& status,
                        const std::string& content_type,
                        const std::string& body,
                        const std::string& extra_headers) {
    std::ostringstream http;
    http << "HTTP/1.1 " << status << "\r\n"
         << "Content-Type: " << content_type << "\r\n"
         << "Content-Length: " << body.size() << "\r\n"
         << "Access-Control-Allow-Origin: *\r\n"
         << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
         << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
         << "Access-Control-Allow-Private-Network: true\r\n"
         << extra_headers
         << "Connection: close\r\n\r\n";
    std::string hdr = http.str();
    if (send_all_str(fd, hdr) && !body.empty()) {
        send_all_str(fd, body);
    }
}

std::string build_sse_http_headers() {
    return "HTTP/1.1 200 OK\r\n"
           "Content-Type: text/event-stream; charset=utf-8\r\n"
           "Cache-Control: no-cache\r\n"
           "Access-Control-Allow-Origin: *\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Private-Network: true\r\n"
           "Connection: close\r\n\r\n";
}

void send_openai_error(int fd,
                       const std::string& status,
                       const std::string& message,
                       const std::string& type,
                       const std::string& code) {
    std::ostringstream oss;
    oss << "{\"error\":{\"message\":\"" << json_escape(message)
        << "\",\"type\":\"" << json_escape(type) << "\"";
    if (!code.empty()) {
        oss << ",\"code\":\"" << json_escape(code) << "\"";
    } else {
        oss << ",\"code\":null";
    }
    oss << "}}";
    send_http_response(fd, status, "application/json", oss.str());
}

namespace {

using SteadyClock = std::chrono::steady_clock;

struct ParsedHeaderMeta {
    bool has_cl = false;
    size_t content_length = 0;
    bool has_te = false;
    bool is_chunked = false;
    bool expect_100 = false;
};

bool recv_http_header_block(int fd,
                            SteadyClock::time_point req_deadline,
                            std::string& raw,
                            size_t& hdr_end,
                            std::string& err_status,
                            std::string& err_msg) {
    raw.clear();
    raw.reserve(4096);
    hdr_end = std::string::npos;
    char tmp[8192];
    while (hdr_end == std::string::npos) {
        if (SteadyClock::now() > req_deadline) {
            err_status = "408 Request Timeout";
            err_msg = "Total HTTP header read deadline exceeded";
            return false;
        }
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                err_status = "408 Request Timeout";
                err_msg = "Timed out waiting for HTTP headers";
            } else {
                err_status = "400 Bad Request";
                err_msg = "Socket recv error while reading HTTP headers";
            }
            return false;
        }
        if (n == 0) {
            if (raw.empty()) {
                err_status.clear();
                err_msg.clear();
                return false;
            }
            err_status = "400 Bad Request";
            err_msg = "Client closed connection before sending complete HTTP headers";
            return false;
        }
        raw.append(tmp, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHttpHeaderBytes) {
            err_status = "431 Request Header Fields Too Large";
            err_msg = "HTTP headers exceed 64 KiB limit";
            return false;
        }
    }
    if (hdr_end > kMaxHttpHeaderBytes) {
        err_status = "431 Request Header Fields Too Large";
        err_msg = "HTTP headers exceed 64 KiB limit";
        return false;
    }
    return true;
}

bool parse_http_request_line(const std::string& raw,
                             size_t first_crlf,
                             HttpRequest& out,
                             std::string& err_status,
                             std::string& err_msg) {
    std::string req_line = raw.substr(0, first_crlf);
    if (req_line.find('\n') != std::string::npos || req_line.find('\r') != std::string::npos) {
        err_status = "400 Bad Request";
        err_msg = "Malformed bare CR/LF in HTTP request line";
        return false;
    }
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        err_status = "400 Bad Request";
        err_msg = "Malformed HTTP request line";
        return false;
    }
    out.method = req_line.substr(0, sp1);
    std::string target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    out.version = req_line.substr(sp2 + 1);
    if (out.version != "HTTP/1.1" && out.version != "HTTP/1.0") {
        err_status = "400 Bad Request";
        err_msg = "Unsupported HTTP version";
        return false;
    }
    auto qpos = target.find('?');
    out.path = (qpos != std::string::npos) ? target.substr(0, qpos) : target;
    return true;
}

bool parse_content_length_value(const std::string& val,
                                bool& has_cl,
                                size_t& content_length,
                                std::string& err_status,
                                std::string& err_msg) {
    if (val.empty()) {
        err_status = "400 Bad Request";
        err_msg = "Empty Content-Length header";
        return false;
    }
    for (char c : val) {
        if (c < '0' || c > '9') {
            err_status = "400 Bad Request";
            err_msg = "Invalid Content-Length header";
            return false;
        }
    }
    unsigned long long parsed_cl = 0;
    try {
        parsed_cl = std::stoull(val);
    } catch (...) {
        err_status = "400 Bad Request";
        err_msg = "Content-Length overflow";
        return false;
    }
    if (has_cl && static_cast<size_t>(parsed_cl) != content_length) {
        err_status = "400 Bad Request";
        err_msg = "Conflicting duplicate Content-Length headers";
        return false;
    }
    has_cl = true;
    content_length = static_cast<size_t>(parsed_cl);
    return true;
}

bool parse_http_header_fields(const std::string& raw,
                              size_t first_crlf,
                              size_t hdr_end,
                              HttpRequest& out,
                              ParsedHeaderMeta& meta,
                              std::string& err_status,
                              std::string& err_msg) {
    size_t pos = first_crlf + 2;
    while (pos < hdr_end) {
        size_t nl = raw.find("\r\n", pos);
        if (nl == std::string::npos || nl > hdr_end) nl = hdr_end;
        std::string_view line(raw.data() + pos, nl - pos);
        pos = nl + 2;
        if (line.empty()) break;
        if (line.find('\n') != std::string_view::npos || line.find('\r') != std::string_view::npos) {
            err_status = "400 Bad Request";
            err_msg = "Bare CR/LF prohibited in HTTP header";
            return false;
        }
        size_t col = line.find(':');
        if (col == std::string_view::npos || col == 0) {
            err_status = "400 Bad Request";
            err_msg = "Malformed HTTP header line";
            return false;
        }
        // RFC 9112 §5.1: no whitespace allowed between field-name and colon.
        std::string_view raw_key = line.substr(0, col);
        for (char kc : raw_key) {
            if (kc == ' ' || kc == '\t' || static_cast<unsigned char>(kc) <= 0x1F) {
                err_status = "400 Bad Request";
                err_msg = "Whitespace prohibited in HTTP header name";
                return false;
            }
        }
        std::string key = to_lower_ascii(raw_key);
        std::string val = trim_ascii(line.substr(col + 1));
        if (key == "content-length") {
            if (!parse_content_length_value(val, meta.has_cl, meta.content_length, err_status, err_msg)) {
                return false;
            }
        } else if (key == "transfer-encoding") {
            if (meta.has_te) {
                err_status = "400 Bad Request";
                err_msg = "Duplicate Transfer-Encoding headers are not supported";
                return false;
            }
            meta.has_te = true;
            if (to_lower_ascii(val) == "chunked") meta.is_chunked = true;
        } else if (key == "expect" && to_lower_ascii(val) == "100-continue") {
            meta.expect_100 = true;
        }
        out.headers[key] = val;
    }

    if (meta.has_cl && meta.has_te) {
        err_status = "400 Bad Request";
        err_msg = "Request must not specify both Content-Length and Transfer-Encoding";
        return false;
    }
    if (meta.has_te && !meta.is_chunked) {
        err_status = "501 Not Implemented";
        err_msg = "Only chunked Transfer-Encoding is supported";
        return false;
    }
    if (meta.has_cl && meta.content_length > kMaxHttpBodyBytes) {
        err_status = "413 Payload Too Large";
        err_msg = "Request body exceeds 32 MiB limit";
        return false;
    }
    return true;
}

bool consume_chunked_trailers(const std::string& buf,
                              size_t& cursor,
                              const std::function<void()>& compact_if_needed,
                              const std::function<bool(size_t)>& ensure_bytes,
                              std::string& err_status,
                              std::string& err_msg) {
    // RFC 9112 §7.1: consume optional trailer fields up to the terminating empty line "\r\n".
    size_t trailer_bytes = 0;
    while (true) {
        compact_if_needed();
        size_t tcrlf = buf.find("\r\n", cursor);
        while (tcrlf == std::string::npos) {
            if (trailer_bytes + (buf.size() - cursor) > kMaxHttpHeaderBytes) {
                err_status = "431 Request Header Fields Too Large";
                err_msg = "HTTP chunked trailer exceeds 64 KiB limit";
                return false;
            }
            if (!ensure_bytes((buf.size() - cursor) + 1)) return false;
            tcrlf = buf.find("\r\n", cursor);
        }
        const size_t line_len = tcrlf - cursor;
        if (line_len == 0) {
            cursor = tcrlf + 2;
            return true;
        }
        trailer_bytes += line_len + 2;
        if (trailer_bytes > kMaxHttpHeaderBytes) {
            err_status = "431 Request Header Fields Too Large";
            err_msg = "HTTP chunked trailer exceeds 64 KiB limit";
            return false;
        }
        std::string_view tline(buf.data() + cursor, line_len);
        size_t tcol = tline.find(':');
        if (tline.find('\r') != std::string_view::npos ||
            tline.find('\n') != std::string_view::npos ||
            tcol == std::string_view::npos || tcol == 0) {
            err_status = "400 Bad Request";
            err_msg = "Malformed HTTP chunked trailer line";
            return false;
        }
        cursor = tcrlf + 2;
    }
}

bool read_chunked_http_body(int fd,
                            SteadyClock::time_point req_deadline,
                            std::string leftover,
                            HttpRequest& out,
                            std::string& err_status,
                            std::string& err_msg) {
    std::string buf = std::move(leftover);
    size_t cursor = 0;
    char tmp[8192];
    auto compact_if_needed = [&]() {
        if (cursor > 65536 && cursor * 2 >= buf.size()) {
            buf.erase(0, cursor);
            cursor = 0;
        }
    };
    auto ensure_bytes = [&](size_t needed_from_cursor) -> bool {
        while (buf.size() - cursor < needed_from_cursor) {
            if (SteadyClock::now() > req_deadline) {
                err_status = "408 Request Timeout";
                err_msg = "Total chunked body read deadline exceeded";
                return false;
            }
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                err_status = (errno == EAGAIN || errno == EWOULDBLOCK) ? "408 Request Timeout" : "400 Bad Request";
                err_msg = "Failed reading chunked request body";
                return false;
            }
            if (n == 0) {
                err_status = "400 Bad Request";
                err_msg = "Unexpected EOF in chunked request body";
                return false;
            }
            buf.append(tmp, static_cast<size_t>(n));
        }
        return true;
    };

    while (true) {
        compact_if_needed();
        size_t crlf = buf.find("\r\n", cursor);
        while (crlf == std::string::npos) {
            if (buf.size() - cursor > 1024) {
                err_status = "400 Bad Request";
                err_msg = "Malformed chunk header";
                return false;
            }
            if (!ensure_bytes((buf.size() - cursor) + 1)) return false;
            crlf = buf.find("\r\n", cursor);
        }
        std::string sz_line = buf.substr(cursor, crlf - cursor);
        auto semi = sz_line.find(';');
        if (semi != std::string::npos) sz_line.resize(semi);
        sz_line = trim_ascii(sz_line);
        if (sz_line.empty()) {
            err_status = "400 Bad Request";
            err_msg = "Empty chunk size";
            return false;
        }
        for (char hc : sz_line) {
            bool is_hex = (hc >= '0' && hc <= '9') || (hc >= 'a' && hc <= 'f') || (hc >= 'A' && hc <= 'F');
            if (!is_hex) {
                err_status = "400 Bad Request";
                err_msg = "Invalid hex chunk size";
                return false;
            }
        }
        errno = 0;
        char* ep = nullptr;
        unsigned long long chunk_sz = std::strtoull(sz_line.c_str(), &ep, 16);
        if (errno == ERANGE || ep == sz_line.c_str() || *ep != '\0') {
            err_status = "400 Bad Request";
            err_msg = "Invalid hex chunk size";
            return false;
        }
        cursor = crlf + 2;
        if (chunk_sz == 0) {
            return consume_chunked_trailers(buf, cursor, compact_if_needed, ensure_bytes, err_status, err_msg);
        }
        if (chunk_sz > kMaxHttpBodyBytes || out.body.size() > kMaxHttpBodyBytes - chunk_sz) {
            err_status = "413 Payload Too Large";
            err_msg = "Decoded chunked body exceeds 32 MiB limit";
            return false;
        }
        if (!ensure_bytes(static_cast<size_t>(chunk_sz) + 2)) return false;
        if (buf[cursor + static_cast<size_t>(chunk_sz)] != '\r' ||
            buf[cursor + static_cast<size_t>(chunk_sz) + 1] != '\n') {
            err_status = "400 Bad Request";
            err_msg = "Missing CRLF after chunk payload";
            return false;
        }
        out.body.append(buf.data() + cursor, static_cast<size_t>(chunk_sz));
        cursor += static_cast<size_t>(chunk_sz) + 2;
    }
}

bool read_content_length_body(int fd,
                              SteadyClock::time_point req_deadline,
                              size_t content_length,
                              std::string leftover,
                              HttpRequest& out,
                              std::string& err_status,
                              std::string& err_msg) {
    out.body = std::move(leftover);
    if (out.body.size() < content_length) {
        char tmp[8192];
        out.body.reserve(content_length);
        while (out.body.size() < content_length) {
            if (SteadyClock::now() > req_deadline) {
                err_status = "408 Request Timeout";
                err_msg = "Total HTTP body read deadline exceeded";
                return false;
            }
            size_t want = std::min(sizeof(tmp), content_length - out.body.size());
            ssize_t n = ::recv(fd, tmp, want, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                err_status = (errno == EAGAIN || errno == EWOULDBLOCK) ? "408 Request Timeout" : "400 Bad Request";
                err_msg = "Timed out or failed reading HTTP request body";
                return false;
            }
            if (n == 0) {
                err_status = "400 Bad Request";
                err_msg = "Truncated HTTP request body";
                return false;
            }
            out.body.append(tmp, static_cast<size_t>(n));
        }
    } else if (out.body.size() > content_length) {
        out.body.resize(content_length);
    }
    return true;
}

}  // namespace

bool read_http_request(int fd, HttpRequest& out, std::string& err_status, std::string& err_msg) {
    struct timeval rtv{};
    rtv.tv_sec = kClientRecvTimeoutSec;
    struct timeval stv{};
    stv.tv_sec = kClientSendTimeoutSec;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

    const auto req_deadline = SteadyClock::now() + std::chrono::seconds(30);
    std::string raw;
    size_t hdr_end = std::string::npos;
    if (!recv_http_header_block(fd, req_deadline, raw, hdr_end, err_status, err_msg)) {
        return false;
    }

    size_t first_crlf = raw.find("\r\n");
    if (!parse_http_request_line(raw, first_crlf, out, err_status, err_msg)) {
        return false;
    }

    ParsedHeaderMeta meta;
    if (!parse_http_header_fields(raw, first_crlf, hdr_end, out, meta, err_status, err_msg)) {
        return false;
    }

    if (meta.expect_100) {
        static const char k100[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!send_all_fd(fd, k100, sizeof(k100) - 1)) {
            err_status = "400 Bad Request";
            err_msg = "Failed to send 100 Continue";
            return false;
        }
    }

    std::string leftover = raw.substr(hdr_end + 4);
    if (meta.is_chunked) {
        return read_chunked_http_body(fd, req_deadline, std::move(leftover), out, err_status, err_msg);
    }
    if (meta.has_cl) {
        return read_content_length_body(fd, req_deadline, meta.content_length, std::move(leftover), out, err_status, err_msg);
    }
    return true;
}

bool extract_content_string(const JsonValue& val, std::string& out_text, std::string& err) {
    std::vector<ContentBlock> blocks;
    return extract_content_blocks(val, out_text, blocks, err);
}

bool extract_content_blocks(const JsonValue& val,
                            std::string& out_text,
                            std::vector<ContentBlock>& out_blocks,
                            std::string& err) {
    out_text.clear();
    out_blocks.clear();
    if (val.is_null()) {
        return true;
    }
    if (val.is_string()) {
        out_text = val.str_val;
        return true;
    }
    if (val.is_array()) {
        bool has_non_text = false;
        for (const auto& part : val.arr_val) {
            if (!part.is_object()) {
                err = "Each element in 'content' array must be an object";
                return false;
            }
            const auto* t = part.find("type");
            if (!t || !t->is_string() || t->str_val.empty()) {
                err = "Each content part must specify a non-empty string 'type'";
                return false;
            }
            if (t->str_val == "text") {
                const auto* txt = part.find("text");
                if (!txt || !txt->is_string()) {
                    err = "text content part must specify a string 'text' field";
                    return false;
                }
                out_text += txt->str_val;
                out_blocks.push_back(ContentBlock{"text", txt->str_val, "", ""});
            } else if (t->str_val == "image_url") {
                std::string url;
                if (const auto* iu = part.find("image_url")) {
                    if (iu->is_string()) {
                        url = iu->str_val;
                    } else if (iu->is_object()) {
                        if (const auto* u = iu->find("url"); u && u->is_string()) {
                            url = u->str_val;
                        }
                    }
                }
                if (url.empty()) {
                    err = "image_url content part must specify a non-empty string 'url'";
                    return false;
                }
                has_non_text = true;
                out_blocks.push_back(ContentBlock{"image_url", "", std::move(url), ""});
            } else if (t->str_val == "image") {
                std::string url;
                if (const auto* src = part.find("source"); src && src->is_object()) {
                    if (const auto* m = src->find("media_type"); m && !m->is_null() && !m->is_string()) {
                        err = "image content part 'source.media_type' must be a string";
                        return false;
                    }
                    if (const auto* d = src->find("data"); d && d->is_string() && !d->str_val.empty()) {
                        std::string mt = "image/png";
                        if (const auto* m = src->find("media_type"); m && m->is_string() && !m->str_val.empty()) {
                            mt = m->str_val;
                        }
                        url = "data:" + mt + ";base64," + d->str_val;
                    }
                } else if (const auto* u = part.find("url"); u && u->is_string()) {
                    url = u->str_val;
                }
                if (url.empty()) {
                    err = "image content part must specify non-empty 'source.data' or 'url'";
                    return false;
                }
                has_non_text = true;
                out_blocks.push_back(ContentBlock{"image_url", "", std::move(url), ""});
            } else {
                err = "Unsupported content part type: " + t->str_val;
                return false;
            }
        }
        if (!has_non_text) {
            out_blocks.clear();
        }
        return true;
    }
    err = "Message 'content' must be a string, null, or array of content parts";
    return false;
}

std::string build_sse_chunk_json(const std::string& req_id,
                                 int64_t created_ts,
                                 const std::string& model_name,
                                 bool is_completion,
                                 const std::string* role_delta,
                                 const std::string* content_delta,
                                 const std::string* finish_reason,
                                 const std::string* reasoning_delta,
                                 const std::string* tool_calls_json_delta) {
    std::ostringstream oss;
    if (is_completion) {
        oss << "{\"id\":\"" << json_escape(req_id)
            << "\",\"object\":\"text_completion\",\"created\":" << created_ts
            << ",\"model\":\"" << json_escape(model_name)
            << "\",\"choices\":[{\"index\":0,\"text\":\""
            << (content_delta ? json_escape(*content_delta) : "")
            << "\",\"finish_reason\":";
        if (finish_reason) oss << "\"" << json_escape(*finish_reason) << "\"";
        else oss << "null";
        oss << "}]}";
    } else {
        oss << "{\"id\":\"" << json_escape(req_id)
            << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
            << ",\"model\":\"" << json_escape(model_name)
            << "\",\"choices\":[{\"index\":0,\"delta\":{";
        bool first = true;
        if (role_delta) {
            oss << "\"role\":\"" << json_escape(*role_delta) << "\"";
            first = false;
        }
        if (reasoning_delta) {
            if (!first) oss << ",";
            oss << "\"reasoning_content\":\"" << json_escape(*reasoning_delta) << "\"";
            first = false;
        }
        if (content_delta) {
            if (!first) oss << ",";
            oss << "\"content\":\"" << json_escape(*content_delta) << "\"";
            first = false;
        }
        if (tool_calls_json_delta) {
            if (!first) oss << ",";
            oss << "\"tool_calls\":" << *tool_calls_json_delta;
            first = false;
        }
        oss << "},\"finish_reason\":";
        if (finish_reason) oss << "\"" << json_escape(*finish_reason) << "\"";
        else oss << "null";
        oss << "}]}";
    }
    return oss.str();
}

std::string build_sse_usage_chunk_json(const std::string& req_id,
                                       int64_t created_ts,
                                       const std::string& model_name,
                                       bool is_completion,
                                       int prompt_tokens,
                                       int completion_tokens,
                                       int cached_tokens) {
    std::ostringstream oss;
    oss << "{\"id\":\"" << json_escape(req_id)
        << "\",\"object\":\"" << (is_completion ? "text_completion" : "chat.completion.chunk")
        << "\",\"created\":" << created_ts
        << ",\"model\":\"" << json_escape(model_name)
        << "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" << prompt_tokens
        << ",\"completion_tokens\":" << completion_tokens
        << ",\"total_tokens\":" << (prompt_tokens + completion_tokens)
        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cached_tokens << "}}}";
    return oss.str();
}

}  // namespace http
}  // namespace spark
