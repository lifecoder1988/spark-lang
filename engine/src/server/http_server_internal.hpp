#pragma once

#include "http_codec.hpp"
#include "spark/json_lite.hpp"
#include "spark/tokenizer.hpp"
#include "spark/tool_parser.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace spark {
namespace srv_internal {

bool is_signal_stop() noexcept;
void reset_signal_stop() noexcept;
void handle_shutdown_signal(int) noexcept;

struct SseStreamState {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> pending_toks;
    std::string utf8_carry;
    ToolStreamParser parser;
    bool streamed_any = false;
    bool write_ok = true;
    bool gen_done = false;
    SseStreamState(bool thinking, bool has_tools) : parser(thinking, has_tools) {}
};

inline void queue_sse_parser_deltas(const std::string& req_id,
                                    int64_t created_ts,
                                    const std::string& model_name,
                                    bool is_comp,
                                    const std::vector<ToolStreamParser::Delta>& deltas,
                                    std::deque<std::string>& out_q) {
    for (const auto& d : deltas) {
        std::string chunk;
        if (d.kind == ToolStreamParser::DeltaKind::Reasoning) {
            chunk = "data: " + http::build_sse_chunk_json(
                req_id, created_ts, model_name, is_comp,
                nullptr, nullptr, nullptr, &d.text, nullptr) + "\n\n";
        } else if (d.kind == ToolStreamParser::DeltaKind::Content) {
            chunk = "data: " + http::build_sse_chunk_json(
                req_id, created_ts, model_name, is_comp,
                nullptr, &d.text, nullptr) + "\n\n";
        } else if (d.kind == ToolStreamParser::DeltaKind::ToolCallComplete) {
            std::string fn_name = d.tool_call.namespace_name.empty()
                ? d.tool_call.name
                : (d.tool_call.namespace_name + "::" + d.tool_call.name);
            std::ostringstream tss;
            tss << "[{\"index\":" << d.tool_index
                << ",\"id\":\"" << json_escape(d.tool_call.id)
                << "\",\"type\":\"function\",\"function\":{\"name\":\""
                << json_escape(fn_name)
                << "\",\"arguments\":\""
                << json_escape(d.tool_call.arguments) << "\"}}]";
            std::string tc_json = tss.str();
            chunk = "data: " + http::build_sse_chunk_json(
                req_id, created_ts, model_name, is_comp,
                nullptr, nullptr, nullptr, nullptr, &tc_json) + "\n\n";
        }
        if (!chunk.empty()) out_q.push_back(std::move(chunk));
    }
}

inline std::string decode_token_for_sse(const Tokenizer& tokenizer, int32_t tok, std::string& carry, bool is_comp) {
    if (is_comp) return tokenizer.decode_token_stream(tok, carry, true);
    if (tokenizer.is_special_token(tok)) {
        std::string sp = tokenizer.decode_token(tok, false);
        if (sp == "<think>" || sp == "</think>" || sp.find("DSML") != std::string::npos) {
            std::string out;
            if (!carry.empty()) {
                out += "\xEF\xBF\xBD";
                carry.clear();
            }
            out += sp;
            return out;
        }
        return "";
    }
    return tokenizer.decode_token_stream(tok, carry, true);
}

inline uint64_t generate_random_seed(uint64_t seq) {
    std::random_device rd;
    uint64_t r = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t s = r ^ (t * 0x9E3779B97F4A7C15ULL) ^ (seq * 0xBF58476D1CE4E5B9ULL);
    return s ? s : 1ULL;
}

inline uint64_t max_rss_bytes() {
#ifdef __linux__
    struct rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;
    }
#endif
    return 0;
}

inline uint64_t live_resident_bytes() {
#ifdef __linux__
    std::ifstream f("/proc/self/statm");
    uint64_t total_pages = 0, rss_pages = 0;
    if (f >> total_pages >> rss_pages) {
        long page_sz = ::sysconf(_SC_PAGESIZE);
        if (page_sz > 0) {
            return rss_pages * static_cast<uint64_t>(page_sz);
        }
    }
    return max_rss_bytes();
#else
    return 0;
#endif
}

inline bool poll_socket_disconnected(int fd) noexcept {
    if (fd < 0) return false;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = 0;
    int rc = ::poll(&pfd, 1, 0);
    return rc > 0 && ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0);
}

inline int bind_and_listen_http_socket(const std::string& host,
                                       int port,
                                       void (*prev_sigint)(int),
                                       void (*prev_sigterm)(int),
                                       int& out_actual_port) {
    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (host.empty()) hints.ai_flags = AI_PASSIVE;
    struct addrinfo* res = nullptr;
    std::string port_str = std::to_string(port);
    int gai = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        std::signal(SIGINT, prev_sigint);
        std::signal(SIGTERM, prev_sigterm);
        throw std::runtime_error("Failed to resolve HTTP bind host '" + host + "': " + ::gai_strerror(gai));
    }
    int sfd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (sfd < 0) {
        ::freeaddrinfo(res);
        std::signal(SIGINT, prev_sigint);
        std::signal(SIGTERM, prev_sigterm);
        throw std::runtime_error("HTTP socket() failed");
    }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (::bind(sfd, res->ai_addr, res->ai_addrlen) != 0 || ::listen(sfd, 64) != 0) {
        ::freeaddrinfo(res);
        ::close(sfd);
        std::signal(SIGINT, prev_sigint);
        std::signal(SIGTERM, prev_sigterm);
        throw std::runtime_error("HTTP bind/listen failed on " + host + ":" + std::to_string(port));
    }
    ::freeaddrinfo(res);
    sockaddr_in bound_addr{};
    socklen_t blen = sizeof(bound_addr);
    out_actual_port = port;
    if (::getsockname(sfd, reinterpret_cast<sockaddr*>(&bound_addr), &blen) == 0) {
        out_actual_port = ntohs(bound_addr.sin_port);
    }
    return sfd;
}

}  // namespace srv_internal
}  // namespace spark
