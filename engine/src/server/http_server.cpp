#include "spark/server.hpp"
#include "http_codec.hpp"
#include "spark/cluster_control.hpp"
#include "spark/constrained_decoder.hpp"
#include "spark/json_lite.hpp"
#include "spark/log.hpp"
#include "spark/runtime_config.hpp"
#include "spark/vision.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <ctime>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace spark {

namespace {

volatile sig_atomic_t g_signal_stop = 0;

void handle_shutdown_signal(int) {
    g_signal_stop = 1;
}

uint64_t generate_random_seed(uint64_t seq) {
    std::random_device rd;
    uint64_t r = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t s = r ^ (t * 0x9E3779B97F4A7C15ULL) ^ (seq * 0xBF58476D1CE4E5B9ULL);
    return s ? s : 1ULL;
}

uint64_t current_rss_bytes() {
#ifdef __linux__
    struct rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;
    }
#endif
    return 0;
}

}  // namespace

OpenAIServer::OpenAIServer(DeepSeekV41Model& model,
                           Tokenizer& tokenizer,
                           std::shared_ptr<Communicator> comm,
                           std::string served_model_name)
    : model_(model), tokenizer_(tokenizer), comm_(std::move(comm)), served_model_name_(std::move(served_model_name)) {
    const auto& rcfg = RuntimeConfig::global();
    max_batch_ = rcfg.max_batch;
    max_concurrent_conns_ = rcfg.max_conns;
    max_pending_reqs_ = rcfg.max_queue;
    api_key_ = rcfg.api_key;
}

void OpenAIServer::request_stop() {
    stop_requested_.store(true);
    queue_cv_.notify_all();
}

void OpenAIServer::run_worker_loop(DeepSeekV41Model& model, Communicator& comm) {
    run_cluster_worker_loop(model, comm);
}

std::shared_ptr<VocabByteIndex> OpenAIServer::get_or_build_vocab_index() {
    std::lock_guard<std::mutex> lk(vocab_idx_mu_);
    if (!vocab_index_) {
        vocab_index_ = VocabByteIndex::build(tokenizer_, model_.config().vocab_size);
    }
    return vocab_index_;
}

std::string OpenAIServer::handle_models() const {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(served_model_name_)
        << "\",\"object\":\"model\",\"owned_by\":\"spark-lang\"}]}";
    return oss.str();
}

std::string OpenAIServer::handle_metrics() const {
    auto rc = model_.radix_cache_stats();
    size_t qdepth = 0;
    {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(queue_mu_));
        qdepth = pending_.size();
    }
    std::ostringstream oss;
    oss << "# HELP spark_requests_total Total inference requests completed\n"
        << "# TYPE spark_requests_total counter\n"
        << "spark_requests_total " << metrics_requests_total_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_requests_errors_total Total inference requests that failed\n"
        << "# TYPE spark_requests_errors_total counter\n"
        << "spark_requests_errors_total " << metrics_requests_errors_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_active_connections Current active HTTP connections\n"
        << "# TYPE spark_active_connections gauge\n"
        << "spark_active_connections " << active_conns_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_queue_depth Pending requests awaiting inference batch\n"
        << "# TYPE spark_queue_depth gauge\n"
        << "spark_queue_depth " << qdepth << "\n"
        << "# HELP spark_prompt_tokens_total Total prompt tokens processed\n"
        << "# TYPE spark_prompt_tokens_total counter\n"
        << "spark_prompt_tokens_total " << metrics_prompt_tokens_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_generated_tokens_total Total completion tokens generated\n"
        << "# TYPE spark_generated_tokens_total counter\n"
        << "spark_generated_tokens_total " << metrics_generated_tokens_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_dspark_drafted_total Total DSpark speculative tokens drafted\n"
        << "# TYPE spark_dspark_drafted_total counter\n"
        << "spark_dspark_drafted_total " << metrics_dspark_drafted_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_dspark_accepted_total Total DSpark speculative tokens accepted\n"
        << "# TYPE spark_dspark_accepted_total counter\n"
        << "spark_dspark_accepted_total " << metrics_dspark_accepted_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_radix_cache_hits_total RadixAttention prefix cache hits\n"
        << "# TYPE spark_radix_cache_hits_total counter\n"
        << "spark_radix_cache_hits_total " << rc.hits << "\n"
        << "# HELP spark_radix_cache_misses_total RadixAttention prefix cache misses\n"
        << "# TYPE spark_radix_cache_misses_total counter\n"
        << "spark_radix_cache_misses_total " << rc.misses << "\n"
        << "# HELP spark_radix_cache_used_bytes RadixAttention prefix cache memory usage in bytes\n"
        << "# TYPE spark_radix_cache_used_bytes gauge\n"
        << "spark_radix_cache_used_bytes " << rc.current_bytes << "\n"
        << "# HELP spark_process_max_rss_bytes Process peak resident set size in bytes\n"
        << "# TYPE spark_process_max_rss_bytes gauge\n"
        << "spark_process_max_rss_bytes " << current_rss_bytes() << "\n";
    return oss.str();
}

std::string OpenAIServer::build_chat_json(const std::string& req_id,
                                          int64_t created_ts,
                                          const std::vector<int32_t>& out_ids,
                                          const GenerationStats& st,
                                          int max_new_tokens,
                                          bool is_completion,
                                          bool thinking,
                                          bool has_tools) const {
    const int32_t eos_id = model_.config().eos_token_id;
    const bool hit_eos = (!out_ids.empty() && out_ids.back() == eos_id);
    std::vector<int32_t> clean_ids = out_ids;
    if (hit_eos) clean_ids.pop_back();

    // Helper: decode keeping <think>, </think>, and ｜DSML｜ markers while hiding BOS/EOS/turn tokens
    auto decode_preserving_markup = [&](const std::vector<int32_t>& ids) -> std::string {
        std::string out;
        for (int32_t id : ids) {
            if (!tokenizer_.is_special_token(id)) {
                out += tokenizer_.decode_token(id, false);
            } else {
                std::string sp = tokenizer_.decode_token(id, false);
                if (sp == "<think>" || sp == "</think>" || sp.find("DSML") != std::string::npos) {
                    out += sp;
                }
            }
        }
        return out;
    };

    std::ostringstream oss;
    if (is_completion) {
        const std::string reply = tokenizer_.decode(clean_ids, true);
        const std::string finish_reason = hit_eos ? "stop"
                                                  : (static_cast<int>(out_ids.size()) >= max_new_tokens ? "length" : "stop");
        oss << "{\"id\":\"" << json_escape(req_id)
            << "\",\"object\":\"text_completion\",\"created\":" << created_ts
            << ",\"model\":\"" << json_escape(served_model_name_)
            << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(reply)
            << "\",\"finish_reason\":\"" << finish_reason
            << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
            << ",\"completion_tokens\":" << st.generated_tokens
            << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens)
            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_prompt_tokens << "}}}";
    } else {
        const std::string raw_reply = decode_preserving_markup(clean_ids);
        auto parsed = parse_assistant_completion(raw_reply, thinking);
        if (!has_tools) {
            parsed.tool_calls.clear();
        }
        const bool called_tools = !parsed.tool_calls.empty();
        const std::string finish_reason = called_tools
            ? "tool_calls"
            : (hit_eos ? "stop" : (static_cast<int>(out_ids.size()) >= max_new_tokens ? "length" : "stop"));

        oss << "{\"id\":\"" << json_escape(req_id)
            << "\",\"object\":\"chat.completion\",\"created\":" << created_ts
            << ",\"model\":\"" << json_escape(served_model_name_)
            << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
        if (called_tools && parsed.content.empty()) {
            oss << "null";
        } else {
            oss << "\"" << json_escape(parsed.content) << "\"";
        }
        if (parsed.has_reasoning && !parsed.reasoning_content.empty()) {
            oss << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning_content) << "\"";
        }
        if (called_tools) {
            oss << ",\"tool_calls\":" << serialize_tool_calls_json(parsed.tool_calls);
        }
        oss << "},\"finish_reason\":\"" << finish_reason
            << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
            << ",\"completion_tokens\":" << st.generated_tokens
            << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens)
            << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_prompt_tokens << "}}}";
    }
    return oss.str();
}

void OpenAIServer::handle_client(int client_fd) {
    http::HttpRequest req;
    std::string err_status, err_msg;
    if (!http::read_http_request(client_fd, req, err_status, err_msg)) {
        if (!err_status.empty()) {
            http::send_openai_error(client_fd, err_status, err_msg);
        }
        return;
    }

    if (req.method == "OPTIONS") {
        http::send_http_response(client_fd, "204 No Content", "text/plain", "");
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        auto rc = model_.radix_cache_stats();
        std::ostringstream hs;
        hs << "{\"status\":\"ok\",\"engine\":\"spark-infer\",\"radix_cache\":{\"hits\":" << rc.hits
           << ",\"misses\":" << rc.misses
           << ",\"cached_tokens_served\":" << rc.cached_tokens_served
           << ",\"entries\":" << rc.num_entries
           << ",\"used_bytes\":" << rc.current_bytes << "}}";
        http::send_http_response(client_fd, "200 OK", "application/json", hs.str());
        return;
    }

    if (req.method == "GET" && req.path == "/ready") {
        if (stop_requested_.load() || g_signal_stop || bound_port_.load() <= 0) {
            http::send_http_response(client_fd, "503 Service Unavailable", "application/json", "{\"ready\":false}");
        } else {
            http::send_http_response(client_fd, "200 OK", "application/json", "{\"ready\":true}");
        }
        return;
    }

    // Optional Bearer token authentication on /metrics and /v1/* endpoints (RFC 7235 case-insensitive scheme, constant-time compare).
    auto check_bearer_auth = [&]() -> bool {
        if (api_key_.empty()) return true;
        auto it = req.headers.find("authorization");
        if (it == req.headers.end() || it->second.size() < 7) return false;
        std::string scheme = it->second.substr(0, 7);
        for (char& ch : scheme) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (scheme != "bearer ") return false;
        std::string_view got = std::string_view(it->second).substr(7);
        volatile uint8_t diff = (got.size() == api_key_.size()) ? 0u : 1u;
        const size_t n = std::min(got.size(), api_key_.size());
        for (size_t i = 0; i < n; ++i) {
            diff |= static_cast<uint8_t>(got[i]) ^ static_cast<uint8_t>(api_key_[i]);
        }
        return diff == 0u;
    };

    if (req.method == "GET" && req.path == "/metrics") {
        if (!check_bearer_auth()) {
            http::send_openai_error(client_fd, "401 Unauthorized", "Invalid or missing API key",
                                    "authentication_error", "invalid_api_key");
            return;
        }
        http::send_http_response(client_fd, "200 OK", "text/plain; version=0.0.4; charset=utf-8", handle_metrics());
        return;
    }

    if (!check_bearer_auth()) {
        http::send_openai_error(client_fd, "401 Unauthorized", "Invalid or missing API key",
                                "authentication_error", "invalid_api_key");
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        http::send_http_response(client_fd, "200 OK", "application/json", handle_models());
        return;
    }

    const bool is_chat = (req.method == "POST" && req.path == "/v1/chat/completions");
    const bool is_comp = (req.method == "POST" && req.path == "/v1/completions");
    if (!is_chat && !is_comp) {
        http::send_openai_error(client_fd, "404 Not Found", "Endpoint not found: " + req.path,
                                "invalid_request_error", "not_found");
        return;
    }

    JsonValue root;
    std::string jerr;
    if (!JsonParser::parse(req.body, root, &jerr) || !root.is_object()) {
        http::send_openai_error(client_fd, "400 Bad Request",
                                "Invalid JSON body: " + (jerr.empty() ? "root must be an object" : jerr));
        return;
    }

    auto pr = std::make_shared<PendingChatReq>();
    pr->is_completion = is_comp;
    const uint64_t seq = req_seq_.fetch_add(1);
    pr->request_id = (is_comp ? "cmpl-spark-" : "chatcmpl-spark-") + std::to_string(seq);
    pr->created_ts = static_cast<int64_t>(std::time(nullptr));

    if (const auto* v = root.find("stream")) {
        if (!v->is_bool()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'stream' must be a boolean");
            return;
        }
        pr->stream = v->bool_val;
    }

    const auto* max_tok_v = root.find("max_completion_tokens");
    if (!max_tok_v) max_tok_v = root.find("max_tokens");
    if (max_tok_v && !max_tok_v->is_null()) {
        if (!max_tok_v->is_number()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'max_tokens' must be an integer");
            return;
        }
        int64_t mt = max_tok_v->as_int(-1);
        if (mt <= 0) {
            http::send_openai_error(client_fd, "400 Bad Request", "'max_tokens' must be >= 1");
            return;
        }
        pr->params.max_new_tokens = static_cast<int>(std::min<int64_t>(mt, model_.config().runtime_max_seq_len));
    }

    if (const auto* v = root.find("temperature"); v && !v->is_null()) {
        if (!v->is_number()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'temperature' must be a number");
            return;
        }
        double t = v->as_double();
        if (!std::isfinite(t) || t < 0.0 || t > 2.0) {
            http::send_openai_error(client_fd, "400 Bad Request", "'temperature' must be in [0.0, 2.0]");
            return;
        }
        pr->params.temperature = static_cast<float>(t);
    }

    if (const auto* v = root.find("top_p"); v && !v->is_null()) {
        if (!v->is_number()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'top_p' must be a number");
            return;
        }
        double tp = v->as_double();
        if (!std::isfinite(tp) || tp <= 0.0 || tp > 1.0) {
            http::send_openai_error(client_fd, "400 Bad Request", "'top_p' must be in (0.0, 1.0]");
            return;
        }
        pr->params.top_p = static_cast<float>(tp);
    }

    if (const auto* v = root.find("top_k"); v && !v->is_null()) {
        if (!v->is_number()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'top_k' must be an integer");
            return;
        }
        int64_t tk = v->as_int(0);
        if (tk <= 0) {
            http::send_openai_error(client_fd, "400 Bad Request", "'top_k' must be >= 1");
            return;
        }
        pr->params.top_k = static_cast<int>(std::min<int64_t>(tk, model_.config().vocab_size));
    }

    if (const auto* v = root.find("seed"); v && !v->is_null()) {
        if (!v->is_number()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'seed' must be an integer");
            return;
        }
        int64_t sd = v->as_int(42);
        pr->params.seed = (sd == 0) ? 1ULL : static_cast<uint64_t>(sd);
    } else {
        pr->params.seed = generate_random_seed(seq);
    }

    pr->params.expert_topp = model_.expert_topp();
    if (const auto* v = root.find("expert_topp"); v && !v->is_null()) {
        if (!v->is_number()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'expert_topp' must be a number");
            return;
        }
        double et = v->as_double();
        if (!std::isfinite(et) || et <= 0.0 || et > 1.0) {
            http::send_openai_error(client_fd, "400 Bad Request", "'expert_topp' must be in (0.0, 1.0]");
            return;
        }
        pr->params.expert_topp = static_cast<float>(et);
    }

    if (is_chat) {
        const auto* msgs_v = root.find("messages");
        if (!msgs_v || !msgs_v->is_array() || msgs_v->arr_val.empty()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'messages' must be a non-empty array");
            return;
        }
        std::vector<ChatMessage> messages;
        messages.reserve(msgs_v->arr_val.size());
        std::vector<std::string> raw_image_urls;
        for (const auto& m : msgs_v->arr_val) {
            if (!m.is_object()) {
                http::send_openai_error(client_fd, "400 Bad Request", "Each element in 'messages' must be an object");
                return;
            }
            const auto* role_v = m.find("role");
            if (!role_v || !role_v->is_string() || role_v->str_val.empty()) {
                http::send_openai_error(client_fd, "400 Bad Request", "Each message must have a non-empty string 'role'");
                return;
            }
            ChatMessage cm;
            cm.role = role_v->str_val;
            if (const auto* cont_v = m.find("content")) {
                std::string cerr;
                if (!http::extract_content_blocks(*cont_v, cm.content, cm.content_blocks, cerr)) {
                    http::send_openai_error(client_fd, "400 Bad Request", cerr);
                    return;
                }
                for (const auto& blk : cm.content_blocks) {
                    if (blk.type == "image_url") {
                        if (cm.role != "user") {
                            http::send_openai_error(client_fd, "400 Bad Request",
                                                    "image_url content blocks are only supported in 'user' messages");
                            return;
                        }
                        raw_image_urls.push_back(blk.image_url);
                    }
                }
            }
            if (const auto* rc_v = m.find("reasoning_content"); rc_v && rc_v->is_string()) {
                cm.reasoning_content = rc_v->str_val;
            }
            if (const auto* tcid_v = m.find("tool_call_id"); tcid_v && tcid_v->is_string()) {
                cm.tool_call_id = tcid_v->str_val;
            }
            if (const auto* tcs_v = m.find("tool_calls"); tcs_v && tcs_v->is_array()) {
                for (const auto& tc_item : tcs_v->arr_val) {
                    if (!tc_item.is_object()) continue;
                    ToolCall tc;
                    if (const auto* idv = tc_item.find("id"); idv && idv->is_string()) tc.id = idv->str_val;
                    if (const auto* fnv = tc_item.find("function"); fnv && fnv->is_object()) {
                        if (const auto* nv = fnv->find("name"); nv && nv->is_string()) tc.name = nv->str_val;
                        if (const auto* av = fnv->find("arguments")) {
                            tc.arguments = av->is_string() ? av->str_val : json_stringify(*av);
                        }
                    }
                    if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
                }
            }
            messages.push_back(std::move(cm));
        }

        bool thinking = true;
        if (const auto* tv = root.find("enable_thinking"); tv && tv->is_bool()) {
            thinking = tv->bool_val;
        } else if (const auto* ctk = root.find("chat_template_kwargs"); ctk && ctk->is_object()) {
            if (const auto* et = ctk->find("enable_thinking"); et && et->is_bool()) {
                thinking = et->bool_val;
            }
        }
        pr->thinking = thinking;

        ChatRenderOptions render_opts;
        render_opts.thinking = thinking;
        // Emit Reasoning Effort header automatically on full V4.1 tokenizer or when explicitly requested
        const bool has_v41_sys = (tokenizer_.token_id("<\xEF\xBD\x9C" "System\xEF\xBD\x9C>") >= 0);
        render_opts.reasoning_effort = (thinking && has_v41_sys) ? 75 : 0;
        if (const auto* re_v = root.find("reasoning_effort"); re_v && !re_v->is_null()) {
            if (re_v->is_number()) {
                render_opts.reasoning_effort = std::clamp(static_cast<int>(re_v->as_int(75)), 1, 100);
            } else if (re_v->is_string()) {
                if (re_v->str_val == "low") render_opts.reasoning_effort = 50;
                else if (re_v->str_val == "medium" || re_v->str_val == "high") render_opts.reasoning_effort = 75;
                else if (re_v->str_val == "max") render_opts.reasoning_effort = 100;
                else {
                    http::send_openai_error(client_fd, "400 Bad Request",
                                            "'reasoning_effort' must be an integer [1,100] or one of 'low','medium','high','max'");
                    return;
                }
            }
        }

        // Parse OpenAI `tools` and `tool_choice`
        if (const auto* tools_v = root.find("tools"); tools_v && !tools_v->is_null()) {
            if (!tools_v->is_array()) {
                http::send_openai_error(client_fd, "400 Bad Request", "'tools' must be an array");
                return;
            }
            for (const auto& titem : tools_v->arr_val) {
                if (!titem.is_object()) continue;
                const JsonValue* fn_obj = titem.find("function");
                if (!fn_obj || !fn_obj->is_object()) {
                    http::send_openai_error(client_fd, "400 Bad Request", "Each tool must contain a 'function' object");
                    return;
                }
                const auto* name_v = fn_obj->find("name");
                if (!name_v || !name_v->is_string() || name_v->str_val.empty()) {
                    http::send_openai_error(client_fd, "400 Bad Request", "Each tool function must have a non-empty 'name'");
                    return;
                }
                ToolDefinition td;
                td.name = name_v->str_val;
                if (const auto* dv = fn_obj->find("description"); dv && dv->is_string()) {
                    td.description = dv->str_val;
                }
                if (const auto* pv = fn_obj->find("parameters"); pv && pv->is_object()) {
                    td.parameters_json = json_stringify(*pv);
                }
                if (const auto* nsv = titem.find("namespace"); nsv && nsv->is_string()) {
                    td.namespace_name = nsv->str_val;
                }
                render_opts.tools.push_back(std::move(td));
            }
            pr->has_tools = !render_opts.tools.empty();
        }
        if (const auto* tc_v = root.find("tool_choice"); tc_v && !tc_v->is_null()) {
            if (tc_v->is_string()) {
                if (tc_v->str_val != "auto" && tc_v->str_val != "none" && tc_v->str_val != "required") {
                    http::send_openai_error(client_fd, "400 Bad Request",
                                            "'tool_choice' string must be 'auto', 'none', or 'required'");
                    return;
                }
                render_opts.tool_choice = tc_v->str_val;
            } else if (tc_v->is_object()) {
                const auto* fn = tc_v->find("function");
                const auto* fn_name = (fn && fn->is_object()) ? fn->find("name") : nullptr;
                if (!fn_name || !fn_name->is_string() || fn_name->str_val.empty()) {
                    http::send_openai_error(client_fd, "400 Bad Request",
                                            "'tool_choice' object must specify function.name");
                    return;
                }
                render_opts.tool_choice = "function:" + fn_name->str_val;
            } else {
                http::send_openai_error(client_fd, "400 Bad Request", "Invalid 'tool_choice'");
                return;
            }
        }

        // Parse OpenAI `response_format` (json_object / json_schema)
        if (const auto* rf_v = root.find("response_format"); rf_v && !rf_v->is_null()) {
            if (!rf_v->is_object()) {
                http::send_openai_error(client_fd, "400 Bad Request", "'response_format' must be an object");
                return;
            }
            const auto* rtype = rf_v->find("type");
            if (!rtype || !rtype->is_string()) {
                http::send_openai_error(client_fd, "400 Bad Request", "'response_format.type' must be a string");
                return;
            }
            const int32_t think_end_id = tokenizer_.token_id("</think>");
            if (rtype->str_val == "json_object") {
                auto dec = std::make_shared<JsonSchemaConstrainedDecoder>();
                dec->init_json_object(get_or_build_vocab_index(), model_.config().eos_token_id,
                                      thinking, think_end_id);
                pr->constrained = std::move(dec);
                render_opts.response_format_schema_json = "{\"type\":\"object\"}";
            } else if (rtype->str_val == "json_schema") {
                const auto* js_obj = rf_v->find("json_schema");
                const auto* sch = (js_obj && js_obj->is_object()) ? js_obj->find("schema") : nullptr;
                if (!sch || !sch->is_object()) {
                    http::send_openai_error(client_fd, "400 Bad Request",
                                            "'response_format.json_schema.schema' must be a JSON Schema object");
                    return;
                }
                auto dec = std::make_shared<JsonSchemaConstrainedDecoder>();
                std::string serr;
                if (!dec->init_json_schema(*sch, get_or_build_vocab_index(), model_.config().eos_token_id,
                                           thinking, think_end_id, &serr)) {
                    http::send_openai_error(client_fd, "400 Bad Request",
                                            "Invalid JSON Schema in response_format: " + serr);
                    return;
                }
                pr->constrained = std::move(dec);
                render_opts.response_format_schema_json = json_stringify(*sch);
            } else if (rtype->str_val != "text") {
                http::send_openai_error(client_fd, "400 Bad Request",
                                        "Unsupported response_format.type: " + rtype->str_val);
                return;
            }
        }

        // Decode and preprocess any VL images in content_blocks (enforce <= 64 matching multi-rank wire cap)
        if (!raw_image_urls.empty()) {
            if (raw_image_urls.size() > 64) {
                http::send_openai_error(client_fd, "400 Bad Request",
                                        "Too many images in a single request (max 64)");
                return;
            }
            if (!model_.has_vision()) {
                http::send_openai_error(client_fd, "400 Bad Request",
                                        "This checkpoint has no Vision Encoder weights; rebuild .spkw with --include-vision");
                return;
            }
            pr->images.reserve(raw_image_urls.size());
            for (const auto& url : raw_image_urls) {
                RgbImage rgb;
                std::string ierr;
                if (!decode_image_url(url, rgb, &ierr)) {
                    http::send_openai_error(client_fd, "400 Bad Request", "Failed to decode image_url: " + ierr);
                    return;
                }
                ImageInput img_in;
                if (!preprocess_image(rgb, model_.config(), img_in, &ierr)) {
                    http::send_openai_error(client_fd, "400 Bad Request", "Failed to preprocess image: " + ierr);
                    return;
                }
                pr->images.push_back(std::move(img_in));
            }
        }

        const bool use_v41_opts = pr->has_tools ||
                                  !render_opts.response_format_schema_json.empty() ||
                                  !raw_image_urls.empty() ||
                                  render_opts.reasoning_effort > 0 ||
                                  std::any_of(messages.begin(), messages.end(), [](const ChatMessage& m) {
                                      return m.role == "tool" || !m.tool_calls.empty() || !m.reasoning_content.empty();
                                  });

        if (use_v41_opts) {
            int32_t img_tid = tokenizer_.token_id("<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>");
            if (img_tid < 0) img_tid = model_.config().image_token_id;
            auto base_ids = tokenizer_.format_chat_ids(messages, render_opts, img_tid);
            if (pr->images.empty() && messages.size() >= 2 &&
                (messages[0].role == "system" || messages[0].role == "developer")) {
                int32_t user_tid = tokenizer_.token_id("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>");
                if (user_tid >= 0) {
                    auto it_u = std::find(base_ids.begin(), base_ids.end(), user_tid);
                    if (it_u != base_ids.end()) {
                        pr->params.prefix_hint_len = static_cast<int>(std::distance(base_ids.begin(), it_u));
                    }
                }
            }
            if (!pr->images.empty()) {
                std::vector<int32_t> expanded;
                expanded.reserve(base_ids.size() + pr->images.size() * 128);
                size_t img_cursor = 0;
                for (int32_t tid : base_ids) {
                    if (tid == img_tid && img_cursor < pr->images.size()) {
                        pr->images[img_cursor].start = static_cast<int>(expanded.size());
                        int n_tok = pr->images[img_cursor].num_llm_tokens();
                        expanded.insert(expanded.end(), static_cast<size_t>(n_tok), img_tid);
                        ++img_cursor;
                    } else {
                        expanded.push_back(tid);
                    }
                }
                pr->prompt_ids = std::move(expanded);
            } else {
                pr->prompt_ids = std::move(base_ids);
            }
        } else {
            if (messages.size() >= 2 && (messages[0].role == "system" || messages[0].role == "developer")) {
                auto sys_ids = tokenizer_.format_system_prefix_ids(messages[0].content);
                pr->params.prefix_hint_len = static_cast<int>(sys_ids.size());
            }
            pr->prompt_ids = tokenizer_.format_chat_ids(messages, thinking);
        }
    } else {
        const auto* p_v = root.find("prompt");
        if (!p_v || !p_v->is_string() || p_v->str_val.empty()) {
            http::send_openai_error(client_fd, "400 Bad Request", "'prompt' must be a non-empty string");
            return;
        }
        pr->prompt_ids = tokenizer_.encode(p_v->str_val, false);
    }

    if (pr->prompt_ids.empty()) {
        http::send_openai_error(client_fd, "400 Bad Request", "Encoded prompt must not be empty");
        return;
    }
    const int max_seq = model_.config().runtime_max_seq_len;
    if (static_cast<int>(pr->prompt_ids.size()) > max_seq) {
        http::send_openai_error(client_fd, "400 Bad Request",
                                "Prompt token count (" + std::to_string(pr->prompt_ids.size()) +
                                    ") exceeds model context limit (" + std::to_string(max_seq) + ")");
        return;
    }
    const int avail_new = std::max(1, max_seq - static_cast<int>(pr->prompt_ids.size()) + 1);
    pr->params.max_new_tokens = std::min(pr->params.max_new_tokens, avail_new);

    struct StreamState {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> out_chunks;
        std::string utf8_carry;
        ToolStreamParser parser;
        bool streamed_any = false;
        bool write_ok = true;
        bool gen_done = false;
        explicit StreamState(bool thinking) : parser(thinking) {}
    };
    std::shared_ptr<StreamState> sstate;
    const int32_t eos_id = model_.config().eos_token_id;
    auto queue_stream_deltas = [this,
                                req_id = pr->request_id, created_ts = pr->created_ts,
                                is_comp = pr->is_completion](const std::vector<ToolStreamParser::Delta>& deltas,
                                                             std::deque<std::string>& out_q) {
        for (const auto& d : deltas) {
            std::string chunk;
            if (d.kind == ToolStreamParser::DeltaKind::Reasoning) {
                chunk = "data: " + http::build_sse_chunk_json(
                    req_id, created_ts, served_model_name_, is_comp,
                    nullptr, nullptr, nullptr, &d.text, nullptr) + "\n\n";
            } else if (d.kind == ToolStreamParser::DeltaKind::Content) {
                chunk = "data: " + http::build_sse_chunk_json(
                    req_id, created_ts, served_model_name_, is_comp,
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
                    req_id, created_ts, served_model_name_, is_comp,
                    nullptr, nullptr, nullptr, nullptr, &tc_json) + "\n\n";
            }
            if (!chunk.empty()) out_q.push_back(std::move(chunk));
        }
    };

    auto decode_for_stream = [this](int32_t tok, std::string& carry, bool is_comp) -> std::string {
        if (is_comp) return tokenizer_.decode_token_stream(tok, carry, true);
        if (tokenizer_.is_special_token(tok)) {
            std::string sp = tokenizer_.decode_token(tok, false);
            if (sp == "<think>" || sp == "</think>" || sp.find("DSML") != std::string::npos) {
                std::string out;
                if (!carry.empty()) {
                    // Replace incomplete trailing UTF-8 bytes with U+FFFD instead of emitting invalid UTF-8 JSON.
                    out += "\xEF\xBF\xBD";
                    carry.clear();
                }
                out += sp;
                return out;
            }
            return "";
        }
        return tokenizer_.decode_token_stream(tok, carry, true);
    };

    if (pr->stream) {
        // Only start ToolStreamParser in Thinking phase if the tokenizer actually supports </think>
        const bool stream_think = (!pr->is_completion && pr->thinking && tokenizer_.token_id("</think>") >= 0);
        sstate = std::make_shared<StreamState>(stream_think);
        // Non-blocking GPU-thread callback: formats SSE JSON into sstate->out_chunks and wakes client writer thread!
        pr->on_token = [sstate, eos_id, decode_for_stream, queue_stream_deltas,
                        this, req_id = pr->request_id,
                        created_ts = pr->created_ts, is_comp = pr->is_completion](int32_t tok) {
            std::lock_guard<std::mutex> lk(sstate->mu);
            sstate->streamed_any = true;
            if (!sstate->write_ok || tok == eos_id) return;
            std::string piece = decode_for_stream(tok, sstate->utf8_carry, is_comp);
            if (piece.empty()) return;
            if (is_comp) {
                std::string chunk = "data: " + http::build_sse_chunk_json(
                    req_id, created_ts, served_model_name_, true,
                    nullptr, &piece, nullptr) + "\n\n";
                sstate->out_chunks.push_back(std::move(chunk));
            } else {
                auto deltas = sstate->parser.feed(piece);
                queue_stream_deltas(deltas, sstate->out_chunks);
            }
            sstate->cv.notify_one();
        };
        pr->on_done = [sstate]() {
            std::lock_guard<std::mutex> lk(sstate->mu);
            sstate->gen_done = true;
            sstate->cv.notify_one();
        };
    }

    auto fut = pr->promise.get_future();
    {
        // Fast check without holding queue_mu_ across blocking socket writes!
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stop_requested_.load() || g_signal_stop) {
            http::send_openai_error(client_fd, "503 Service Unavailable", "Server is shutting down", "server_error");
            return;
        }
        if (pending_.size() >= max_pending_reqs_) {
            http::send_openai_error(client_fd, "503 Service Unavailable", "Server request queue is full", "server_error");
            return;
        }
    }
    if (pr->stream) {
        // Send SSE HTTP headers on the client thread OUTSIDE queue_mu_!
        std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (!http::send_all_str(client_fd, sse_hdr)) return;
        if (!pr->is_completion) {
            std::string role = "assistant";
            std::string empty;
            std::string init_chunk = "data: " + http::build_sse_chunk_json(
                pr->request_id, pr->created_ts, served_model_name_, false,
                &role, &empty, nullptr) + "\n\n";
            if (!http::send_all_str(client_fd, init_chunk)) return;
        }
    }
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stop_requested_.load() || g_signal_stop) {
            if (!pr->stream) {
                http::send_openai_error(client_fd, "503 Service Unavailable", "Server is shutting down", "server_error");
            } else {
                http::send_all_str(client_fd, "data: {\"error\":{\"message\":\"Server is shutting down\"}}\n\ndata: [DONE]\n\n");
            }
            return;
        }
        if (pending_.size() >= max_pending_reqs_) {
            if (!pr->stream) {
                http::send_openai_error(client_fd, "503 Service Unavailable", "Server request queue is full", "server_error");
            } else {
                http::send_all_str(client_fd, "data: {\"error\":{\"message\":\"Server request queue is full\"}}\n\ndata: [DONE]\n\n");
            }
            return;
        }
        pending_.push_back(pr);
    }
    queue_cv_.notify_one();

    // For streaming requests, drain SSE chunks asynchronously on this client thread so the GPU
    // inference thread NEVER blocks on socket I/O!
    if (pr->stream && sstate) {
        for (;;) {
            std::deque<std::string> local_q;
            bool done = false;
            {
                std::unique_lock<std::mutex> lk(sstate->mu);
                sstate->cv.wait(lk, [&]() { return !sstate->out_chunks.empty() || sstate->gen_done; });
                local_q.swap(sstate->out_chunks);
                done = sstate->gen_done;
            }
            bool send_ok = true;
            for (const auto& c : local_q) {
                if (!http::send_all_str(client_fd, c)) {
                    send_ok = false;
                    break;
                }
            }
            if (!send_ok) {
                std::lock_guard<std::mutex> lk(sstate->mu);
                sstate->write_ok = false;
                sstate->out_chunks.clear();
            }
            if (done) break;
        }
    }

    PendingResult res;
    try {
        res = fut.get();
    } catch (const std::exception& e) {
        metrics_requests_errors_.fetch_add(1, std::memory_order_relaxed);
        if (!pr->stream) {
            http::send_openai_error(client_fd, "500 Internal Server Error", e.what(), "server_error");
        } else {
            std::string err_ev = "data: {\"error\":{\"message\":\"" + json_escape(e.what()) + "\"}}\n\ndata: [DONE]\n\n";
            http::send_all_str(client_fd, err_ev);
        }
        return;
    }

    metrics_requests_total_.fetch_add(1, std::memory_order_relaxed);
    metrics_prompt_tokens_.fetch_add(static_cast<uint64_t>(res.stats.prompt_tokens), std::memory_order_relaxed);
    metrics_generated_tokens_.fetch_add(static_cast<uint64_t>(res.stats.generated_tokens), std::memory_order_relaxed);
    metrics_dspark_drafted_.fetch_add(static_cast<uint64_t>(res.stats.dspark_drafted), std::memory_order_relaxed);
    metrics_dspark_accepted_.fetch_add(static_cast<uint64_t>(res.stats.dspark_accepted), std::memory_order_relaxed);

    if (!pr->stream) {
        std::string resp_body = build_chat_json(
            pr->request_id, pr->created_ts, res.out_ids, res.stats,
            pr->params.max_new_tokens, pr->is_completion, pr->thinking, pr->has_tools);
        http::send_http_response(client_fd, "200 OK", "application/json", resp_body);
    } else {
        std::deque<std::string> final_chunks;
        bool write_ok = true;
        {
            std::lock_guard<std::mutex> lk(sstate->mu);
            write_ok = sstate->write_ok;
            if (write_ok && !sstate->streamed_any) {
                for (int32_t tok : res.out_ids) {
                    if (tok == eos_id) break;
                    std::string piece = decode_for_stream(tok, sstate->utf8_carry, pr->is_completion);
                    if (piece.empty()) continue;
                    if (pr->is_completion) {
                        final_chunks.push_back("data: " + http::build_sse_chunk_json(
                            pr->request_id, pr->created_ts, served_model_name_, true,
                            nullptr, &piece, nullptr) + "\n\n");
                    } else {
                        auto deltas = sstate->parser.feed(piece);
                        queue_stream_deltas(deltas, final_chunks);
                    }
                }
            }
            if (write_ok) {
                if (!sstate->utf8_carry.empty()) {
                    sstate->utf8_carry.clear();
                    std::string repl = "\xEF\xBF\xBD";
                    if (pr->is_completion) {
                        final_chunks.push_back("data: " + http::build_sse_chunk_json(
                            pr->request_id, pr->created_ts, served_model_name_, true,
                            nullptr, &repl, nullptr) + "\n\n");
                    } else {
                        auto deltas = sstate->parser.feed(repl);
                        queue_stream_deltas(deltas, final_chunks);
                    }
                }
                if (!pr->is_completion) {
                    auto fin_deltas = sstate->parser.finish();
                    queue_stream_deltas(fin_deltas, final_chunks);
                }
                const bool hit_eos = (!res.out_ids.empty() && res.out_ids.back() == eos_id);
                const std::string finish_reason = (!pr->is_completion && pr->has_tools && sstate->parser.saw_tool_calls())
                    ? "tool_calls"
                    : (hit_eos ? "stop"
                               : (static_cast<int>(res.out_ids.size()) >= pr->params.max_new_tokens ? "length" : "stop"));
                final_chunks.push_back("data: " + http::build_sse_chunk_json(
                    pr->request_id, pr->created_ts, served_model_name_, pr->is_completion,
                    nullptr, nullptr, &finish_reason) + "\n\ndata: [DONE]\n\n");
            }
        }
        for (const auto& c : final_chunks) {
            if (!http::send_all_str(client_fd, c)) break;
        }
    }
}

void OpenAIServer::serve(const std::string& host, int port) {
    if (port < 0 || port > 65535) {
        throw std::invalid_argument("Invalid HTTP port: " + std::to_string(port));
    }

    std::signal(SIGPIPE, SIG_IGN);
    g_signal_stop = 0;
    stop_requested_.store(false);
    auto prev_sigint = std::signal(SIGINT, handle_shutdown_signal);
    auto prev_sigterm = std::signal(SIGTERM, handle_shutdown_signal);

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
    int actual_port = port;
    if (::getsockname(sfd, reinterpret_cast<sockaddr*>(&bound_addr), &blen) == 0) {
        actual_port = ntohs(bound_addr.sin_port);
    }
    listen_fd_ = sfd;
    bound_port_.store(actual_port);

    SPARK_LOG_INFO("OpenAI API listening on http://" << host << ":" << actual_port
                   << "/v1 (model=" << served_model_name_ << ", max_batch=" << max_batch_
                   << ", auth=" << (api_key_.empty() ? "off" : "bearer") << ")");

    std::thread accept_th([this, sfd]() {
        while (!stop_requested_.load() && !g_signal_stop) {
            struct pollfd pfd{};
            pfd.fd = sfd;
            pfd.events = POLLIN;
            int pr = ::poll(&pfd, 1, 200);
            if (pr <= 0) continue;
            int cfd = ::accept(sfd, nullptr, nullptr);
            if (cfd < 0) continue;
            if (active_conns_.fetch_add(1) >= max_concurrent_conns_) {
                active_conns_.fetch_sub(1);
                struct timeval stv{}; stv.tv_sec = 1;
                setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
                http::send_openai_error(cfd, "503 Service Unavailable", "Too many concurrent connections", "server_error");
                ::close(cfd);
                continue;
            }
            {
                std::lock_guard<std::mutex> clk(conns_mu_);
                active_client_fds_.push_back(cfd);
            }
            try {
                std::thread([this, cfd]() {
                    struct ConnGuard {
                        OpenAIServer* self;
                        int fd;
                        ~ConnGuard() {
                            {
                                std::lock_guard<std::mutex> clk(self->conns_mu_);
                                auto it = std::find(self->active_client_fds_.begin(), self->active_client_fds_.end(), fd);
                                if (it != self->active_client_fds_.end()) self->active_client_fds_.erase(it);
                            }
                            ::close(fd);
                            if (self->active_conns_.fetch_sub(1) == 1) {
                                self->conns_cv_.notify_all();
                            }
                        }
                    } guard{this, cfd};
                    try {
                        handle_client(cfd);
                    } catch (const std::exception& e) {
                        SPARK_LOG_WARN("HTTP request error: " << e.what());
                    }
                }).detach();
            } catch (const std::exception& e) {
                {
                    std::lock_guard<std::mutex> clk(conns_mu_);
                    auto it = std::find(active_client_fds_.begin(), active_client_fds_.end(), cfd);
                    if (it != active_client_fds_.end()) active_client_fds_.erase(it);
                }
                if (active_conns_.fetch_sub(1) == 1) conns_cv_.notify_all();
                struct timeval stv{}; stv.tv_sec = 1;
                setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
                http::send_openai_error(cfd, "503 Service Unavailable", "Failed to spawn worker thread", "server_error");
                ::close(cfd);
                SPARK_LOG_ERROR("Client thread spawn failed: " << e.what());
            }
        }
    });

    auto last_keepalive = std::chrono::steady_clock::now();
    bool fatal_cluster_error = false;

    while (!stop_requested_.load() && !g_signal_stop) {
        std::vector<std::shared_ptr<PendingChatReq>> batch;
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait_for(lk, std::chrono::milliseconds(200), [this]() {
                return !pending_.empty() || stop_requested_.load() || g_signal_stop;
            });
            if (stop_requested_.load() || g_signal_stop) break;
            auto is_solo_req = [](const std::shared_ptr<PendingChatReq>& r) {
                return r->constrained != nullptr || !r->images.empty();
            };
            while (!pending_.empty() && static_cast<int>(batch.size()) < max_batch_ * 2) {
                if (!batch.empty() && is_solo_req(pending_.front())) break;
                batch.push_back(std::move(pending_.front()));
                pending_.pop_front();
                if (is_solo_req(batch.back())) break;
            }
        }
        if (batch.empty()) {
            if (comm_ && comm_->world_size() > 1) {
                auto now = std::chrono::steady_clock::now();
                if (now - last_keepalive >= std::chrono::seconds(4)) {
                    CtrlHeader ka{};
                    ka.magic = kSparkKeepaliveMagic;
                    try {
                        comm_->broadcast_ctrl_bytes_host(&ka, sizeof(ka), 0);
                        last_keepalive = now;
                    } catch (const std::exception& e) {
                        SPARK_LOG_ERROR("Worker keepalive failed (" << e.what() << "), shutting down");
                        fatal_cluster_error = true;
                        break;
                    }
                }
            }
            continue;
        }

        last_keepalive = std::chrono::steady_clock::now();
        try {
            if (batch.size() == 1) {
                auto& r = batch[0];
                if (r->constrained) r->params.force_rank0_sampling = true;
                std::vector<uint8_t> img_bytes;
                if (!r->images.empty()) serialize_images(r->images, img_bytes);
                if (comm_ && comm_->world_size() > 1) {
                    CtrlHeader hdr = pack_req_hdr(r->prompt_ids, r->params, static_cast<uint32_t>(img_bytes.size()));
                    comm_->broadcast_ctrl_bytes_host(&hdr, sizeof(hdr), 0);
                    comm_->broadcast_ctrl_bytes_host(r->prompt_ids.data(), r->prompt_ids.size() * sizeof(int32_t), 0);
                    if (!img_bytes.empty()) {
                        comm_->broadcast_ctrl_bytes_host(img_bytes.data(), img_bytes.size(), 0);
                    }
                }
                std::function<void(float*, int)> logit_proc;
                std::function<void(int32_t)> wrapped_on_token = r->on_token;
                if (r->constrained) {
                    auto dec = r->constrained;
                    logit_proc = [dec](float* logits, int V) { dec->mask_logits(logits, V); };
                    auto orig_cb = r->on_token;
                    wrapped_on_token = [dec, orig_cb](int32_t tok) {
                        dec->accept_token(tok);
                        if (orig_cb) orig_cb(tok);
                    };
                }
                GenerationStats st{};
                auto out_ids = model_.generate(r->prompt_ids, r->params, &st, wrapped_on_token, logit_proc,
                                               r->images.empty() ? nullptr : &r->images);
                r->promise.set_value(PendingResult{std::move(out_ids), st});
                if (r->on_done) r->on_done();
            } else {
                std::vector<BatchRequest> breqs;
                breqs.reserve(batch.size());
                if (comm_ && comm_->world_size() > 1) {
                    CtrlHeader bhdr{};
                    bhdr.magic = kSparkBatchMagic;
                    bhdr.count = static_cast<int32_t>(batch.size());
                    bhdr.max_new_or_batch = max_batch_;
                    comm_->broadcast_ctrl_bytes_host(&bhdr, sizeof(bhdr), 0);
                    for (auto& r : batch) {
                        CtrlHeader rh = pack_req_hdr(r->prompt_ids, r->params);
                        comm_->broadcast_ctrl_bytes_host(&rh, sizeof(rh), 0);
                        comm_->broadcast_ctrl_bytes_host(r->prompt_ids.data(), r->prompt_ids.size() * sizeof(int32_t), 0);
                    }
                }
                for (auto& r : batch) breqs.push_back(BatchRequest{r->prompt_ids, r->params});
                auto results = model_.generate_batch(breqs, max_batch_, nullptr);
                for (size_t i = 0; i < batch.size(); ++i) {
                    batch[i]->promise.set_value(PendingResult{std::move(results[i].output_tokens), results[i].stats});
                    if (batch[i]->on_done) batch[i]->on_done();
                }
            }
        } catch (const std::exception& e) {
            auto eptr = std::current_exception();
            for (auto& r : batch) {
                try { r->promise.set_exception(eptr); } catch (...) {}
                if (r->on_done) r->on_done();
            }
            if (comm_ && comm_->world_size() > 1) {
                SPARK_LOG_ERROR("Multi-rank inference error (" << e.what() << "), stopping cluster");
                fatal_cluster_error = true;
                break;
            }
        }
    }

    stop_requested_.store(true);
    if (accept_th.joinable()) accept_th.join();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    bound_port_.store(0);

    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        while (!pending_.empty()) {
            auto pr_drop = std::move(pending_.front());
            pending_.pop_front();
            try {
                pr_drop->promise.set_exception(
                    std::make_exception_ptr(std::runtime_error("Server shutting down")));
            } catch (...) {}
            if (pr_drop->on_done) pr_drop->on_done();
        }
    }

    if (!fatal_cluster_error && comm_ && comm_->world_size() > 1) {
        try {
            CtrlHeader sh{};
            sh.magic = kSparkShutdownMagic;
            comm_->broadcast_ctrl_bytes_host(&sh, sizeof(sh), 0);
        } catch (...) {}
    }

    // Force-unblock all active client sockets (eliminates detached-thread UAF on shutdown!)
    {
        std::unique_lock<std::mutex> clk(conns_mu_);
        for (int fd : active_client_fds_) {
            ::shutdown(fd, SHUT_RDWR);
        }
        conns_cv_.wait(clk, [this]() { return active_conns_.load() == 0; });
    }

    std::signal(SIGINT, prev_sigint);
    std::signal(SIGTERM, prev_sigterm);
}

}  // namespace spark
