#include "spark/server.hpp"
#include "http_codec.hpp"
#include "http_server_internal.hpp"
#include "spark/constrained_decoder.hpp"
#include "spark/json_lite.hpp"
#include "spark/log.hpp"
#include "spark/runtime_config.hpp"
#include "spark/vision.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <sstream>
#include <string_view>

namespace spark {

using namespace srv_internal;

namespace {

bool parse_message_tool_calls(const JsonValue& tcs_v, std::vector<ToolCall>& out_calls, std::string& err) {
    if (!tcs_v.is_array()) {
        err = "'tool_calls' must be an array";
        return false;
    }
    for (const auto& tc_item : tcs_v.arr_val) {
        if (!tc_item.is_object()) {
            err = "Each element in 'tool_calls' must be an object";
            return false;
        }
        const auto* fnv = tc_item.find("function");
        if (!fnv || !fnv->is_object()) {
            err = "Each tool_call must contain a 'function' object";
            return false;
        }
        const auto* nv = fnv->find("name");
        if (!nv || !nv->is_string() || nv->str_val.empty()) {
            err = "Each tool_call function must have a non-empty string 'name'";
            return false;
        }
        ToolCall tc;
        if (const auto* idv = tc_item.find("id"); idv && !idv->is_null()) {
            if (!idv->is_string()) {
                err = "tool_call 'id' must be a string";
                return false;
            }
            tc.id = idv->str_val;
        }
        tc.name = nv->str_val;
        if (const auto* av = fnv->find("arguments"); av && !av->is_null()) {
            tc.arguments = av->is_string() ? av->str_val : json_stringify(*av);
        } else {
            tc.arguments = "{}";
        }
        out_calls.push_back(std::move(tc));
    }
    return true;
}

bool parse_chat_messages_array(const JsonValue& root,
                               std::vector<ChatMessage>& messages,
                               std::vector<std::string>& raw_image_urls,
                               std::string& err) {
    const auto* msgs_v = root.find("messages");
    if (!msgs_v || !msgs_v->is_array() || msgs_v->arr_val.empty()) {
        err = "'messages' must be a non-empty array";
        return false;
    }
    messages.clear();
    messages.reserve(msgs_v->arr_val.size());
    raw_image_urls.clear();
    for (const auto& m : msgs_v->arr_val) {
        if (!m.is_object()) {
            err = "Each element in 'messages' must be an object";
            return false;
        }
        const auto* role_v = m.find("role");
        if (!role_v || !role_v->is_string() || role_v->str_val.empty()) {
            err = "Each message must have a non-empty string 'role'";
            return false;
        }
        ChatMessage cm;
        cm.role = role_v->str_val;
        if (const auto* cont_v = m.find("content")) {
            if (!http::extract_content_blocks(*cont_v, cm.content, cm.content_blocks, err)) {
                return false;
            }
            for (const auto& blk : cm.content_blocks) {
                if (blk.type == "image_url") {
                    if (cm.role != "user") {
                        err = "image_url content blocks are only supported in 'user' messages";
                        return false;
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
        if (const auto* tcs_v = m.find("tool_calls"); tcs_v && !tcs_v->is_null()) {
            if (!parse_message_tool_calls(*tcs_v, cm.tool_calls, err)) return false;
        }
        messages.push_back(std::move(cm));
    }
    return true;
}

bool parse_thinking_and_effort_opts(const JsonValue& root,
                                    bool has_v41_sys,
                                    bool& out_thinking,
                                    ChatRenderOptions& render_opts,
                                    std::string& err) {
    bool thinking = true;
    if (const auto* tv = root.find("enable_thinking"); tv && !tv->is_null()) {
        if (!tv->is_bool()) {
            err = "'enable_thinking' must be a boolean";
            return false;
        }
        thinking = tv->bool_val;
    } else if (const auto* ctk = root.find("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->find("enable_thinking"); et && !et->is_null()) {
            if (!et->is_bool()) {
                err = "'chat_template_kwargs.enable_thinking' must be a boolean";
                return false;
            }
            thinking = et->bool_val;
        }
    } else if (const auto* th = root.find("thinking"); th && !th->is_null()) {
        if (th->is_bool()) {
            thinking = th->bool_val;
        } else if (th->is_object()) {
            const auto* tt = th->find("type");
            if (!tt || !tt->is_string() || (tt->str_val != "enabled" && tt->str_val != "disabled")) {
                err = "'thinking.type' must be 'enabled' or 'disabled'";
                return false;
            }
            thinking = (tt->str_val == "enabled");
        } else {
            err = "'thinking' must be a boolean or {\"type\":\"enabled\"|\"disabled\"}";
            return false;
        }
    }
    out_thinking = thinking;
    render_opts.thinking = thinking;
    render_opts.reasoning_effort = (thinking && has_v41_sys) ? 75 : 0;

    if (const auto* re_v = root.find("reasoning_effort"); re_v && !re_v->is_null()) {
        int64_t re_int = 0;
        if (re_v->is_strict_int(re_int)) {
            if (re_int < 1 || re_int > 100) {
                err = "'reasoning_effort' integer must be in [1, 100]";
                return false;
            }
            render_opts.reasoning_effort = static_cast<int>(re_int);
        } else if (re_v->is_string()) {
            if (re_v->str_val == "low") render_opts.reasoning_effort = 50;
            else if (re_v->str_val == "medium" || re_v->str_val == "high") render_opts.reasoning_effort = 75;
            else if (re_v->str_val == "max") render_opts.reasoning_effort = 100;
            else {
                err = "'reasoning_effort' must be an integer [1,100] or one of 'low','medium','high','max'";
                return false;
            }
        } else {
            err = "'reasoning_effort' must be an integer [1,100] or one of 'low','medium','high','max'";
            return false;
        }
    }
    return true;
}

bool parse_tools_and_choice_opts(const JsonValue& root, ChatRenderOptions& render_opts, std::string& err) {
    if (const auto* tools_v = root.find("tools"); tools_v && !tools_v->is_null()) {
        if (!tools_v->is_array()) {
            err = "'tools' must be an array";
            return false;
        }
        for (const auto& titem : tools_v->arr_val) {
            if (!titem.is_object()) {
                err = "Each element in 'tools' must be an object";
                return false;
            }
            const JsonValue* fn_obj = titem.find("function");
            if (!fn_obj || !fn_obj->is_object()) {
                err = "Each tool must contain a 'function' object";
                return false;
            }
            const auto* name_v = fn_obj->find("name");
            if (!name_v || !name_v->is_string() || name_v->str_val.empty()) {
                err = "Each tool function must have a non-empty 'name'";
                return false;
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
    }
    if (const auto* tc_v = root.find("tool_choice"); tc_v && !tc_v->is_null()) {
        if (tc_v->is_string()) {
            if (tc_v->str_val != "auto" && tc_v->str_val != "none" && tc_v->str_val != "required") {
                err = "'tool_choice' string must be 'auto', 'none', or 'required'";
                return false;
            }
            render_opts.tool_choice = tc_v->str_val;
        } else if (tc_v->is_object()) {
            const auto* fn = tc_v->find("function");
            const auto* fn_name = (fn && fn->is_object()) ? fn->find("name") : nullptr;
            if (!fn_name || !fn_name->is_string() || fn_name->str_val.empty()) {
                err = "'tool_choice' object must specify function.name";
                return false;
            }
            render_opts.tool_choice = "function:" + fn_name->str_val;
        } else {
            err = "Invalid 'tool_choice'";
            return false;
        }
    }
    return true;
}

}  // namespace

std::string OpenAIServer::handle_models() const {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(served_model_name_)
        << "\",\"object\":\"model\",\"owned_by\":\"spark-lang\",\"max_model_len\":"
        << model_.config().runtime_max_seq_len << "}]}";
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
        << "# HELP spark_http_errors_total Total HTTP 4xx/5xx error responses returned\n"
        << "# TYPE spark_http_errors_total counter\n"
        << "spark_http_errors_total " << metrics_http_errors_.load(std::memory_order_relaxed) << "\n"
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
        << "# HELP spark_copy_drafted_total Total lossless Copy-Drafter tokens drafted\n"
        << "# TYPE spark_copy_drafted_total counter\n"
        << "spark_copy_drafted_total " << metrics_copy_drafted_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_copy_accepted_total Total lossless Copy-Drafter tokens accepted\n"
        << "# TYPE spark_copy_accepted_total counter\n"
        << "spark_copy_accepted_total " << metrics_copy_accepted_.load(std::memory_order_relaxed) << "\n"
        << "# HELP spark_radix_cache_hits_total RadixAttention prefix cache hits\n"
        << "# TYPE spark_radix_cache_hits_total counter\n"
        << "spark_radix_cache_hits_total " << rc.hits << "\n"
        << "# HELP spark_radix_cache_misses_total RadixAttention prefix cache misses\n"
        << "# TYPE spark_radix_cache_misses_total counter\n"
        << "spark_radix_cache_misses_total " << rc.misses << "\n"
        << "# HELP spark_radix_cache_used_bytes RadixAttention prefix cache memory usage in bytes\n"
        << "# TYPE spark_radix_cache_used_bytes gauge\n"
        << "spark_radix_cache_used_bytes " << rc.current_bytes << "\n"
        << "# HELP spark_process_resident_bytes Process live resident set size in bytes\n"
        << "# TYPE spark_process_resident_bytes gauge\n"
        << "spark_process_resident_bytes " << live_resident_bytes() << "\n"
        << "# HELP spark_process_max_rss_bytes Process peak resident set size in bytes\n"
        << "# TYPE spark_process_max_rss_bytes gauge\n"
        << "spark_process_max_rss_bytes " << max_rss_bytes() << "\n";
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
        auto parsed = parse_assistant_completion(raw_reply, thinking, has_tools);
        const bool called_tools = has_tools && !parsed.tool_calls.empty();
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

void OpenAIServer::send_error_resp(int client_fd,
                                   const std::string& status,
                                   const std::string& message,
                                   const std::string& type,
                                   const std::string& code) {
    metrics_http_errors_.fetch_add(1, std::memory_order_relaxed);
    SPARK_LOG_DEBUG("HTTP error response (" << status << "): " << message);
    http::send_openai_error(client_fd, status, message, type, code);
}

bool OpenAIServer::check_bearer_auth(const std::unordered_map<std::string, std::string>& headers) const {
    // Optional Bearer token authentication on /v1/* endpoints (RFC 7235 case-insensitive scheme, constant-time compare).
    if (api_key_.empty()) return true;
    auto it = headers.find("authorization");
    if (it == headers.end() || it->second.size() < 7) return false;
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
}

bool OpenAIServer::parse_common_sampling_params(int client_fd,
                                                const JsonValue& root,
                                                uint64_t seq,
                                                PendingChatReq& pr) {
    auto fail = [&](const char* msg) {
        send_error_resp(client_fd, "400 Bad Request", msg);
        return false;
    };
    if (const auto* v = root.find("stream"); v && !v->is_null()) {
        if (!v->is_bool()) return fail("'stream' must be a boolean");
        pr.stream = v->bool_val;
    }
    if (const auto* so = root.find("stream_options"); so && !so->is_null()) {
        if (!so->is_object()) return fail("'stream_options' must be an object");
        if (const auto* iu = so->find("include_usage"); iu && !iu->is_null()) {
            if (!iu->is_bool()) return fail("'stream_options.include_usage' must be a boolean");
            pr.include_usage = iu->bool_val;
        }
    }
    const auto* max_tok_v = root.find("max_completion_tokens");
    if (!max_tok_v) max_tok_v = root.find("max_tokens");
    if (max_tok_v && !max_tok_v->is_null()) {
        int64_t mt = 0;
        if (!max_tok_v->is_strict_int(mt)) return fail("'max_tokens' must be an integer");
        if (mt <= 0) return fail("'max_tokens' must be >= 1");
        pr.params.max_new_tokens = static_cast<int>(std::min<int64_t>(mt, model_.config().runtime_max_seq_len));
    } else {
        pr.params.max_new_tokens = model_.config().runtime_max_seq_len;
    }
    if (const auto* v = root.find("temperature"); v && !v->is_null()) {
        if (!v->is_number()) return fail("'temperature' must be a number");
        double t = v->as_double();
        if (!std::isfinite(t) || t < 0.0 || t > 2.0) return fail("'temperature' must be in [0.0, 2.0]");
        pr.params.temperature = static_cast<float>(t);
    }
    if (const auto* v = root.find("top_p"); v && !v->is_null()) {
        if (!v->is_number()) return fail("'top_p' must be a number");
        double tp = v->as_double();
        if (!std::isfinite(tp) || tp <= 0.0 || tp > 1.0) return fail("'top_p' must be in (0.0, 1.0]");
        pr.params.top_p = static_cast<float>(tp);
    }
    if (const auto* v = root.find("top_k"); v && !v->is_null()) {
        int64_t tk = 0;
        if (!v->is_strict_int(tk)) return fail("'top_k' must be an integer");
        if (tk <= 0) return fail("'top_k' must be >= 1");
        pr.params.top_k = static_cast<int>(std::min<int64_t>(tk, model_.config().vocab_size));
    }
    if (const auto* v = root.find("seed"); v && !v->is_null()) {
        int64_t sd = 0;
        if (!v->is_strict_int(sd)) return fail("'seed' must be an integer");
        pr.params.seed = (sd == 0) ? 1ULL : static_cast<uint64_t>(sd);
    } else {
        pr.params.seed = generate_random_seed(seq);
    }
    pr.params.expert_topp = model_.default_expert_topp();
    if (const auto* v = root.find("expert_topp"); v && !v->is_null()) {
        if (!v->is_number()) return fail("'expert_topp' must be a number");
        double et = v->as_double();
        if (!std::isfinite(et) || et <= 0.0 || et > 1.0) return fail("'expert_topp' must be in (0.0, 1.0]");
        pr.params.expert_topp = static_cast<float>(et);
    }
    if (const auto* v = root.find("enable_dspark"); v && !v->is_null()) {
        if (!v->is_bool()) return fail("'enable_dspark' must be a boolean");
        pr.params.enable_dspark = v->bool_val;
    }
    pr.params.enable_copy_drafter = true;
    if (const auto* v = root.find("enable_copy_drafter"); v && !v->is_null()) {
        if (!v->is_bool()) return fail("'enable_copy_drafter' must be a boolean");
        pr.params.enable_copy_drafter = v->bool_val;
    }
    return true;
}

bool OpenAIServer::setup_response_format_and_images(int client_fd,
                                                    const JsonValue& root,
                                                    bool thinking,
                                                    const std::vector<std::string>& raw_image_urls,
                                                    ChatRenderOptions& render_opts,
                                                    PendingChatReq& pr) {
    // Parse OpenAI `response_format` (json_object / json_schema)
    if (const auto* rf_v = root.find("response_format"); rf_v && !rf_v->is_null()) {
        if (!rf_v->is_object()) {
            send_error_resp(client_fd, "400 Bad Request", "'response_format' must be an object");
            return false;
        }
        const auto* rtype = rf_v->find("type");
        if (!rtype || !rtype->is_string()) {
            send_error_resp(client_fd, "400 Bad Request", "'response_format.type' must be a string");
            return false;
        }
        const int32_t think_end_id = tokenizer_.token_id("</think>");
        if (rtype->str_val == "json_object") {
            auto dec = std::make_shared<JsonSchemaConstrainedDecoder>();
            dec->init_json_object(get_or_build_vocab_index(), model_.config().eos_token_id,
                                  thinking, think_end_id);
            pr.constrained = std::move(dec);
            render_opts.response_format_schema_json = "{\"type\":\"object\"}";
        } else if (rtype->str_val == "json_schema") {
            const auto* js_obj = rf_v->find("json_schema");
            const auto* sch = (js_obj && js_obj->is_object()) ? js_obj->find("schema") : nullptr;
            if (!sch || !sch->is_object()) {
                send_error_resp(client_fd, "400 Bad Request",
                                "'response_format.json_schema.schema' must be a JSON Schema object");
                return false;
            }
            auto dec = std::make_shared<JsonSchemaConstrainedDecoder>();
            std::string serr;
            if (!dec->init_json_schema(*sch, get_or_build_vocab_index(), model_.config().eos_token_id,
                                       thinking, think_end_id, &serr)) {
                send_error_resp(client_fd, "400 Bad Request", "Invalid JSON Schema in response_format: " + serr);
                return false;
            }
            pr.constrained = std::move(dec);
            render_opts.response_format_schema_json = json_stringify(*sch);
        } else if (rtype->str_val != "text") {
            send_error_resp(client_fd, "400 Bad Request", "Unsupported response_format.type: " + rtype->str_val);
            return false;
        }
    }

    // Decode and preprocess any VL images in content_blocks (enforce <= 64 matching multi-rank wire cap)
    if (!raw_image_urls.empty()) {
        if (raw_image_urls.size() > 64) {
            send_error_resp(client_fd, "400 Bad Request", "Too many images in a single request (max 64)");
            return false;
        }
        if (!model_.has_vision()) {
            send_error_resp(client_fd, "400 Bad Request",
                            "This checkpoint has no Vision Encoder weights; rebuild .spkw with --include-vision");
            return false;
        }
        pr.images.reserve(raw_image_urls.size());
        for (const auto& url : raw_image_urls) {
            RgbImage rgb;
            std::string ierr;
            if (!decode_image_url(url, rgb, &ierr)) {
                send_error_resp(client_fd, "400 Bad Request", "Failed to decode image_url: " + ierr);
                return false;
            }
            ImageInput img_in;
            if (!preprocess_image(rgb, model_.config(), img_in, &ierr)) {
                send_error_resp(client_fd, "400 Bad Request", "Failed to preprocess image: " + ierr);
                return false;
            }
            pr.images.push_back(std::move(img_in));
        }
    }
    return true;
}

bool OpenAIServer::build_chat_prompt_ids(int client_fd,
                                         const std::vector<ChatMessage>& messages,
                                         const ChatRenderOptions& render_opts,
                                         bool has_v41_sys,
                                         bool has_raw_images,
                                         PendingChatReq& pr) {
    const bool use_v41_opts = has_v41_sys ||
                              pr.has_tools ||
                              !render_opts.response_format_schema_json.empty() ||
                              has_raw_images ||
                              render_opts.reasoning_effort > 0 ||
                              std::any_of(messages.begin(), messages.end(), [](const ChatMessage& m) {
                                  return m.role == "tool" || !m.tool_calls.empty() || !m.reasoning_content.empty();
                              });

    if (use_v41_opts) {
        int32_t img_tid = tokenizer_.token_id("<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>");
        if (img_tid < 0) img_tid = model_.config().image_token_id;
        auto base_ids = tokenizer_.format_chat_ids(messages, render_opts, img_tid);
        if (messages.size() >= 2 &&
            (messages[0].role == "system" || messages[0].role == "developer")) {
            int32_t user_tid = tokenizer_.token_id("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>");
            if (user_tid >= 0) {
                auto it_u = std::find(base_ids.begin(), base_ids.end(), user_tid);
                if (it_u != base_ids.end() &&
                    (pr.images.empty() || std::find(base_ids.begin(), it_u, img_tid) == it_u)) {
                    pr.params.prefix_hint_len = static_cast<int>(std::distance(base_ids.begin(), it_u));
                }
            }
        }
        if (!pr.images.empty()) {
            std::vector<int32_t> expanded;
            expanded.reserve(base_ids.size() + pr.images.size() * 128);
            size_t img_cursor = 0;
            for (int32_t tid : base_ids) {
                if (tid == img_tid && img_cursor < pr.images.size()) {
                    pr.images[img_cursor].start = static_cast<int>(expanded.size());
                    int n_tok = pr.images[img_cursor].num_llm_tokens();
                    expanded.insert(expanded.end(), static_cast<size_t>(n_tok), img_tid);
                    ++img_cursor;
                } else {
                    expanded.push_back(tid);
                }
            }
            if (img_cursor != pr.images.size()) {
                send_error_resp(client_fd, "400 Bad Request",
                                "Image placeholder token count mismatch during chat template expansion");
                return false;
            }
            pr.prompt_ids = std::move(expanded);
        } else {
            pr.prompt_ids = std::move(base_ids);
        }
    } else {
        if (messages.size() >= 2 && (messages[0].role == "system" || messages[0].role == "developer")) {
            auto sys_ids = tokenizer_.format_system_prefix_ids(messages[0].content);
            pr.params.prefix_hint_len = static_cast<int>(sys_ids.size());
        }
        pr.prompt_ids = tokenizer_.format_chat_ids(messages, pr.thinking);
    }
    return true;
}

bool OpenAIServer::parse_inference_request(int client_fd,
                                           const JsonValue& root,
                                           bool is_chat,
                                           uint64_t seq,
                                           PendingChatReq& pr) {
    if (!parse_common_sampling_params(client_fd, root, seq, pr)) {
        return false;
    }

    if (is_chat) {
        std::vector<ChatMessage> messages;
        std::vector<std::string> raw_image_urls;
        std::string perr;
        if (!parse_chat_messages_array(root, messages, raw_image_urls, perr)) {
            send_error_resp(client_fd, "400 Bad Request", perr);
            return false;
        }
        const bool has_v41_sys = (tokenizer_.token_id("<\xEF\xBD\x9C" "System\xEF\xBD\x9C>") >= 0);
        ChatRenderOptions render_opts;
        bool thinking = true;
        if (!parse_thinking_and_effort_opts(root, has_v41_sys, thinking, render_opts, perr) ||
            !parse_tools_and_choice_opts(root, render_opts, perr)) {
            send_error_resp(client_fd, "400 Bad Request", perr);
            return false;
        }
        pr.thinking = thinking;
        pr.has_tools = !render_opts.tools.empty() && (render_opts.tool_choice != "none");

        if (!setup_response_format_and_images(client_fd, root, thinking, raw_image_urls, render_opts, pr)) {
            return false;
        }
        if (!build_chat_prompt_ids(client_fd, messages, render_opts, has_v41_sys, !raw_image_urls.empty(), pr)) {
            return false;
        }
    } else {
        const auto* p_v = root.find("prompt");
        if (!p_v || !p_v->is_string() || p_v->str_val.empty()) {
            send_error_resp(client_fd, "400 Bad Request", "'prompt' must be a non-empty string");
            return false;
        }
        pr.prompt_ids = tokenizer_.encode(p_v->str_val, false);
    }

    if (pr.prompt_ids.empty()) {
        send_error_resp(client_fd, "400 Bad Request", "Encoded prompt must not be empty");
        return false;
    }
    const int max_seq = model_.config().runtime_max_seq_len;
    if (static_cast<int>(pr.prompt_ids.size()) > max_seq) {
        send_error_resp(client_fd, "400 Bad Request",
                        "Prompt token count (" + std::to_string(pr.prompt_ids.size()) +
                            ") exceeds model context limit (" + std::to_string(max_seq) + ")");
        return false;
    }
    const int avail_new = std::max(1, max_seq - static_cast<int>(pr.prompt_ids.size()) + 1);
    pr.params.max_new_tokens = std::min(pr.params.max_new_tokens, avail_new);
    return true;
}

void OpenAIServer::handle_client(int client_fd) {
    http::HttpRequest req;
    std::string err_status, err_msg;
    if (!http::read_http_request(client_fd, req, err_status, err_msg)) {
        if (!err_status.empty()) {
            send_error_resp(client_fd, err_status, err_msg);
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
        if (stop_requested_.load() || is_signal_stop() || bound_port_.load() <= 0) {
            metrics_http_errors_.fetch_add(1, std::memory_order_relaxed);
            http::send_http_response(client_fd, "503 Service Unavailable", "application/json", "{\"ready\":false}");
        } else {
            http::send_http_response(client_fd, "200 OK", "application/json", "{\"ready\":true}");
        }
        return;
    }

    if (req.method == "GET" && req.path == "/metrics") {
        http::send_http_response(client_fd, "200 OK", "text/plain; version=0.0.4; charset=utf-8", handle_metrics());
        return;
    }

    if (!check_bearer_auth(req.headers)) {
        send_error_resp(client_fd, "401 Unauthorized", "Invalid or missing API key",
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
        send_error_resp(client_fd, "404 Not Found", "Endpoint not found: " + req.path,
                        "invalid_request_error", "not_found");
        return;
    }

    // Enforce inference connection cap on POST /v1/* while leaving probe headroom for /health, /ready, /metrics, OPTIONS.
    if (active_conns_.load(std::memory_order_relaxed) > max_concurrent_conns_) {
        send_error_resp(client_fd, "503 Service Unavailable", "Too many concurrent inference connections",
                        "server_error");
        return;
    }

    JsonValue root;
    std::string jerr;
    if (!JsonParser::parse(req.body, root, &jerr) || !root.is_object()) {
        send_error_resp(client_fd, "400 Bad Request",
                        "Invalid JSON body: " + (jerr.empty() ? "root must be an object" : jerr));
        return;
    }

    auto pr = std::make_shared<PendingChatReq>();
    pr->is_completion = is_comp;
    pr->client_fd = client_fd;
    pr->client_disconnected = std::make_shared<std::atomic<bool>>(false);
    struct ClientDisconnectGuard {
        std::shared_ptr<std::atomic<bool>> flag;
        ~ClientDisconnectGuard() {
            if (flag) flag->store(true, std::memory_order_relaxed);
        }
    } disc_guard{pr->client_disconnected};

    const uint64_t seq = req_seq_.fetch_add(1);
    pr->request_id = (is_comp ? "cmpl-spark-" : "chatcmpl-spark-") + std::to_string(seq);
    pr->created_ts = static_cast<int64_t>(std::time(nullptr));

    if (!parse_inference_request(client_fd, root, is_chat, seq, *pr)) {
        return;
    }

    dispatch_inference_and_respond(client_fd, pr);
}

}  // namespace spark
