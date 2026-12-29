#include "spark/tokenizer.hpp"
#include "spark/json_lite.hpp"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

namespace spark {

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages, bool thinking) const {
    std::ostringstream oss;
    oss << "<｜begin▁of▁sentence｜>";
    for (const auto& m : messages) {
        if (m.role == "system" || m.role == "developer") {
            oss << m.content << "\n";
        } else if (m.role == "user") {
            oss << "<｜User｜>" << m.content;
        } else if (m.role == "assistant") {
            oss << "<｜Assistant｜>" << m.content << "<｜end▁of▁sentence｜>";
        } else if (m.role == "tool") {
            oss << "<｜User｜>" << m.content;
        }
    }
    oss << "<｜Assistant｜>";
    if (thinking) oss << "<think>\n";
    else oss << "<think>\n</think>";
    return oss.str();
}

std::vector<int32_t> Tokenizer::format_system_prefix_ids(const std::string& system_content) const {
    if (!loaded_) {
        return encode("<｜begin▁of▁sentence｜>" + system_content + "\n", false);
    }
    std::vector<int32_t> out;
    auto append_sp = [&](const char* tok) {
        auto it = special_to_id_.find(tok);
        if (it != special_to_id_.end()) {
            out.push_back(it->second);
        } else {
            auto v = encode(tok, false);
            out.insert(out.end(), v.begin(), v.end());
        }
    };
    append_sp("<｜begin▁of▁sentence｜>");
    auto body = encode(system_content + "\n", false);
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

std::vector<int32_t> Tokenizer::format_chat_ids(const std::vector<ChatMessage>& messages, bool thinking) const {
    if (!loaded_) {
        return encode(format_chat(messages, thinking), false);
    }
    std::vector<int32_t> out;
    auto append_sp = [&](const char* tok) {
        auto it = special_to_id_.find(tok);
        if (it != special_to_id_.end()) {
            out.push_back(it->second);
        } else {
            auto it2 = token_to_id_.find(tok);
            if (it2 != token_to_id_.end()) out.push_back(it2->second);
            else {
                auto v = encode(tok, false);
                out.insert(out.end(), v.begin(), v.end());
            }
        }
    };
    auto append_text = [&](const std::string& s) {
        auto v = encode(s, false);  // Injection-safe: user text cannot forge special tokens!
        out.insert(out.end(), v.begin(), v.end());
    };

    append_sp("<｜begin▁of▁sentence｜>");
    for (const auto& m : messages) {
        if (m.role == "system" || m.role == "developer") {
            append_text(m.content + "\n");
        } else if (m.role == "user" || m.role == "tool") {
            append_sp("<｜User｜>");
            append_text(m.content);
        } else if (m.role == "assistant") {
            append_sp("<｜Assistant｜>");
            append_text(m.content);
            append_sp("<｜end▁of▁sentence｜>");
        }
    }
    append_sp("<｜Assistant｜>");
    append_sp("<think>");
    append_text("\n");
    if (!thinking) {
        append_sp("</think>");
    }
    return out;
}

namespace {

constexpr const char* kBosTok  = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
constexpr const char* kEosTok  = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
constexpr const char* kSysTok  = "<\xEF\xBD\x9C" "System\xEF\xBD\x9C>";
constexpr const char* kUserTok = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
constexpr const char* kAsstTok = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
constexpr const char* kImgTok  = "<\xEF\xBD\x9C" "deepseek_image\xEF\xBD\x9C>";
constexpr const char* kDsmlTok = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";

// Normalize messages per official DeepSeek-V4.1 encoding.py:
//  - Merge consecutive role=="tool" messages into user <tool_result> blocks
//  - Reorder tool results to match the preceding assistant.tool_calls IDs when present
std::vector<ChatMessage> preprocess_v41_messages(const std::vector<ChatMessage>& raw) {
    std::vector<ChatMessage> out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        if (raw[i].role == "tool") {
            size_t j = i;
            while (j < raw.size() && raw[j].role == "tool") ++j;
            std::vector<const ChatMessage*> grp;
            for (size_t k = i; k < j; ++k) grp.push_back(&raw[k]);

            // Reorder tool results to match preceding assistant tool_calls IDs
            if (!out.empty() && out.back().role == "assistant" && !out.back().tool_calls.empty()) {
                std::vector<const ChatMessage*> ordered;
                std::vector<uint8_t> used(grp.size(), 0);
                for (const auto& tc : out.back().tool_calls) {
                    for (size_t k = 0; k < grp.size(); ++k) {
                        if (!used[k] && !tc.id.empty() && grp[k]->tool_call_id == tc.id) {
                            ordered.push_back(grp[k]);
                            used[k] = 1;
                            break;
                        }
                    }
                }
                for (size_t k = 0; k < grp.size(); ++k) {
                    if (!used[k]) ordered.push_back(grp[k]);
                }
                grp = std::move(ordered);
            }

            ChatMessage merged_user;
            merged_user.role = "user";
            for (const ChatMessage* tm : grp) {
                ContentBlock tb;
                tb.type = "tool_result";
                tb.text = tm->content;
                tb.tool_call_id = tm->tool_call_id;
                merged_user.content_blocks.push_back(std::move(tb));
            }
            if (!out.empty() && out.back().role == "user") {
                // Append into preceding user turn if consecutive
                if (out.back().content_blocks.empty() && !out.back().content.empty()) {
                    out.back().content_blocks.push_back(ContentBlock{"text", out.back().content, "", ""});
                    out.back().content.clear();
                }
                for (auto& tb : merged_user.content_blocks) {
                    out.back().content_blocks.push_back(std::move(tb));
                }
            } else {
                out.push_back(std::move(merged_user));
            }
            i = j;
            continue;
        }
        out.push_back(raw[i]);
        ++i;
    }
    return out;
}

std::string build_system_header(const std::string& base_sys, const ChatRenderOptions& opts) {
    std::string s;
    if (opts.thinking && opts.reasoning_effort > 0) {
        int eff = std::clamp(opts.reasoning_effort, 1, 100);
        s += "Reasoning Effort: " + std::to_string(eff) +
             " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    }
    s += base_sys;
    if (!opts.tools.empty() && opts.tool_choice != "none") {
        s += render_dsml_tools_section(opts.tools, opts.tool_choice);
    }
    if (!opts.response_format_schema_json.empty()) {
        s += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
        s += opts.response_format_schema_json;
    }
    return s;
}

void append_v41_special(const Tokenizer& tz, const char* tok, std::vector<int32_t>& out) {
    int32_t id = tz.token_id(tok);
    if (id >= 0) {
        out.push_back(id);
    } else {
        auto v = tz.encode(tok, false);
        out.insert(out.end(), v.begin(), v.end());
    }
}

void append_v41_text(const Tokenizer& tz, const std::string& s, std::vector<int32_t>& out) {
    if (s.empty()) return;
    auto v = tz.encode(s, false);
    out.insert(out.end(), v.begin(), v.end());
}

// Strict injection-proof DSML encoding: emit the real ｜DSML｜ special token ONLY for
// template-owned structural tags, and encode ALL tool names, descriptions, schemas,
// tool_choice names, and tool_call arguments strictly with allow_special = false!
void append_tools_section_safe(const Tokenizer& tz,
                               const std::vector<ToolDefinition>& tools,
                               const std::string& tool_choice,
                               std::vector<int32_t>& out) {
    if (tools.empty() || tool_choice == "none") return;
    std::string seg;
    auto flush_seg = [&]() {
        if (!seg.empty()) {
            append_v41_text(tz, seg, out);
            seg.clear();
        }
    };
    auto emit_dsml = [&]() {
        flush_seg();
        append_v41_special(tz, kDsmlTok, out);
    };

    seg += "\n\n## Tools\n\n"
           "You have access to a set of tools to help answer the user's question. "
           "You can invoke tools by writing a \"<";
    emit_dsml();
    seg += " calls>\" block like the following:\n\n<";
    emit_dsml();
    seg += " calls>\n<";
    emit_dsml();
    seg += " invoke name=\"$TOOL_NAME\">\n<";
    emit_dsml();
    seg += " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</";
    emit_dsml();
    seg += " parameter>\n...\n</";
    emit_dsml();
    seg += " invoke>\n<";
    emit_dsml();
    seg += " invoke name=\"$TOOL_NAME2\">\n...\n</";
    emit_dsml();
    seg += " invoke>\n</";
    emit_dsml();
    seg += " calls>\n\n"
           "String parameters should be specified as is and set `string=\"true\"`. "
           "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
           "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
           "Otherwise, output directly after </think> with tool calls or final response.\n\n"
           "### Available Tool Schemas\n\n";

    for (const auto& t : tools) {
        std::string full_name = t.namespace_name.empty() ? t.name : (t.namespace_name + "::" + t.name);
        seg += "{\"name\":\"";
        seg += json_escape(full_name);
        seg += "\"";
        if (!t.description.empty()) {
            seg += ",\"description\":\"";
            seg += json_escape(t.description);
            seg += "\"";
        }
        seg += ",\"parameters\":";
        if (!t.parameters_json.empty()) {
            seg += t.parameters_json;
        } else {
            seg += "{\"type\":\"object\",\"properties\":{}}";
        }
        seg += "}\n";
    }
    seg += "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    if (tool_choice == "required") {
        seg += "\nYou MUST invoke at least one of the available tools above in your response.\n";
    } else if (tool_choice.rfind("function:", 0) == 0 && tool_choice.size() > 9) {
        seg += "\nYou MUST invoke the tool named \"";
        seg += tool_choice.substr(9);
        seg += "\" in your response.\n";
    }
    flush_seg();
}

void append_tool_calls_safe(const Tokenizer& tz,
                            const std::vector<ToolCall>& calls,
                            std::vector<int32_t>& out) {
    if (calls.empty()) return;
    std::string seg;
    auto flush_seg = [&]() {
        if (!seg.empty()) {
            append_v41_text(tz, seg, out);
            seg.clear();
        }
    };
    auto emit_dsml = [&]() {
        flush_seg();
        append_v41_special(tz, kDsmlTok, out);
    };

    seg += "\n\n<";
    emit_dsml();
    seg += " calls>\n";
    for (const auto& tc : calls) {
        std::string full_name = tc.namespace_name.empty()
            ? tc.name
            : (tc.namespace_name + "::" + tc.name);
        seg += "<";
        emit_dsml();
        seg += " invoke name=\"";
        seg += full_name;
        seg += "\">\n";
        JsonValue args_v;
        if (!tc.arguments.empty() && JsonParser::parse(tc.arguments, args_v) && args_v.is_object()) {
            for (const auto& [k, v] : args_v.obj_val) {
                seg += "<";
                emit_dsml();
                seg += " parameter name=\"";
                seg += k;
                if (v.is_string()) {
                    seg += "\" string=\"true\">";
                    seg += v.str_val;
                } else {
                    seg += "\" string=\"false\">";
                    seg += json_stringify(v);
                }
                seg += "</";
                emit_dsml();
                seg += " parameter>\n";
            }
        }
        seg += "</";
        emit_dsml();
        seg += " invoke>\n";
    }
    seg += "</";
    emit_dsml();
    seg += " calls>";
    flush_seg();
}

void append_v41_turn_ids(const Tokenizer& tz,
                         const ChatMessage& m,
                         bool has_sys_tok,
                         int32_t img_tid,
                         std::vector<int32_t>& out) {
    if (m.role == "system" || m.role == "developer") {
        if (has_sys_tok) {
            append_v41_special(tz, kSysTok, out);
            append_v41_text(tz, m.content, out);
        } else {
            append_v41_text(tz, m.content + "\n", out);
        }
    } else if (m.role == "user") {
        append_v41_special(tz, kUserTok, out);
        if (!m.content_blocks.empty()) {
            for (const auto& b : m.content_blocks) {
                if (b.type == "image_url") {
                    out.push_back(img_tid);
                } else if (b.type == "tool_result") {
                    append_v41_text(tz, "<tool_result>", out);
                    append_v41_text(tz, b.text, out);
                    append_v41_text(tz, "</tool_result>", out);
                } else {
                    append_v41_text(tz, b.text, out);
                }
            }
        } else {
            append_v41_text(tz, m.content, out);
        }
    } else if (m.role == "assistant") {
        append_v41_special(tz, kAsstTok, out);
        if (!m.reasoning_content.empty()) {
            append_v41_special(tz, "<think>", out);
            append_v41_text(tz, "\n", out);
            append_v41_text(tz, m.reasoning_content, out);
            append_v41_special(tz, "</think>", out);
        }
        append_v41_text(tz, m.content, out);
        if (!m.tool_calls.empty()) {
            append_tool_calls_safe(tz, m.tool_calls, out);
        }
        append_v41_special(tz, kEosTok, out);
    }
}

}  // namespace

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages, const ChatRenderOptions& opts) const {
    auto norm = preprocess_v41_messages(messages);
    const bool has_sys_tok = opts.official_v41_system_token && (token_id(kSysTok) >= 0);

    bool has_leading_sys = !norm.empty() && (norm[0].role == "system" || norm[0].role == "developer");
    std::string leading_sys = has_leading_sys ? norm[0].content : "";
    bool need_sys_block = has_leading_sys ||
                          (opts.thinking && opts.reasoning_effort > 0) ||
                          (!opts.tools.empty() && opts.tool_choice != "none") ||
                          !opts.response_format_schema_json.empty();

    std::ostringstream oss;
    oss << kBosTok;
    size_t start_idx = has_leading_sys ? 1 : 0;
    if (need_sys_block) {
        if (has_sys_tok) oss << kSysTok;
        oss << build_system_header(leading_sys, opts);
        if (!has_sys_tok) oss << "\n";
    }

    for (size_t i = start_idx; i < norm.size(); ++i) {
        const auto& m = norm[i];
        if (m.role == "system" || m.role == "developer") {
            if (has_sys_tok) oss << kSysTok << m.content;
            else oss << m.content << "\n";
        } else if (m.role == "user") {
            oss << kUserTok;
            if (!m.content_blocks.empty()) {
                for (const auto& b : m.content_blocks) {
                    if (b.type == "image_url") oss << kImgTok;
                    else if (b.type == "tool_result") oss << "<tool_result>" << b.text << "</tool_result>";
                    else oss << b.text;
                }
            } else {
                oss << m.content;
            }
        } else if (m.role == "assistant") {
            oss << kAsstTok;
            if (!m.reasoning_content.empty()) {
                oss << "<think>\n" << m.reasoning_content << "</think>";
            }
            oss << m.content;
            if (!m.tool_calls.empty()) {
                oss << render_dsml_tool_calls(m.tool_calls);
            }
            oss << kEosTok;
        }
    }

    oss << kAsstTok;
    if (opts.thinking) oss << "<think>\n";
    else oss << "<think>\n</think>";
    return oss.str();
}

std::vector<int32_t> Tokenizer::format_chat_ids(const std::vector<ChatMessage>& messages,
                                                const ChatRenderOptions& opts,
                                                int32_t image_token_id) const {
    if (!loaded_) {
        return encode(format_chat(messages, opts), false);
    }
    auto norm = preprocess_v41_messages(messages);
    const bool has_sys_tok = opts.official_v41_system_token && (token_id(kSysTok) >= 0);

    bool has_leading_sys = !norm.empty() && (norm[0].role == "system" || norm[0].role == "developer");
    std::string leading_sys = has_leading_sys ? norm[0].content : "";
    bool need_sys_block = has_leading_sys ||
                          (opts.thinking && opts.reasoning_effort > 0) ||
                          (!opts.tools.empty() && opts.tool_choice != "none") ||
                          !opts.response_format_schema_json.empty();

    std::vector<int32_t> out;
    append_v41_special(*this, kBosTok, out);
    size_t start_idx = has_leading_sys ? 1 : 0;
    if (need_sys_block) {
        if (has_sys_tok) append_v41_special(*this, kSysTok, out);
        if (opts.thinking && opts.reasoning_effort > 0) {
            int eff = std::clamp(opts.reasoning_effort, 1, 100);
            append_v41_text(*this,
                            "Reasoning Effort: " + std::to_string(eff) +
                                " (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                            out);
        }
        append_v41_text(*this, leading_sys, out);
        if (!opts.tools.empty() && opts.tool_choice != "none") {
            append_tools_section_safe(*this, opts.tools, opts.tool_choice, out);
        }
        if (!opts.response_format_schema_json.empty()) {
            append_v41_text(*this,
                            "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" +
                                opts.response_format_schema_json,
                            out);
        }
        if (!has_sys_tok) append_v41_text(*this, "\n", out);
    }

    int32_t img_tid = token_id(kImgTok);
    if (img_tid < 0) img_tid = image_token_id;

    for (size_t i = start_idx; i < norm.size(); ++i) {
        append_v41_turn_ids(*this, norm[i], has_sys_tok, img_tid, out);
    }

    append_v41_special(*this, kAsstTok, out);
    append_v41_special(*this, "<think>", out);
    append_v41_text(*this, "\n", out);
    if (!opts.thinking) {
        append_v41_special(*this, "</think>", out);
    }
    return out;
}

}  // namespace spark
