#include "spark/tool_parser.hpp"
#include "spark/json_lite.hpp"

#include <algorithm>
#include <sstream>

namespace spark {

namespace {

constexpr const char* kCallsOpen      = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C calls>";
constexpr const char* kCallsClose     = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C calls>";
constexpr const char* kInvokePrefix   = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C invoke";
constexpr const char* kInvokeClose    = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C invoke>";
constexpr const char* kParamPrefix    = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter";
constexpr const char* kParamClose     = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C parameter>";
constexpr const char* kThinkOpen      = "<think>";
constexpr const char* kThinkClose     = "</think>";

std::string trim_ws(std::string_view sv) {
    size_t s = 0, e = sv.size();
    while (s < e && (sv[s] == ' ' || sv[s] == '\t' || sv[s] == '\r' || sv[s] == '\n')) ++s;
    while (e > s && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(s, e - s));
}

bool extract_attr(std::string_view tag_attrs, std::string_view attr_name, std::string& out_val) {
    std::string needle = std::string(attr_name) + "=\"";
    size_t search_pos = 0;
    while (search_pos < tag_attrs.size()) {
        size_t pos = tag_attrs.find(needle, search_pos);
        if (pos == std::string_view::npos) return false;
        // Require start-of-string or ASCII whitespace boundary before attribute name (prevents filename= matching name=).
        if (pos > 0 && tag_attrs[pos - 1] != ' ' && tag_attrs[pos - 1] != '\t' &&
            tag_attrs[pos - 1] != '\r' && tag_attrs[pos - 1] != '\n') {
            search_pos = pos + 1;
            continue;
        }
        pos += needle.size();
        size_t end = tag_attrs.find('"', pos);
        if (end == std::string_view::npos) return false;
        out_val.assign(tag_attrs.substr(pos, end - pos));
        return true;
    }
    return false;
}

bool parse_single_invoke(std::string_view invoke_block, int call_idx, ToolCall& out) {
    // Expect: <｜DSML｜ invoke name="..."> ... </｜DSML｜ invoke>
    size_t gt = invoke_block.find('>');
    if (gt == std::string_view::npos) return false;
    std::string_view header = invoke_block.substr(0, gt);
    std::string full_name;
    if (!extract_attr(header, "name", full_name) || full_name.empty()) return false;

    size_t body_start = gt + 1;
    size_t body_end = invoke_block.rfind(kInvokeClose);
    if (body_end == std::string_view::npos || body_end < body_start) {
        body_end = invoke_block.size();
    }
    std::string_view body = invoke_block.substr(body_start, body_end - body_start);

    std::ostringstream args_oss;
    args_oss << "{";
    bool first_param = true;
    size_t p = 0;
    const size_t pfx_len = std::char_traits<char>::length(kParamPrefix);
    const size_t close_len = std::char_traits<char>::length(kParamClose);

    while (p < body.size()) {
        size_t ps = body.find(kParamPrefix, p);
        if (ps == std::string_view::npos) break;
        size_t pgt = body.find('>', ps + pfx_len);
        if (pgt == std::string_view::npos) break;
        std::string_view pattrs = body.substr(ps + pfx_len, pgt - (ps + pfx_len));

        std::string pname, pstr_flag;
        if (!extract_attr(pattrs, "name", pname)) {
            p = pgt + 1;
            continue;
        }
        extract_attr(pattrs, "string", pstr_flag);

        size_t pclose = body.find(kParamClose, pgt + 1);
        if (pclose == std::string_view::npos) break;
        std::string_view raw_val = body.substr(pgt + 1, pclose - (pgt + 1));

        if (!first_param) args_oss << ", ";
        first_param = false;
        args_oss << "\"" << json_escape(pname) << "\": ";

        if (pstr_flag == "true") {
            args_oss << "\"" << json_escape(raw_val) << "\"";
        } else if (pstr_flag == "false") {
            std::string trimmed = trim_ws(raw_val);
            JsonValue parsed;
            if (!trimmed.empty() && JsonParser::parse(trimmed, parsed)) {
                args_oss << trimmed;
            } else {
                // Safe fallback so OpenAI client JSON.parse(tool.function.arguments) never throws
                args_oss << "\"" << json_escape(raw_val) << "\"";
            }
        } else {
            // Auto-detect when string attribute is omitted
            std::string trimmed = trim_ws(raw_val);
            JsonValue parsed;
            if (!trimmed.empty() && JsonParser::parse(trimmed, parsed)) {
                args_oss << trimmed;
            } else {
                args_oss << "\"" << json_escape(raw_val) << "\"";
            }
        }
        p = pclose + close_len;
    }
    args_oss << "}";

    out = ToolCall{};
    out.id = "call_spark_" + std::to_string(call_idx);
    auto sep = full_name.find("::");
    if (sep != std::string::npos) {
        out.namespace_name = full_name.substr(0, sep);
        out.name = full_name.substr(sep + 2);
        if (out.name.empty()) return false;
    } else {
        out.name = full_name;
    }
    out.arguments = args_oss.str();
    return true;
}

// Compute longest suffix of `buf` that is a proper prefix of `needle`.
size_t partial_suffix_match(std::string_view buf, std::string_view needle) {
    size_t max_k = std::min(buf.size(), needle.size() - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (buf.compare(buf.size() - k, k, needle.data(), k) == 0) {
            return k;
        }
    }
    return 0;
}

}  // namespace

std::string render_dsml_tool_calls(const std::vector<ToolCall>& calls) {
    if (calls.empty()) return "";
    std::ostringstream oss;
    oss << "\n\n" << kCallsOpen << "\n";
    for (const auto& tc : calls) {
        std::string full_name = tc.namespace_name.empty()
            ? tc.name
            : (tc.namespace_name + "::" + tc.name);
        oss << kInvokePrefix << " name=\"" << full_name << "\">\n";
        JsonValue args_v;
        if (!tc.arguments.empty() && JsonParser::parse(tc.arguments, args_v) && args_v.is_object()) {
            for (const auto& [k, v] : args_v.obj_val) {
                if (v.is_string()) {
                    oss << kParamPrefix << " name=\"" << k << "\" string=\"true\">"
                        << v.str_val << kParamClose << "\n";
                } else {
                    oss << kParamPrefix << " name=\"" << k << "\" string=\"false\">"
                        << json_stringify(v) << kParamClose << "\n";
                }
            }
        }
        oss << kInvokeClose << "\n";
    }
    oss << kCallsClose;
    return oss.str();
}

std::string render_dsml_tools_section(const std::vector<ToolDefinition>& tools,
                                      const std::string& tool_choice) {
    if (tools.empty() || tool_choice == "none") return "";
    std::ostringstream oss;
    oss << "\n\n## Tools\n\n"
        << "You have access to a set of tools to help answer the user's question. "
        << "You can invoke tools by writing a \"" << kCallsOpen << "\" block like the following:\n\n"
        << kCallsOpen << "\n"
        << kInvokePrefix << " name=\"$TOOL_NAME\">\n"
        << kParamPrefix << " name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE" << kParamClose << "\n"
        << "...\n"
        << kInvokeClose << "\n"
        << kInvokePrefix << " name=\"$TOOL_NAME2\">\n"
        << "...\n"
        << kInvokeClose << "\n"
        << kCallsClose << "\n\n"
        << "String parameters should be specified as is and set `string=\"true\"`. "
        << "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
        << "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        << "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        << "### Available Tool Schemas\n\n";

    for (size_t i = 0; i < tools.size(); ++i) {
        const auto& t = tools[i];
        std::string full_name = t.namespace_name.empty() ? t.name : (t.namespace_name + "::" + t.name);
        oss << "{\"name\":\"" << json_escape(full_name) << "\"";
        if (!t.description.empty()) {
            oss << ",\"description\":\"" << json_escape(t.description) << "\"";
        }
        oss << ",\"parameters\":";
        if (!t.parameters_json.empty()) {
            oss << t.parameters_json;
        } else {
            oss << "{\"type\":\"object\",\"properties\":{}}";
        }
        oss << "}\n";
    }
    oss << "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

    if (tool_choice == "required") {
        oss << "\nYou MUST invoke at least one of the available tools above in your response.\n";
    } else if (tool_choice.rfind("function:", 0) == 0 && tool_choice.size() > 9) {
        std::string fn = tool_choice.substr(9);
        oss << "\nYou MUST invoke the tool named \"" << fn << "\" in your response.\n";
    }
    return oss.str();
}

ParsedAssistantMessage parse_assistant_completion(std::string_view raw_text,
                                                  bool thinking_enabled,
                                                  bool has_tools) {
    ParsedAssistantMessage out;
    std::string_view rest = raw_text;

    if (thinking_enabled) {
        // Strip optional leading <think> (and single trailing newline) if echoed
        if (rest.rfind(kThinkOpen, 0) == 0) {
            rest.remove_prefix(std::char_traits<char>::length(kThinkOpen));
            if (!rest.empty() && rest[0] == '\n') rest.remove_prefix(1);
        }
        size_t close_pos = rest.find(kThinkClose);
        if (close_pos != std::string_view::npos) {
            out.reasoning_content.assign(rest.substr(0, close_pos));
            out.has_reasoning = true;
            rest.remove_prefix(close_pos + std::char_traits<char>::length(kThinkClose));
            // Strip single leading newline immediately after </think>
            if (!rest.empty() && rest[0] == '\n') {
                rest.remove_prefix(1);
            }
        }
    } else {
        // Non-thinking mode: still gracefully handle an unexpected leading <think>...</think> block
        if (rest.rfind(kThinkOpen, 0) == 0) {
            size_t body_s = std::char_traits<char>::length(kThinkOpen);
            size_t close_pos = rest.find(kThinkClose, body_s);
            if (close_pos != std::string_view::npos) {
                if (body_s < close_pos && rest[body_s] == '\n') ++body_s;
                out.reasoning_content.assign(rest.substr(body_s, close_pos - body_s));
                out.has_reasoning = !out.reasoning_content.empty();
                rest.remove_prefix(close_pos + std::char_traits<char>::length(kThinkClose));
                if (!rest.empty() && rest[0] == '\n') {
                    rest.remove_prefix(1);
                }
            }
        }
    }

    if (!has_tools) {
        out.content.assign(rest);
        return out;
    }

    size_t dsml_pos = rest.find(kCallsOpen);
    if (dsml_pos == std::string_view::npos) {
        out.content.assign(rest);
        return out;
    }

    // Content before <｜DSML｜ calls> (strip official "\n\n" separator immediately before block)
    std::string_view before = rest.substr(0, dsml_pos);
    while (!before.empty() && (before.back() == '\n' || before.back() == '\r')) {
        before.remove_suffix(1);
    }
    out.content.assign(before);

    size_t block_start = dsml_pos + std::char_traits<char>::length(kCallsOpen);
    size_t block_end = rest.find(kCallsClose, block_start);
    std::string_view calls_body = (block_end != std::string_view::npos)
        ? rest.substr(block_start, block_end - block_start)
        : rest.substr(block_start);

    const size_t inv_close_len = std::char_traits<char>::length(kInvokeClose);
    size_t p = 0;
    int call_idx = 1;
    while (p < calls_body.size()) {
        size_t is = calls_body.find(kInvokePrefix, p);
        if (is == std::string_view::npos) break;
        size_t ie = calls_body.find(kInvokeClose, is);
        size_t span_end = (ie != std::string_view::npos) ? (ie + inv_close_len) : calls_body.size();
        ToolCall tc;
        if (parse_single_invoke(calls_body.substr(is, span_end - is), call_idx, tc)) {
            out.tool_calls.push_back(std::move(tc));
            ++call_idx;
        }
        p = span_end;
    }
    return out;
}

std::string serialize_tool_calls_json(const std::vector<ToolCall>& calls) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i) oss << ",";
        std::string fn_name = calls[i].namespace_name.empty()
            ? calls[i].name
            : (calls[i].namespace_name + "::" + calls[i].name);
        oss << "{\"id\":\"" << json_escape(calls[i].id)
            << "\",\"type\":\"function\",\"function\":{\"name\":\""
            << json_escape(fn_name)
            << "\",\"arguments\":\""
            << json_escape(calls[i].arguments) << "\"}}";
    }
    oss << "]";
    return oss.str();
}

ToolStreamParser::ToolStreamParser(bool thinking_enabled, bool has_tools)
    : phase_(thinking_enabled ? Phase::Thinking : Phase::Content),
      thinking_enabled_(thinking_enabled),
      has_tools_(has_tools),
      stripped_leading_think_(false),
      strip_post_think_newline_(false) {}

void ToolStreamParser::parse_completed_invokes(std::vector<Delta>& out, bool final_flush) {
    (void)final_flush;
    const size_t inv_close_len = std::char_traits<char>::length(kInvokeClose);
    while (true) {
        size_t is = dsml_buf_.find(kInvokePrefix);
        if (is == std::string::npos) {
            if (dsml_buf_.find(kCallsClose) != std::string::npos) {
                dsml_buf_.clear();
                phase_ = Phase::Done;
            }
            break;
        }
        size_t ie = dsml_buf_.find(kInvokeClose, is);
        if (ie == std::string::npos) {
            // Never emit a truncated/unterminated <｜DSML｜ invoke> (e.g. cut off by max_tokens) as valid tool_calls!
            break;
        }
        size_t span_end = ie + inv_close_len;
        ToolCall tc;
        int idx = static_cast<int>(emitted_tools_.size());
        if (parse_single_invoke(std::string_view(dsml_buf_).substr(is, span_end - is), idx + 1, tc)) {
            emitted_tools_.push_back(tc);
            out.push_back(Delta{DeltaKind::ToolCallComplete, "", idx, std::move(tc)});
        }
        dsml_buf_.erase(0, span_end);
        if (dsml_buf_.find(kCallsClose) != std::string::npos && dsml_buf_.find(kInvokePrefix) == std::string::npos) {
            dsml_buf_.clear();
            phase_ = Phase::Done;
            break;
        }
    }
}

void ToolStreamParser::flush_safe_prefix(std::vector<Delta>& out, bool final_flush) {
    constexpr std::string_view kOpenSv(kThinkOpen);
    constexpr std::string_view kOpenNlSv("<think>\n");

    while (!buf_.empty()) {
        if (phase_ == Phase::Done) {
            buf_.clear();
            return;
        }
        if (phase_ == Phase::Thinking) {
            if (!stripped_leading_think_) {
                if (buf_.rfind(kOpenNlSv, 0) == 0) {
                    buf_.erase(0, kOpenNlSv.size());
                    stripped_leading_think_ = true;
                    if (buf_.empty()) return;
                } else if (buf_.rfind(kOpenSv, 0) == 0) {
                    if (buf_.size() > kOpenSv.size() || final_flush) {
                        buf_.erase(0, kOpenSv.size());
                        stripped_leading_think_ = true;
                        if (buf_.empty()) return;
                    } else {
                        return;  // Wait for next byte to check for optional '\n' after '<think>'
                    }
                } else if (!final_flush && buf_.size() < kOpenSv.size() &&
                           kOpenSv.substr(0, buf_.size()) == buf_) {
                    return;  // Hold partial prefix of "<think>"
                } else {
                    stripped_leading_think_ = true;
                }
            }

            size_t pos = buf_.find(kThinkClose);
            if (pos != std::string::npos) {
                if (pos > 0) {
                    out.push_back(Delta{DeltaKind::Reasoning, buf_.substr(0, pos), -1, {}});
                }
                buf_.erase(0, pos + std::char_traits<char>::length(kThinkClose));
                phase_ = Phase::Content;
                strip_post_think_newline_ = true;
                stripped_leading_think_ = true;
                continue;
            }
            if (final_flush) {
                if (!buf_.empty()) {
                    out.push_back(Delta{DeltaKind::Reasoning, std::move(buf_), -1, {}});
                    buf_.clear();
                }
                return;
            }
            size_t hold = partial_suffix_match(buf_, kThinkClose);
            if (buf_.size() > hold) {
                size_t emit_len = buf_.size() - hold;
                out.push_back(Delta{DeltaKind::Reasoning, buf_.substr(0, emit_len), -1, {}});
                buf_.erase(0, emit_len);
            }
            return;
        }
        if (phase_ == Phase::Content) {
            // Gracefully handle unexpected leading <think>...</think> even when thinking_enabled_ == false!
            if (!thinking_enabled_ && !stripped_leading_think_) {
                if (buf_.rfind(kOpenNlSv, 0) == 0) {
                    buf_.erase(0, kOpenNlSv.size());
                    stripped_leading_think_ = true;
                    phase_ = Phase::Thinking;
                    continue;
                } else if (buf_.rfind(kOpenSv, 0) == 0) {
                    if (buf_.size() > kOpenSv.size()) {
                        buf_.erase(0, kOpenSv.size());
                        stripped_leading_think_ = true;
                        phase_ = Phase::Thinking;
                        continue;
                    } else if (!final_flush) {
                        return;  // Wait 1 byte to check for optional '\n' after '<think>'
                    } else {
                        stripped_leading_think_ = true;
                    }
                } else if (!final_flush && buf_.size() < kOpenSv.size() &&
                           kOpenSv.substr(0, buf_.size()) == buf_) {
                    return;  // Hold partial prefix of "<think>"
                } else {
                    stripped_leading_think_ = true;
                }
            }

            if (strip_post_think_newline_) {
                if (!buf_.empty()) {
                    if (buf_[0] == '\n') {
                        buf_.erase(0, 1);
                    }
                    strip_post_think_newline_ = false;
                    if (buf_.empty()) return;
                }
            }

            if (!has_tools_) {
                out.push_back(Delta{DeltaKind::Content, std::move(buf_), -1, {}});
                buf_.clear();
                return;
            }

            size_t pos = buf_.find(kCallsOpen);
            if (pos != std::string::npos) {
                std::string pre = buf_.substr(0, pos);
                while (!pre.empty() && (pre.back() == '\n' || pre.back() == '\r')) pre.pop_back();
                if (!pre.empty()) {
                    out.push_back(Delta{DeltaKind::Content, std::move(pre), -1, {}});
                }
                buf_.erase(0, pos + std::char_traits<char>::length(kCallsOpen));
                phase_ = Phase::ToolCalls;
                dsml_buf_ += buf_;
                buf_.clear();
                parse_completed_invokes(out, final_flush);
                return;
            }
            if (final_flush) {
                out.push_back(Delta{DeltaKind::Content, std::move(buf_), -1, {}});
                buf_.clear();
                return;
            }
            // Hold back potential "\n\n<｜DSML｜ calls>" or "<｜DSML｜ calls>" prefix
            size_t h1 = partial_suffix_match(buf_, kCallsOpen);
            std::string nl_calls = std::string("\n\n") + kCallsOpen;
            size_t h2 = partial_suffix_match(buf_, nl_calls);
            size_t hold = std::max(h1, h2);
            if (buf_.size() > hold) {
                size_t emit_len = buf_.size() - hold;
                out.push_back(Delta{DeltaKind::Content, buf_.substr(0, emit_len), -1, {}});
                buf_.erase(0, emit_len);
            }
            return;
        }
        if (phase_ == Phase::ToolCalls) {
            dsml_buf_ += buf_;
            buf_.clear();
            parse_completed_invokes(out, final_flush);
            return;
        }
    }
    if (final_flush && phase_ == Phase::ToolCalls && !dsml_buf_.empty()) {
        parse_completed_invokes(out, true);
    }
}

std::vector<ToolStreamParser::Delta> ToolStreamParser::feed(std::string_view chunk) {
    std::vector<Delta> out;
    if (chunk.empty() || phase_ == Phase::Done) return out;
    buf_.append(chunk.data(), chunk.size());
    flush_safe_prefix(out, false);
    return out;
}

std::vector<ToolStreamParser::Delta> ToolStreamParser::finish() {
    std::vector<Delta> out;
    flush_safe_prefix(out, true);
    return out;
}

}  // namespace spark
