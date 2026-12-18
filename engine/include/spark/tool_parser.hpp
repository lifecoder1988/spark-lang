#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace spark {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;  // Always a valid JSON object string, e.g. {"city":"Tokyo"}
    std::string namespace_name;
};

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string parameters_json;  // Compact JSON schema object (or "{}")
    std::string namespace_name;
};

struct ContentBlock {
    std::string type;          // "text", "image_url", "tool_result"
    std::string text;          // text payload or tool_result content
    std::string image_url;     // data URI or path for "image_url"
    std::string tool_call_id;  // optional id for "tool_result"
};

struct ChatRenderOptions {
    bool thinking = true;
    int reasoning_effort = 75;  // 1..100 ("low"=50, "high"=75, "max"=100); <= 0 omits header
    std::vector<ToolDefinition> tools;
    std::string tool_choice = "auto";  // "auto", "none", "required", or "function:<name>"
    std::string response_format_schema_json;  // non-empty injects official ## Response Format block
    bool official_v41_system_token = true;    // emit <｜System｜> when present in tokenizer
};

struct ParsedAssistantMessage {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;
    bool has_reasoning = false;
};

// Render an assistant's tool_calls list into official DeepSeek-V4.1 DSML markup.
std::string render_dsml_tool_calls(const std::vector<ToolCall>& calls);

// Render the official DeepSeek-V4.1 "## Tools" prompt section from OpenAI ToolDefinitions.
std::string render_dsml_tools_section(const std::vector<ToolDefinition>& tools,
                                      const std::string& tool_choice = "auto");

// Parse a completed model output string into {reasoning_content, content, tool_calls}.
// Tolerant to optional leading <think> tag, whitespace around DSML tags, and raw/escaped JSON params.
ParsedAssistantMessage parse_assistant_completion(std::string_view raw_text,
                                                  bool thinking_enabled = true,
                                                  bool has_tools = true);

// Serialize OpenAI-compatible tool_calls JSON array:
// [{"id":"call_spark_1","type":"function","function":{"name":"...","arguments":"..."}}]
std::string serialize_tool_calls_json(const std::vector<ToolCall>& calls);

// Incremental streaming parser for DeepSeek-V4.1 <think>...</think> + <｜DSML｜ calls> output.
// Buffers partial control-tag prefixes so raw DSML or </think> markup never leaks to SSE clients.
class ToolStreamParser {
public:
    enum class DeltaKind {
        Reasoning,
        Content,
        ToolCallComplete,
    };

    struct Delta {
        DeltaKind kind = DeltaKind::Content;
        std::string text;
        int tool_index = -1;
        ToolCall tool_call;
    };

    explicit ToolStreamParser(bool thinking_enabled = true, bool has_tools = true);

    std::vector<Delta> feed(std::string_view chunk);
    std::vector<Delta> finish();

    bool saw_tool_calls() const { return !emitted_tools_.empty(); }
    const std::vector<ToolCall>& tool_calls() const { return emitted_tools_; }

private:
    enum class Phase {
        Thinking,
        Content,
        ToolCalls,
        Done,
    };

    void flush_safe_prefix(std::vector<Delta>& out, bool final_flush);
    void parse_completed_invokes(std::vector<Delta>& out, bool final_flush);

    Phase phase_;
    bool thinking_enabled_ = true;
    bool has_tools_ = true;
    bool stripped_leading_think_ = false;
    bool strip_post_think_newline_ = false;
    std::string buf_;
    std::string dsml_buf_;
    std::vector<ToolCall> emitted_tools_;
};

}  // namespace spark
