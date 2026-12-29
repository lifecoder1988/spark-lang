---
title: API 约定
status: active
owner: spark-lang
last_reviewed: 2026-12-17
source_of_truth: true
applies_to:
  - engine/src/server/**
  - engine/include/spark/server.hpp
---

# API 约定

## 1. 端点与版本

所有推理接口遵循 OpenAI HTTP/1.1 + JSON / Server-Sent Events (SSE) 协议，默认监听 `--host 0.0.0.0 --port 8888`（通过 `getaddrinfo` 解析主机名，`localhost` 绑定 `127.0.0.1`）：

| 方法 | 路径 | 用途 | 鉴权 |
| --- | --- | --- | --- |
| `GET` | `/health` | 存活探针 + RadixCache 统计 JSON | 免鉴权 |
| `GET` | `/ready` | 就绪探针（正常返回 `200 {"ready":true}`，关闭中返回 `503`） | 免鉴权 |
| `GET` | `/metrics` | Prometheus 文本格式指标（`text/plain; version=0.0.4`） | 免鉴权 |
| `GET` | `/v1/models` | 返回当前服务模型列表（含 `max_model_len` 上下文上限） | 若启用 `SPARK_API_KEY` 则必需 |
| `POST` | `/v1/chat/completions` | 对话补全（支持 `stream`、思考模式、`tools`/`tool_choice`、`response_format` JSON Schema、多模态 `image_url`） | 若启用 `SPARK_API_KEY` 则必需 |
| `POST` | `/v1/completions` | 原始文本补全（支持 `stream: true/false`） | 若启用 `SPARK_API_KEY` 则必需 |
| `OPTIONS` | `*` | CORS 预检响应（`204 No Content`） | 免鉴权 |

## 2. 请求校验与安全约束

- **HTTP/1.1 读帧限制**：请求头上限 `64 KiB`（超限返回 `431`），请求体上限 `32 MiB`（超限返回 `413`，适配多模态 Base64 图片），支持 `Content-Length` 与 `Transfer-Encoding: chunked` 以及 `Expect: 100-continue`；同时携带 `Content-Length` 与 `Transfer-Encoding` 或重复冲突 `Content-Length` 一律返回 `400`。
- **严格 JSON 解析**：采用零依赖 RFC 8259 递归下降解析器（最大嵌套深度 64，支持 `\uXXXX` 与 UTF-16 代理对），解析失败或缺少必填字段返回 `400 Bad Request`，绝不静默回退默认 prompt。
- **参数范围校验**：
  - `max_tokens` / `max_completion_tokens`：整数 `>= 1`，自动裁剪至 `runtime_max_seq_len - prompt_len + 1`；省略或为 `null` 时默认使用剩余上下文窗口 `runtime_max_seq_len - prompt_len + 1`（`runtime_max_seq_len` 默认 `1048576` / 1M，可通过 `SPARK_MAX_SEQ_LEN` 在 `[128, 1048576]` 覆盖）。
  - `temperature`：有限浮点数 `[0.0, 2.0]`；`top_p`：`(0.0, 1.0]`；`top_k`：`>= 1`；`expert_topp`：`(0.0, 1.0]`；`enable_thinking` / `thinking`：布尔值或 `{"type":"enabled"|"disabled"}`（亦支持 `chat_template_kwargs.enable_thinking`）；`reasoning_effort`：整数 `[1, 100]` 或 `"low"`/`"medium"`/`"high"`/`"max"`；`enable_dspark` / `enable_copy_drafter`：布尔值（`temperature == 0` 默认开启无损后缀 Copy-Drafter）。
  - `messages`：非空数组，支持 `system`/`developer`/`user`/`assistant`/`tool` 角色（含 `assistant.tool_calls`、`tool.tool_call_id` 自动按调用顺序归并 `<tool_result>`），`content` 支持字符串、`null` 或多模态数组（`text`、`image_url`、`image`）。
  - `tools` & `tool_choice`：支持官方 DeepSeek-V4.1 `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` 模板渲染与解析，支持 `tool_choice`（`"auto"` / `"none"` / `"required"` / `{"type":"function","function":{"name":...}}`），解析输出 `choices[0].message.tool_calls`、`reasoning_content` 与 `finish_reason: "tool_calls"`。
  - `response_format`：支持 `{"type":"text"}`、`{"type":"json_object"}` 与 `{"type":"json_schema","json_schema":{"name":...,"schema":{...},"strict":true}}`，启用增量下推自动机 token 级 logit mask 约束解码（支持 `properties`/`required`/`additionalProperties`/`array`/`items`/`enum`/`const`/`anyOf`/`oneOf`/`$ref` 及思考模式 `</think>` 自动接管，并支持双机多卡 Rank 0 锁步采样广播）。
  - **多模态视觉 (`image_url`)**：支持 `data:image/<png|jpeg|bmp|ppm>;base64,...`（拒绝远端 `http(s)://` 防 SSRF），经 32 层 ViT + 2D RoPE + 3×3 Aligner 编码后拼接至 `<｜deepseek_image｜>` 位置，并启用 MoE `bias_vl` 路由与 Engram 图像位掩码；未加载视觉权重时返回 `400 Bad Request`。
  - 特殊 token 防注入：用户消息正文统一以 `allow_special=false` 编码，仅模板边界插入真实特殊 token ID。
- **SSE 流式协议**：当 `stream: true` 时立即下发 `Content-Type: text/event-stream; charset=utf-8`，逐 token 推送 OpenAI `chat.completion.chunk`（支持 `delta.reasoning_content`、`delta.content` 与 `delta.tool_calls`，缓冲半截 `</think>`/`<｜DSML｜` 标记绝不泄露原始标记）或 `text_completion` 事件，通过 UTF-8 carry 缓冲避免中文等多字节字符跨 token 乱码，结束发送带 `finish_reason`（`"stop"` / `"tool_calls"` / `"length"`）的终结块及 `data: [DONE]\n\n`。

## 3. 错误码与错误信封规范

所有错误响应均返回标准 OpenAI JSON 错误信封：

```json
{
  "error": {
    "message": "human-readable description",
    "type": "invalid_request_error | authentication_error | server_error",
    "code": "optional_machine_code_or_null"
  }
}
```

| HTTP 状态码 | 触发场景 |
| --- | --- |
| `400 Bad Request` | HTTP 帧非法、JSON 解析失败、参数越界、prompt 为空或超过 `runtime_max_seq_len` |
| `401 Unauthorized` | 已配置 `SPARK_API_KEY` 但缺失或错误 `Authorization: Bearer <key>` |
| `404 Not Found` | 未注册路径或方法 |
| `408 Request Timeout` | 客户端超过 10s 未发完请求头/体 |
| `413 Payload Too Large` | 请求体超过 32 MiB |
| `431 Request Header Fields Too Large` | 请求头超过 64 KiB |
| `500 Internal Server Error` | 推理执行期内部异常 |
| `503 Service Unavailable` | 并发连接数超过 `SPARK_MAX_CONNS`、队列超过 `SPARK_MAX_QUEUE` 或服务关闭中 |

## 4. 鉴权约定

- 默认不启用鉴权（适用于内网直连）；设置环境变量 `SPARK_API_KEY=<secret>` 后，所有 `/v1/*` 端点强制校验 `Authorization: Bearer <secret>`。
- `SPARK_API_KEY` 仅在 Rank 0 生效，不参与多卡配置一致性哈希，且绝不会在启动日志或 `/metrics` 中明文打印。
