---
title: openai-server OpenAI HTTP/SSE 与受限解码接入模块业务规则
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/include/spark/server.hpp
  - engine/include/spark/cluster_control.hpp
  - engine/include/spark/tokenizer.hpp
  - engine/include/spark/tool_parser.hpp
  - engine/include/spark/constrained_decoder.hpp
  - engine/src/server/**
---

# openai-server OpenAI HTTP/SSE 与受限解码接入模块业务规则

## 术语

- **DSML**：DeepSeek-V4.1 原生 `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` 工具调用标记语法。
- **Lockstep Control Plane**：Rank 0 通过 `broadcast_ctrl_bytes_host` 驱动全集群同步进入/退出批处理迭代或优雅停机。

## 硬限制（不可违反）

- **HTTP 安全与防走私红线**：严禁接受同时携带 `Content-Length` 与 `Transfer-Encoding`、多值冲突 `Content-Length`、冒号前含空白（RFC 9112 §5.1）或带 `0x`/负号 chunk 长度的请求；JSON 解析深度与请求体字节数必须有硬上限。
- **防特殊 Token 与 DSML 注入**：对用户消息与工具返回文本编码时强制 `allow_special=false`，严禁外部输入伪造 EOS、`<think>`/`</think>` 或 DSML 控制 token。
- **JSON Schema 状态机有界性**：`JsonSchemaConstrainedDecoder` 必须具备 `$ref` 循环/深度防护与 PDA 状态上限，严禁因复杂 Schema 触发无限递归或内存耗尽；多卡推理时必须在 Rank 0 计算掩码/采样后锁步同步，防止跨卡分叉。
- **纯 CPU 可测试性**：`tokenizer`、`tool_parser`、`constrained_decoder`、`http_codec` 严禁引入任何 CUDA 头或设备依赖（由 Gate 2 与 `SPARK_PURE_CPU_ONLY` ASan 构建双重锁死）。

## 软限制（可权衡）

- `/health`、`/ready`、`/metrics` 探针默认免 Bearer 鉴权并预留独立连接余量，确保满队列高负载下监控探针不假死。
