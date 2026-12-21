---
title: openai-server OpenAI HTTP/SSE 与受限解码接入模块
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

# openai-server OpenAI HTTP/SSE 与受限解码接入模块（L2 黑盒契约）

## 唯一对外公共接口

- 纯 CPU 文本与受限解码头（Layer 1，零 CUDA）：`engine/include/spark/tokenizer.hpp`, `engine/include/spark/tool_parser.hpp`, `engine/include/spark/constrained_decoder.hpp`
- HTTP/1.1 + SSE 服务与多卡控制面入口（Layer 4）：`engine/include/spark/server.hpp` (`OpenAIServer`), `engine/include/spark/cluster_control.hpp` (`verify_cluster_consistency`, Worker 锁步循环)
- 私有内部头（严禁外部模块 `#include`）：`engine/src/server/http_codec.hpp`

## 职责

- 提供 RFC 9112 合规的 HTTP/1.1 + SSE 服务（`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/ready`, `/metrics`）、Bearer 常量时间鉴权与优雅停机。
- 实现 DeepSeek-V4.1 Byte-Level BPE 分词器（含 `\p{N}{1,3}` 数字切分与控制 token 注入防护）、1-byte 流式 `<｜DSML｜>` 工具调用解析器（`ToolStreamParser`）与 JSON Schema 增量 PDA 受限解码器（`JsonSchemaConstrainedDecoder`）。
- 通过 `cluster_control` 在 Rank 0 与 Worker 节点间执行零 CPU 空转（OS `poll()`）的多卡锁步请求分发与断连取消。

## 非职责（明确不做什么）

- **不直接发射**任何 CUDA 算子或直接操作 RDMA Verbs 队列对（通过 `DeepSeekV41Model` 与 `Communicator` 抽象调用）。
- `tokenizer.cpp`、`tool_parser.cpp`、`constrained_decoder.cpp`、`http_codec.cpp` 必须保持 **100% 纯 CPU C++20**，以便在无 GPU 环境下常驻运行 `ASan + UBSan`。

## 核心对象与生命周期

| 对象 | 生命周期与不变量 |
|---|---|
| `Tokenizer` | 启动期只读加载 `tokenizer.json`；用户输入默认 `allow_special=false`，流式输出维护 UTF-8 carry 缓冲。 |
| `JsonSchemaConstrainedDecoder` | 请求级 PDA 状态机；对 `$ref` 做 memo 化并对活跃状态数设硬上限，防递归爆栈或 DoS。 |
| `OpenAIServer` | Rank 0 监听连接池（预留无鉴权探针槽位），退出时广播 `kSparkShutdownMagic` 协调全集群干净收敛。 |

## 上游依赖与下游影响

- **上游依赖**：`spark_base`、`spark_comm`、`spark_model`。
- **下游影响**：面向外部 OpenAI SDK / Agent 客户端暴露兼容 HTTP/SSE API（契约详见 [API Conventions](../../api/conventions.md)）。

## 关键规则入口与关联 ADR

- [业务规则](./rules.md)
- [ADR-0001：Repository conventions](../../adr/0001-repository-conventions.md)
- [ADR-0005：分层依赖架构与自动化硬门禁](../../adr/0005-layered-architecture-and-hard-gates.md)
- [ADR-0006：3×3 正交棘轮护栏治理体系](../../adr/0006-three-by-three-ratchet-guardrails.md)
