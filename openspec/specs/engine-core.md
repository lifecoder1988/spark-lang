# Specification: spark-lang DeepSeek-V4.1-Flash-1214 Inference Engine Baseline

Status: Baseline (consolidated from archived changes `dsv41-1214-2x-spark-v1` and `sota-vllm-sglang-papers-v2`, 2026-12-17)

## 1. Supported Topologies & Memory Contracts
- **2× DGX Spark (`TP_EP_2X`)**: EXL3/QTIP Trellis EAQ (~2.85 bpw routed MoE, `<= 104 GiB` resident weights/node, `<= 112 GiB` peak RSS with `>= 6 GiB` OS margin), lossless MXFP8/MXFP4 dense & MTP weights, NVMe `O_DIRECT` Engram tables (`189.12 GiB` never resident in RAM).
- **3× DGX Spark (`EP_3X`)**: Official native lossless MXFP4 + MXFP8 (`286.13 GiB` total / `~98 GiB`/node).

## 2. Numerical Parity Requirements
- RMSNorm (`eps=1e-20`, FP32 accumulation), FP64-precomputed YaRN RoPE & Inverse RoPE, Single-Pass mHC (20-iter Sinkhorn), CSA2 Sparse Attention (padded SW ring buffer, overflow-safe `attn_sink`, 2-level GPU Indexer, FP4 E4M3 compressed KV), `sqrt(softplus(x))` MoE router + unbiased top-k normalization (`scale=1.5`), clamped SwiGLU (`up in [-10,10]`, `gate <= 10`), BF16/F16→FP32 MTP Confidence Head.
- Global `--use_fast_math` is prohibited; `plain vs dspark` greedy generation MUST remain bit-exact.

## 3. Runtime, Storage & Serving Contracts
- `.spkw` v1, `.spko` v1, `.spke` v1 binary containers validate header/table/tensor bounds and reject truncated or malformed inputs; `.spke` EOF is 4096B-aligned for `O_DIRECT`; `.spko` overlays enforce `kl_measured <= 0.02` and release mmap/page-cache immediately after fusion.
- All `SPARK_*` environment variables are centralized in `RuntimeConfig` with startup validation and cross-rank FNV-1a consistency verification.
- OpenAI HTTP/1.1 + SSE server provides `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/ready`, `/metrics` with RFC 8259 JSON parsing, Byte-Level BPE tokenization with special-token injection protection, optional Bearer auth, graceful shutdown, and zero-spin `poll()`-based multi-rank control plane.
- **OpenAI Tools (Function Calling)**: Official DeepSeek-V4.1 `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` template rendering, `tool_result` reordering by `tool_call_id`, `tool_choice` (`auto`/`none`/`required`/specific function), non-streaming & 1-byte-safe streaming `ToolStreamParser` emitting `reasoning_content`, `content`, `tool_calls`, and `finish_reason: "tool_calls"`.
- **JSON Schema Constrained Decoding**: Incremental PDA token-level logit masking (`JsonSchemaConstrainedDecoder`) for `response_format` (`json_object` and strict `json_schema` including `properties`, `required`, `additionalProperties`, `array`/`items`, `enum`/`const`, `anyOf`/`oneOf`, `$ref`), thinking-mode `</think>` handoff, and Rank-0 broadcast lockstep for multi-rank serving.
- **32-Layer Vision Encoder (VL Multimodal)**: Exact C++20/CUDA13 port of DeepSeek-V4.1 `ViT` (32 layers, `hidden=1024`, `heads=16`, `inter=2816`, `patch=14`, split-half 2D RoPE, bidirectional SDPA, SwiGLU) + `3×3 Aligner` (`unfold(3,3) -> w1 -> exact GELU -> w2` to `5120`), self-contained PNG(zlib)/baseline-JPEG/BMP/PPM decoding, `image_start`/`image_newline`/`image_end` embedding splice, MoE `bias_vl` routing, Engram `image_mask` exclusion, multi-rank image serialization, and standalone `--vision-spkw` (`pack-vision`) sidecar loading (`cosine_sim >= 0.999` vs official PyTorch `vision.py`).
