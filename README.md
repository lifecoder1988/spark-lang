# spark-lang

DGX Spark (NVIDIA Blackwell GB10 `sm_121a`, 128 GB Unified LPDDR5X, Dual ConnectX-7 RoCE v2) native **C++20 / CUDA 13** inference engine, **EXL3/QTIP Trellis EAQ** quantizer, and **Norm-Preserving Abliteration** overlay toolkit for **DeepSeek-V4.1-Flash-1214 (543.58B MoE)**.

## Key Capabilities

- **Dual Cluster Topologies**
  - **2× DGX Spark (`world_size=2`)**: EXL3/QTIP Trellis EAQ (~2.85 bpw routed MoE, ~98 GiB/node resident weights), lossless MXFP8/MXFP4 dense & MTP layers, NVMe `O_DIRECT` Engram tables.
  - **3× DGX Spark (`world_size=3`)**: Native lossless MXFP4 + MXFP8 (`286.13 GiB` total / `~98 GiB`/node, TP=3 or EP=3).
- **Exact DeepSeek-V4.1-Flash-1214 Numerical Contract**: RMSNorm (`eps=1e-20`), Single-Pass mHC (20-iter Sinkhorn), CSA2 Sparse Attention + Inverse RoPE + grouped `wo_a`, `sqrt(softplus(x))` router gate (with VL `bias_vl`), clamped SwiGLU (`limit=10.0`), Confidence-Adaptive DSpark speculative decoding, and RadixAttention prefix KV cache.
- **Production OpenAI API Server**: Zero-dependency HTTP/1.1 + true token-by-token SSE streaming (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/ready`, `/metrics`), RFC 8259 JSON parser, Byte-Level BPE tokenizer with special-token injection protection, optional Bearer authentication, and zero-spin multi-rank control plane.
- **OpenAI Tools (Function Calling)**: Official DeepSeek-V4.1 `<｜DSML｜ calls>` / `<｜DSML｜ invoke>` / `<｜DSML｜ parameter>` template rendering, `tool_result` reordering, `tool_choice` (`auto`/`none`/`required`/function), and non-streaming + 1-byte-safe streaming `ToolStreamParser`.
- **JSON Schema Constrained Decoding**: Incremental pushdown-automaton token-level logit masking for `response_format` (`json_object` and strict `json_schema` with `properties`, `required`, `additionalProperties`, `array`/`items`, `enum`/`const`, `anyOf`/`oneOf`, `$ref`, and thinking-mode `</think>` handoff).
- **32-Layer Vision Encoder (VL Multimodal)**: Native C++20/CUDA13 port of DeepSeek-V4.1 `ViT` (32 layers, `hidden=1024`, `heads=16`, `inter=2816`, `patch=14`, 2D RoPE, bidirectional SDPA) + `3×3 Aligner` (`5120`-dim), built-in PNG/JPEG/BMP/PPM decoding, Engram image masking, and standalone `--vision-spkw` sidecar loading (`cosine_sim = 0.99925` vs official PyTorch `vision.py`).
- **Zero-Overhead Abliteration Overlay (`.spko`)**: Norm-preserving `wo_b` orthogonalization with hard KL-divergence guard (`<= 0.02`), fused at load time with zero extra runtime ops.

## Repository Layout

```text
spark-lang/
├── engine/                  # C++20 + CUDA 13 (sm_121a) inference engine
│   ├── include/spark/       # Public headers (model, kernels, vision, comm, server, tool_parser, constrained_decoder)
│   ├── src/
│   │   ├── comm/            # Dual-Rail CX7 RoCE v2 RDMA & TCP fallback communicators
│   │   ├── engram/          # NVMe O_DIRECT + Clock-LRU Engram table engine
│   │   ├── kernels/         # sm_121a CUDA/PTX kernels (mHC, CSA2, GEMV/TC, MoE, Vision)
│   │   ├── model/           # Modular Transformer runtime (init, layers, vision_encoder, dspark, generate, batch, radix)
│   │   ├── quantizer/       # GPU Viterbi EXL3 quantizer shared library (libspark_quant.so)
│   │   └── server/          # HTTP/1.1 codec, OpenAI server, BPE tokenizer, DSML tool parser, JSON Schema decoder
│   └── tests/               # CTest unit, numerical parity, storage, HTTP/SSE, Tools, JSON Schema, and Vision tests
├── tools/
│   ├── quantizer/           # EXL3/QTIP EAQ quantizer, .spkw/.spke/vision packer, spark-repack
│   ├── abliterate/          # Concept-cone norm-preserving abliteration & .spko builder
│   └── tests/               # Python unit & official 1214 parity tests
├── web/
│   ├── playground.html      # Zero-build OpenAI Chat/Tools/Vision/Thinking Playground UI
│   └── guide/               # Interactive 15-chapter architecture & source code guide
├── scripts/                 # 8-gate arch_gate.py, sync/build/test, and 2x/3x cluster launchers
├── docs/                    # Architecture, ADRs, domain rules, API conventions, runbooks
└── openspec/                # Baseline specifications & archived design records
```

## Quick Start

### 1. Build & Test on DGX Spark (`sm_121a`)

```bash
# Natively on a DGX Spark host using CMake Presets:
cd engine
cmake --preset release-gb10
cmake --build --preset release-gb10 -j
ctest --preset release-gb10 --output-on-failure

# Or sync & build remotely on a target DGX Spark SSH host:
bash scripts/build_and_test_spark.sh <spark-host>
```

### 2. Python Quantizer, Vision Packer & Abliteration Tests

```bash
python3 -m pip install -e ".[dev]"
pytest tools/tests -v

# Pack official 32-layer Vision + Aligner BF16 weights into standalone vision.spkw (~926 MiB):
python3 -m tools.quantizer.cli pack-vision \
  --hf-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --out /path/to/vision.spkw
```

### 3. Serve OpenAI API (Single-Node, 2×, or 3× DGX Spark)

```bash
# Single node (with optional standalone 32-layer vision sidecar)
./engine/build/spark-infer serve \
  --weights /path/to/rank0.spkw \
  --vision-spkw /path/to/vision.spkw \
  --tokenizer /path/to/tokenizer.json \
  --host 0.0.0.0 --port 8888

# 2x / 3x DGX Spark cluster helpers (see docs/runbooks/README.md)
bash scripts/serve_2x_spark.sh --help
bash scripts/serve_3x_spark.sh --help

# Run 8-gate architecture, ABI & sanitization hard gate
python3 scripts/arch_gate.py
```

## Documentation

- [System Overview](docs/architecture/system-overview.md) & [ADRs](docs/adr/README.md)
- [Engineering Constraints](docs/engineering/constraints.md) & [Testing Standards](docs/engineering/testing.md)
- [OpenAI API Conventions](docs/api/conventions.md)
- [Operations Runbook & Configuration Reference](docs/runbooks/README.md)

## License

MIT License — see [LICENSE](LICENSE).
