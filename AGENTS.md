# AGENTS.md

## Project Overview

- Project: **spark-lang** — DGX Spark (NVIDIA GB10 `sm_121a`, 128 GB Unified LPDDR5X, Dual ConnectX-7 RoCE v2) native C++20/CUDA 13 inference engine, EXL3/QTIP EAQ quantizer, and norm-preserving abliteration overlay toolkit for **DeepSeek-V4.1-Flash-1214**.
- Supported cluster topologies:
  - **2× DGX Spark (`world_size=2`)**: EXL3/QTIP Trellis EAQ (~2.85 bpw routed MoE, ~195 GiB total / ~98 GiB per node, lossless MXFP8/MXFP4 dense & MTP, NVMe `O_DIRECT` Engram).
  - **3× DGX Spark (`world_size=3`)**: Official lossless MXFP4 + MXFP8 (`286.13 GiB` total / `~98 GiB` per node, TP=3 or EP=3 + sharded embed/shared).
- Main paths:
  - `engine/` — C++20 + CUDA 13 (`sm_121a`) inference runtime, kernels, Vision encoder, RDMA comm, Engram NVMe engine, OpenAI HTTP/SSE server (Tools + JSON Schema + VL).
  - `tools/quantizer/` — Streaming layer-wise EXL3/QTIP Trellis EAQ quantizer (2× Spark), Native MXFP4/MXFP8 packer (3× Spark), and standalone `pack-vision` builder producing `.spkw` files.
  - `tools/abliterate/` — Norm-preserving `wo_b` refusal-direction orthogonalization pipeline with KL-divergence guard producing `.spko` overlays.
  - `web/` — Standalone OpenAI Playground (`web/playground.html`) and interactive 15-chapter architecture & source guide (`web/guide/`).
  - `scripts/` — Architecture hard gate (`arch_gate.py`), build/test automation, and 2×/3× cluster launch scripts.

## Project Commands

```bash
# Run 11-gate architecture, ABI, L3 code style & sanitization checks
python3 scripts/arch_gate.py
python3 scripts/code_style_gate.py

# Pure-CPU Layer-1 C++20 ASan + UBSan tests (runs on any host without GPU/CUDA)
cmake -S engine -B engine/build-cpu -DSPARK_PURE_CPU_ONLY=ON -DSPARK_ENABLE_ASAN=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build engine/build-cpu -j && ctest --test-dir engine/build-cpu --output-on-failure

# Build C++20/CUDA13 engine on DGX Spark (sm_121a)
cmake -S engine -B engine/build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=121a-real -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j

# Run C++/CUDA unit & parity tests on DGX Spark
ctest --test-dir engine/build --output-on-failure

# Quantizer & Abliteration Python tests
pytest tools/tests -v
```

## Important Documentation

- Architecture & glossary: `docs/architecture/system-overview.md`, `docs/domain/glossary.md`
- L2 Module contracts (`docs/domain/`): `storage-engram`, `cuda-kernels`, `cluster-rdma`, `inference-engine`, `openai-server`, `quantizer`, `abliteration`
- API conventions: `docs/api/conventions.md`
- Engineering & L3 coding rules (`docs/engineering/`): `constraints.md`, `coding-standards.md`, `tech-stack.md`, `testing.md`
- Architecture decisions: `docs/adr/`
- Baseline specs: `openspec/specs/`

## Working Rules

- Read the relevant `docs/domain/<domain>/rules.md` and `docs/engineering/constraints.md` before modifying behavior.
- Never violate declared hard constraints (`<= 104 GiB` resident weights/node, no global `--use_fast_math`, Engram stays on NVMe, all `SPARK_*` env vars centralized in `RuntimeConfig`).
- Update specifications and unit/parity tests whenever behavior changes.

## Definition of Done

- C++/CUDA tests (`ctest`) and Python tool tests (`pytest`) pass with zero compiler warnings.
- Numerical parity against `deepseek-ai/DeepSeek-V4.1-Flash-1214` official reference holds within declared tolerances.
- Memory budget per Spark stays strictly within `<= 104 GiB` resident weights (`<= 112 GiB` peak RSS with KV cache).
