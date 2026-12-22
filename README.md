# spark-lang

[![CI](https://github.com/lifecoder1988/spark-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/lifecoder1988/spark-lang/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA 13](https://img.shields.io/badge/CUDA-13.0%20%28sm__121a%29-76B900.svg)](engine/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](engine/)

Native **C++20 / CUDA 13 (`sm_121a`)** distributed inference engine, **EXL3/QTIP + SpinQuant/KBVQ/HEPH** quantizer, and **Norm-Preserving Concept-Cone Abliteration** overlay toolkit purpose-built for **DeepSeek-V4.1-Flash-1214 (543.58B MoE + 32-Layer Vision VL)** on **NVIDIA DGX Spark** (Grace-Blackwell GB10, 128 GB Unified LPDDR5X @ 273 GB/s, Dual ConnectX-7 400GbE RoCE v2).

---

## Verified DGX Spark Cluster Benchmarks (`DeepSeek-V4.1-Flash-1214`, 543.58B)

All numbers below are measured live via the built-in OpenAI HTTP/SSE server (`T = 0`, greedy bit-exact verification, `expert_topp = 1.0` lossless routing, `<= 98 GiB` resident weights per node):

| Cluster Topology | Precision & Footprint | Workload (`T = 0`) | TTFT | Pure Decode | End-to-End | Roofline / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **3× DGX Spark (`TP=3`)** | **Native Lossless MXFP4 + MXFP8** (`286.13 GiB` total, `~96.8 GiB`/node) | Cross-request JSON / agent edit (`Suffix` + `Tree-DSpark` + `RadixCache`) | `289.1 ms` | **`97.86 tok/s`** | **`76.20 tok/s`** | **89.6%** of practical DRAM + RoCE v2 physical ceiling (`2.29×` non-spec `M=1` limit) |
| **3× DGX Spark (`TP=3`)** | **Native Lossless MXFP4 + MXFP8** (`286.13 GiB` total) | C++20 algorithmic code generation (`220` tokens SSE) | `379.8 ms` | **`80.28 tok/s`** | **`70.79 tok/s`** | **84.4%** of practical physical ceiling (`75.0%` draft acceptance) |
| **3× DGX Spark (`TP=3`)** | **Native Lossless MXFP4 + MXFP8** (`286.13 GiB` total) | Long-context Prefill (`~4K` prompt, 2-Pass LPT MXFP4 TC MoE) | `2.31 s` | **`110.50 tok/s`** | `~1,730 tok/s` prefill | MoE prefill kernel reaches **`187.6 GB/s`** cold-DRAM bandwidth on 20-SM GB10 |
| **2× DGX Spark (`TP/EP=2`)** | **EXL3/QTIP Trellis EAQ ~2.85 bpw** (`~195 GiB` total, `~98 GiB`/node) | Code & structured generation (lossless dense/MTP + NVMe `O_DIRECT` Engram) | `< 450 ms` | **`56.5 – 69.1 tok/s`** | **`51.4 – 63.0 tok/s`** | Fits 543.58B + Vision + Engram comfortably on **2** desktop DGX Spark boxes |

---

## Key Capabilities

- **Dual Native DGX Spark Topologies (`<= 104 GiB` weights / `<= 112 GiB` peak RSS per node)**
  - **3× DGX Spark (`world_size=3`)**: Official zero-loss MXFP4 routed MoE + MXFP8 dense/attention/shared/MTP (`286.13 GiB` total), supporting both `TP=3` (group-aligned `24/24/16` heads) and `EP=3`.
  - **2× DGX Spark (`world_size=2`)**: Streaming layer-wise EXL3/QTIP Trellis Entropy-Aware Quantization (~2.85 bpw routed MoE) enhanced with **Cayley `SpinQuant` orthogonal rotations**, **KL-Bregman `KBVQ-MoE` Hessian bit allocation**, and **`HEPH` cross-tile residual refinement**.
- **Lossless Multi-Token Speculative Decoding (`SuffixDecoding` + 2-Branch `Tree-DSpark`)**
  - **3-Layer Confidence-Adaptive MTP (`DSpark`)** fused with a lock-free 65,536-token cross-request **`SuffixCorpusCache`** (orders `3..64`) and **2-branch tree attention verification** (`csa2_tree.cu`), strictly bounded within `M <= 8` so verification shares the exact same FP32 FMA reduction tree and segmented CUDA Graphs as `M = 1` (**100% bit-exact at `T = 0`**).
- **Blackwell GB10 (`sm_121a`) Hardware Kernels & Async NVLink-C2C RoCE v2 RDMA**
  - Native `mma.sync.aligned.block_scale` MXFP8/MXFP4 Tensor Core prefill & decode kernels, **Expert-Locality 2-Pass LPT MoE scheduler** with single-quantize activation reuse, hardware `cvt.rn.satfinite.e2m1x2` CSA2 KV compression, PDL (`cudaTriggerProgrammaticLaunchCompletion`), and **0 bytes register spill** across all 453 `sm_121a` kernels.
  - **Dual-Rail 400GbE ConnectX-7 RoCE v2 RDMA** with **Async NVLink-C2C GPU-Doorbell Proxy** (`rdma_c2c_proxy.cpp`): GPU `st.global.release.sys` triggers multi-rail `IBV_WR_RDMA_WRITE_WITH_IMM` transfers asynchronously without blocking the CUDA stream.
- **Exact `DeepSeek-V4.1-Flash-1214` Mathematical Parity (`cos = 0.99946`, `57/57` top-1)**
  - No global `--use_fast_math` / FTZ; exact RMSNorm (`eps=1e-20`), FP64-precomputed YaRN RoPE & Inverse RoPE, Single-Pass mHC (20-iter Sinkhorn), CSA2 Sparse Attention + `attn_sink` joint online softmax, `sqrt(softplus(x))` router (with VL `bias_vl`), clamped SwiGLU (`limit=10.0`), and NVMe `O_DIRECT` + Clock-LRU `189 GiB` Engram conditional memory.
- **Production Zero-Dependency OpenAI Server (Tools + JSON Schema + 32-Layer Vision + RadixCache)**
  - Pure C++20 HTTP/1.1 + token-by-token SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/ready`, `/metrics`), hardened against request smuggling, special-token injection, and mid-stream client disconnects.
  - **OpenAI Tools (`<｜DSML｜>`)**: Streaming 1-byte-safe `ToolStreamParser`, `tool_choice` (`auto`/`none`/`required`/named), and automatic `tool_result` ordering.
  - **JSON Schema Constrained Decoding**: Incremental pushdown-automaton token-masking for `json_object` and `json_schema` (`$ref`, `anyOf`/`oneOf`, `enum`/`const`, thinking `</think>` handoff).
  - **32-Layer Vision Encoder (`vision.spkw`)**: Native CUDA port of DeepSeek-V4.1 `ViT` + `3×3 Aligner` (`cosine_sim = 0.99925` vs PyTorch reference) with built-in PNG/JPEG/BMP/PPM decoding.
  - **Zero-Overhead Abliteration Overlay (`.spko`)**: Concept-cone norm-preserving orthogonalization with hard `KL <= 0.02` guard, fused in-place into the single GPU weight slab at startup (`munmap` + `POSIX_FADV_DONTNEED` immediately after fusion).

---

## Repository Layout

```text
spark-lang/
├── engine/                  # 7-layer DAG C++20 + CUDA 13 (sm_121a) inference runtime
│   ├── include/spark/       # Public headers (model, kernels, vision, comm, server, suffix_cache, ...)
│   ├── src/
│   │   ├── comm/            # Dual-Rail CX7 RoCE v2 RDMA, Async C2C Doorbell proxy & TCP fallback
│   │   ├── engram/          # NVMe O_DIRECT + Clock-LRU 189 GiB Engram table engine
│   │   ├── kernels/         # Zero-spill sm_121a CUDA/PTX kernels (mHC, CSA2, Tree-CSA2, LPT MoE, Vision)
│   │   ├── model/           # Transformer runtime (layers, tree_spec, suffix_cache, dspark, batch, radix)
│   │   ├── quantizer/       # GPU Viterbi EXL3 quantizer shared library (libspark_quant.so)
│   │   └── server/          # HTTP/1.1 codec, OpenAI SSE server, BPE tokenizer, DSML tools, JSON Schema PDA
│   └── tests/               # Pure-CPU ASan/UBSan + GPU numerical parity, storage, HTTP/SSE, Vision & rooflines
├── tools/
│   ├── common/              # Shared .spkw / .spko / .spke binary ABI & I/O
│   ├── quantizer/           # EXL3/QTIP + SpinQuant/KBVQ/HEPH quantizer, TP=3 packer, vision packer, spark-repack
│   ├── abliterate/          # Concept-cone norm-preserving abliteration & .spko overlay builder
│   └── tests/               # Python unit, Cayley SpinQuant/KBVQ/HEPH & official 1214 parity tests
├── web/
│   ├── playground.html      # Zero-build OpenAI Chat / Tools / Vision / Thinking Playground UI
│   └── guide/               # Interactive 15-chapter architecture & source code guide
├── scripts/                 # 11-gate arch_gate.py, L3 code_style_gate.py, GB10 ratchet & 2x/3x cluster launchers
├── benchmarks/baselines/    # Monotonic code-debt & sm_121a cold-DRAM roofline ratchet baselines
├── docs/                    # System overview, ADRs, L2 domain contracts, API conventions & Operations Runbook
└── openspec/                # Baseline specifications & archived design records
```

---

## Quick Start

### 1. Build & Test on DGX Spark (`sm_121a`)

```bash
# Native Release build & CTest verification on DGX Spark (CUDA 13, sm_121a):
cmake -S engine -B engine/build -G Ninja \
  -DCMAKE_CUDA_ARCHITECTURES=121a-real \
  -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j
ctest --test-dir engine/build --output-on-failure

# Pure-CPU Layer-1 ASan + UBSan suite (runs on any Linux host without GPU/CUDA):
cmake -S engine -B engine/build-cpu \
  -DSPARK_PURE_CPU_ONLY=ON \
  -DSPARK_ENABLE_ASAN=ON \
  -DCMAKE_BUILD_TYPE=Debug
cmake --build engine/build-cpu -j
ctest --test-dir engine/build-cpu --output-on-failure
```

### 2. Python Quantizer, Vision Packer & Abliteration Toolkit

```bash
python3 -m pip install -e ".[dev]"
pytest tools/tests -v

# Pack official lossless MXFP4+MXFP8 TP=3 shards (.spkw) or standalone 32-layer Vision sidecar:
python3 -m tools.quantizer.cli pack-vision \
  --hf-dir /path/to/DeepSeek-V4.1-Flash-1214 \
  --out /path/to/vision.spkw
```

### 3. Launch 3× or 2× DGX Spark Production OpenAI Cluster

```bash
# Recommended SOTA runtime flags for 3x DGX Spark lossless TP=3 cluster:
export SPARK_SUFFIX_DECODING=1
export SPARK_TREE_DSPARK=1
export SPARK_RDMA_ASYNC_DOORBELL=1
export SPARK_RADIX_CACHE_MB=2048
export SPARK_ENGRAM_CACHE_MB=512

RANK0_WEIGHTS=/path/to/rank0-tp3-ws3.spkw \
RANK1_WEIGHTS=/path/to/rank1-tp3-ws3.spkw \
RANK2_WEIGHTS=/path/to/rank2-tp3-ws3.spkw \
TOKENIZER=/path/to/tokenizer.json \
bash scripts/serve_3x_spark.sh \
  --rank1-host <node1-rdma-host> \
  --rank2-host <node2-rdma-host> \
  --peers <ip0>:29500,<ip1>:29500,<ip2>:29500 \
  --engram /path/to/engram_L1.spke,/path/to/engram_L14.spke \
  --vision-spkw /path/to/vision.spkw \
  --overlay /path/to/ablit_1214.spko \
  --host 0.0.0.0 --port 8888
```

### 4. Architecture & L3 Code Quality Hard Gates

```bash
python3 scripts/arch_gate.py        # 11/11 DAG, ABI, zero-CUDA isolation & sanitization gates
python3 scripts/code_style_gate.py  # L3 API safety & monotonic file/function debt ratchet
```

---

## Documentation

- [System Overview](docs/architecture/system-overview.md), [SOTA Roadmap](docs/architecture/sota-research-roadmap.md) & [ADRs](docs/adr/README.md)
- [Engineering Hard Constraints](docs/engineering/constraints.md), [L3 Coding Standards](docs/engineering/coding-standards.md) & [Testing Standards](docs/engineering/testing.md)
- [OpenAI API Conventions](docs/api/conventions.md)
- [Operations Runbook & `SPARK_*` Configuration Reference](docs/runbooks/README.md)
- Interactive 15-Chapter Architecture & Source Guide: open `web/guide/index.html` or `web/playground.html`

## License

MIT License — see [LICENSE](LICENSE).
