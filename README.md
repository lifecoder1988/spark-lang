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
| **3× DGX Spark (`TP=3`)** | **Native Lossless MXFP4 + MXFP8** (`286.13 GiB` total, `~96.8 GiB`/node) | Cross-request JSON / agent edit (`Suffix` + `Tree-DSpark` + `RadixCache`) | `231.2 ms` | **`98.58 tok/s`** | **`80.76 tok/s`** | **90.3%** of practical DRAM + RoCE v2 physical ceiling (`2.31×` non-spec `M=1` limit) |
| **3× DGX Spark (`TP=3`)** | **Native Lossless MXFP4 + MXFP8** (`286.13 GiB` total) | C++20 algorithmic code generation (`220` tokens SSE) | `266.8 ms` | **`86.91 tok/s`** | **`78.95 tok/s`** | **91.3%** of practical physical ceiling (`100%` bit-exact greedy verify) |
| **3× DGX Spark (`TP=3`)** | **Native Lossless MXFP4 + MXFP8** (`286.13 GiB` total) | Multi-turn 19K coding agent (`Paged RadixCache` + `Split-K TC CSA2` + `SPARK_OPTIMAL_STOP=1`) | `67 – 197 ms` (**`99.87%–99.99%`** cache hit) | **`61.9 – 74.0 tok/s`** (`T=0.0` / `T=0.6`) | **`59.0 – 64.1 tok/s`** | **93–96%** of GB10 `273 GB/s` LPDDR5X physical wall (`22.6×` faster warm TTFT) |
| **3× DGX Spark (`TP=3`)** | **Native Lossless MXFP4 + MXFP8** (`286.13 GiB` total) | Cold Long-Context Prefill (`10.7K – 31.1K` tokens, `cached=0`, Causal Light-Cone Pyramid + `BM=128 ldmatrix` + C2C RDMA Ring) | `3.05 s` (`10.7K`) / `4.35 s` (`16.0K`) / `8.63 s` (`31.1K`) | — | **`3,501 – 3,681 tok/s`** (**`98,338 tok/s`** warm `RadixCache`) | **`1.90 – 1.99×`** faster cold prefill with **100% lossless** `MXFP8 × MXFP4` math (`>= 12.1 GiB`/node free RAM) |
| **3× DGX Spark (`TP=3`)** | **Native MXFP4 + `SPARK_FP4_TC_PREFILL=1`** (`446.83 TFLOPS` `mxf4.m16n8k64`) | Cold Long-Context Prefill (`10.7K – 31.1K` tokens, `cached=0`, native `FP4 × FP4` Tensor Core turbo) | `2.91 s` (`10.7K`) / `3.97 s` (`15.5K`) / `8.27 s` (`31.1K`) | — | **`3,673 – 3,911 tok/s`** | **`1.99 – 2.12×`** faster cold prefill via `BM=128` 512-thread `ldmatrix` + L2 `y_strip` + `mxf4.block_scale` |
| **2× DGX Spark (`TP/EP=2`)** | **EXL3/QTIP Trellis EAQ ~2.85 bpw** (`~195 GiB` total, `~98 GiB`/node) | Code & structured generation (lossless dense/MTP + NVMe `O_DIRECT` Engram) | `< 450 ms` | **`56.5 – 69.1 tok/s`** | **`51.4 – 63.0 tok/s`** | Fits 543.58B + Vision + Engram comfortably on **2** desktop DGX Spark boxes |

---

## Key Capabilities

- **Dual Native DGX Spark Topologies (`<= 104 GiB` weights / `<= 112 GiB` peak RSS per node)**
  - **3× DGX Spark (`world_size=3`)**: Official zero-loss MXFP4 routed MoE + MXFP8 dense/attention/shared/MTP (`286.13 GiB` total), supporting both `TP=3` (group-aligned `24/24/16` heads) and `EP=3`.
  - **2× DGX Spark (`world_size=2`)**: Streaming layer-wise EXL3/QTIP Trellis Entropy-Aware Quantization (~2.85 bpw routed MoE) enhanced with **Cayley `SpinQuant` orthogonal rotations**, **KL-Bregman `KBVQ-MoE` Hessian bit allocation**, and **`HEPH` cross-tile residual refinement**.
- **Lossless Multi-Token Speculative Decoding (`SuffixDecoding` + 2-Branch `Tree-DSpark`, `T >= 0`)**
  - **3-Layer Confidence-Adaptive MTP (`DSpark`)** with concave MoE marginal optimal stopping (`SPARK_OPTIMAL_STOP=1`), fused with a lock-free 65,536-token cross-request **`SuffixCorpusCache`** (orders `3..64`) and **2-branch tree attention verification** (`csa2_tree.cu`) for both greedy (`T = 0`) and stochastic (`T > 0`) decoding, strictly preserving exact target distribution (**100% bit-exact parity vs `M = 1` for identical RNG seed**).
- **1M Default Context, Paged RadixCache & Multi-Turn Coding Prefix Reuse**
  - **1M (`1,048,576`) default context** with dynamically growing compressed KV slabs (`SPARK_MAX_SEQ_LEN`) and bitpacked CSA2 candidate masks.
  - **Block-Paged `CompKVBlock` RadixPrefixCache** with dual `pre_gen_aligned` + `prompt_aligned` snapshot chaining, odd-length final-turn aligned MTP seeding, and `<think>\n` BPE boundary isolation — sustaining **`99.87%–99.99%`** prefix cache hit rates across reasoning-stripped multi-turn coding agents and exact retries.
- **Blackwell GB10 (`sm_121a`) Hardware Kernels, Causal Light-Cone Pyramid Prefill & Async NVLink-C2C RoCE v2 RDMA**
  - **Lossless Causal Light-Cone Pyramid Prefill & Split-K BF16 TC CSA2**: Exploits DeepSeek-V4.1's CED + CSA2 architecture (`kv_source_layer_ids = {2, 8, 14, 20}`, decoder `sliding_window = 128`) to compute only the exact causal light-cone `sub_seqlen(l) = min(S, tail_keep + (L - 1 - l) * (W - 1))` on Layers `21..39`, combined with `16K` single-chunk / balanced 128-aligned multi-chunk prefill, **`MXFP4` (`e2m1 × e2m1`) CSA2 Indexer (`csa2_indexer_mxf4.cu`)**, Q-in-register `BH=16/24/32` prefill & **Split-K BF16 Tensor Core decode/verify CSA2 (`~4×` faster at `M=6`)**, warp-aggregated `__match_any_sync` Radix Top-K, and post-TTFT asynchronous Radix snapshot commit across both single-request and continuous `generate_batch` serving (`98,338 tok/s` warm `10.9K` hit).
  - Native `mma.sync.aligned.block_scale` `MXFP8 × MXFP4` (`223.4 TFLOPS`/node), **2D TMA (`tc_gemm_tma.cu`)**, and opt-in `446.83 TFLOPS`/node **`mxf4.m16n8k64` (`FP4 × FP4`, `SPARK_FP4_TC_PREFILL=1`)** Tensor Core prefill & decode kernels, including **`128×128×64` `ldmatrix` dense MXFP8 TC GEMMs**, **512-thread `BM=128` Large-M MoE prefill (`moe_prefill_large_m.cu`)** with L2-resident `y_strip` and fractional `L2::evict_first` streaming policies, **Expert-Locality 2-Pass LPT MoE scheduler** with single-quantize activation reuse, **`io_uring` async NVMe `O_DIRECT` Engram (`engram_uring.cpp`)** + 48-thread parallel `MXFP8 -> BF16` dequantization, PDL (`cudaTriggerProgrammaticLaunchCompletion`), and **0 bytes register spill** across all **`562`** `sm_121a` kernels.
  - **Dual-Rail 400GbE ConnectX-7 RoCE v2 RDMA** with **Zero-Lock NVLink-C2C Multi-CTA Pipelined Ring Proxy** (`rdma_c2c_proxy.cpp`) & **K=3 Direct Reduce-Scatter + AllGather (`rdma_k3_rsag.cpp`)**: supports full-span multi-layer CUDA **SuperGraphs** with C2C RDMA capture, dispatching `<= 256 KiB` Decode collectives through a 16-slot ultra-low-latency C2C ring and `> 256 KiB` multi-megabyte Prefill collectives through a disjoint 4-slot × `4 MiB` lookahead-1 software-pipelined multi-CTA NVLink-C2C ring (`0` background CUDA API calls, `0` `CUcontext` driver lock contention).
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
export SPARK_OPTIMAL_STOP=1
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
