# Design: DeepSeek-V4.1-Flash-1214 2×/3× DGX Spark 统一架构

## 1. 二进制容器契约

### `.spkw` v1（单 Rank 权重文件，4096B 对齐）
- Header (64 bytes): magic `"SPKW0001"`, `version=1`, `world_size`, `rank`, `parallel_mode` (`0=TP_EP_2X`, `1=EP_3X`), `n_tensors`, `config_json_offset`, `config_json_len`, `table_offset`, `data_offset`.
- Tensor Entry (128 bytes each): `name[80]`, `dtype` (`BF16`, `FP32`, `MXFP8_UE8M0`, `MXFP4_UE8M0`, `EXL3_TRELLIS_RHT`, `UINT8`, `INT32`), `ndims`, `shape[4]`, `bpw_x100` (e.g. 275 = 2.75 bpw), `data_offset`, `data_bytes`, `scale_offset`, `scale_bytes`, `aux_offset`, `aux_bytes` (for EXL3 RHT signs `su`/`sv` & per-tile scales).
- All payload regions are 4096-byte aligned for direct `mmap` + `cudaHostRegister` zero-copy on GB10.

### `.spko` v1（可插拔去审查 Overlay 文件）
- Header (64 bytes): magic `"SPKO0001"`, `version=1`, `n_tensors`, `meta_json_offset`, `meta_json_len`, `table_offset`, `data_offset`.
- Stores full-width modified `layers.{L}.attn.wo_b` (MXFP8 + UE8M0 scales) so that on `world_size=2` (RowParallel along dim=1) each rank slices its own column half, and on `world_size=3` (replicated Attention) each rank loads full `wo_b`.

### `.spke` v1（NVMe Engram 紧凑表）
- Per-row interleaved layout: `[256 bytes FP8 e4m3fn | 8 bytes UE8M0 scales]` = `264 bytes/row` (aligned to 264B or 272B) so one single `pread()` fetches both weight and scale for a hash index!

## 2. EXL3 / QTIP 8-state Trellis + RHT 编码（2× Spark）
- Weight matrix $W \in \mathbb{R}^{N \times K}$ (padded to multiples of 16):
  1. Left/right random sign flips $s_u \in \{\pm 1\}^N, s_v \in \{\pm 1\}^K$ + 16-point / 256-point orthonormal Walsh-Hadamard transform: $\tilde{W} = H_N \mathrm{diag}(s_u) W \mathrm{diag}(s_v) H_K^T$.
  2. Partition into $16 \times 16$ tiles (256 weights per tile). Each tile has a bit budget $b \in \{2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0\}$ → exact `int(256 * b / 8)` bytes packed bitstream + 1 FP16 tile scale $\sigma$.
  3. 8-state Trellis ($S=8$, state bits $L=16$ hash / LUT into Gaussian-optimal centroid codebook, Viterbi dynamic programming with LDLQ Hessian error propagation).
  4. CUDA `sm_121a` decode kernel: warp-cooperative RHT on input vector $x$ (shared mem), warp-level streaming trellis decode + FMA directly in registers without materializing full tile to global memory, output inverse RHT!

## 3. C++20/CUDA13 引擎模块布局
- `engine/include/spark/`:
  - `config.hpp` — 1214 ModelConfig & TopologySpec (`N=1,2,3`)
  - `spkw_format.hpp` — `.spkw`, `.spko`, `.spke` binary format definitions & zero-copy `mmap` loader
  - `tensor.hpp` — Unified/Device Tensor view & GB10 zero-copy memory pool
  - `comm.hpp` — `Communicator` interface (`libibverbs` RoCE v2 + TCP fallback)
  - `kernels.cuh` — All `sm_121a` CUDA kernel declarations
  - `engram.hpp` — Prime bucket layout, compressed vocab map, XOR rolling hash, NVMe pread + LRU cache
  - `model.hpp` — DeepSeek-V4.1-Flash-1214 Transformer + CSA2 KV Cache + DSpark speculative runner
  - `server.hpp` — OpenAI-compatible HTTP/SSE server & BPE tokenizer
