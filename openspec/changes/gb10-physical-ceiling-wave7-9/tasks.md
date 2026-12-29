# gb10-physical-ceiling-wave7-9 — Tasks

## 1. Implementation

### Wave 7 — P0 Fixes & Quick Roofline Wins
- [x] 1.1 修复 `csa2_indexer`、`mhc`、`moe` 与 `model` 热路径边界、冗余拷贝与多余同步
- [x] 1.2 在 GB10 `sm_121a` 实机通过 Pure-CPU ASan、0-spill PTX 门禁与 7/7 CUDA 单测

### Wave 8 — RDMA Trinity, MXFP4 Indexer, Decode Roofline & Whole-Model Graph / SpecDecode
- [x] 1.3 落地 RDMA 三合一通信栈（小消息 `IBV_SEND_INLINE`、3-Rank `rdma_k3_rsag.cpp` RS+AG、双轨流水线与可捕获 NVLink-C2C 设备核 `elem_c2c_graph.cu`）
- [x] 1.4 落地原生 GB10 `sm_121a` `mxf4.m16n8k64` CSA2 Sparse Indexer（`csa2_indexer_mxf4.cu`）
- [x] 1.5 落地 Decode 屋顶线融合核（`norm_rope_fused.cu`、`quant_gemv.cu`、`grouped_wo_a.cu`、`mhc_fused_kernels.cu`、`moe_mxfp4.cu`、`moe_decode_exl3*.cu`）
- [x] 1.6 落地跨多层 Super-Graph、DSpark 整步 CUDA Graph、`SuffixDecoding` Trigram 哈希与树状 SpecDecode 重构（`model_decode_graph.cpp`、`model_dspark*.cpp`、`model_tree_spec.cpp`、`suffix_cache.cpp`）

### Wave 9 — 2D TMA, `io_uring` Engram, Paged Radix & Iteration-Level Continuous Batching
- [x] 1.7 落地 `sm_121a` 2D TMA `CU_TENSOR_MAP_SWIZZLE_64B` 3-stage `128×128×64`（2 CTAs/SM, `107 regs`, `0 spill`）与窄 N 确定性 `64×64×64` Split-K（`tc_gemm_tma.cu`）
- [x] 1.8 落地 `mxfp8_hw_tc_fused_w13_swiglu_64x64x64_kernel<MXFP8_OUT>` 直出 MXFP8、`moe_flush_and_zero_y_strip_kernel` BF16 写回融合、以及 `moe_prefill_exl3_tc.cu` 零 bank conflict + PDL
- [x] 1.9 落地纯 CPU 零 CUDA 污染原生 Linux `io_uring` Engram（`engram_uring.hpp/.cpp`）、2 次幂平坦开放寻址 Clock 缓存、128-bit Barrett 分片哈希、Prefill 零解量化 `lookup_raw_mxfp8` 与双缓冲锁页 `AsyncPinnedStager` `.spkw` 异步加载
- [x] 1.10 落地 64-row 不可变块分页引用计数 `CompKVBlock` Radix Cache、真迭代级连续批处理（`poll_admit` + `on_slot_done` + `kSparkAdmitMagic` 集群锁步广播）与 Sarathi 512-token 分块 Prefill/Decode 交错

## 2. Validation

- [x] 2.1 新增 Wave 9 CUDA 单测（`test_wave9_tma_splitk_shared`）与纯 CPU 单测（`test_wave9_radix_blocks_and_engram_sharded`）
- [x] 2.2 纯 CPU `SPARK_PURE_CPU_ONLY=ON` + `ASan/UBSan` `test_pure_cpu_base` 1/1 PASS（`0.49s`）
- [x] 2.3 GB10 `sm_121a` (`121a-real`) 全量 CUDA 13 零警告编译，Gate 3 Silicon Ratchet **559/559 核 `0 bytes spill`** PASS
- [x] 2.4 GB10 `sm_121a` 实机 `ctest` **7/7 PASS**（`26.89s`）与 Python 工具单测 `pytest tools/tests` PASS
- [x] 2.5 11 道架构硬门禁（`scripts/arch_gate.py`）、L3 代码卫生棘轮（`scripts/code_style_gate.py`）与 `wing sync && wing check --strict` 全部 PASS
