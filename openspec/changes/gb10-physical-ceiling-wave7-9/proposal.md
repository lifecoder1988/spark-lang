# gb10-physical-ceiling-wave7-9

## Why

在 Wave 6（S17）之后，`spark-lang` 在 3× DGX Spark（GB10 `sm_121a`）上已达成 100% 无损 3,501–3,681 tok/s 冷启动 Prefill 与 86.9–98.6 tok/s Decode，但逐层物理屋顶线审查显示距离 GB10 `sm_121a` 硅片、Dual ConnectX-7 RoCE v2 与 NVMe 物理上限仍有显著剩余空间：

1. **正确性与 P0 瓶颈残留（Wave 7）**：`csa2_indexer` 存在稀疏块边界/零分竞争隐患、单流/多流同步冗余、`tc_gemm` 与 `mhc` 仍有内存写回与指令密度浪费、`spkw_format` 与 `radix_cache` 存在启动/恢复热路径额外拷贝。
2. **通信、稀疏索引、图捕获与投机解码上限（Wave 8）**：
   - 3 机 RoCE v2 仅使用单一 Ring/AllReduce 路径，缺乏小包 Inline RDMA、双轨 400GbE 流水线与 3-Rank Reduce-Scatter + AllGather（RS+AG）三合一路由；且 NVLink-C2C 门铃路径无法被 CUDA Graph 原生捕获。
   - `csa2_indexer` 仍运行 BF16 TC，未释放 GB10 原生 `mxf4.m16n8k64`（`446.83 TFLOPS`）算力。
   - Decode 分段图仍受单层分段切分限制，缺乏跨多层 Super-Graph 与 DSpark 整步 CUDA Graph；`SuffixDecoding` 的 4 路组相联索引受冲突与线扫限制，树状投机解码仍存在额外显存拷贝。
3. **硅片 2D TMA、内核态 `io_uring`、块分页 Radix 与真连续批处理（Wave 9）**：
   - `128×128×64` MXFP8 TC 采用 `STR=80` 占据 61.4 KiB SMEM（1 CTA/SM），未启用硬件 2D TMA `cp.async.bulk.tensor` + 64B Swizzle 实现 2 CTAs/SM；窄 N（`N <= 1536`）场景 SM 利用率不足；`shared_experts.w13 → w2` 存在 BF16 往返；大批次 MoE 仍多一次 `y_acc_f32 → moe_out` 读写；EXL3 TC 存在 SMEM bank conflict。
   - Engram `O_DIRECT` 每次提交仍依赖大量用户态线程池 `pread` 系统调用，哈希表采用 `std::unordered_map` 节点分配，且 3 机集群重复计算全部哈希列并在 CPU 解量化为 BF16。
   - Radix Prefix KV Cache 快照按整段深拷贝而非 64-row 不可变块引用计数共享；`generate_batch` 尚未实现迭代级动态接纳（Iteration-Level Continuous Batching）与 Sarathi 长 prompt 分块 Prefill/Decode 交错。

## What Changes

### Wave 7 — P0 修复与立竿见影的屋顶线收割
- 修复 `csa2_indexer`、`mhc`、`moe` 与 `model` 关键热路径边界与冗余同步/拷贝，夯实数值对齐与零溢出基线。

### Wave 8 — 8A（RDMA 三合一 + 原生 MXFP4 Indexer + Decode 屋顶线核）& 8B（可捕获 C2C RDMA + 多层 Super-Graph + DSpark 整步图 + 后缀 Trigram 哈希 + SpecDecode 重构）
- **RDMA 三合一通信栈**（`rdma_k3_rsag.cpp`, `rdma_c2c_internal.hpp`, `rdma_c2c_proxy.cpp`, `rdma_collectives.cpp`, `rdma_async_overlap.cpp`, `rdma_comm.cpp`, `rdma_control.cpp`）：小消息 `IBV_SEND_INLINE` 极低延迟直写、3-Rank 环状 RS+AG（总通信量较 AllGather/朴素 Reduce 减半）、可被 CUDA Graph 捕获的 NVLink-C2C 设备端单核门铃原语（`elem_c2c_graph.cu`）。
- **原生 MXFP4 CSA2 Indexer**（`csa2_indexer_mxf4.cu`, `csa2_indexer.cu`）：利用 GB10 `sm_121a` `mxf4.m16n8k64` 硬件指令加速超长上下文稀疏索引打分。
- **Decode 屋顶线融合核**（`norm_rope_fused.cu`, `quant_gemv.cu`, `grouped_wo_a.cu`, `mhc_fused_kernels.cu`, `moe_mxfp4.cu`, `moe_decode_exl3.cu`, `moe_decode_exl3_multi.cu`）：合并 RoPE/Norm/残差与 Decode GEMV 访存，贴近 GB10 `252.5 GB/s` 冷 DRAM 屋顶线。
- **跨层 Super-Graph 与 DSpark 整步图**（`model_decode_graph.cpp`, `model_dspark.cpp`, `model_dspark_batch.cpp`, `model_generate.cpp`, `model_tree_spec.cpp`, `suffix_cache.cpp`）：以可捕获 C2C RDMA 贯通多层 Super-Graph 与 DSpark 整步执行，重构 `SuffixDecoding` trigram 哈希与树状投机验证路径。

### Wave 9 — 9A（2D TMA + Split-K + 融合 Shared W13→MXFP8 + MoE Strip BF16 融合 + EXL3 零 Bank Conflict）& 9B（原生 `io_uring` Engram + 平坦 Clock 缓存 + 128-bit Barrett 分片哈希 + 零解量化 Raw 264B MXFP8 + 双缓冲锁页 `.spkw` 异步加载）& 9C（64-row 块分页引用计数 Radix Cache + 迭代级连续批处理与 Sarathi 分块交错）
- **9A Blackwell `sm_121a` 2D TMA 与算子融合**（`tc_gemm_tma.cu`, `tc_gemm.cu`, `tc_shared_w13.cu`, `moe_prefill_large_m.cu`, `moe_prefill_tc.cu`, `moe_prefill_mxf4_tc.cu`, `moe_prefill_exl3_tc.cu`, `model_moe.cpp`, `model_init.cpp`）：
  - 动态加载 `cuTensorMapEncodeTiled`（128 项描述符缓存），实现 `CU_TENSOR_MAP_SWIZZLE_64B` + `mbarrier` 3-stage `128×128×64` TMA MXFP8 TC（`50,048 B` SMEM → **2 CTAs/SM**）。
  - 窄 N（`N <= 1536, K >= 2048`）确定性 `64×64×64` Split-K（`SPLIT_K=4/8`）打满全部 48 SM。
  - 参数化 `mxfp8_hw_tc_fused_w13_swiglu_64x64x64_kernel<MXFP8_OUT>` 直出 MXFP8 送入 `shared_experts.w2`，消除 BF16 往返；`moe_flush_and_zero_y_strip_kernel` 融合 `y_strip + shared_out → moe_out BF16`；修复 `moe_prefill_exl3_tc.cu` `s_blk[32][33]` 与 `s_a` XOR swizzle 消除 bank conflict 并启用 PDL。
- **9B 纯 CPU 零 CUDA 污染 `io_uring` Engram 与异步权重加载**（`engram_uring.hpp/.cpp`, `engram.hpp/.cpp`, `spkw_internal.hpp`, `spkw_format.cpp`, `model_forward.cpp`, `model_layers.cpp`, `model_batch_forward.cpp`）：
  - 原生 Linux `<linux/io_uring.h>` 批量提交最多 128 个 `O_DIRECT` 读（单次 `io_uring_enter` + `IORING_OP_READ_FIXED` 注册缓冲，内核受限或非对齐尾页安全降级至 `pread` 池）。
  - 替换 `std::unordered_map` 为 2 次幂平坦开放寻址 Clock 哈希表（Knuth Algorithm R 后向移位删除）；引入 128-bit Barrett 快速取模与 `compute_hashes_sharded`（3 机跳过 2/3 无关列）；Prefill（`seqlen > 64`）直通 `lookup_raw_mxfp8` 零 CPU 解量化送 `launch_linear_mxfp8_prequant`。
  - `.spkw` 启动加载新增双缓冲 `2×16 MiB` 锁页 `AsyncPinnedStager` 重叠 NVMe `pread` 与 `cudaMemcpyAsync`，多线程并行完成 `head.weight` 在线 MXFP8 量化。
- **9C 块分页引用计数 Radix Cache 与真迭代级连续批处理**（`radix_cache.hpp/.cpp`, `model_decode_graph.cpp`, `model_batch_forward.cpp`, `model_batch.cpp`, `cluster_control.hpp/.cpp`, `http_server.cpp`, `http_server_internal.hpp`）：
  - `LayerKVSnapshot::comp_blocks` 按 64-row 不可变 `CompKVBlock` 分页引用计数（`block_refs_` 精确统计唯一物理字节），`capture_kv_snapshot` 对未变前缀零 GPU D2H 拷贝直接别名共享。
  - `generate_batch` 新增 `on_slot_done`（EOS 立即回调完成流式响应）与 `poll_admit`（每 Decode 步动态接纳新请求）+ `batch_run_lm_head` 紧凑 `logit_rows` 聚集 + 长 prompt（`> 512` 未命中 token）Sarathi 512-token 分块 Prefill/Decode 交错 + 多机 `kSparkAdmitMagic` 锁步连续接纳协议。

## Impact

- Affected domains: `cuda-kernels`, `cluster-rdma`, `storage-engram`, `inference-engine`, `openai-server`
- Affected specs: `openspec/specs/` (core runtime, CUDA kernel contracts, RDMA collective protocol, Engram NVMe cache, Radix prefix cache, OpenAI batching server)
- Affected code:
  - `engine/CMakeLists.txt`
  - `engine/include/spark/{cluster_control,comm,engram,model,radix_cache,runtime_config,server}.hpp`, `engine/include/spark/{kernels,kernels_elem}.cuh`
  - `engine/src/kernels/` (`tc_gemm_tma.cu`, `csa2_indexer_mxf4.cu`, `elem_c2c_graph.cu`, `norm_rope_fused.cu` 新增，及 20+ 核心算子文件升级)
  - `engine/src/comm/` (`rdma_k3_rsag.cpp`, `rdma_c2c_internal.hpp` 新增，及全部 RDMA 通信层升级)
  - `engine/src/engram/` (`engram_uring.hpp`, `engram_uring.cpp` 新增，`engram.cpp` 升级)
  - `engine/src/model/` (`model_decode_graph.cpp` 新增，及 `radix_cache`, `suffix_cache`, `model_*` 升级)
  - `engine/src/server/` (`cluster_control.cpp`, `http_server.cpp`, `http_server_internal.hpp`)
  - `engine/src/spkw_{format,overlay}.cpp`, `engine/src/spkw_internal.hpp`
  - `engine/tests/{test_kernels.cu,test_pure_cpu_base.cpp}`
