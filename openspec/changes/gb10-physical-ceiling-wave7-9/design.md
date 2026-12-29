# gb10-physical-ceiling-wave7-9 — Design

## Context

`spark-lang` 面向 NVIDIA DGX Spark GB10（`sm_121a`：48 SMs、99 KiB SMEM/SM、24 MiB L2、121.7 GiB 统一 LPDDR5X @ `252.5 GB/s` 裸冷 DRAM、Dual ConnectX-7 200GbE RoCE v2、PCIe NVMe SSD）运行 `DeepSeek-V4.1-Flash-1214`（543.58B MoE），同时原生支持 `world_size=2`（EXL3 ~2.85 bpw）与 `world_size=3`（官方原版无损 MXFP4 + MXFP8）。

Wave 7 → Wave 8 → Wave 9 在严格不增加任何新 `SPARK_*` 隐藏开关、不牺牲数学无损对齐（禁止 `--use_fast_math` / FTZ）、保持全核 `0 bytes` PTX 栈溢出且不触碰生产集群服务的前提下，系统性逼近算力、显存带宽、RDMA 通信、NVMe I/O 与调度层五大物理上限。

## Goals / Non-Goals

- **Goals**:
  1. 全面落地 Wave 7（P0 正确性与冗余消除）、Wave 8（RDMA 三合一、原生 MXFP4 Indexer、Decode 屋顶线核、可捕获 C2C RDMA 多层 Super-Graph、DSpark 整步图、Suffix Trigram 哈希与 SpecDecode 重构）及 Wave 9（`sm_121a` 2D TMA 2-CTA/SM MXFP8 TC、窄 N Split-K、融合 Shared W13→MXFP8、MoE Strip BF16 融合、EXL3 零 bank conflict、原生 Linux `io_uring` Engram + 平坦 Clock 缓存 + 128-bit Barrett 分片哈希 + Raw 264B MXFP8 零解量化、双缓冲锁页 `.spkw` 异步加载、64-row 不可变块引用计数 Radix Cache、真迭代级连续批处理与 Sarathi 分块 Prefill/Decode 交错）。
  2. 全仓通过 11 道架构硬门禁（`scripts/arch_gate.py`）、L3 微观卫生棘轮（`scripts/code_style_gate.py`）、`wing check --strict`、纯 CPU `ASan/UBSan` 单测，以及 GB10 `sm_121a` 实机 `0 bytes spill` 与全量 CUDA 单测。
- **Non-Goals**:
  1. 不引入有损近似或开启全局 `--use_fast_math` / `--ftz=true`。
  2. 不新增任何未归档的 `SPARK_*` 环境变量（保持 `RuntimeConfig` 与 `docs/runbooks/README.md` 零漂移）。
  3. 不擅自重启或覆盖目标集群线上运行中的推理服务。

## Decisions

### 1. Blackwell `sm_121a` 2D TMA `CU_TENSOR_MAP_SWIZZLE_64B` 与 2 CTAs/SM（`tc_gemm_tma.cu`）
- 64B 行跨距在 32-bank（128B 周期）SMEM 中每 2 行占据一个完整 bank 周期，因此物理 16B chunk 偏移采用精确公式 `col_phys = col_log ^ (((row >> 1) & 3) << 4)` 配合 `ldmatrix.m8n8.x4` / `x2`，零 SMEM bank conflict。
- 3-stage `mbarrier` 流水线 `128×128×64` 总 SMEM 仅 `50,048 B`（`48.88 KiB`），配合 `__launch_bounds__(256, 2)` 在 GB10（99 KiB SMEM/SM）实现 **2 CTAs/SM**（较旧 `STR=80` 61.4 KiB 的 1 CTA/SM 翻倍），并通过 `cudaGetDriverEntryPointByVersion(..., 12000)` 动态解析 `cuTensorMapEncodeTiled` 避免额外驱动静态链接依赖。
- 窄 N（`N <= 1536, K >= 2048, base_tiles < 48`）路由至确定性 `64×64×64` Split-K（`SPLIT_K=4/8`）+ 独立归约核，打满 48 SM 且保持确定性求和顺序；per-stream 临时缓冲统一由 `release_stream_scratch` 回收。

### 2. 可捕获 NVLink-C2C RDMA 与跨层 Super-Graph（`elem_c2c_graph.cu`, `rdma_c2c_proxy.cpp`, `model_decode_graph.cpp`）
- 将 C2C 门铃写入、原子计数与确定性归约完全下沉为独立可捕获设备核，消除后台代理线程与 CUDA Graph 捕获之间的 `CUcontext` 锁冲突与主机同步点。
- 通信层按消息规模与拓扑自动路由：超小消息走 `IBV_SEND_INLINE`；3 机大消息走 3-Rank RS+AG（`rdma_k3_rsag.cpp`）；中/小批量 Decode 走可捕获 C2C 门铃流水线，贯通多层 Super-Graph 与 DSpark 整步图。

### 3. 原生 Linux `io_uring` Engram 与纯 CPU 零 CUDA 边界（`engram_uring.hpp/.cpp`, `engram.cpp`）
- `engram_uring.cpp` 归属 `spark_base` 纯 CPU 层（零 `<cuda*>` 头文件），直接通过 `<linux/io_uring.h>` 与 `<sys/syscall.h>` 封装 `EngramIoUring`，单次 `io_uring_enter` 提交最多 128 个 `O_DIRECT` 读（优先 `IORING_OP_READ_FIXED` 注册缓冲，降级 `IORING_OP_READ`），遇内核受限或非 4096B 对齐尾页自动透明降级为现有 `pread` 线程池。
- 用平坦 2 次幂开放寻址 Clock 哈希表（Knuth Algorithm R 后向移位删除）替代 `std::unordered_map` 消除堆节点碎片；用 128-bit Barrett 乘法取模配合 `compute_hashes_sharded(col_start, local_cols)` 在 3 机集群跳过 2/3 无关哈希列；Prefill（`seqlen > 64`）经 `lookup_raw_mxfp8` 零 CPU 解量化直喂 `launch_linear_mxfp8_prequant`。

### 4. 64-Row 不可变块分页 Radix Cache 与 Sarathi 迭代级连续批处理（`radix_cache.cpp`, `model_batch.cpp`, `cluster_control.cpp`, `http_server.cpp`）
- `LayerKVSnapshot::comp_blocks` 将压缩 KV 切分为 64-row 不可变 `CompKVBlock`，`RadixPrefixCache` 通过 `block_refs_` 精确维护去重后的物理唯一字节预算；`capture_kv_snapshot(..., base_snap)` 对命中的已有前缀块直接引用计数共享，零 GPU D2H 拷贝。
- `generate_batch` 支持每步 `poll_admit` 动态接纳与 `on_slot_done` 即时完结；仅当新接纳请求存在 `> 512` 未命中 prompt token 且已有活跃解码槽位时启用 Sarathi 512-token 分块 Prefill/Decode 交错，保证短 prompt 零额外迭代开销且在所有合成对齐测试下 100% Bit-Exact；多机集群通过 `kSparkAdmitMagic` + `broadcast_batch_requests` 实现锁步一致接纳。

## Hard Constraints（硬限制核对）

| 硬限制 | 来源 | 核对结论 |
|---|---|---|
| 单机常驻权重 `<= 104 GiB`，峰值 RSS `<= 112 GiB` | `docs/engineering/constraints.md` | 满足。TMA/Split-K 复用 per-stream 可回收 scratch；`CompKVBlock` 跨前缀去重进一步降低 Radix 内存；`AsyncPinnedStager` 仅用 `2×16 MiB` 启动期临时锁页缓冲并在加载后立即释放。 |
| GB10 单副本零冗余权重 & Engram 严禁常驻 RAM | `docs/engineering/constraints.md` | 满足。`.spkw` 仍顺序读入单块 GPU Slab + `POSIX_FADV_DONTNEED`；Engram 通过 `io_uring` `O_DIRECT` + 有界平坦 Clock 缓存常驻 NVMe，尾页自动安全降级。 |
| 严禁 `--use_fast_math` / FTZ，数学对齐官方 1214 | `docs/engineering/constraints.md` Gate 5 | 满足。全仓零 fast-math/FTZ；所有新核保持确定性归约与数值对齐，并通过 GB10 硬件数值测试与 `test_e2e_parity`。 |
| C++ 7 层 DAG 零循环 & 纯 CPU 层零 CUDA 污染 | `docs/engineering/constraints.md` Gate 1, 2, 7, 10 | 满足。`engram_uring.cpp` 与 `radix_cache.cpp` 严格位于 `spark_base` 纯 CPU 层，通过 `SPARK_PURE_CPU_ONLY` + `ASan/UBSan`；所有私有头封装在 `engine/src/<submod>/`。 |
| 环境变量单一入口 & 与运维手册零漂移 | `docs/engineering/constraints.md` Gate 3, 9 | 满足。Wave 7–9 新增 `0` 个 `SPARK_*` 环境变量，`arch_gate.py` 11/11 全绿。 |
| 公开仓库脱敏红线 | `docs/engineering/constraints.md` Gate 8 | 满足。代码、脚本与文档中零私网 IP 与内部主机名。 |
| 全核 `0 bytes` PTX spill & L3 代码卫生棘轮 | `scripts/gb10_ratchet_gate.py`, `scripts/code_style_gate.py` Gate 11 | 满足。`code_style_gate.py` 零违规，GB10 `sm_121a` 全核 `0 bytes spill` 验证通过。 |

## Risks / Trade-offs

- **2D TMA `2 CTAs/SM` 寄存器压力**：`128×128×64` 双 CTA 驻留将单线程寄存器上限定为 128；实测通过精细安排累加器与片上 swizzle 生命周期达成 `0 bytes` PTX spill（若未来扩展 tile 尺寸导致寄存器超限，应优先降为 `(256, 1)` 或缩减双缓冲深度以严守 0-spill 红线）。
- **受限容器/旧内核 `io_uring` 可用性**：部分 seccomp 策略可能禁用 `io_uring_setup`；`EngramIoUring::init()` 失败时无缝降级回已验证的 `pread` 双层线程池，零功能退化。
- **连续批处理锁步一致性**：多机集群下 `poll_admit` 必须由 rank 0 统一决策并通过 `kSparkAdmitMagic` 广播至所有 worker rank，防止任意 rank 提前退出或批大小失配死锁。
