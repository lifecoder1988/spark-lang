---
title: Operations Runbook
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - scripts/**
  - engine/src/runtime_config.cpp
  - engine/src/server/**
---

# Operations Runbook（运维与排障手册）

## 1. 标准部署与启动流程

### 1.1 在目标 DGX Spark 上编译与回归验证

```bash
# 从开发机同步并原生编译 + 运行全部 CTest 与 pytest（GB10 sm_121a）
bash scripts/build_and_test_spark.sh <spark-ssh-host>

# 本机使用 CMake Presets 构建（含 ASan/UBSan/TSan 预设）
cd engine
cmake --preset release-gb10
cmake --build --preset release-gb10 -j
ctest --preset release-gb10 --output-on-failure
```

### 1.2 双机 2× DGX Spark 集群拉起

使用标准化启动脚本（自动同步关键 `SPARK_*` 环境变量并在退出时回收 worker）：

```bash
RANK0_WEIGHTS=/data/dsv41/rank0-tp2-ws2.spkw \
RANK1_WEIGHTS=/data/dsv41/rank1-tp2-ws2.spkw \
TOKENIZER=/data/dsv41/tokenizer.json \
bash scripts/serve_2x_spark.sh \
  --rank1-host <node1-ssh-host> \
  --peers 10.200.0.1:29500,10.200.0.2:29500 \
  --engram /data/dsv41/engram_l1.spke,/data/dsv41/engram_l14.spke \
  --host 0.0.0.0 --port 8888
```

> 先加 `--dry-run` 核对双节点（或 `scripts/serve_3x_spark.sh` 三节点）命令，确认无误再正式拉起。严禁未经确认终止目标 DGX Spark 节点上现有其他业务进程。

### 1.3 健康检查、就绪探针与指标采集

```bash
curl -sf http://127.0.0.1:8888/health
curl -sf http://127.0.0.1:8888/ready
curl -sf http://127.0.0.1:8888/metrics
```

## 2. 统一运行时配置（`RuntimeConfig` / `SPARK_*` 环境变量）

所有运行时开关集中由 `engine/src/runtime_config.cpp` 解析与校验。**标注 `集群一致` 的变量会在多卡启动时自动计算 64-bit FNV-1a 哈希并在全节点比对，不一致将立即报错退出，防止静默分叉或死锁。**

| 环境变量 | 默认值 | 集群一致 | 说明 |
| --- | --- | :---: | --- |
| `SPARK_LOG_LEVEL` | `info` | 否 | 日志级别：`debug` / `info` / `warn` / `error` |
| `SPARK_API_KEY` | 空（关闭） | 否 | Rank 0 `/v1/*` Bearer 鉴权密钥（日志不打印明文） |
| `SPARK_MAX_BATCH` | `4` | 否 | 连续批处理最大并发槽位 `[1, 16]` |
| `SPARK_MAX_CONNS` | `160` | 否 | HTTP 最大并发连接数 `[4, 4096]`（预留 `/health`/`/ready`/`/metrics` 探针余量） |
| `SPARK_MAX_QUEUE` | `128` | 否 | 请求队列上限 `[4, 4096]` |
| `SPARK_CTRL_TIMEOUT_SEC` | `30` | 否 | 多机 TCP 引导与控制面超时秒数（`[0, 86400]`，Worker 等待新请求保持阻塞，帧中途断连按此超时报错） |
| `SPARK_RADIX_CACHE_MB` | `2048` | **是** | RadixAttention 前缀缓存预算（MiB，`0` 为关闭） |
| `SPARK_ENGRAM_CACHE_MB` | `512` | 否 | 每张 Engram 表 Clock-LRU 行缓存预算（MiB） |
| `SPARK_DISABLE_DECODE_GRAPH` | `0` | **是** | 设为 `1` 禁用 Decode CUDA Graph（排查图捕获问题用） |
| `SPARK_DISABLE_PDL` | `0` | **是** | 设为 `1` 禁用 Blackwell Programmatic Dependent Launch（PDL 尾头重叠） |
| `SPARK_DISABLE_RADIX_CACHE` | `0` | **是** | 设为 `1` 禁用 RadixAttention 前缀复用 |
| `SPARK_ALLOW_SYNTHETIC_ENGRAM` | `0` | **是** | 仅调试用：允许生产大模型缺失 `engram_meta.bin` 时降级 |
| `SPARK_MAX_SEQ_LEN` | `0`（沿用模型默认 `1048576`） | **是** | 覆盖运行期上下文上限（`0` 或 `[128, 1048576]`，自动裁剪不超过模型 `max_position_embeddings`；压缩 KV 初始仅分配 32K 槽位，超 32K 按需倍增至 1M 并在 `reset_kv_cache` 自动回缩） |
| `SPARK_PREFILL_CHUNK` | `4096` | **是** | Prefill 分块长度 `[64, 32768]`（Native TP=3 且全节点 `MemAvailable >= 12 GiB` 时自动升至 `16384` 单块执行） |
| `SPARK_DISABLE_PYRAMID_PREFILL` | `0` | **是** | 设为 `1` 禁用解码尾层（L21–L39）因果光锥金字塔无损裁剪 |
| `SPARK_FP4_TC_PREFILL` | `0` | **是** | 设为 `1` 启用 GB10 原生 `mxf4.m16n8k64`（`FP4 × FP4`，446.8 TFLOPS）MoE Prefill 加速模式 |
| `SPARK_EXPERT_TOPP` | `1.0` | **是** | MoE 专家 top-p 裁剪阈值（`1.0` = 严格无损） |
| `SPARK_EXL3_TC_PREFILL_MIN_M` | `192` | **是** | EXL3 硬件 MXFP8 TC Prefill 启用 token 阈值 |
| `SPARK_EXL3_DEQUANT_MIN_M` | `4096` | **是** | Legacy EXL3 解压回退阈值 |
| `SPARK_OPTIMAL_STOP` | `0` | **是** | DSpark 累积置信度最优早停开关 |
| `SPARK_COPY_DRAFTER` | `0` | **是** | 启用无损多阶 SuffixDecoding 语料与历史草稿器（最高 15 token） |
| `SPARK_SUFFIX_DECODING` | `0` | **是** | 启用 SuffixDecoding 跨请求语料环与 DSpark 尾部嫁接加速 |
| `SPARK_TREE_DSPARK` | `0` | **是** | 启用双分支 Tree-DSpark（DSpark + SuffixDecoding / Top-2 Markov 并行树验证） |
| `SPARK_BATCH_MAX_DRAFT` | `-1` | **是** | 批处理 DSpark 最大草稿长度（`-1` 自适应） |
| `SPARK_RDMA_FP32` | `0` | **是** | 设为 `1` 将 RDMA 线缆归约切回 FP32（默认 BF16） |
| `SPARK_RDMA_DUAL_KB` | `32` | **是** | CX7 双轨条带化载荷阈值（KiB，`>= 4`） |
| `SPARK_RDMA_ASYNC_DOORBELL` | `1` | **是** | 启用 ConnectX-7 NVLink-C2C 零主机阻塞异步 GPU 门铃代理与 GPU 端等待归约 |
| `SPARK_KEEP_FULL_ENGRAM_WKV` | `0` | **是** | 设为 `1` 禁止 2× Spark 对 `engram.wkv` 列分片 |
| `SPARK_KEEP_FULL_ATTN` | `0` | **是** | 设为 `1` 禁止 2× Spark 在线对注意力投影张量按头分片 |
| `SPARK_ATTN_SMALL_RANK` | `-1` | **是** | TP=3 非均分注意力（`24/24/16` 头）中指定分配较小组（`16` 头）的 rank 索引 `[-1, 15]`（`-1` 默认放在最高 rank；建议指向负载最重节点消除木桶拖尾） |
| `SPARK_KEEP_BF16_HEAD` | `0` | **是** | 设为 `1` 保留 `head.weight` 为 BF16（禁止 2× 自动 MXFP8 转换） |
| `SPARK_MXFP8_HEAD` | `0` | **是** | 设为 `1` 强制在线将 `head.weight` 转换为 MXFP8 块缩放格式 |
| `SPARK_PROFILE` | `0` | 否 | 启用 Decode / 端到端逐阶段 CUDA 耗时剖析输出 |
| `SPARK_PROFILE_PREFILL` | `0` | 否 | 启用 Prefill 阶段逐子算子 CUDA 耗时剖析输出 |
| `SPARK_SKIP_SINGLE_BENCH` | `0` | **是** | `--bench` 模式下跳过单流基准、直接进入批处理基准 |
| `SPARK_CONF_SWEEP` | `0` | **是** | `--bench` 模式下运行 DSpark 置信度阈值扫描实验 |
| `SPARK_TOPP_SWEEP` | `0` | **是** | `--bench` 模式下运行 `expert_topp` 专家裁剪扫描实验 |
| `SPARK_PREFILL_BENCH` | `0` | **是** | `--bench` 模式下运行多序列长度 Prefill 吞吐扫描 |
| `SPARK_PREFILL_MAX_LEN` | `8192` | **是** | `SPARK_PREFILL_BENCH` 最大扫描上下文长度 `[32, 262144]` |
| `SPARK_BATCH_EXTRA` | `0` | **是** | `--bench` 模式下额外运行 `C=8/16` 高并发批处理基准 |

## 3. 常见故障排查

### 3.1 启动报 `Cluster RuntimeConfig mismatch`
- **原因**：Rank 0 与 Worker 节点上的 `SPARK_*` 环境变量不一致。
- **处置**：统一通过 `scripts/serve_2x_spark.sh` 透传环境，或核对启动日志中的 `RuntimeConfig{..., hash=0x...}`。

### 3.2 ConnectX-7 RoCE v2 建链失败或回退 TCP
- 核对网卡端口状态：`ibv_devinfo` 确认 `PORT_ACTIVE` 且 RoCE v2 GID 存在。
- 核对 `--peers` 顺序：`rank 0` 对应索引 0，`rank 1` 对应索引 1，且两端 TCP bootstrap 端口可达。
- 临时排障可显式传 `--transport tcp` 隔离 RDMA 硬件问题。

### 3.3 内存水位逼近 112 GiB / OOM 风险
- 检查 `/metrics`（探针免 Bearer 鉴权）中的实时常驻内存 `spark_process_resident_bytes`、峰值 `spark_process_max_rss_bytes`、`spark_radix_cache_used_bytes` 与 `spark_http_errors_total`，确保单机常驻权重 `<= 104 GiB`、系统可用余量 `>= 6 GiB`。
- 必要时调低 `SPARK_RADIX_CACHE_MB`（如 `512`）或 `SPARK_ENGRAM_CACHE_MB`（如 `256`）。
- 确认 Engram `.spke` 所在文件系统支持 `O_DIRECT`（日志若出现 `O_DIRECT open failed` 警告，检查文件权限与对齐）。

### 3.4 优雅停止
- 向 Rank 0 发送 `SIGINT` 或 `SIGTERM`：Rank 0 会立即停止接收新连接、等待在途 HTTP 响应收尾并向所有 Worker 广播 `kSparkShutdownMagic`，各节点自动干净退出。
