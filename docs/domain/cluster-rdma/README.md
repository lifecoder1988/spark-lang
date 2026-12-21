---
title: cluster-rdma 多机 RoCE v2 RDMA 集合通信模块
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/include/spark/comm.hpp
  - engine/src/comm/**
  - engine/src/bench_rdma.cpp
  - scripts/**
---

# cluster-rdma 多机 RoCE v2 RDMA 集合通信模块（L2 黑盒契约）

## 唯一对外公共接口

- 集合通信抽象头（Layer 2c）：`engine/include/spark/comm.hpp` (`Communicator`, `TopologyConfig`, `create_communicator`, `verify_cluster_consistency`)
- 私有内部头（严禁外部模块 `#include`）：`engine/src/comm/comm_internal.hpp`

## 职责

- 为 `world_size in {1, 2, 3}` DGX Spark 集群提供低延迟双轨/三角直连 ConnectX-7 RoCE v2 (`libibverbs` RC-QP) 与 TCP 回退集合通信实现（`all_reduce_sum_bf16`, `all_reduce_sum_f32`, `all_gather_f32`, `all_gather_bytes_host`, `broadcast_ctrl_bytes_host`, `barrier`）。
- 自动按 IPv4-mapped RoCE v2 `/24` GID 子网执行 1-to-1 物理网口配对、双缓冲映射锁页 `recv_buf` GPU 直接归约、以及 3 机三角直连跨 PD 共享 `shared_lo_send_mr` 零主机 `memcpy` 发送。

## 非职责（明确不做什么）

- **不直接耦合**上层 Transformer 结构、权重格式或 HTTP 协议（严禁 `#include` `spkw_format.hpp`、`kernels.cuh`、`model.hpp`、`server.hpp`；GPU 归约仅依赖轻量 `spark_kernels_elem`）。
- **绝不泄露** `infiniband/verbs.h` 到公共头文件（`IBVERBS` 在 CMake 中严格 `PRIVATE`）。

## 核心对象与生命周期

| 对象 | 生命周期与不变量 |
|---|---|
| `RdmaCommunicator` | 构造期通过 TCP 引导交换 GID/QPN/PSN/rkey 并完成端到端 Ping 校验；析构 `cleanup()` 先销毁 QP/CQ 与跨 PD `shared_lo_send_mr`，再注销自身 MR、解除 CUDA Pinned 注册并释放内存。 |
| `TcpCommunicator` | 无 RDMA 设备或 `--transport tcp` 时的确定性回退后端，保持完全一致的秩序归约语义。 |

## 上游依赖与下游影响

- **上游依赖**：`spark_base`、`spark_kernels_elem`、`CUDA::cudart`、`PRIVATE ibverbs`。
- **下游影响**：被 `inference-engine` 与 `openai-server` 调用，决定 TP=2 / TP=3 跨机延迟、多卡锁步一致性与异常防死锁能力。

## 关键规则入口与关联 ADR

- [业务规则](./rules.md)
- [RDMA RC-QP 生命周期与锁步控制面状态机](./state-machine.md)
- [OpenSpec 基线规格：Engine Core](../../openspec/specs/engine-core.md)
- [ADR-0002：面向 DGX Spark GB10 的双拓扑 C++20 推理引擎](../../adr/0002-dual-topology-gb10-engine.md)
- [ADR-0005：分层依赖架构与自动化硬门禁](../../adr/0005-layered-architecture-and-hard-gates.md)
- [ADR-0006：3×3 正交棘轮护栏治理体系](../../adr/0006-three-by-three-ratchet-guardrails.md)
