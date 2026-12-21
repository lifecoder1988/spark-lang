---
title: cluster-rdma 业务规则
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

# cluster-rdma 业务规则

## 术语

- **双轨 RoCE v2**：两台 DGX Spark 通过 `rocep1s0f0`（如 `10.200.0.0/24`）与 `roceP2p1s0f0`（如 `10.201.0.0/24`）两条 200GbE ConnectX-7 直连链路并行传输。
- **三角直连（3 机无交换机）**：三台 DGX Spark 每台两个 CX7 口两两直连（A↔B、B↔C、C↔A），构成无交换机全互联拓扑。

## 硬限制（不可违反）

- **低延迟小包优化**：Decode 阶段每层 AllReduce 仅 `10 KB`（`5120 × bf16`），RoCE 路径必须预注册固定 RDMA MR（Memory Region）并支持 Inline/RDMA Write + Atomic/Imm 门铃同步，避免每步重新 `ibv_reg_mr`。
- **支持 `N=1, 2, 3` 统一接口**：通信抽象层 `Communicator` 必须统一提供 `all_reduce_sum`、`all_gather`、`broadcast`、`barrier`，支持 `libibverbs`（生产）与 `TCP`（开发/单机回退）两种后端。
- **显式防死锁与超时保护**：建链与集体通信必须具备显式超时与 rank 掉线检测，严禁静默永久挂死。

## 软限制（可权衡）

- 大消息（Prefill 阶段 `> 64 KB`）可切分到双轨并行发送，小消息（Decode `<= 16 KB`）优先走低延迟单轨或双轨镜像择快。
