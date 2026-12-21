---
title: cluster-rdma 连接与集体通信状态机
status: active
owner: spark-lang
last_reviewed: 2026-12-21
source_of_truth: true
applies_to:
  - engine/src/comm/**
---

# cluster-rdma 连接与集体通信状态机

## 状态列表

| 状态 | 含义 | 是否终态 |
|---|---|---|
| `TCP_BOOTSTRAP` | 建立全互联 TCP 控制通道并交换 RoCE v2 GID 列表 | 否 |
| `RAIL_NEGOTIATED` | 按 IPv4-mapped `/24` 子网 1-to-1 协商物理网口对并注册 Pinned MR | 否 |
| `QP_INIT_PREPOST` | RC-QP 进入 `IBV_QPS_INIT` 并预投递 16 个 Recv WR（防远端 RNR） | 否 |
| `QP_RTR_RTS_VERIFIED` | QP 转入 `RTR -> RTS`，完成跨卡 Ping 魔数校验与 3 机 `shared_lo_send_mr` 注册 | 否 |
| `COLLECTIVE_ACTIVE` | 执行 1-RTT 单轨/双轨 ping-pong `recv_slot` 集合通信与 GPU 归约 | 否 |
| `CLEANUP_PREPASS` | 预遍历销毁全部 QP/CQ 并先注销跨 PD `shared_lo_send_mr` | 否 |
| `CLOSED` | 注销自身 MR、`cudaHostUnregister`、释放内存与 PD/Context | 是 |

## 状态流转

```mermaid
stateDiagram-v2
  [*] --> TCP_BOOTSTRAP
  TCP_BOOTSTRAP --> RAIL_NEGOTIATED
  RAIL_NEGOTIATED --> QP_INIT_PREPOST
  QP_INIT_PREPOST --> QP_RTR_RTS_VERIFIED
  QP_RTR_RTS_VERIFIED --> COLLECTIVE_ACTIVE
  COLLECTIVE_ACTIVE --> CLEANUP_PREPASS
  TCP_BOOTSTRAP --> CLEANUP_PREPASS
  RAIL_NEGOTIATED --> CLEANUP_PREPASS
  QP_INIT_PREPOST --> CLEANUP_PREPASS
  QP_RTR_RTS_VERIFIED --> CLEANUP_PREPASS
  CLEANUP_PREPASS --> CLOSED
```

## 流转规则

| 当前状态 | 触发事件 | 下一个状态 | 前置条件 | 副作用 |
|---|---|---|---|---|
| `TCP_BOOTSTRAP` | GID 交换与 1-to-1 子网匹配成功 | `RAIL_NEGOTIATED` | `n_pairs in [1, 2]` | 锁定双方本地/对端 HCA 下标 |
| `RAIL_NEGOTIATED` | `ibv_create_qp` & `IBV_QPS_INIT` | `QP_INIT_PREPOST` | MR 注册成功 | 预投递 16 个 Recv WR |
| `QP_INIT_PREPOST` | Handshake 交换 + `RTR->RTS` + Ping 通过 | `QP_RTR_RTS_VERIFIED` | `got_magic == 0x52444D41` | `world_size==3` 时注册 `shared_lo_send_mr` |
| `QP_RTR_RTS_VERIFIED` | 进入推理或基准循环 | `COLLECTIVE_ACTIVE` | 所有对端 `ready == 1` | 每次交换翻转 `recv_slot ^= 1` |
| 任意非终态 | 析构函数或异常抛出 | `CLEANUP_PREPASS` | 无 | 先销毁全部 QP/CQ 与 `shared_lo_send_mr`，再释放 `send_buf` |

## 幂等规则

- `cleanup()` 对所有指针判空并在释放后立即置 `nullptr` / `-1`，保证构造中途异常与析构重复调用 100% 幂等安全。
