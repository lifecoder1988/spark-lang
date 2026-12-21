# cluster-rdma Module Rules

## Scope

Covers `engine/src/comm/**`, `engine/include/spark/comm.hpp`, `engine/src/bench_rdma.cpp`, and multi-node launch scripts in `scripts/`.

## Required Reading

- `README.md`
- `rules.md`
- `../../engineering/constraints.md`
- `../../engineering/coding-standards.md`

## Rules for Agents

- Preserve canonical rank-order (`0 .. world_size - 1`) summation across all 3-node BF16 and FP32 reductions (`launch_add3_*_inplace` and host fallback) so every rank stays bit-identical.
- Never hardcode private LAN `192.168.x.x` IPs or internal `spark<N>` hostnames in scripts, comments, or docs (enforced by Gate 8).
- Keep `libibverbs` strictly `PRIVATE` to `spark_comm` and keep `comm_internal.hpp` private to `engine/src/comm/`.
- In `cleanup()`, always destroy QPs/CQs and deregister cross-PD `shared_lo_send_mr` before freeing any peer's `send_buf`.
