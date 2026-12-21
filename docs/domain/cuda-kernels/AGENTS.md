# cuda-kernels Module Rules

## Scope

Covers `engine/src/kernels/**` and `engine/include/spark/{kernels,kernels_elem,pdl,exl3_codebook,memory}*` for NVIDIA GB10 (`sm_121a`).

## Required Reading

- `README.md`
- `rules.md`
- `../../architecture/sota-research-roadmap.md`
- `../../engineering/coding-standards.md`

## Rules for Agents

- Gate every kernel optimization on real GB10 (`sm_121a`) hardware with L2-flushed cold-DRAM A/B benchmarks (`spark-layer-bench`) and `-Xptxas=-v` zero-spill verification (`scripts/gb10_ratchet_gate.py`). Roll back any change that regresses bandwidth or numerical parity.
- Keep `device_primitives.cuh` and `moe_internal.cuh` strictly internal to `engine/src/kernels/`.
- Never pass `GpuBuffer::bytes()` or `aligned_capacity_bytes()` as the transfer size to `cudaMemcpy*` with host vectors; pass exact `vec.size() * sizeof(T)` or `requested_bytes()`.
