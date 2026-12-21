# inference-engine Module Rules

## Scope

Covers `DeepSeekV41Model` (`engine/src/model/**`), `VisionEncoder`, `RadixPrefixCache`, `RuntimeConfig` (`engine/src/runtime_config.cpp`), and CLI/benchmark entrypoints.

## Required Reading

- `README.md`
- `rules.md`
- `../../engineering/constraints.md`
- `../../engineering/coding-standards.md`

## Rules for Agents

- Keep total resident weights `<= 104 GiB` and peak RSS `<= 112 GiB` (`>= 6 GiB` OS free memory margin) across all topologies and `ScratchArena` configurations.
- Centralize every `SPARK_*` environment variable in `engine/src/runtime_config.cpp`, include collective-affecting knobs in `cluster_consistency_hash()`, and document every knob in `docs/runbooks/README.md` (enforced by Gate 3 & Gate 9).
- Always call `invalidate_decode_graphs()` before resizing any buffer referenced by captured Decode or DSpark CUDA Graphs, and guard `SlotSwapGuard` pointer swaps.
- Preserve 100% greedy `plain vs dspark` bit-exactness (`ctest -R test_e2e_parity`).
