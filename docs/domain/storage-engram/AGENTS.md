# storage-engram Module Rules

## Scope

Covers `.spkw`/`.spko`/`.spke` binary ABI, `WeightStore` unified-memory loader, `EngramEngine` NVMe `O_DIRECT` prefetcher, and `tools/common/spkw_io.py`.

## Required Reading

- `README.md`
- `rules.md`
- `../../engineering/coding-standards.md`

## Rules for Agents

- Never duplicate `Spkw*`/`Spko*`/`Spke*` structs outside `engine/include/spark/spkw_abi.hpp` and `tools/common/spkw_io.py` (enforced by Gate 4).
- Never introduce `<cuda*>` includes into `engram.hpp` or `engram.cpp` (enforced by Gate 2).
- Always call `POSIX_FADV_DONTNEED` after streaming large weight/table reads so Linux page cache never starves GB10 unified memory.
- Run `ctest -R "test_spkw_engram|test_pure_cpu_base"` and `python3 scripts/arch_gate.py` after any edit.
