# quantizer Module Rules

## Scope

Covers `tools/quantizer/**`, `engine/src/quantizer/**`, and `engine/include/spark/exl3_quant_capi.h`.

## Required Reading

- `README.md`
- `rules.md`
- `../../engineering/coding-standards.md`

## Rules for Agents

- Keep `extern "C"` declarations for `libspark_quant` exclusively in `engine/include/spark/exl3_quant_capi.h` (enforced by Gate 4).
- Keep `tools/quantizer/repack_ep_to_tp.cpp` 100% pure CPU with zero CUDA headers (enforced by Gate 2).
- Never requantize dense Attention, Shared Experts, mHC, Embed, LM Head, or MTP weights below 4-bit, and keep `native-3x` 100% bit-exact lossless.
- Run `pytest tools/tests -v` and `ctest -R test_cuda_viterbi` after changes.
