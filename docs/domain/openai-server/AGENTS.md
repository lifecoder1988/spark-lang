# openai-server Module Rules

## Scope

Covers `engine/src/server/**` and `engine/include/spark/{server,tokenizer,tool_parser,constrained_decoder}.hpp`.

## Required Reading

- `README.md`
- `rules.md`
- `../../api/conventions.md`
- `../../engineering/coding-standards.md`

## Rules for Agents

- Keep `tokenizer.cpp`, `tool_parser.cpp`, `constrained_decoder.cpp`, and `http_codec.cpp` 100% free of CUDA headers so they run under C++20 `ASan + UBSan` on non-GPU CI runners.
- Preserve multi-rank lockstep control broadcasts whenever adding request fields, cancellation paths, or constrained-decoding states.
- Run `ctest -R "test_pure_cpu_base|test_server_tokenizer|test_tools_schema_vision"` after modifying any file in this domain.
