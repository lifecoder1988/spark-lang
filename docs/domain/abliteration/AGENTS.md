# abliteration Module Rules

## Scope

Covers `tools/abliterate/**` and `.spko` v1 norm-preserving refusal-cone orthogonalization tests.

## Required Reading

- `README.md`
- `rules.md`
- `../../engineering/coding-standards.md`

## Rules for Agents

- Never import `tools.quantizer*` from `tools/abliterate/` (use `tools/common/` only; enforced by Gate 6).
- Wrap any dynamic `sys.path` insertion for external HuggingFace model code in `try...finally` restoring `sys.path` (enforced by Gate 6).
- Fail closed whenever `kl_divergence` is missing, non-finite, or exceeds `kl_limit` (`<= 0.02` default), and never touch routed MoE or `mtp.*` weights.
- Run `pytest tools/tests -v` after any modification.
