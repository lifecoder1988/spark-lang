#!/usr/bin/env python3
"""Gate 1 Agent PreToolUse Guard for spark-lang 3x3 Fortress Guardrails.

Intercepts unsafe agent tool invocations before execution:
  1. Blocks direct edits to Wing-generated indexes (`docs/domain/README.md`, `docs/adr/README.md`).
  2. Blocks direct edits to external skills managed by `skills.json` (`wing-cli`, `openspec-*`).
  3. Blocks `--no-verify` Git hook bypasses and remote SSH kills of user services (ComfyUI/vLLM/IndexTTS).

Protocol: Claude Code / Agent PreToolUse JSON on stdin; exit 2 blocks with reason on stderr.
Run `python3 scripts/hooks/agent_guard.py --self-test` to verify guard rules.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GENERATED_INDEXES = {
    "docs/domain/README.md",
    "docs/adr/README.md",
}

EXTERNAL_SKILL_PREFIXES = (
    ".claude/skills/wing-cli/",
    ".claude/skills/openspec-",
)

REMOTE_KILL_RE = re.compile(
    r"\bssh\b[^\n]*(?:\bpkill\b|\bkillall\b|\bsystemctl\s+(?:stop|restart)\b|\bdocker\s+(?:stop|kill|rm)\b)"
    r"[^\n]*\b(?:comfy|comfyui|vllm|indextts|tts)\b",
    re.IGNORECASE,
)

GIT_NO_VERIFY_RE = re.compile(r"\bgit\s+(?:commit|push)\b[^\n]*\s--no-verify\b")


def _norm_repo_rel(raw_path: str) -> str:
    p = Path(raw_path)
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    else:
        p = p.resolve()
    try:
        return os.path.relpath(str(p), str(ROOT)).replace("\\", "/")
    except ValueError:
        return raw_path.replace("\\", "/")


def evaluate_payload(payload: dict) -> str | None:
    """Return a blocking error message if the tool invocation violates Gate 1 rules, else None."""
    tool_name = str(payload.get("tool_name", ""))
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        return None

    if tool_name in {"Edit", "MultiEdit", "Write", "NotebookEdit"}:
        raw_path = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
        if not raw_path:
            return None
        rel = _norm_repo_rel(raw_path)
        if rel in GENERATED_INDEXES:
            return (
                f"Blocked by 3x3 Agent Guard: '{rel}' is a Wing-generated index. "
                f"Edit source domain/ADR markdown files and run 'wing sync --indexes' instead."
            )
        if any(rel.startswith(pref) or rel == pref.rstrip("/") for pref in EXTERNAL_SKILL_PREFIXES):
            return (
                f"Blocked by 3x3 Agent Guard: '{rel}' is a managed external skill declared in skills.json. "
                f"Edit repo-owned '.claude/skills/spark-lang-dev/' or update skills.json instead."
            )

    if tool_name == "Bash":
        cmd = str(tool_input.get("command") or "")
        if GIT_NO_VERIFY_RE.search(cmd):
            return (
                "Blocked by 3x3 Agent Guard: Bypassing Git hooks with '--no-verify' is prohibited "
                "by ADR-0006 (3x3 Fortress Guardrails)."
            )
        if REMOTE_KILL_RE.search(cmd):
            return (
                "Blocked by 3x3 Agent Guard: Stopping or killing user services (ComfyUI/vLLM/IndexTTS) "
                "on remote cluster nodes without explicit user confirmation violates docs/engineering/constraints.md."
            )

    return None


def _run_self_test() -> int:
    blocked_cases = [
        {"tool_name": "Edit", "tool_input": {"file_path": str(ROOT / "docs/domain/README.md")}},
        {"tool_name": "Write", "tool_input": {"file_path": str(ROOT / ".claude/skills/wing-cli/SKILL.md")}},
        {"tool_name": "Bash", "tool_input": {"command": "git commit -m 'wip' --no-verify"}},
        {"tool_name": "Bash", "tool_input": {"command": "ssh node-0 'pkill -f comfyui'"}},
    ]
    allowed_cases = [
        {"tool_name": "Edit", "tool_input": {"file_path": str(ROOT / "docs/domain/cuda-kernels/rules.md")}},
        {"tool_name": "Edit", "tool_input": {"file_path": str(ROOT / ".claude/skills/spark-lang-dev/SKILL.md")}},
        {"tool_name": "Bash", "tool_input": {"command": "python3 scripts/arch_gate.py"}},
    ]
    for case in blocked_cases:
        if evaluate_payload(case) is None:
            print(f"[FAIL] Expected block for {case}", file=sys.stderr)
            return 1
    for case in allowed_cases:
        reason = evaluate_payload(case)
        if reason is not None:
            print(f"[FAIL] Unexpected block for {case}: {reason}", file=sys.stderr)
            return 1
    print("[PASS] agent_guard.py self-test (4 blocked + 3 allowed scenarios)")
    return 0


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return _run_self_test()
    raw = sys.stdin.read().strip()
    if not raw:
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return 0
    if not isinstance(payload, dict):
        return 0
    reason = evaluate_payload(payload)
    if reason is not None:
        print(reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
