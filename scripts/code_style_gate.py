#!/usr/bin/env python3
"""L3 Code Micro-Hygiene & Monotonic Debt Ratchet Gate for spark-lang.

Enforces L3 coding standards defined in docs/engineering/coding-standards.md & ADR-0006:
  1. Dangerous API anti-patterns (e.g., passing GpuBuffer::bytes() / aligned_capacity_bytes()
     to cudaMemcpy*, or raw C++ array `new T[...]`).
  2. Dual-track file line limits (Host C++/Python <= 800, CUDA .cu/.cuh <= 1000) with
     monotonic ratchet baseline (`benchmarks/baselines/code_metrics_baseline.json`):
     new files must obey limits strictly; legacy grandfathered files may NEVER grow.
  3. Dual-track function line limits (Host C++/Python <= 120, CUDA .cu/.cuh <= 180) with
     monotonic ratchet baseline: new functions must obey limits strictly; legacy functions
     may NEVER grow.
  4. Public CUDA kernel header naming convention (`launch_*` / `release_*`).

Zero external dependencies (Python 3.10+ stdlib only).
Usage:
  python3 scripts/code_style_gate.py             # Verify all L3 checks (< 0.3s)
  python3 scripts/code_style_gate.py --tighten   # Tighten ratchet downward after refactoring
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "benchmarks/baselines/code_metrics_baseline.json"

HOST_FILE_LIMIT = 800
CUDA_FILE_LIMIT = 1000
PY_FILE_LIMIT = 800

HOST_FUNC_LIMIT = 120
CUDA_FUNC_LIMIT = 180
PY_FUNC_LIMIT = 120

CONTROL_OR_TYPE_KEYWORDS = {
    "if", "for", "while", "switch", "catch", "namespace", "class", "struct",
    "union", "enum", "extern", "try", "else", "do", "sizeof", "alignas",
    "decltype", "static_assert", "return",
}


def _rel(p: Path | str) -> str:
    return os.path.relpath(str(p), str(ROOT)).replace("\\", "/")


def _is_cuda_file(rel: str) -> bool:
    return rel.endswith((".cu", ".cuh"))


def _file_limit(rel: str) -> int:
    if rel.endswith(".py"):
        return PY_FILE_LIMIT
    if _is_cuda_file(rel):
        return CUDA_FILE_LIMIT
    return HOST_FILE_LIMIT


def _func_limit(rel: str) -> int:
    if rel.endswith(".py"):
        return PY_FUNC_LIMIT
    if _is_cuda_file(rel):
        return CUDA_FUNC_LIMIT
    return HOST_FUNC_LIMIT


def _collect_prod_files() -> list[str]:
    patterns = [
        "engine/include/spark/*.hpp",
        "engine/include/spark/*.cuh",
        "engine/include/spark/*.h",
        "engine/src/**/*.cpp",
        "engine/src/**/*.cu",
        "engine/src/**/*.hpp",
        "engine/src/**/*.cuh",
        "engine/src/**/*.h",
        "tools/common/**/*.py",
        "tools/quantizer/**/*.py",
        "tools/quantizer/*.cpp",
        "tools/abliterate/**/*.py",
    ]
    out: set[str] = set()
    for pat in patterns:
        for f in glob.glob(str(ROOT / pat), recursive=True):
            if os.path.isfile(f) and "__pycache__" not in f:
                out.add(_rel(f))
    return sorted(out)


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Replace comments and string/char literals with spaces while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
        elif c in ('"', "'"):
            quote = c
            out.append(" ")
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append(" ")
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


_FUNC_SIG_RE = re.compile(r"([A-Za-z_~][A-Za-z0-9_:~]*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?(?:final\s*)?(?:__attribute__\s*\(\([^)]*\)\)\s*)?$")
_TYPE_HEADER_RE = re.compile(r"\b(namespace|class|struct|union|enum)\b[^;{}]*$")


def _scan_cpp_functions(clean_src: str) -> dict[str, int]:
    """Lightweight brace-balanced C++/CUDA function span extractor (max span per symbol name)."""
    funcs: dict[str, int] = {}
    depth = 0
    scope_kinds: list[str] = []
    line = 1
    seg_start = 0
    i = 0
    n = len(clean_src)

    while i < n:
        ch = clean_src[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == ";":
            if depth <= 2:
                seg_start = i + 1
            i += 1
            continue
        if ch == "{":
            header = clean_src[seg_start:i].strip()
            is_container = False
            if depth <= 2:
                if _TYPE_HEADER_RE.search(header) or header.startswith("extern"):
                    is_container = True
                else:
                    # Ignore variable/array/lambda initializers containing '=' before '(' or ']'
                    eq_pos = header.find("=")
                    paren_pos = header.find("(")
                    if (eq_pos == -1 or (paren_pos != -1 and paren_pos < eq_pos)) and not header.endswith("]"):
                        m = _FUNC_SIG_RE.search(header)
                        if m:
                            raw_name = m.group(1).split("::")[-1]
                            if raw_name not in CONTROL_OR_TYPE_KEYWORDS and not raw_name.startswith("~"):
                                # Match closing brace of this function body!
                                fn_start_line = line - header.count("\n")
                                fn_depth = 1
                                j = i + 1
                                end_line = line
                                while j < n and fn_depth > 0:
                                    cj = clean_src[j]
                                    if cj == "\n":
                                        end_line += 1
                                    elif cj == "{":
                                        fn_depth += 1
                                    elif cj == "}":
                                        fn_depth -= 1
                                    j += 1
                                span = max(1, end_line - fn_start_line + 1)
                                prev = funcs.get(raw_name, 0)
                                if span > prev:
                                    funcs[raw_name] = span
                                line = end_line
                                i = j
                                seg_start = i
                                continue
            depth += 1
            scope_kinds.append("container" if is_container else "other")
            seg_start = i + 1
            i += 1
            continue
        if ch == "}":
            if depth > 0:
                depth -= 1
                scope_kinds.pop()
            seg_start = i + 1
            i += 1
            continue
        i += 1

    return funcs


def _scan_py_functions(src: str) -> dict[str, int]:
    tree = ast.parse(src)
    funcs: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and getattr(node, "end_lineno", None):
            span = int(node.end_lineno) - int(node.lineno) + 1
            prev = funcs.get(node.name, 0)
            if span > prev:
                funcs[node.name] = span
    return funcs


def check_dangerous_apis() -> list[str]:
    errors: list[str] = []
    all_cpp = sorted(
        set(
            glob.glob(str(ROOT / "engine/**/*.[ch]pp"), recursive=True)
            + glob.glob(str(ROOT / "engine/**/*.cu*"), recursive=True)
            + glob.glob(str(ROOT / "engine/**/*.h"), recursive=True)
        )
    )
    memcpy_bytes_re = re.compile(
        r"\bcudaMemcpy(?:Async)?\s*\([^;]*\.(?:bytes|aligned_capacity_bytes)\s*\(\s*\)",
        re.DOTALL,
    )
    raw_new_arr_re = re.compile(r"\bnew\s+[A-Za-z0-9_:<>]+\s*\[")

    for f in all_cpp:
        if not os.path.isfile(f):
            continue
        rel = _rel(f)
        raw = Path(f).read_text(encoding="utf-8", errors="ignore")
        clean = _strip_cpp_comments_and_strings(raw)
        for m in memcpy_bytes_re.finditer(clean):
            lineno = clean.count("\n", 0, m.start()) + 1
            errors.append(
                f"{rel}:{lineno}: dangerous cudaMemcpy* with GpuBuffer::bytes()/aligned_capacity_bytes() "
                f"(256B-aligned capacity can overrun host vectors; use requested_bytes() or exact sizeof)"
            )
        if rel.startswith("engine/src/"):
            for m in raw_new_arr_re.finditer(clean):
                lineno = clean.count("\n", 0, m.start()) + 1
                errors.append(
                    f"{rel}:{lineno}: raw C++ array allocation `new T[...]` is prohibited "
                    f"(use RAII std::vector, std::unique_ptr, or GpuBuffer)"
                )
    return errors


def check_public_kernel_naming() -> list[str]:
    errors: list[str] = []
    fn_decl_re = re.compile(r"^\s*(?:void|bool|size_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.MULTILINE)
    for hdr in ("engine/include/spark/kernels.cuh", "engine/include/spark/kernels_elem.cuh"):
        p = ROOT / hdr
        if not p.is_file():
            continue
        clean = _strip_cpp_comments_and_strings(p.read_text(encoding="utf-8", errors="ignore"))
        for m in fn_decl_re.finditer(clean):
            name = m.group(1)
            if not (name.startswith("launch_") or name.startswith("release_")):
                lineno = clean.count("\n", 0, m.start()) + 1
                errors.append(
                    f"{hdr}:{lineno}: public kernel entry '{name}' must use `launch_*` or `release_*` prefix"
                )
    return errors


def collect_current_metrics() -> tuple[dict[str, int], dict[str, int]]:
    file_lines: dict[str, int] = {}
    func_lines: dict[str, int] = {}
    for rel in _collect_prod_files():
        raw = (ROOT / rel).read_text(encoding="utf-8", errors="ignore")
        n_lines = raw.count("\n") + (0 if raw.endswith("\n") or not raw else 1)
        file_lines[rel] = n_lines
        if rel.endswith(".py"):
            fn_map = _scan_py_functions(raw)
        else:
            fn_map = _scan_cpp_functions(_strip_cpp_comments_and_strings(raw))
        for fn, span in fn_map.items():
            func_lines[f"{rel}::{fn}"] = span
    return file_lines, func_lines


def build_ratchet_snapshot(
    file_lines: dict[str, int],
    func_lines: dict[str, int],
    existing: dict | None = None,
) -> dict:
    old_files = (existing or {}).get("files", {})
    old_funcs = (existing or {}).get("functions", {})
    new_files: dict[str, int] = {}
    new_funcs: dict[str, int] = {}

    for rel, cnt in sorted(file_lines.items()):
        lim = _file_limit(rel)
        if cnt > lim:
            cap = min(cnt, int(old_files[rel])) if rel in old_files else cnt
            new_files[rel] = cap

    for key, cnt in sorted(func_lines.items()):
        rel = key.split("::", 1)[0]
        lim = _func_limit(rel)
        if cnt > lim:
            cap = min(cnt, int(old_funcs[key])) if key in old_funcs else cnt
            new_funcs[key] = cap

    return {
        "schema_version": 1,
        "policy": {
            "host_file_max_lines": HOST_FILE_LIMIT,
            "cuda_file_max_lines": CUDA_FILE_LIMIT,
            "python_file_max_lines": PY_FILE_LIMIT,
            "host_func_max_lines": HOST_FUNC_LIMIT,
            "cuda_func_max_lines": CUDA_FUNC_LIMIT,
            "python_func_max_lines": PY_FUNC_LIMIT,
            "ratchet_rule": "New files/functions must strictly obey limits; grandfathered entries may only shrink, never grow.",
        },
        "files": new_files,
        "functions": new_funcs,
    }


def run_all_l3_checks(tighten: bool = False, init_baseline: bool = False) -> list[str]:
    errors: list[str] = []
    errors.extend(check_dangerous_apis())
    errors.extend(check_public_kernel_naming())

    file_lines, func_lines = collect_current_metrics()

    if init_baseline or (tighten and not BASELINE_PATH.is_file()):
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        snap = build_ratchet_snapshot(file_lines, func_lines, None)
        BASELINE_PATH.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return errors

    if not BASELINE_PATH.is_file():
        errors.append(f"Missing L3 ratchet baseline: {_rel(BASELINE_PATH)} (run with --init-baseline)")
        return errors

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    base_files: dict[str, int] = baseline.get("files", {})
    base_funcs: dict[str, int] = baseline.get("functions", {})

    for rel, cnt in sorted(file_lines.items()):
        lim = _file_limit(rel)
        allowed = int(base_files.get(rel, lim))
        if cnt > allowed:
            tag = f"ratchet baseline {allowed}" if rel in base_files else f"new-file limit {lim}"
            errors.append(
                f"{rel}: file has {cnt} lines, exceeding {tag} "
                f"(split into cohesive sub-units per docs/engineering/coding-standards.md)"
            )

    for key, cnt in sorted(func_lines.items()):
        rel, fn = key.split("::", 1)
        lim = _func_limit(rel)
        allowed = int(base_funcs.get(key, lim))
        if cnt > allowed:
            tag = f"ratchet baseline {allowed}" if key in base_funcs else f"new-function limit {lim}"
            errors.append(
                f"{rel}: function '{fn}' spans {cnt} lines, exceeding {tag} "
                f"(extract cohesive helper primitives per docs/engineering/coding-standards.md)"
            )

    if tighten and not errors:
        tightened = build_ratchet_snapshot(file_lines, func_lines, baseline)
        BASELINE_PATH.write_text(json.dumps(tightened, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="L3 Code Micro-Hygiene & Monotonic Debt Ratchet Gate")
    ap.add_argument("--init-baseline", action="store_true", help="Initialize ratchet baseline JSON from current tree")
    ap.add_argument("--tighten", action="store_true", help="Ratchet grandfathered line caps downward after refactoring")
    args = ap.parse_args()

    errs = run_all_l3_checks(tighten=args.tighten, init_baseline=args.init_baseline)
    if errs:
        print(f"[FAIL] L3 Code Style & Ratchet Gate ({len(errs)} violation(s)):")
        for e in errs:
            print(f"  - {e}")
        return 1

    print("[PASS] L3 Code Style & Monotonic Debt Ratchet Gate (API safety, kernel naming, file/function ratchets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
