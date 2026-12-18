#!/usr/bin/env python3
"""Automated Architecture & Dependency Hard Gate for spark-lang.

Enforces the 7 hard architectural invariants documented in:
  - docs/adr/0005-layered-architecture-and-hard-gates.md
  - docs/engineering/constraints.md

Zero external dependencies (Python 3.10+ stdlib only). Run locally or in CI:
  python3 scripts/arch_gate.py
"""
from __future__ import annotations

import ast
import glob
import os
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _rel(p: Path | str) -> str:
    return os.path.relpath(str(p), str(ROOT)).replace("\\", "/")


def _mod_of(rel_or_inc: str) -> str:
    p = rel_or_inc.replace("\\", "/")
    if "spkw_abi.hpp" in p:
        return "abi"
    if "spkw_format" in p:
        return "storage"
    if "kernels_elem" in p or "elem_kernels" in p:
        return "kernels_elem"
    if any(
        k in p
        for k in (
            "runtime_config",
            "config.hpp",
            "config.cpp",
            "log.hpp",
            "json_lite",
            "memory.hpp",
            "exl3_codebook",
            "exl3_quant_capi",
        )
    ):
        return "base"
    if "/comm/" in p or p.endswith("comm.hpp") or "comm_internal.hpp" in p:
        return "comm"
    if "/engram/" in p or p.endswith("engram.hpp"):
        return "engram"
    if "/kernels/" in p or "kernels.cuh" in p or "pdl.cuh" in p or "device_primitives.cuh" in p or "_internal.cuh" in p:
        return "kernels"
    if "/model/" in p or p.endswith("model.hpp") or p.endswith("vision.hpp") or p.endswith("radix_cache.hpp"):
        return "model"
    if any(k in p for k in ("tokenizer.", "tool_parser.", "constrained_decoder.")):
        return "tokenizer_tools"
    if "cluster_control." in p:
        return "cluster_control"
    if p.endswith("server.hpp") or "http_" in p:
        return "http_server"
    if "quantizer/" in p:
        return "quantizer"
    return "app"


def gate1_cpp_module_dag() -> list[str]:
    """Gate 1: C++ module dependency graph must be strictly acyclic and obey allowed layer edges."""
    allowed: dict[str, set[str]] = {
        "abi": set(),
        "base": set(),
        "kernels_elem": set(),
        "engram": {"abi", "base"},
        "tokenizer_tools": {"base"},
        "storage": {"abi", "base"},
        "comm": {"base", "kernels_elem"},
        "kernels": {"base", "kernels_elem", "storage"},
        "model": {"base", "storage", "comm", "engram", "kernels"},
        "cluster_control": {"base", "comm", "model"},
        "http_server": {"base", "comm", "model", "tokenizer_tools", "cluster_control"},
        "quantizer": {"base"},
    }

    patterns = [
        "engine/include/spark/*",
        "engine/src/**/*.cpp",
        "engine/src/**/*.cu",
        "engine/src/**/*.cuh",
        "engine/src/**/*.hpp",
    ]
    files: list[str] = []
    for pat in patterns:
        files.extend(glob.glob(str(ROOT / pat), recursive=True))

    edges: dict[str, set[str]] = defaultdict(set)
    errors: list[str] = []

    for f in sorted(set(files)):
        rel = _rel(f)
        u = _mod_of(rel)
        if u == "app":
            continue
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                m = re.match(r'^\s*#include\s+"([^"]+)"', line)
                if not m:
                    continue
                inc = m.group(1)
                v = _mod_of(inc)
                if v == u or v == "app":
                    continue
                edges[u].add(v)
                if v not in allowed.get(u, set()):
                    errors.append(f"{rel}:{lineno}: forbidden layer edge `{u} -> {v}` via `#include \"{inc}\"`")

    # Cycle detection via 3-color DFS
    color: dict[str, int] = {}

    def dfs(node: str, stack: list[str]) -> None:
        color[node] = 1
        for nxt in sorted(edges.get(node, ())):
            st = color.get(nxt, 0)
            if st == 1:
                cyc = " -> ".join(stack[stack.index(nxt) :] + [nxt])
                errors.append(f"module cycle detected: {cyc}")
            elif st == 0:
                dfs(nxt, stack + [nxt])
        color[node] = 2

    for node in sorted(allowed):
        if color.get(node, 0) == 0:
            dfs(node, [node])

    return errors


def gate2_pure_cpu_zero_cuda() -> list[str]:
    """Gate 2: Pure-CPU spark_base files and standalone repacker must never include CUDA or memory.hpp."""
    pure_cpu_files = [
        "engine/include/spark/spkw_abi.hpp",
        "engine/include/spark/config.hpp",
        "engine/include/spark/log.hpp",
        "engine/include/spark/json_lite.hpp",
        "engine/include/spark/runtime_config.hpp",
        "engine/include/spark/engram.hpp",
        "engine/include/spark/radix_cache.hpp",
        "engine/include/spark/tokenizer.hpp",
        "engine/include/spark/tool_parser.hpp",
        "engine/include/spark/constrained_decoder.hpp",
        "engine/src/config.cpp",
        "engine/src/runtime_config.cpp",
        "engine/src/engram/engram.cpp",
        "engine/src/model/radix_cache.cpp",
        "engine/src/server/tokenizer.cpp",
        "engine/src/server/tool_parser.cpp",
        "engine/src/server/constrained_decoder.cpp",
        "tools/quantizer/repack_ep_to_tp.cpp",
    ]
    forbidden_re = re.compile(r'^\s*#include\s+[<"](cuda[^">]*|spark/memory\.hpp|spark/spkw_format\.hpp|spark/model\.hpp|spark/server\.hpp)[">]')
    errors: list[str] = []
    for rel in pure_cpu_files:
        fp = ROOT / rel
        if not fp.exists():
            errors.append(f"missing expected pure-CPU file: {rel}")
            continue
        with open(fp, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                m = forbidden_re.match(line)
                if m:
                    errors.append(f"{rel}:{lineno}: pure-CPU file includes forbidden CUDA/upper-layer header `{m.group(1)}`")
    return errors


def gate3_single_getenv_entrypoint() -> list[str]:
    """Gate 3: All std::getenv() calls in engine/ must be centralized in engine/src/runtime_config.cpp."""
    allowed_file = "engine/src/runtime_config.cpp"
    errors: list[str] = []
    patterns = [
        "engine/include/**/*",
        "engine/src/**/*",
    ]
    files: list[str] = []
    for pat in patterns:
        files.extend(glob.glob(str(ROOT / pat), recursive=True))

    getenv_re = re.compile(r"\b(?:std::)?getenv\s*\(")
    for f in sorted(set(files)):
        if os.path.isdir(f):
            continue
        rel = _rel(f)
        if rel == allowed_file:
            continue
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                code = line.split("//", 1)[0]
                if getenv_re.search(code):
                    errors.append(f"{rel}:{lineno}: direct getenv() outside {allowed_file}")
    return errors


def gate4_single_source_abi() -> list[str]:
    """Gate 4: Binary container structs (.spkw/.spko/.spke) and libspark_quant C-ABI have single sources of truth."""
    errors: list[str] = []

    # 4a: Struct definitions only in spkw_abi.hpp
    struct_re = re.compile(r"^\s*struct\s+(SpkwHeader|SpkwTensorEntry|SpkoHeader|SpkeHeader)\s*\{")
    scan_files = (
        glob.glob(str(ROOT / "engine/**/*.[ch]*"), recursive=True)
        + glob.glob(str(ROOT / "tools/**/*.[ch]*"), recursive=True)
    )
    for f in sorted(set(scan_files)):
        rel = _rel(f)
        if rel == "engine/include/spark/spkw_abi.hpp":
            continue
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                m = struct_re.match(line)
                if m:
                    errors.append(f"{rel}:{lineno}: duplicated binary ABI struct `{m.group(1)}` (must include spark/spkw_abi.hpp)")

    # 4b: Cross-check C++ static_assert sizes vs Python struct.calcsize in tools/common/spkw_io.py
    abi_txt = (ROOT / "engine/include/spark/spkw_abi.hpp").read_text(encoding="utf-8")
    py_txt = (ROOT / "tools/common/spkw_io.py").read_text(encoding="utf-8")
    cpp_sizes = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"static_assert\(sizeof\((\w+)\)\s*==\s*(\d+)", abi_txt)
    }
    py_fmts = {
        m.group(1): m.group(2)
        for m in re.finditer(r'^(SPK[WOE]_(?:HEADER|ENTRY)_FMT)\s*=\s*"([^"]+)"', py_txt, re.M)
    }
    mapping = [
        ("SpkwHeader", "SPKW_HEADER_FMT"),
        ("SpkwTensorEntry", "SPKW_ENTRY_FMT"),
        ("SpkoHeader", "SPKO_HEADER_FMT"),
        ("SpkeHeader", "SPKE_HEADER_FMT"),
    ]
    for cpp_name, py_name in mapping:
        if cpp_name not in cpp_sizes:
            errors.append(f"spkw_abi.hpp missing static_assert(sizeof({cpp_name}))")
            continue
        if py_name not in py_fmts:
            errors.append(f"tools/common/spkw_io.py missing {py_name}")
            continue
        py_sz = struct.calcsize(py_fmts[py_name])
        if cpp_sizes[cpp_name] != py_sz:
            errors.append(
                f"ABI size drift: C++ sizeof({cpp_name})={cpp_sizes[cpp_name]} vs Python {py_name}={py_sz}"
            )

    # 4c: No hand-written extern "C" spark_exl3_quantize_* outside exl3_quant_capi.h / exl3_cuda_quant.cu
    capi_re = re.compile(r'extern\s+"C"\s+.*spark_exl3_quantize_')
    for f in sorted(set(scan_files)):
        rel = _rel(f)
        if rel in ("engine/include/spark/exl3_quant_capi.h", "engine/src/quantizer/exl3_cuda_quant.cu"):
            continue
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                if capi_re.search(line):
                    errors.append(f"{rel}:{lineno}: hand-written extern \"C\" declaration (must include spark/exl3_quant_capi.h)")

    return errors


def gate5_no_fast_math() -> list[str]:
    """Gate 5: Never enable global --use_fast_math / -ffast-math (breaks eps=1e-20 & FP64 RoPE parity)."""
    errors: list[str] = []
    bad_re = re.compile(r"(--use_fast_math|-use_fast_math|-ffast-math)")
    for rel in ("engine/CMakeLists.txt", "engine/CMakePresets.json"):
        fp = ROOT / rel
        if not fp.exists():
            continue
        for lineno, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if bad_re.search(code):
                errors.append(f"{rel}:{lineno}: forbidden fast-math flag `{code.strip()}`")
    return errors


def gate6_python_domain_isolation() -> list[str]:
    """Gate 6: tools/abliterate must not import tools.quantizer; no unguarded global sys.path.insert in tools/."""
    errors: list[str] = []
    for f in sorted(glob.glob(str(ROOT / "tools/abliterate/*.py"))):
        rel = _rel(f)
        tree = ast.parse(Path(f).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("tools.quantizer"):
                errors.append(f"{rel}:{node.lineno}: abliterate imports `{node.module}` (use `tools.common.*` instead)")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("tools.quantizer"):
                        errors.append(f"{rel}:{node.lineno}: abliterate imports `{alias.name}` (use `tools.common.*` instead)")

    for f in sorted(glob.glob(str(ROOT / "tools/**/*.py"), recursive=True)):
        rel = _rel(f)
        if "/tests/" in rel:
            continue
        txt = Path(f).read_text(encoding="utf-8")
        if "sys.path.insert" in txt and "sys.path.remove" not in txt:
            errors.append(f"{rel}: permanent sys.path.insert without matching cleanup (use importlib + try/finally)")
    return errors


def gate7_cmake_layered_targets() -> list[str]:
    """Gate 7: engine/CMakeLists.txt must enforce 7 layered static libraries and keep IBVERBS/ZLIB private."""
    errors: list[str] = []
    cm = (ROOT / "engine/CMakeLists.txt").read_text(encoding="utf-8")
    if re.search(r"add_library\s*\(\s*spark_core\b", cm):
        errors.append("engine/CMakeLists.txt: monolithic `spark_core` library is forbidden")

    required_libs = [
        "spark_base",
        "spark_storage",
        "spark_kernels_elem",
        "spark_comm",
        "spark_kernels",
        "spark_model",
        "spark_server",
    ]
    for lib in required_libs:
        if not re.search(rf"add_library\s*\(\s*{lib}\s+STATIC", cm):
            errors.append(f"engine/CMakeLists.txt: missing required layered static library `{lib}`")

    if re.search(r"target_link_libraries\s*\([^)]*PUBLIC[^)]*IBVERBS_LIBRARY", cm, re.S):
        errors.append("engine/CMakeLists.txt: IBVERBS_LIBRARY must be PRIVATE to spark_comm, not PUBLIC")
    if re.search(r"target_link_libraries\s*\([^)]*PUBLIC[^)]*ZLIB::ZLIB", cm, re.S):
        errors.append("engine/CMakeLists.txt: ZLIB::ZLIB must be PRIVATE to spark_model, not PUBLIC")

    return errors


def main() -> int:
    gates = [
        ("Gate 1: C++ Acyclic Layered Module DAG", gate1_cpp_module_dag),
        ("Gate 2: Pure-CPU Zero-CUDA Isolation", gate2_pure_cpu_zero_cuda),
        ("Gate 3: Single std::getenv() Entry Point", gate3_single_getenv_entrypoint),
        ("Gate 4: Single-Source Binary ABI & C-ABI", gate4_single_source_abi),
        ("Gate 5: No Global --use_fast_math", gate5_no_fast_math),
        ("Gate 6: Python Tools Domain Isolation", gate6_python_domain_isolation),
        ("Gate 7: CMake 7-Layer Static Library DAG", gate7_cmake_layered_targets),
    ]

    total_errors = 0
    for name, fn in gates:
        errs = fn()
        if errs:
            print(f"[FAIL] {name} ({len(errs)} error(s))")
            for e in errs:
                print(f"       - {e}")
            total_errors += len(errs)
        else:
            print(f"[PASS] {name}")

    if total_errors > 0:
        print(f"\nArchitecture Hard Gate FAILED ({total_errors} violation(s)).")
        return 1
    print("\nAll 7 Architecture Hard Gates PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
