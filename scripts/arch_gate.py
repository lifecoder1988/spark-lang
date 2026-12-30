#!/usr/bin/env python3
"""Automated Architecture, Black-Box Contract & Micro-Hygiene Hard Gate for spark-lang.

Enforces the 11 interlocking architectural, L2 contract, and L3 hygiene invariants documented in:
  - docs/adr/0005-layered-architecture-and-hard-gates.md
  - docs/adr/0006-three-by-three-ratchet-guardrails.md
  - docs/engineering/constraints.md

Zero external dependencies (Python 3.10+ stdlib only). Run locally or in CI:
  python3 scripts/arch_gate.py
"""
from __future__ import annotations

import ast
import fnmatch
import glob
import importlib.util
import os
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

APP_ENTRYPOINTS = {
    "engine/src/main.cpp",
    "engine/src/bench_runner.hpp",
    "engine/src/bench_runner.cpp",
    "engine/src/bench_rdma.cpp",
    "engine/src/bench_layer.cpp",
}


def _rel(p: Path | str) -> str:
    return os.path.relpath(str(p), str(ROOT)).replace("\\", "/")


def _mod_of(rel_or_inc: str) -> str:
    p = rel_or_inc.replace("\\", "/")
    base = os.path.basename(p)
    if p in APP_ENTRYPOINTS:
        return "app"
    if p.endswith("spkw_abi.hpp"):
        return "abi"
    if any(k in p for k in ("spkw_format.", "spkw_overlay.", "spkw_internal.")):
        return "storage"
    if "kernels_elem.cuh" in p or "elem_kernels.cu" in p:
        return "kernels_elem"
    if p.endswith("memory.hpp") or p.endswith("exl3_codebook.cuh") or p.endswith("pdl.cuh"):
        return "cuda_base"
    if any(
        p.endswith(k)
        for k in (
            "runtime_config.hpp",
            "runtime_config.cpp",
            "config.hpp",
            "config.cpp",
            "log.hpp",
            "json_lite.hpp",
            "exl3_quant_capi.h",
        )
    ):
        return "base"
    if any(p.endswith(k) for k in ("radix_cache.hpp", "radix_cache.cpp", "suffix_cache.hpp", "suffix_cache.cpp", "spec_sampling.hpp")):
        return "radix_cache"
    if "/comm/" in p or p.endswith("comm.hpp") or p.endswith("comm_internal.hpp"):
        return "comm"
    if "/engram/" in p or p.endswith("engram.hpp"):
        return "engram"
    if (
        "/kernels/" in p
        or p.endswith("kernels.cuh")
        or p.endswith("device_primitives.cuh")
        or p.endswith("_internal.cuh")
    ):
        return "kernels"
    if "/model/" in p or p.endswith("model.hpp") or p.endswith("vision.hpp"):
        return "model"
    if base.startswith(("tokenizer.", "tokenizer_", "tool_parser.", "constrained_decoder.", "constrained_decoder_")):
        return "tokenizer_tools"
    if p.endswith("cluster_control.hpp") or p.endswith("cluster_control.cpp"):
        return "cluster_control"
    if p.endswith("server.hpp") or base.startswith(("http_codec.", "http_server.", "http_server_")):
        return "http_server"
    if "/quantizer/" in p:
        return "quantizer"
    return "unknown"


def _resolve_repo_header(including_rel: str, inc: str) -> str | None:
    inc_norm = inc.replace("\\", "/")
    candidates = [
        ROOT / "engine/include" / inc_norm,
        (ROOT / including_rel).parent / inc_norm,
        ROOT / "engine/src" / inc_norm,
    ]
    for c in candidates:
        if c.is_file():
            return _rel(c.resolve())
    if inc_norm.startswith("spark/"):
        return f"engine/include/{inc_norm}"
    return None


def gate1_cpp_module_dag() -> list[str]:
    """Gate 1: C++ module dependency graph must be strictly acyclic and obey allowed layer edges."""
    allowed: dict[str, set[str]] = {
        "abi": set(),
        "base": {"abi"},
        "cuda_base": {"abi", "base"},
        "radix_cache": {"base"},
        "kernels_elem": {"base", "cuda_base"},
        "engram": {"abi", "base"},
        "tokenizer_tools": {"base"},
        "storage": {"abi", "base", "cuda_base"},
        "comm": {"base", "cuda_base", "kernels_elem"},
        "kernels": {"abi", "base", "cuda_base", "kernels_elem", "storage"},
        "quantizer": {"base", "cuda_base"},
        "model": {"abi", "base", "cuda_base", "radix_cache", "storage", "comm", "engram", "kernels"},
        "cluster_control": {"base", "cuda_base", "comm", "model"},
        "http_server": {"base", "cuda_base", "radix_cache", "comm", "model", "tokenizer_tools", "cluster_control"},
    }

    patterns = [
        "engine/include/spark/*",
        "engine/src/**/*.cpp",
        "engine/src/**/*.cu",
        "engine/src/**/*.cuh",
        "engine/src/**/*.hpp",
        "engine/src/**/*.h",
    ]
    files: list[str] = []
    for pat in patterns:
        files.extend(glob.glob(str(ROOT / pat), recursive=True))

    edges: dict[str, set[str]] = defaultdict(set)
    errors: list[str] = []
    inc_re = re.compile(r'^\s*#include\s+([<"])([^">]+)[">]')

    for f in sorted(set(files)):
        if os.path.isdir(f):
            continue
        rel = _rel(f)
        u = _mod_of(rel)
        if u == "unknown":
            errors.append(f"{rel}: unclassified engine source/header (register its layer in scripts/arch_gate.py)")
            continue
        if u == "app":
            continue
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                m = inc_re.match(line)
                if not m:
                    continue
                delim, inc = m.group(1), m.group(2)
                resolved = _resolve_repo_header(rel, inc)
                if resolved is None:
                    # System/external angle-bracket header
                    if delim == '"':
                        v = _mod_of(inc)
                        if v == "unknown":
                            errors.append(f'{rel}:{lineno}: unresolved local include "{inc}"')
                    continue
                v = _mod_of(resolved)
                if v == "unknown":
                    errors.append(f"{rel}:{lineno}: include `{inc}` resolved to unclassified `{resolved}`")
                    continue
                if v == u:
                    continue
                if v == "app":
                    errors.append(f"{rel}:{lineno}: library module `{u}` must not include app file `{resolved}`")
                    continue
                edges[u].add(v)
                if v not in allowed.get(u, set()):
                    close_delim = ">" if delim == "<" else '"'
                    errors.append(f"{rel}:{lineno}: forbidden layer edge `{u} -> {v}` via `#include {delim}{inc}{close_delim}`")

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
    """Gate 2: All spark_base sources (parsed from CMakeLists.txt), transitive headers, and repacker must have zero CUDA."""
    errors: list[str] = []
    cm_path = ROOT / "engine/CMakeLists.txt"
    cm_txt = cm_path.read_text(encoding="utf-8")
    m = re.search(r"add_library\s*\(\s*spark_base\s+STATIC\s+([^)]+)\)", cm_txt, re.S)
    if not m:
        return ["engine/CMakeLists.txt: could not locate `add_library(spark_base STATIC ...)`"]

    seeds: list[str] = [
        "engine/include/spark/spkw_abi.hpp",
        "engine/include/spark/config.hpp",
        "engine/include/spark/log.hpp",
        "engine/include/spark/json_lite.hpp",
        "engine/include/spark/runtime_config.hpp",
        "engine/include/spark/engram.hpp",
        "engine/include/spark/radix_cache.hpp",
        "engine/include/spark/suffix_cache.hpp",
        "engine/include/spark/tokenizer.hpp",
        "engine/include/spark/tool_parser.hpp",
        "engine/include/spark/constrained_decoder.hpp",
        "engine/include/spark/exl3_quant_capi.h",
        "tools/quantizer/repack_ep_to_tp.cpp",
    ]
    for tok in m.group(1).split():
        tok = tok.strip()
        if tok and not tok.startswith("#"):
            seeds.append(f"engine/{tok}")

    forbidden_re = re.compile(
        r"^(?:"
        r"cuda.*|nvfunctional|mma\.h|cooperative_groups.*|"
        r".*\.cuh|"
        r"spark/(?:memory|spkw_format|model|vision|server|comm|cluster_control)\.hpp"
        r")$"
    )
    inc_re = re.compile(r'^\s*#include\s+[<"]([^">]+)[">]')

    visited: set[str] = set()
    queue: list[str] = list(dict.fromkeys(seeds))
    while queue:
        rel = queue.pop(0)
        if rel in visited:
            continue
        visited.add(rel)
        fp = ROOT / rel
        if not fp.exists():
            errors.append(f"missing expected pure-CPU file: {rel}")
            continue
        with open(fp, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                im = inc_re.match(line)
                if not im:
                    continue
                inc = im.group(1).replace("\\", "/")
                if forbidden_re.match(inc):
                    errors.append(f"{rel}:{lineno}: pure-CPU file includes forbidden CUDA/upper-layer header `{inc}`")
                    continue
                resolved = _resolve_repo_header(rel, inc)
                if resolved is not None:
                    if forbidden_re.match(resolved) or resolved.endswith(".cuh"):
                        errors.append(
                            f"{rel}:{lineno}: pure-CPU file transitively includes forbidden header `{resolved}`"
                        )
                    elif resolved not in visited:
                        queue.append(resolved)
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
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                code = line.split("//", 1)[0]
                if getenv_re.search(code):
                    errors.append(f"{rel}:{lineno}: direct getenv() outside {allowed_file}")
    return errors


def _cpp_struct_to_pack_tokens(abi_txt: str, struct_name: str) -> list[str] | None:
    m = re.search(rf"struct\s+{struct_name}\s*\{{([^}}]+)\}};", abi_txt, re.S)
    if not m:
        return None
    type_map = {
        "char": "s",
        "uint32_t": "I",
        "int32_t": "i",
        "uint64_t": "Q",
        "int64_t": "q",
    }
    tokens: list[str] = []
    for raw_line in m.group(1).splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        fm = re.match(r"^(\w+)\s+\w+(?:\[(\d+)\])?\s*;$", line)
        if not fm:
            return None
        ctype, arr_n = fm.group(1), fm.group(2)
        code = type_map.get(ctype)
        if code is None:
            return None
        cnt = int(arr_n) if arr_n else 1
        if code == "s":
            tokens.append(f"{cnt}s")
        else:
            tokens.extend([code] * cnt)
    return tokens


def _expand_py_fmt_tokens(fmt: str) -> list[str]:
    if not fmt.startswith("<"):
        return [fmt]
    tokens: list[str] = []
    for m in re.finditer(r"(\d*)([a-zA-Z])", fmt[1:]):
        cnt_s, code = m.group(1), m.group(2)
        cnt = int(cnt_s) if cnt_s else 1
        if code == "s":
            tokens.append(f"{cnt}s")
        else:
            tokens.extend([code] * cnt)
    return tokens


def _parse_cpp_enum(txt: str, enum_name: str) -> dict[str, int]:
    m = re.search(rf"enum\s+class\s+{enum_name}\s*(?::\s*\w+)?\s*\{{([^}}]+)\}}", txt, re.S)
    if not m:
        return {}
    out: dict[str, int] = {}
    for raw in m.group(1).splitlines():
        line = raw.split("//", 1)[0].strip().rstrip(",")
        if not line:
            continue
        em = re.match(r"^(\w+)\s*=\s*(\d+)$", line)
        if em:
            out[em.group(1)] = int(em.group(2))
    return out


def _parse_py_int_enum(py_txt: str, class_name: str) -> dict[str, int]:
    tree = ast.parse(py_txt)
    out: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, int)
                ):
                    out[stmt.targets[0].id] = int(stmt.value.value)
    return out


def gate4_single_source_abi() -> list[str]:
    """Gate 4: Binary container structs/enums (.spkw/.spko/.spke) and libspark_quant C-ABI match field-for-field."""
    errors: list[str] = []

    struct_re = re.compile(r"^\s*struct\s+(SpkwHeader|SpkwTensorEntry|SpkoHeader|SpkeHeader)\s*\{")
    scan_files = glob.glob(str(ROOT / "engine/**/*.[ch]*"), recursive=True) + glob.glob(
        str(ROOT / "tools/**/*.[ch]*"), recursive=True
    )
    for f in sorted(set(scan_files)):
        rel = _rel(f)
        if rel == "engine/include/spark/spkw_abi.hpp":
            continue
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                m = struct_re.match(line)
                if m:
                    errors.append(
                        f"{rel}:{lineno}: duplicated binary ABI struct `{m.group(1)}` (must include spark/spkw_abi.hpp)"
                    )

    abi_txt = (ROOT / "engine/include/spark/spkw_abi.hpp").read_text(encoding="utf-8")
    cfg_txt = (ROOT / "engine/include/spark/config.hpp").read_text(encoding="utf-8")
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
        py_fmt = py_fmts[py_name]
        if not py_fmt.startswith("<"):
            errors.append(f"tools/common/spkw_io.py {py_name} must force little-endian `<` prefix, got `{py_fmt}`")
        py_sz = struct.calcsize(py_fmt)
        if cpp_sizes[cpp_name] != py_sz:
            errors.append(f"ABI size drift: C++ sizeof({cpp_name})={cpp_sizes[cpp_name]} vs Python {py_name}={py_sz}")
        cpp_tokens = _cpp_struct_to_pack_tokens(abi_txt, cpp_name)
        py_tokens = _expand_py_fmt_tokens(py_fmt)
        if cpp_tokens is None:
            errors.append(f"spkw_abi.hpp: failed to parse exact field layout of `{cpp_name}`")
        elif cpp_tokens != py_tokens:
            errors.append(
                f"ABI field-type drift on {cpp_name}: C++ fields={cpp_tokens} vs Python {py_name}={py_tokens}"
            )

    cpp_dtypes = _parse_cpp_enum(abi_txt, "TensorDType")
    py_dtypes = _parse_py_int_enum(py_txt, "TensorDType")
    if not cpp_dtypes or cpp_dtypes != py_dtypes:
        errors.append(f"TensorDType enum drift: C++={cpp_dtypes} vs Python={py_dtypes}")

    cpp_pmodes = _parse_cpp_enum(cfg_txt, "ParallelMode")
    py_pmodes = _parse_py_int_enum(py_txt, "ParallelMode")
    if not cpp_pmodes or cpp_pmodes != py_pmodes:
        errors.append(f"ParallelMode enum drift: C++={cpp_pmodes} vs Python={py_pmodes}")

    capi_re = re.compile(r'extern\s+"C"\s+.*spark_exl3_quantize_')
    for f in sorted(set(scan_files)):
        rel = _rel(f)
        if rel in ("engine/include/spark/exl3_quant_capi.h", "engine/src/quantizer/exl3_cuda_quant.cu"):
            continue
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                if capi_re.search(line):
                    errors.append(
                        f'{rel}:{lineno}: hand-written extern "C" declaration (must include spark/exl3_quant_capi.h)'
                    )

    return errors


def gate5_no_fast_math() -> list[str]:
    """Gate 5: Never enable fast-math / FTZ / approx-div flags (breaks eps=1e-20 & FP64 RoPE parity)."""
    errors: list[str] = []
    bad_re = re.compile(
        r"(--use_fast_math|-use_fast_math|-ffast-math|-Ofast\b|--ftz\s*=\s*true|--prec-div\s*=\s*false|--prec-sqrt\s*=\s*false)"
    )
    targets = [
        ROOT / "engine/CMakeLists.txt",
        ROOT / "engine/CMakePresets.json",
        *[Path(p) for p in sorted(glob.glob(str(ROOT / "scripts/*.sh")))],
    ]
    for fp in targets:
        if not fp.exists():
            continue
        rel = _rel(fp)
        for lineno, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if bad_re.search(code):
                errors.append(f"{rel}:{lineno}: forbidden fast-math flag `{code.strip()}`")
    return errors


def _is_sys_path_mut(call: ast.Call, names: set[str]) -> bool:
    fn = call.func
    return (
        isinstance(fn, ast.Attribute)
        and fn.attr in names
        and isinstance(fn.value, ast.Attribute)
        and fn.value.attr == "path"
        and isinstance(fn.value.value, ast.Name)
        and fn.value.value.id == "sys"
    )


def gate6_python_domain_isolation() -> list[str]:
    """Gate 6: tools/abliterate must not import tools.quantizer; AST-verified cleanup on any sys.path mutation."""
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
                        errors.append(
                            f"{rel}:{node.lineno}: abliterate imports `{alias.name}` (use `tools.common.*` instead)"
                        )

    for f in sorted(glob.glob(str(ROOT / "tools/**/*.py"), recursive=True)):
        rel = _rel(f)
        if "/tests/" in rel:
            continue
        tree = ast.parse(Path(f).read_text(encoding="utf-8"), filename=rel)
        all_muts: list[ast.Call] = [
            n for n in ast.walk(tree) if isinstance(n, ast.Call) and _is_sys_path_mut(n, {"insert", "append"})
        ]
        if not all_muts:
            continue
        guarded_muts: set[int] = set()
        for parent in ast.walk(tree):
            for field_val in ast.iter_fields(parent):
                stmts = field_val[1]
                if not isinstance(stmts, list) or not all(isinstance(x, ast.stmt) for x in stmts):
                    continue
                for idx, stmt in enumerate(stmts):
                    if isinstance(stmt, ast.Try) and stmt.finalbody:
                        has_cleanup = any(
                            isinstance(sub, ast.Call) and _is_sys_path_mut(sub, {"remove", "pop"})
                            for fstmt in stmt.finalbody
                            for sub in ast.walk(fstmt)
                        )
                        if has_cleanup:
                            scope_stmts = list(stmt.body)
                            if idx > 0:
                                scope_stmts.append(stmts[idx - 1])
                            for s in scope_stmts:
                                for sub in ast.walk(s):
                                    if isinstance(sub, ast.Call) and _is_sys_path_mut(sub, {"insert", "append"}):
                                        guarded_muts.add(id(sub))
        for call in all_muts:
            if id(call) not in guarded_muts:
                errors.append(
                    f"{rel}:{call.lineno}: sys.path.{call.func.attr}() outside try...finally sys.path cleanup"  # type: ignore[attr-defined]
                )
    return errors


def gate7_cmake_layered_targets() -> list[str]:
    """Gate 7: engine/CMakeLists.txt must enforce 7 layered static libraries and keep IBVERBS/ZLIB strictly PRIVATE."""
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

    if re.search(r"target_link_libraries\s*\([^)]*(?:PUBLIC|INTERFACE)[^)]*IBVERBS_LIBRARY", cm, re.S):
        errors.append("engine/CMakeLists.txt: IBVERBS_LIBRARY must be PRIVATE to spark_comm, not PUBLIC/INTERFACE")
    if re.search(r"target_link_libraries\s*\([^)]*(?:PUBLIC|INTERFACE)[^)]*ZLIB::ZLIB", cm, re.S):
        errors.append("engine/CMakeLists.txt: ZLIB::ZLIB must be PRIVATE to spark_model, not PUBLIC/INTERFACE")

    return errors


def gate8_public_repo_sanitization() -> list[str]:
    """Gate 8: Zero private LAN IPv4s (192.168.*.*) or internal cluster hostnames in public repository files."""
    errors: list[str] = []
    # Constructed without literal self-match so arch_gate.py scans itself cleanly too.
    lan_ip_re = re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")
    host_re = re.compile(r"\bspark" + r"(?:50|244|85)\b", re.I)

    scan_roots = [
        "README.md",
        "AGENTS.md",
        "pyproject.toml",
        "wing.config.yaml",
        ".gitea",
        ".githooks",
        ".claude/skills/spark-lang-dev",
        "benchmarks",
        "engine",
        "tools",
        "scripts",
        "web",
        "docs",
        "openspec",
    ]
    skip_dirs = {"build", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", ".ckpt_cache"}
    text_exts = {
        ".md",
        ".txt",
        ".py",
        ".sh",
        ".cpp",
        ".hpp",
        ".h",
        ".cu",
        ".cuh",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".html",
        ".js",
        ".css",
        ".cmake",
    }

    candidates: list[Path] = []
    for item in scan_roots:
        p = ROOT / item
        if p.is_file():
            candidates.append(p)
        elif p.is_dir():
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames[:] = [d for d in dirnames if d not in skip_dirs]
                for fn in filenames:
                    fp = Path(dirpath) / fn
                    if fp.suffix.lower() in text_exts or fn in ("CMakeLists.txt", "pre-commit", "pre-push"):
                        candidates.append(fp)

    for fp in sorted(set(candidates)):
        rel = _rel(fp)
        try:
            lines = fp.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(lines, 1):
            m_ip = lan_ip_re.search(line)
            if m_ip:
                errors.append(f"{rel}:{lineno}: private LAN IP `{m_ip.group(0)}` forbidden in public repo")
            m_host = host_re.search(line)
            if m_host:
                errors.append(f"{rel}:{lineno}: internal hostname `{m_host.group(0)}` forbidden in public repo")

    return errors


def gate9_runtime_config_doc_sync() -> list[str]:
    """Gate 9: Bidirectional 100% sync between RuntimeConfig SPARK_* env vars and docs/runbooks/README.md."""
    errors: list[str] = []
    rc_path = ROOT / "engine/src/runtime_config.cpp"
    rb_path = ROOT / "docs/runbooks/README.md"
    if not rc_path.is_file():
        return ["missing engine/src/runtime_config.cpp"]
    if not rb_path.is_file():
        return ["missing docs/runbooks/README.md"]

    rc_txt = rc_path.read_text(encoding="utf-8")
    rb_txt = rb_path.read_text(encoding="utf-8")

    code_vars = set(re.findall(r'"(SPARK_[A-Z0-9_]+)"', rc_txt))
    doc_vars = set(re.findall(r"\|\s*`(SPARK_[A-Z0-9_]+)`\s*\|", rb_txt))

    for v in sorted(code_vars - doc_vars):
        errors.append(
            f"engine/src/runtime_config.cpp: env var `{v}` is undocumented in docs/runbooks/README.md table"
        )
    for v in sorted(doc_vars - code_vars):
        errors.append(
            f"docs/runbooks/README.md: documented env var `{v}` does not exist in engine/src/runtime_config.cpp"
        )
    return errors


def _parse_frontmatter_applies_to(md_path: Path) -> list[str]:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return []
    patterns: list[str] = []
    in_applies = False
    for line in lines[1:]:
        s = line.strip()
        if s == "---":
            break
        if re.match(r"^applies_to\s*:\s*$", line):
            in_applies = True
            continue
        if in_applies:
            m = re.match(r"^\s*-\s+(.+?)\s*$", line)
            if m:
                patterns.append(m.group(1).strip("'\""))
            elif not line.startswith(" ") and not line.startswith("\t"):
                in_applies = False
    return patterns


def _matches_repo_glob(rel_path: str, pattern: str) -> bool:
    pat = pattern.replace("\\", "/").strip("/")
    if pat.endswith("/**"):
        prefix = pat[:-3]
        return rel_path == prefix or rel_path.startswith(prefix + "/")
    return fnmatch.fnmatchcase(rel_path, pat)


def gate10_l2_encapsulation_and_coverage() -> list[str]:
    """Gate 10: L2 submodule private header encapsulation & 100% domain applies_to production file coverage."""
    errors: list[str] = []

    # 1. Submodule private headers under engine/src/<submod>/*.{hpp,h,cuh} must never leak outside <submod>.
    inc_re = re.compile(r'^\s*#include\s+[<"]([^">]+)[">]')
    engine_files: list[str] = []
    for pat in (
        "engine/include/**/*",
        "engine/src/**/*.cpp",
        "engine/src/**/*.cu",
        "engine/src/**/*.cuh",
        "engine/src/**/*.hpp",
        "engine/src/**/*.h",
    ):
        engine_files.extend(glob.glob(str(ROOT / pat), recursive=True))

    for f in sorted(set(engine_files)):
        if not os.path.isfile(f):
            continue
        rel = _rel(f)
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for lineno, line in enumerate(fh, 1):
                m = inc_re.match(line)
                if not m:
                    continue
                resolved = _resolve_repo_header(rel, m.group(1))
                if resolved is None or not resolved.startswith("engine/src/"):
                    continue
                parts = resolved.split("/")
                # engine/src/<submod>/<header> has >= 4 segments; top-level app helpers like engine/src/bench_runner.hpp have 3.
                if resolved == "engine/src/spkw_internal.hpp" and not rel.startswith("engine/src/spkw_"):
                    errors.append(
                        f"{rel}:{lineno}: cross-module leak of private storage header `{resolved}` "
                        f"(only `engine/src/spkw_*` may include it)"
                    )
                elif len(parts) >= 4:
                    owner_prefix = f"engine/src/{parts[2]}/"
                    if not rel.startswith(owner_prefix):
                        errors.append(
                            f"{rel}:{lineno}: cross-module leak of private internal header `{resolved}` "
                            f"(only `{owner_prefix}*` or white-box tests may include it)"
                        )

    # 2. Every production header/source in engine/include, engine/src, and tools/{common,quantizer,abliterate}
    #    must be covered by at least one L2 domain's docs/domain/*/rules.md applies_to contract.
    domain_rules = sorted(glob.glob(str(ROOT / "docs/domain/*/rules.md")))
    if not domain_rules:
        errors.append("docs/domain/*/rules.md: no L2 domain rules found")
        return errors

    all_patterns: list[str] = []
    for rf in domain_rules:
        pats = _parse_frontmatter_applies_to(Path(rf))
        if not pats:
            errors.append(f"{_rel(rf)}: missing `applies_to` list in frontmatter")
        all_patterns.extend(pats)

    prod_globs = (
        "engine/include/spark/*",
        "engine/src/**/*.cpp",
        "engine/src/**/*.cu",
        "engine/src/**/*.cuh",
        "engine/src/**/*.hpp",
        "engine/src/**/*.h",
        "tools/common/*.py",
        "tools/quantizer/*.py",
        "tools/quantizer/*.cpp",
        "tools/abliterate/*.py",
    )
    prod_files: set[str] = set()
    for pg in prod_globs:
        for hit in glob.glob(str(ROOT / pg), recursive=True):
            if os.path.isfile(hit) and "__pycache__" not in hit:
                prod_files.add(_rel(hit))

    for rel in sorted(prod_files):
        if not any(_matches_repo_glob(rel, pat) for pat in all_patterns):
            errors.append(f"{rel}: orphan production file not covered by any docs/domain/*/rules.md `applies_to`")

    return errors


def gate11_l3_code_hygiene_ratchet() -> list[str]:
    """Gate 11: L3 micro-hygiene (dangerous APIs, kernel naming, dual-track file/function line monotonic ratchet)."""
    gate_path = ROOT / "scripts/code_style_gate.py"
    if not gate_path.is_file():
        return ["missing scripts/code_style_gate.py"]
    spec = importlib.util.spec_from_file_location("spark_code_style_gate", gate_path)
    if spec is None or spec.loader is None:
        return ["failed to load scripts/code_style_gate.py"]
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.run_all_l3_checks(tighten=False, init_baseline=False))


def main() -> int:
    gates = [
        ("Gate 1: C++ Acyclic Layered Module DAG", gate1_cpp_module_dag),
        ("Gate 2: Pure-CPU Zero-CUDA Isolation", gate2_pure_cpu_zero_cuda),
        ("Gate 3: Single std::getenv() Entry Point", gate3_single_getenv_entrypoint),
        ("Gate 4: Single-Source Binary ABI & C-ABI", gate4_single_source_abi),
        ("Gate 5: No Fast-Math / FTZ Flags", gate5_no_fast_math),
        ("Gate 6: Python Tools Domain Isolation", gate6_python_domain_isolation),
        ("Gate 7: CMake 7-Layer Static Library DAG", gate7_cmake_layered_targets),
        ("Gate 8: Public Repo Sanitization (No LAN IPs/Hosts)", gate8_public_repo_sanitization),
        ("Gate 9: RuntimeConfig SPARK_* <-> Runbook Doc Sync", gate9_runtime_config_doc_sync),
        ("Gate 10: L2 Private Header Encapsulation & Domain Coverage", gate10_l2_encapsulation_and_coverage),
        ("Gate 11: L3 Code Micro-Hygiene & Monotonic Debt Ratchet", gate11_l3_code_hygiene_ratchet),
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
    print(f"\nAll {len(gates)} Architecture Hard Gates PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
