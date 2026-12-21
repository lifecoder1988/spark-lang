#!/usr/bin/env python3
"""Gate 3 Silicon, Roofline & PTX Zero-Spill Ratchet Gate for DGX Spark GB10 (sm_121a).

Enforces ADR-0006 Gate 3 hardware ratchets against `benchmarks/baselines/gb10_roofline.json`:
  1. `--schema-check`: Validates baseline JSON schema, memory ceilings (<=104/112 GiB), and KL<=0.02 guard.
  2. `--check-ptx-log <build.log>`: Parses `nvcc -Xptxas=-v` output and fails if any sm_121a kernel
     has non-zero spill stores/loads or if required hot Roofline kernels are missing from build output.
  3. `--check-bench-log <bench.log>`: Parses `spark-layer-bench` cold-DRAM TP=3 output and fails if
     any kernel regresses beyond `baseline_us_per_layer * (1 + max_regression_pct / 100)` or drops below `min_gbps`.
  4. `--tighten-bench <bench.log>`: Monotonically ratchets `baseline_us_per_layer` downward when hardware improves.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = ROOT / "benchmarks/baselines/gb10_roofline.json"

PTX_ENTRY_RE = re.compile(r"ptxas info\s*:\s*Compiling entry function '([^']+)' for '([^']+)'")
PTX_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
PTX_REGS_RE = re.compile(r"ptxas info\s*:\s*Used\s+(\d+)\s+registers")

TP3_BENCH_RE = re.compile(
    r"\[TP3\s+M=(\d+)\]\s+([^:]+?)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*us/L\s*"
    r"\([0-9]+(?:\.[0-9]+)?\s*ms/40L,\s*([0-9]+(?:\.[0-9]+)?)\s*GB/s\)"
)


def load_baseline(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Gate 3 baseline JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_schema(data: dict) -> list[str]:
    errors: list[str] = []
    if data.get("schema_version") != 1:
        errors.append(f"Unsupported schema_version: {data.get('schema_version')}")

    hw = data.get("hardware_target", {})
    if hw.get("cuda_arch") != "sm_121a":
        errors.append(f"hardware_target.cuda_arch must be 'sm_121a', got {hw.get('cuda_arch')!r}")

    guards = data.get("memory_and_quality_guards", {})
    if float(guards.get("max_resident_weights_gib", 999)) > 104.0:
        errors.append("max_resident_weights_gib exceeds 104.0 GiB hard constraint")
    if float(guards.get("max_peak_rss_gib", 999)) > 112.0:
        errors.append("max_peak_rss_gib exceeds 112.0 GiB hard constraint")
    if float(guards.get("max_abliteration_kl_divergence", 1.0)) > 0.02:
        errors.append("max_abliteration_kl_divergence exceeds 0.02 hard constraint")

    ptx = data.get("ptx_zero_spill_policy", {})
    if int(ptx.get("max_spill_stores_bytes", -1)) != 0 or int(ptx.get("max_spill_loads_bytes", -1)) != 0:
        errors.append("ptx_zero_spill_policy must enforce 0 spill stores and 0 spill loads")
    if not ptx.get("required_kernel_substrings"):
        errors.append("ptx_zero_spill_policy.required_kernel_substrings must be non-empty")

    roof = data.get("tp3_cold_dram_roofline", {})
    metrics = roof.get("metrics", {})
    if not isinstance(metrics, dict) or len(metrics) < 10:
        errors.append("tp3_cold_dram_roofline.metrics must define all TP=3 Decode & Prefill anchors")
    else:
        for key, spec in metrics.items():
            if float(spec.get("baseline_us_per_layer", 0)) <= 0:
                errors.append(f"metric '{key}' has non-positive baseline_us_per_layer")
            if float(spec.get("min_gbps", 0)) <= 0:
                errors.append(f"metric '{key}' has non-positive min_gbps")
    return errors


def check_ptx_log(data: dict, log_path: Path) -> tuple[list[str], int]:
    errors: list[str] = []
    if not log_path.is_file():
        return [f"PTX build log not found: {log_path}"], 0

    policy = data["ptx_zero_spill_policy"]
    max_stores = int(policy["max_spill_stores_bytes"])
    max_loads = int(policy["max_spill_loads_bytes"])
    req_subs: list[str] = list(policy["required_kernel_substrings"])

    cur_fn: str | None = None
    cur_arch: str | None = None
    seen_kernels: dict[str, tuple[int, int, int]] = {}

    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m_ent = PTX_ENTRY_RE.search(line)
        if m_ent:
            cur_fn, cur_arch = m_ent.group(1), m_ent.group(2)
            continue
        m_sp = PTX_SPILL_RE.search(line)
        if m_sp and cur_fn is not None:
            stack_b, st_b, ld_b = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
            seen_kernels[cur_fn] = (stack_b, st_b, ld_b)
            # Enforce zero register spilling on every required hot Roofline kernel (and flag any sm_121a spill).
            is_required = any(sub in cur_fn for sub in req_subs)
            if is_required and (st_b > max_stores or ld_b > max_loads):
                errors.append(
                    f"PTX spill detected in hot kernel '{cur_fn}' ({cur_arch}): "
                    f"{st_b}B spill stores, {ld_b}B spill loads (allowed 0B)"
                )
            elif st_b > 0 or ld_b > 0:
                errors.append(
                    f"PTX spill detected in kernel '{cur_fn}' ({cur_arch}): "
                    f"{st_b}B spill stores, {ld_b}B spill loads"
                )
            continue
        m_reg = PTX_REGS_RE.search(line)
        if m_reg and cur_fn is not None:
            cur_fn = None

    if not seen_kernels:
        errors.append(
            f"{log_path}: zero ptxas kernel entries parsed (compile cleanly with -DCMAKE_CUDA_FLAGS='-Xptxas=-v')"
        )
        return errors, 0

    for sub in req_subs:
        if not any(sub in fn for fn in seen_kernels):
            errors.append(f"Required hot Roofline kernel matching '{sub}' not found in PTX build log")

    return errors, len(seen_kernels)


def parse_bench_metrics(log_path: Path) -> dict[str, tuple[float, float]]:
    found: dict[str, tuple[float, float]] = {}
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = TP3_BENCH_RE.search(line)
        if m:
            m_val, tag, us, gbps = m.group(1), m.group(2).strip(), float(m.group(3)), float(m.group(4))
            found[f"M={m_val}::{tag}"] = (us, gbps)
    return found


def check_or_tighten_bench(
    data: dict,
    log_path: Path,
    baseline_path: Path,
    override_reg_pct: float | None,
    tighten: bool,
) -> tuple[list[str], int]:
    if not log_path.is_file():
        return [f"Benchmark log not found: {log_path}"], 0

    parsed = parse_bench_metrics(log_path)
    roof = data["tp3_cold_dram_roofline"]
    reg_pct = float(override_reg_pct if override_reg_pct is not None else roof.get("max_regression_pct", 6.0))
    metrics: dict[str, dict] = roof["metrics"]
    errors: list[str] = []

    for key, spec in metrics.items():
        if key not in parsed:
            errors.append(f"Missing TP=3 Roofline benchmark anchor '{key}' in {log_path}")
            continue
        meas_us, meas_gbps = parsed[key]
        base_us = float(spec["baseline_us_per_layer"])
        max_allowed_us = base_us * (1.0 + reg_pct / 100.0)
        min_gbps = float(spec["min_gbps"])
        if meas_us > max_allowed_us:
            errors.append(
                f"Roofline latency regression on '{key}': measured {meas_us:.2f} us/L > "
                f"allowed {max_allowed_us:.2f} us/L (baseline {base_us:.2f} us/L + {reg_pct:.1f}%)"
            )
        if meas_gbps < min_gbps:
            errors.append(
                f"Roofline bandwidth drop on '{key}': measured {meas_gbps:.1f} GB/s < floor {min_gbps:.1f} GB/s"
            )
        if tighten and meas_us < base_us:
            spec["baseline_us_per_layer"] = round(meas_us, 2)

    if tighten and not errors:
        baseline_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return errors, len(parsed)


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 3 GB10 PTX Zero-Spill & Cold-DRAM Roofline Ratchet Gate")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="Path to gb10_roofline.json")
    ap.add_argument("--schema-check", action="store_true", help="Validate baseline JSON schema and hard ceilings")
    ap.add_argument("--check-ptx-log", type=Path, help="Verify 0 register spills across nvcc -Xptxas=-v build log")
    ap.add_argument("--check-bench-log", type=Path, help="Verify cold-DRAM TP=3 benchmark log against Roofline ratchet")
    ap.add_argument("--tighten-bench", type=Path, help="Monotonically tighten baseline_us_per_layer from GB10 run")
    ap.add_argument("--max-regression-pct", type=float, default=None, help="Override allowed latency regression %")
    args = ap.parse_args()

    if not any([args.schema_check, args.check_ptx_log, args.check_bench_log, args.tighten_bench]):
        args.schema_check = True

    try:
        data = load_baseline(args.baseline)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] Gate 3 baseline load error: {exc}", file=sys.stderr)
        return 1

    all_errors = check_schema(data)
    summary_parts: list[str] = ["schema OK"]

    if args.check_ptx_log:
        ptx_errs, n_k = check_ptx_log(data, args.check_ptx_log)
        all_errors.extend(ptx_errs)
        summary_parts.append(f"PTX 0-spill verified across {n_k} sm_121a kernels")

    bench_target = args.tighten_bench or args.check_bench_log
    if bench_target:
        b_errs, n_m = check_or_tighten_bench(
            data,
            bench_target,
            args.baseline,
            args.max_regression_pct,
            tighten=bool(args.tighten_bench),
        )
        all_errors.extend(b_errs)
        mode_s = "tightened" if args.tighten_bench else "verified"
        summary_parts.append(f"Cold-DRAM Roofline {mode_s} across {n_m} anchors")

    if all_errors:
        print(f"[FAIL] Gate 3 GB10 Silicon Ratchet Gate ({len(all_errors)} violation(s)):")
        for e in all_errors:
            print(f"  - {e}")
        return 1

    print(f"[PASS] Gate 3 GB10 Silicon Ratchet Gate ({'; '.join(summary_parts)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
