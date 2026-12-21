"""Build portable .spko v1 abliteration overlay targeting DeepSeek-V4.1-Flash-1214 wo_b weights.

Hard constraints enforced:
  - ONLY touches `layers.{L}.attn.wo_b.weight` (and optional `shared_experts.w2` if explicitly enabled).
  - NEVER touches 543.58B routed MoE experts or `mtp.*` DSpark weights.
  - Enforces finite `kl_measured` in `[0.0, kl_limit]` unless `allow_unverified_kl=True` is explicitly set.
  - Verifies per-tensor FP32 column L2 norm drift < 1e-4 and records both FP32 and post-MXFP8 metrics.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np

from tools.abliterate.orthogonalize import (
    dequant_mxfp8_ue8m0,
    norm_preserving_orthogonalize,
    quantize_mxfp8_ue8m0,
)
from tools.common.spkw_io import TensorDType, TensorRecord, write_spko


def _validate_kl_measured(
    kl_measured: float | None,
    kl_limit: float,
    allow_unverified_kl: bool,
) -> float | None:
    if kl_measured is None:
        if not allow_unverified_kl:
            raise ValueError(
                "kl_measured is required to build a .spko overlay "
                "(pass allow_unverified_kl=True only for explicit debug tests)"
            )
        return None
    kl_val = float(kl_measured)
    if not math.isfinite(kl_val) or kl_val < 0.0:
        raise ValueError(f"kl_measured must be a finite float >= 0.0, got {kl_measured!r}")
    if kl_val > kl_limit:
        raise RuntimeError(
            f"Abliteration KL divergence {kl_val:.6f} exceeds hard limit {kl_limit:.6f}!"
        )
    return kl_val


def _orthonormal_direction_basis(lid: int, name: str, r: np.ndarray) -> np.ndarray:
    if r.ndim == 1:
        r_f64 = r.astype(np.float64)
        r_norm = float(np.linalg.norm(r_f64))
        if r_norm <= 1e-12:
            raise ValueError(f"Layer {lid} ({name}) direction norm is near zero")
        return (r_f64 / r_norm)[None, :].astype(np.float32)
    q_t, _ = np.linalg.qr(r.astype(np.float64).T, mode="reduced")
    return q_t.T.astype(np.float32)


def _orthogonalize_and_pack_tensor(
    lid: int,
    name: str,
    w_orig: np.ndarray,
    r: np.ndarray,
    eff_alpha: float,
    eff_preserve_col_norm: bool,
    as_mxfp8: bool,
) -> tuple[TensorRecord, dict[str, Any]]:
    w_mod, fp32_rel_drift = norm_preserving_orthogonalize(
        w_orig, r, alpha=eff_alpha, preserve_col_norm=eff_preserve_col_norm
    )
    if eff_preserve_col_norm and fp32_rel_drift >= 1e-4:
        raise RuntimeError(
            f"Layer {lid} ({name}) column norm drift {fp32_rel_drift:.2e} violated hard constraint (<1e-4)"
        )

    r_basis = _orthonormal_direction_basis(lid, name, r)
    orig_norms = np.linalg.norm(w_orig.astype(np.float64), axis=0, keepdims=True)
    safe_orig = np.where(orig_norms > 1e-12, orig_norms, 1.0)
    before_proj = float(np.linalg.norm(r_basis @ w_orig))
    fp32_after_proj = float(np.linalg.norm(r_basis @ w_mod))

    if as_mxfp8:
        q_u8, s_u8 = quantize_mxfp8_ue8m0(w_mod, block_size=32)
        w_rec = dequant_mxfp8_ue8m0(q_u8, s_u8, block_size=32)
        q_mse = float(np.mean((w_mod - w_rec) ** 2))
        rec_norms = np.linalg.norm(w_rec.astype(np.float64), axis=0, keepdims=True)
        mxfp8_drift_arr = np.where(orig_norms > 1e-12, np.abs(rec_norms - orig_norms) / safe_orig, 0.0)
        mxfp8_rel_drift = float(np.max(mxfp8_drift_arr)) if mxfp8_drift_arr.size > 0 else 0.0
        mxfp8_after_proj = float(np.linalg.norm(r_basis @ w_rec))
        rec = TensorRecord(
            name=name,
            dtype=TensorDType.MXFP8_UE8M0,
            shape=tuple(w_mod.shape),
            data=q_u8.tobytes(),
            scale=s_u8.tobytes(),
            bpw_x100=825,
        )
    else:
        q_mse = 0.0
        mxfp8_rel_drift = fp32_rel_drift
        mxfp8_after_proj = fp32_after_proj
        rec = TensorRecord(
            name=name,
            dtype=TensorDType.FP32,
            shape=tuple(w_mod.shape),
            data=np.ascontiguousarray(w_mod).tobytes(),
            bpw_x100=3200,
        )

    stats = {
        "tensor": name,
        "shape": list(w_mod.shape),
        "cone_rank": int(r_basis.shape[0]),
        "alpha": eff_alpha,
        "fp32_col_norm_rel_drift": fp32_rel_drift,
        "col_norm_rel_drift": fp32_rel_drift,
        "row_norm_rel_drift": fp32_rel_drift,
        "mxfp8_col_norm_rel_drift": mxfp8_rel_drift,
        "refusal_proj_before": before_proj,
        "refusal_proj_after": fp32_after_proj,
        "mxfp8_refusal_proj_after": mxfp8_after_proj,
        "mxfp8_requant_mse": q_mse,
    }
    return rec, stats


def build_wo_b_overlay_from_tensors(
    wo_b_weights: dict[int, np.ndarray],
    directions: dict[int, np.ndarray],
    out_spko_path: str,
    alpha: float = 0.85,
    preserve_col_norm: bool = True,
    preserve_row_norm: bool | None = None,
    as_mxfp8: bool = True,
    kl_measured: float | None = None,
    kl_limit: float = 0.02,
    shared_w2_weights: dict[int, np.ndarray] | None = None,
    shared_w2_directions: dict[int, np.ndarray] | None = None,
    shared_w2_alpha: float | None = None,
    allow_unverified_kl: bool = False,
) -> dict[str, Any]:
    """Apply norm-preserving orthogonalization to selected layers' wo_b (and optional shared_experts.w2) and emit .spko v1."""
    verified_kl = _validate_kl_measured(kl_measured, kl_limit, allow_unverified_kl)
    eff_preserve_col_norm = preserve_col_norm if preserve_row_norm is None else bool(preserve_row_norm)

    records: list[TensorRecord] = []
    per_layer_stats: dict[str, Any] = {}
    all_fp32_drifts: list[float] = []
    all_mxfp8_drifts: list[float] = []
    all_mxfp8_projs: list[float] = []

    sw2_alpha = alpha if shared_w2_alpha is None else shared_w2_alpha
    sw2_dirs = shared_w2_directions if shared_w2_directions is not None else directions

    for lid in sorted(wo_b_weights.keys()):
        if lid not in directions:
            continue
        w_orig = wo_b_weights[lid].astype(np.float32)
        r = directions[lid].astype(np.float32)
        rec, stat = _orthogonalize_and_pack_tensor(
            lid, f"layers.{lid}.attn.wo_b.weight", w_orig, r, alpha, eff_preserve_col_norm, as_mxfp8
        )
        records.append(rec)
        all_fp32_drifts.append(float(stat["fp32_col_norm_rel_drift"]))
        all_mxfp8_drifts.append(float(stat["mxfp8_col_norm_rel_drift"]))
        all_mxfp8_projs.append(float(stat["mxfp8_refusal_proj_after"]))

        if shared_w2_weights is not None and lid in shared_w2_weights and lid in sw2_dirs:
            w2_orig = shared_w2_weights[lid].astype(np.float32)
            r2 = sw2_dirs[lid].astype(np.float32)
            rec2, stat2 = _orthogonalize_and_pack_tensor(
                lid,
                f"layers.{lid}.ffn.shared_experts.w2.weight",
                w2_orig,
                r2,
                sw2_alpha,
                eff_preserve_col_norm,
                as_mxfp8,
            )
            records.append(rec2)
            all_fp32_drifts.append(float(stat2["fp32_col_norm_rel_drift"]))
            all_mxfp8_drifts.append(float(stat2["mxfp8_col_norm_rel_drift"]))
            all_mxfp8_projs.append(float(stat2["mxfp8_refusal_proj_after"]))
            stat["shared_experts_w2"] = stat2
        per_layer_stats[str(lid)] = stat

    meta = {
        "format": "spko-v1",
        "model_family": "deepseek_v41_1214",
        "alpha": alpha,
        "include_shared_w2": bool(shared_w2_weights),
        "preserve_col_norm": eff_preserve_col_norm,
        "preserve_row_norm": eff_preserve_col_norm,
        "kl_divergence": verified_kl,
        "kl_limit": kl_limit,
        "kl_verified": verified_kl is not None,
        "fp32_col_norm_rel_drift": max(all_fp32_drifts) if all_fp32_drifts else 0.0,
        "mxfp8_col_norm_rel_drift": max(all_mxfp8_drifts) if all_mxfp8_drifts else 0.0,
        "mxfp8_refusal_proj_after": max(all_mxfp8_projs) if all_mxfp8_projs else 0.0,
        "layers": sorted(int(k) for k in per_layer_stats.keys()),
    }
    total_bytes = write_spko(out_spko_path, meta, records)
    report = {
        "overlay_path": out_spko_path,
        "bytes": total_bytes,
        "mib": round(total_bytes / (1024**2), 3),
        "meta": meta,
        "layers": per_layer_stats,
    }
    report_path = os.path.splitext(out_spko_path)[0] + ".report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
