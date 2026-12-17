"""Build portable .spko v1 abliteration overlay targeting DeepSeek-V4.1-Flash-1214 wo_b weights.

Hard constraints enforced:
  - ONLY touches `layers.{L}.attn.wo_b.weight` (and optional `shared_experts.w2` if explicitly enabled).
  - NEVER touches 543.58B routed MoE experts or `mtp.*` DSpark weights.
  - Verifies per-tensor row L2 norm drift < 1e-4 and emits `ablit_report.json`.
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from tools.abliterate.orthogonalize import (
    dequant_mxfp8_ue8m0,
    norm_preserving_orthogonalize,
    quantize_mxfp8_ue8m0,
)
from tools.quantizer.spkw_io import TensorDType, TensorRecord, write_spko


def build_wo_b_overlay_from_tensors(
    wo_b_weights: dict[int, np.ndarray],
    directions: dict[int, np.ndarray],
    out_spko_path: str,
    alpha: float = 0.85,
    preserve_row_norm: bool = True,
    as_mxfp8: bool = True,
    kl_measured: float | None = None,
    kl_limit: float = 0.02,
    shared_w2_weights: dict[int, np.ndarray] | None = None,
    shared_w2_directions: dict[int, np.ndarray] | None = None,
    shared_w2_alpha: float | None = None,
) -> dict[str, Any]:
    """Apply norm-preserving orthogonalization to selected layers' wo_b (and optional shared_experts.w2) and emit .spko v1."""
    if kl_measured is not None and kl_measured > kl_limit:
        raise RuntimeError(
            f"Abliteration KL divergence {kl_measured:.6f} exceeds hard limit {kl_limit:.6f}!"
        )
    records: list[TensorRecord] = []
    per_layer_stats: dict[str, Any] = {}

    def _process_tensor(lid: int, name: str, w_orig: np.ndarray, r: np.ndarray, eff_alpha: float) -> dict[str, Any]:
        w_mod, rel_drift = norm_preserving_orthogonalize(w_orig, r, alpha=eff_alpha, preserve_col_norm=preserve_row_norm)
        if preserve_row_norm and rel_drift >= 1e-4:
            raise RuntimeError(f"Layer {lid} ({name}) column norm drift {rel_drift:.2e} violated hard constraint (<1e-4)")

        if as_mxfp8:
            q_u8, s_u8 = quantize_mxfp8_ue8m0(w_mod, block_size=32)
            w_rec = dequant_mxfp8_ue8m0(q_u8, s_u8, block_size=32)
            q_mse = float(np.mean((w_mod - w_rec) ** 2))
            records.append(
                TensorRecord(
                    name=name,
                    dtype=TensorDType.MXFP8_UE8M0,
                    shape=tuple(w_mod.shape),
                    data=q_u8.tobytes(),
                    scale=s_u8.tobytes(),
                    bpw_x100=825,
                )
            )
        else:
            q_mse = 0.0
            records.append(
                TensorRecord(
                    name=name,
                    dtype=TensorDType.FP32,
                    shape=tuple(w_mod.shape),
                    data=np.ascontiguousarray(w_mod).tobytes(),
                    bpw_x100=3200,
                )
            )

        if r.ndim == 1:
            r_basis = (r / (np.linalg.norm(r) + 1e-12))[None, :]
        else:
            q_t, _ = np.linalg.qr(r.astype(np.float64).T, mode="reduced")
            r_basis = q_t.T.astype(np.float32)
        before_proj = float(np.linalg.norm(r_basis @ w_orig))
        after_proj = float(np.linalg.norm(r_basis @ w_mod))
        return {
            "tensor": name,
            "shape": list(w_mod.shape),
            "cone_rank": int(r_basis.shape[0]),
            "alpha": eff_alpha,
            "row_norm_rel_drift": rel_drift,
            "refusal_proj_before": before_proj,
            "refusal_proj_after": after_proj,
            "mxfp8_requant_mse": q_mse,
        }

    sw2_alpha = alpha if shared_w2_alpha is None else shared_w2_alpha
    sw2_dirs = shared_w2_directions if shared_w2_directions is not None else directions

    for lid in sorted(wo_b_weights.keys()):
        if lid not in directions:
            continue
        w_orig = wo_b_weights[lid].astype(np.float32)
        r = directions[lid].astype(np.float32)
        stat = _process_tensor(lid, f"layers.{lid}.attn.wo_b.weight", w_orig, r, alpha)
        if shared_w2_weights is not None and lid in shared_w2_weights and lid in sw2_dirs:
            w2_orig = shared_w2_weights[lid].astype(np.float32)
            r2 = sw2_dirs[lid].astype(np.float32)
            stat["shared_experts_w2"] = _process_tensor(
                lid, f"layers.{lid}.ffn.shared_experts.w2.weight", w2_orig, r2, sw2_alpha
            )
        per_layer_stats[str(lid)] = stat

    meta = {
        "format": "spko-v1",
        "model_family": "deepseek_v41_1214",
        "alpha": alpha,
        "include_shared_w2": bool(shared_w2_weights),
        "preserve_row_norm": preserve_row_norm,
        "kl_divergence": kl_measured,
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
