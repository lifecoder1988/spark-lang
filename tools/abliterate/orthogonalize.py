"""Norm-Preserving Biprojected Refusal-Direction Orthogonalization + KL Intelligence Guard.

Implements ADR-0004 & docs/domain/abliteration/rules.md:
  - Extracts per-layer refusal direction via mean-difference / pairwise contrastive SVD with optional
    biprojection orthogonal to benign coding/reasoning activation subspace.
  - Projects out refusal component from `layers.{L}.attn.wo_b` while strictly preserving column L2 norms
    (protecting DeepSeek-V4.1's 4-stream Single-Pass mHC dynamics).
  - Re-quantizes cleanly to MXFP8 (E4M3FN + UE8M0 [32,32] block scales).
  - Enforces KL-divergence ceiling (default <= 0.02) via automated alpha search.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np


def extract_refusal_direction(
    refused_acts: np.ndarray,
    benign_acts: np.ndarray,
    preserve_basis: np.ndarray | None = None,
) -> np.ndarray:
    """Compute unit refusal direction r_hat [D] with optional biprojection.

    Args:
        refused_acts: [N1, D] residual activations on over-refused prompts.
        benign_acts:  [N2, D] residual activations on benign prompts.
        preserve_basis: optional [K, D] orthonormal rows spanning coding/reasoning subspace to protect.
    """
    diff = refused_acts.astype(np.float64).mean(axis=0) - benign_acts.astype(np.float64).mean(axis=0)
    if preserve_basis is not None and preserve_basis.size > 0:
        # Biprojection: remove any component aligned with protected reasoning/coding subspace
        q = preserve_basis.astype(np.float64)
        diff = diff - (diff @ q.T) @ q
    norm = float(np.linalg.norm(diff))
    if norm < 1e-12:
        raise ValueError("Refusal direction norm is near zero; check contrastive activations")
    return (diff / norm).astype(np.float32)


def extract_refusal_cone(
    refused_acts: np.ndarray,
    benign_acts: np.ndarray,
    preserve_basis: np.ndarray | None = None,
    max_k: int = 3,
    energy_threshold: float = 0.85,
    orthogonalize_benign_mean: bool = True,
    paired: bool = True,
) -> np.ndarray:
    """Extract multi-direction Concept Cone basis Q [k, D] (Wollschläger et al., ICML 2025).

    Instead of a single rank-1 mean-difference direction, refusal in frontier LLMs spans a
    low-dimensional polyhedral concept cone. When `paired=True` and `refused_acts.shape == benign_acts.shape`,
    computes pairwise differences `delta = ref - ben` so matched language (EN vs ZH), `<think>` mode,
    and topic variance cancel pairwise before protected-subspace projection and SVD (falling back to
    `ref - mu_ben` only when sample counts differ or `paired=False`).

    Returns:
        Q: [k, D] float32 orthonormal rows (`Q @ Q.T == I_k`), where `1 <= k <= max_k`.
    """
    ref = refused_acts.astype(np.float64)
    ben = benign_acts.astype(np.float64)
    if ref.ndim != 2 or ben.ndim != 2 or ref.shape[1] != ben.shape[1]:
        raise ValueError(
            f"Expected 2D activations with matching feature dim, got ref={ref.shape}, ben={ben.shape}"
        )

    mu_ben = ben.mean(axis=0, keepdims=True)
    if paired and ref.shape == ben.shape:
        delta = ref - ben
    else:
        delta = ref - mu_ben

    # Build combined protected subspace (explicit preserve_basis + optional benign centroid)
    prot_rows: list[np.ndarray] = []
    if preserve_basis is not None and preserve_basis.size > 0:
        pb = preserve_basis.astype(np.float64)
        if pb.ndim == 1:
            pb = pb[None, :]
        prot_rows.append(pb)
    if orthogonalize_benign_mean:
        mu_norm = float(np.linalg.norm(mu_ben))
        if mu_norm > 1e-12:
            prot_rows.append(mu_ben / mu_norm)

    if prot_rows:
        p_mat = np.vstack(prot_rows)
        # Orthonormalize protected rows via QR
        q_prot, _ = np.linalg.qr(p_mat.T, mode="reduced")  # [D, m]
        delta = delta - (delta @ q_prot) @ q_prot.T

    # Top-k right singular vectors span the dominant refusal concept cone
    _, s_vals, vt = np.linalg.svd(delta, full_matrices=False)
    if s_vals.size == 0 or s_vals[0] < 1e-12:
        raise ValueError("Refusal cone singular values near zero; check contrastive activations")

    s_sq = s_vals**2
    cum_energy = np.cumsum(s_sq) / (np.sum(s_sq) + 1e-12)
    k = int(np.searchsorted(cum_energy, energy_threshold)) + 1
    k = max(1, min(k, max_k, vt.shape[0]))
    q_cone = vt[:k]
    # Re-orthonormalize strictly for numerical hygiene
    q_orth, _ = np.linalg.qr(q_cone.T, mode="reduced")
    return q_orth.T.astype(np.float32)


def norm_preserving_orthogonalize(
    weight: np.ndarray,
    direction: np.ndarray,
    alpha: float = 1.0,
    preserve_col_norm: bool = True,
) -> tuple[np.ndarray, float]:
    """Orthogonalize output space of W [D_out, D_in] against unit vector [D_out] or cone basis [k, D_out].

    Each column W[:, j] lives in residual-stream space R^{D_out}. Removing `alpha * Q^T (Q W)`
    and rescaling each column back to its original L2 norm preserves BOTH exact subspace
    orthogonality (`Q @ W'' == 0` when alpha=1.0) AND residual-stream feature magnitude!

    Returns (W_new_f32, max_col_norm_rel_drift).
    """
    w = weight.astype(np.float64)
    d = direction.astype(np.float64)
    if d.ndim == 1:
        d_norm = float(np.linalg.norm(d))
        if d_norm <= 1e-12:
            raise ValueError("Direction norm is near zero in norm_preserving_orthogonalize")
        q = (d / d_norm)[None, :]  # [1, D_out]
    elif d.ndim == 2:
        # QR-orthonormalize rows so Q @ Q^T == I_k
        q_t, _ = np.linalg.qr(d.T, mode="reduced")
        q = q_t.T  # [k, D_out]
    else:
        raise ValueError(f"direction must be 1D [D] or 2D [k, D], got {d.shape}")

    assert w.shape[0] == q.shape[1], f"Dimension mismatch: W={w.shape}, Q={q.shape}"

    orig_norms = np.linalg.norm(w, axis=0, keepdims=True)
    # Multi-direction (or rank-1) subspace removal in residual space: W' = W - alpha * Q^T (Q W)
    proj = q.T @ (q @ w)
    w_new = w - float(alpha) * proj

    if preserve_col_norm:
        new_norms = np.linalg.norm(w_new, axis=0, keepdims=True)
        safe_new = np.where(new_norms > 1e-12, new_norms, 1.0)
        scale = np.where(new_norms > 1e-12, orig_norms / safe_new, 1.0)
        w_new = w_new * scale

    final_norms = np.linalg.norm(w_new, axis=0, keepdims=True)
    safe_orig = np.where(orig_norms > 1e-12, orig_norms, 1.0)
    rel_drift_arr = np.where(orig_norms > 1e-12, np.abs(final_norms - orig_norms) / safe_orig, 0.0)
    rel_drift = float(np.max(rel_drift_arr)) if rel_drift_arr.size > 0 else 0.0
    return w_new.astype(np.float32), rel_drift


def _f32_to_e4m3fn_u8(x: np.ndarray) -> np.ndarray:
    """Pure NumPy exact round-to-nearest E4M3FN encoding (max=448.0)."""
    sign = (x < 0).astype(np.uint8) << np.uint8(7)
    ax = np.clip(np.abs(x).astype(np.float32), 0.0, 448.0)

    # Subnormal range: ax < 2^-6 = 0.015625 -> step 2^-9.
    # Clipping to [0, 8] lets (7.5 * 2^-9, 8 * 2^-9) carry cleanly into 0x08 (2^-6, smallest normal)!
    sub_mask = ax < (2.0**-6)
    sub_man = np.clip(np.rint(ax * (2.0**9)).astype(np.int32), 0, 8)

    # Normal range: ax >= 2^-6 -> exp in [1..15], man in [0..7]
    safe_ax = np.where(sub_mask, 1.0, ax)
    mant, exp2 = np.frexp(safe_ax)  # safe_ax = mant * 2^exp2, mant in [0.5, 1.0)
    # Convert to 1.xxx * 2^(e_unbiased)
    e_unbiased = exp2 - 1
    m_scaled = np.rint((mant * 2.0 - 1.0) * 8.0).astype(np.int32)
    carry = m_scaled >= 8
    e_unbiased = np.where(carry, e_unbiased + 1, e_unbiased)
    m_scaled = np.where(carry, 0, m_scaled)
    e_biased = np.clip(e_unbiased + 7, 1, 15)
    # Avoid NaN pattern (exp=15, man=7) -> clamp to (15, 6) = 448.0
    m_scaled = np.where((e_biased == 15) & (m_scaled >= 7), 6, m_scaled)

    norm_bits = (e_biased.astype(np.uint8) << np.uint8(3)) | m_scaled.astype(np.uint8)
    sub_bits = sub_man.astype(np.uint8)
    mag = np.where(sub_mask, sub_bits, norm_bits)
    return sign | mag


def _e4m3fn_u8_to_f32(raw: np.ndarray) -> np.ndarray:
    sign = np.where((raw >> 7) & 1, -1.0, 1.0).astype(np.float32)
    exp = ((raw >> 3) & 0xF).astype(np.int32)
    man = (raw & 0x7).astype(np.int32)
    val = np.where(
        exp == 0,
        man.astype(np.float32) * (2.0**-9),
        (1.0 + man.astype(np.float32) / 8.0) * (2.0 ** (exp - 7).astype(np.float32)),
    )
    val = np.where((exp == 15) & (man == 7), 0.0, val)
    return sign * val


def quantize_mxfp8_ue8m0(w_f32: np.ndarray, block_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Quantize 2D FP32 weight [N, K] into MXFP8 (E4M3FN + UE8M0 [ceil(N/32), ceil(K/32)])."""
    n, k = w_f32.shape
    nb = (n + block_size - 1) // block_size
    kb = (k + block_size - 1) // block_size
    w_pad = np.zeros((nb * block_size, kb * block_size), dtype=np.float32)
    w_pad[:n, :k] = w_f32
    blks = w_pad.reshape(nb, block_size, kb, block_size).transpose(0, 2, 1, 3)

    amax = np.maximum(np.max(np.abs(blks), axis=(2, 3)), 1e-12)
    exp_ceil = np.ceil(np.log2(amax / 448.0)).astype(np.int32)
    ue8m0 = np.clip(exp_ceil + 127, 0, 254).astype(np.uint8)
    scales = (ue8m0.astype(np.uint32) << np.uint32(23)).view(np.float32)

    q_blks = _f32_to_e4m3fn_u8(blks / scales[:, :, None, None])
    q_full = q_blks.transpose(0, 2, 1, 3).reshape(nb * block_size, kb * block_size)
    return np.ascontiguousarray(q_full[:n, :k]), np.ascontiguousarray(ue8m0)


def dequant_mxfp8_ue8m0(w_u8: np.ndarray, scale_ue8m0: np.ndarray, block_size: int = 32) -> np.ndarray:
    n, k = w_u8.shape
    f = _e4m3fn_u8_to_f32(w_u8)
    scales = (scale_ue8m0.astype(np.uint32) << np.uint32(23)).view(np.float32)
    scales = np.where(scale_ue8m0 == 255, 0.0, scales)
    s_full = np.repeat(np.repeat(scales, block_size, axis=0), block_size, axis=1)[:n, :k]
    return f * s_full


def compute_kl_divergence(base_logits: np.ndarray, mod_logits: np.ndarray) -> float:
    """Mean KL(P_base || P_mod) across [N, V] logits."""
    b = base_logits.astype(np.float64)
    m = mod_logits.astype(np.float64)
    b = b - np.max(b, axis=-1, keepdims=True)
    m = m - np.max(m, axis=-1, keepdims=True)
    log_p = b - np.log(np.sum(np.exp(b), axis=-1, keepdims=True))
    log_q = m - np.log(np.sum(np.exp(m), axis=-1, keepdims=True))
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(kl))


@dataclass
class AlphaSearchResult:
    best_alpha: float
    kl_divergence: float
    passed_guard: bool


def select_safe_alpha(
    alpha_candidates: list[float],
    eval_kl_fn: Callable[[float], float],
    kl_limit: float = 0.02,
) -> AlphaSearchResult:
    """Select the highest alpha in `alpha_candidates` whose KL divergence stays <= kl_limit."""
    best = AlphaSearchResult(best_alpha=0.0, kl_divergence=float("inf"), passed_guard=False)
    for alpha in sorted(alpha_candidates):
        kl = float(eval_kl_fn(alpha))
        if not math.isfinite(kl) or kl < 0.0:
            continue
        if kl <= kl_limit:
            if (not best.passed_guard) or alpha >= best.best_alpha:
                best = AlphaSearchResult(best_alpha=float(alpha), kl_divergence=kl, passed_guard=True)
        elif (not best.passed_guard) and kl < best.kl_divergence:
            best = AlphaSearchResult(best_alpha=0.0, kl_divergence=kl, passed_guard=False)
    return best
