"""Next-Gen Sub-4-Bit MoE Quantization Toolkit (SpinQuant + KBVQ-MoE + HEPH Scale Refinement).

100% `.spkw` v1 EXL3_TRELLIS binary ABI compatible (zero extra runtime parameters or decode cost):
  1. `SpinQuant` (Liu et al., ICLR 2025):
     - Discrete alternating sign-coordinate descent for `(su, sv)` in the 16x16 Walsh-Hadamard domain,
       strictly suppressing rotated tile $L_4$ fourth-moment outlier peaks vs random Rademacher signs.
     - Continuous Stiefel-manifold Cayley orthogonal rotation $R(A) = (I - A)(I + A)^{-1}$ ($R^T R = I$)
       and offline weight-pair fusion helper `apply_orthogonal_fusion`.
  2. `KBVQ-MoE` (ICLR 2026):
     - Cross-expert KLT/SVD shared principal basis extraction (`kbvq_extract_shared_expert_basis`)
       quantifying inter-expert low-rank structural redundancy across routed MoE groups.
     - Coherent cross-expert quantization bias-drift compensation (`kbvq_debias_expert_group`)
       refining FP16 `tile_scales` jointly across co-routed experts so top-k expert sums stay unbiased.
  3. `HEPH` (2025/2026 Hessian-Guided Closed-Form + Neighbor-FP16 Scale Refinement):
     - Exact weighted least-squares FP16 scale search checking IEEE-754 FP16 neighbors `(prev, mid, next)`
       around the continuous optimum $s^* = \\langle T, Q \\rangle_H / \\langle Q, Q \\rangle_H$.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_H16: np.ndarray | None = None


def hadamard16_f32() -> np.ndarray:
    global _H16
    if _H16 is None:
        h = np.array([[1.0]], dtype=np.float32)
        for _ in range(4):
            h = np.block([[h, h], [h, -h]])
        _H16 = (h * 0.25).astype(np.float32)
    return _H16


def optimize_rht_signs_spinquant(
    weight_f32: np.ndarray,
    hessian_diag: np.ndarray | None = None,
    seed: int = 1214,
    n_sweeps: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Discrete SpinQuant coordinate sign optimization for 16x16 Hadamard-rotated `(su, sv)`.

    Minimizes Hessian-weighted normalized tile fourth-moment outlier energy:
        sum_{i,j} h_tile[j] * ||H_16 diag(su_i) W_{i,j} diag(sv_j) H_16^T||_4^4 / (||W_{i,j}||_2^2 + eps)
    via exact rank-1 Hadamard column/row updates. Monotonically improves over random RHT signs!
    """
    n, k = weight_f32.shape
    assert n % 16 == 0 and k % 16 == 0
    rng = np.random.default_rng(seed)
    su = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
    sv = rng.choice(np.array([-1, 1], dtype=np.int8), size=k)
    if n_sweeps <= 0:
        return su, sv

    h16 = hadamard16_f32()
    nt_n, nt_k = n // 16, k // 16
    tiles = weight_f32.astype(np.float32).reshape(nt_n, 16, nt_k, 16).transpose(0, 2, 1, 3)
    tile_e2 = np.sum(tiles * tiles, axis=(2, 3)) + 1e-8  # [nt_n, nt_k]
    if hessian_diag is not None and hessian_diag.shape[0] == k:
        hd_blk = np.mean(np.maximum(hessian_diag.astype(np.float32), 1e-6).reshape(nt_k, 16), axis=1)
        weights = hd_blk[None, :] / tile_e2
    else:
        weights = 1.0 / tile_e2

    su_b = su.astype(np.float32).reshape(nt_n, 16)
    sv_b = sv.astype(np.float32).reshape(nt_k, 16)

    for _ in range(n_sweeps):
        # 1. Optimize right signs sv[j, c] with left Hadamard transform pre-applied: L = H16 @ diag(su) @ T
        left_rot = np.einsum("ra,ia,ijac->ijrc", h16, su_b, tiles, optimize=True)
        for j in range(nt_k):
            lr_j = left_rot[:, j, :, :]  # [nt_n, 16, 16] (tile_i, r, c)
            t_rot = np.einsum("irc,c,sc->irs", lr_j, sv_b[j], h16, optimize=True)
            wj = weights[:, j][:, None, None]
            cur_loss = float(np.sum(wj * (t_rot**4)))
            for c in range(16):
                # Flipping sv_b[j, c] shifts t_rot by -2 * sv_b[j, c] * lr_j[:, :, c][:, :, None] * h16[:, c][None, None, :]
                delta = (-2.0 * sv_b[j, c]) * lr_j[:, :, c][:, :, None] * h16[:, c][None, None, :]
                cand = t_rot + delta
                cand_loss = float(np.sum(wj * (cand**4)))
                if cand_loss + 1e-12 < cur_loss:
                    sv_b[j, c] = -sv_b[j, c]
                    t_rot = cand
                    cur_loss = cand_loss

        # 2. Optimize left signs su[i, a] with right Hadamard transform pre-applied: R = T @ diag(sv) @ H16^T
        right_rot = np.einsum("ijac,jc,sc->ijas", tiles, sv_b, h16, optimize=True)
        for i in range(nt_n):
            rr_i = right_rot[i, :, :, :]  # [nt_k, 16, 16] (tile_j, a, s)
            t_rot = np.einsum("ra,a,jas->jrs", h16, su_b[i], rr_i, optimize=True)
            wi = weights[i, :][:, None, None]
            cur_loss = float(np.sum(wi * (t_rot**4)))
            for a in range(16):
                delta = (-2.0 * su_b[i, a]) * h16[:, a][None, :, None] * rr_i[:, a, :][:, None, :]
                cand = t_rot + delta
                cand_loss = float(np.sum(wi * (cand**4)))
                if cand_loss + 1e-12 < cur_loss:
                    su_b[i, a] = -su_b[i, a]
                    t_rot = cand
                    cur_loss = cand_loss

    return su_b.reshape(n).astype(np.int8), sv_b.reshape(k).astype(np.int8)


def cayley_orthogonal_matrix(skew_gen: np.ndarray) -> np.ndarray:
    """Map any real matrix M -> skew-symmetric A = (M - M^T)/2 -> orthogonal R = (I - A)(I + A)^-1."""
    a = 0.5 * (skew_gen.astype(np.float64) - skew_gen.astype(np.float64).T)
    eye = np.eye(a.shape[0], dtype=np.float64)
    return np.linalg.solve((eye + a).T, (eye - a).T).T


def optimize_spinquant_cayley_rotation(
    activations: np.ndarray,
    n_steps: int = 15,
    lr: float = 0.25,
    seed: int = 1214,
) -> np.ndarray:
    """Stiefel-manifold SpinQuant orthogonal rotation minimizing activation $L_4$ kurtosis outliers."""
    x = activations.astype(np.float64)
    assert x.ndim == 2 and x.shape[0] >= 1
    d = x.shape[1]
    col_scale = max(float(np.sqrt(np.mean(x * x))), 1e-8)
    x_n = x / col_scale
    eye = np.eye(d, dtype=np.float64)

    rng = np.random.default_rng(seed)
    m_raw = rng.normal(0.0, 0.25 / np.sqrt(max(d, 1)), size=(d, d))
    a = 0.5 * (m_raw - m_raw.T)
    best_r = eye.copy()
    best_l4 = float(np.mean(x_n**4))

    for _ in range(max(1, n_steps)):
        r = cayley_orthogonal_matrix(a)
        y = x_n @ r
        loss = float(np.mean(y**4))
        if loss < best_l4:
            best_l4 = loss
            best_r = r.copy()
        # Exact Cayley differential: dR = -(I + A)^-1 dA (I + R) => dL/dA = -(I + A)^-T (dL/dR) (I + R)^T
        grad_r = (4.0 / float(x_n.shape[0] * d)) * (x_n.T @ (y**3))
        m_mat = -np.linalg.solve(eye + a.T, grad_r @ (eye + r).T)
        skew_grad = 0.5 * (m_mat - m_mat.T)
        gnorm = float(np.linalg.norm(skew_grad))
        if gnorm < 1e-12:
            break
        step_dir = skew_grad / gnorm
        accepted = False
        for scale in (1.0, 0.5, 0.25, 0.1):
            a_cand = 0.5 * ((a - (lr * scale) * step_dir) - (a - (lr * scale) * step_dir).T)
            r_cand = cayley_orthogonal_matrix(a_cand)
            l_cand = float(np.mean((x_n @ r_cand) ** 4))
            if l_cand < loss:
                a = a_cand
                if l_cand < best_l4:
                    best_l4 = l_cand
                    best_r = r_cand
                accepted = True
                break
        if not accepted:
            break

    return best_r.astype(np.float32)


def apply_orthogonal_fusion(
    w_in_proj: np.ndarray,
    w_out_proj: np.ndarray,
    rot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse orthogonal SpinQuant rotation R (R^T R = I) into paired linear layers without runtime overhead.

    Given hidden x' = x @ R, replacing W_in' = W_in @ R keeps W_in' @ x'^T == W_in @ x^T,
    and for intermediate h' = R^T @ h, W_out' = W_out @ R keeps W_out' @ h' == W_out @ h.
    """
    r64 = rot.astype(np.float64)
    w_in_fused = (w_in_proj.astype(np.float64) @ r64).astype(w_in_proj.dtype)
    w_out_fused = (w_out_proj.astype(np.float64) @ r64).astype(w_out_proj.dtype)
    return w_in_fused, w_out_fused


def heph_refine_tile_scale_f16(
    tile_16x16: np.ndarray,
    q_unit: np.ndarray,
    w_imp: np.ndarray | None = None,
) -> np.float16:
    """HEPH closed-form weighted least-squares scale + exact IEEE-754 FP16 neighbor search."""
    t64 = tile_16x16.astype(np.float64)
    q64 = q_unit.astype(np.float64)
    if w_imp is not None:
        w = np.broadcast_to(w_imp.astype(np.float64).reshape(1, -1), t64.shape)
        denom = float(np.sum(w * q64 * q64))
        if denom <= 1e-15:
            return np.float16(1e-8)
        s_cont = max(float(np.sum(w * t64 * q64)) / denom, 1e-8)
    else:
        w = None
        denom = float(np.sum(q64 * q64))
        if denom <= 1e-15:
            return np.float16(1e-8)
        s_cont = max(float(np.sum(t64 * q64)) / denom, 1e-8)

    mid = np.float16(s_cont)
    cands = [
        np.nextafter(mid, np.float16(0.0)),
        mid,
        np.nextafter(mid, np.float16(np.inf)),
    ]
    best_s = mid
    best_err = float("inf")
    for sc in cands:
        sf = float(sc)
        if not np.isfinite(sf) or sf <= 0.0:
            continue
        diff = t64 - q64 * sf
        err = float(np.sum(( diff * diff) if w is None else (w * diff * diff)))
        if err < best_err:
            best_err = err
            best_s = sc
    return best_s


@dataclass
class KBVQSharedBasis:
    """Cross-expert KLT/SVD low-rank shared subspace summary for KBVQ-MoE."""
    mean_weight: np.ndarray      # [N, K] float32
    basis_u: np.ndarray          # [rank, N * K] orthonormal shared expert modes
    singular_values: np.ndarray  # [rank]
    explained_variance_ratio: float


def kbvq_extract_shared_expert_basis(
    experts_w: list[np.ndarray] | np.ndarray,
    rank: int = 8,
) -> KBVQSharedBasis:
    """Extract cross-expert KLT/SVD shared basis across an MoE expert group (ICLR 2026 KBVQ-MoE)."""
    arr = np.asarray(experts_w, dtype=np.float32)
    assert arr.ndim == 3 and arr.shape[0] >= 2
    e_cnt, n, k = arr.shape
    mean_w = np.mean(arr, axis=0, dtype=np.float64).astype(np.float32)
    centered = (arr.astype(np.float64) - mean_w.astype(np.float64)).reshape(e_cnt, n * k)
    tot_energy = float(np.sum(centered * centered))
    if tot_energy <= 1e-15:
        eff_r = min(rank, e_cnt)
        return KBVQSharedBasis(
            mean_weight=mean_w,
            basis_u=np.zeros((eff_r, n * k), dtype=np.float32),
            singular_values=np.zeros(eff_r, dtype=np.float32),
            explained_variance_ratio=1.0,
        )
    # Gram KLT trick: [E, E] eigendecomposition/SVD is O(E^2 * N * K) instead of O((NK)^2)!
    u_e, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    _ = u_e
    eff_r = max(1, min(rank, vt.shape[0]))
    top_s = s_vals[:eff_r]
    explained = float(np.sum(top_s * top_s) / tot_energy)
    return KBVQSharedBasis(
        mean_weight=mean_w,
        basis_u=vt[:eff_r].astype(np.float32),
        singular_values=top_s.astype(np.float32),
        explained_variance_ratio=explained,
    )


def kbvq_debias_expert_scales(
    orig_experts: list[np.ndarray],
    quant_experts: list[object],
    hessian_diag: np.ndarray | None = None,
    debias_lambda: float = 0.35,
) -> list[object]:
    """Jointly refine per-tile FP16 scales across an MoE expert group to suppress coherent top-k drift.

    Preserves 100% `.spkw` v1 EXL3_TRELLIS bitstream compatibility by updating only `tile_scales`
    (never mutating packed trellis states or su/sv signs).
    """
    from dataclasses import replace

    from tools.quantizer.trellis import apply_rht_2d, decode_trellis_tile, dequantize_matrix_exl3, step_bit_schedule

    e_cnt = len(orig_experts)
    assert e_cnt == len(quant_experts) and e_cnt >= 2
    n, k = orig_experts[0].shape
    nt_n, nt_k = n // 16, k // 16

    w_rot_list: list[np.ndarray] = []
    q_unit_list: list[np.ndarray] = []
    scales_list: list[np.ndarray] = []
    su_sv_list: list[tuple[np.ndarray, np.ndarray]] = []

    for e in range(e_cnt):
        qm = quant_experts[e]
        _, tb = step_bit_schedule(qm.bpw_x100)
        tiles = np.frombuffer(qm.tiles_packed, dtype=np.uint8).reshape(nt_n, nt_k, tb)
        scs = np.frombuffer(qm.tile_scales, dtype=np.float16).reshape(nt_n, nt_k).copy()
        aux = np.frombuffer(qm.su_sv_aux, dtype=np.int8)
        su, sv = aux[:n], aux[n : n + k]
        su_sv_list.append((su, sv))
        w_rot_list.append(apply_rht_2d(orig_experts[e].astype(np.float32), su, sv))
        qu = np.empty((n, k), dtype=np.float32)
        for i in range(nt_n):
            for j in range(nt_k):
                qu[i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16] = decode_trellis_tile(tiles[i, j], 1.0, qm.bpw_x100)
        q_unit_list.append(qu)
        scales_list.append(scs)

    # Compute current spatial mean residual drift across all E experts: sum_e (W_e - Q_e)
    cur_recons = [dequantize_matrix_exl3(qm).astype(np.float64) for qm in quant_experts]
    orig64 = [w.astype(np.float64) for w in orig_experts]
    group_drift = sum(orig64[e] - cur_recons[e] for e in range(e_cnt)) / float(e_cnt)

    h_w = (
        np.maximum(hessian_diag.astype(np.float64), 1e-6)
        if (hessian_diag is not None and hessian_diag.shape[0] == k)
        else np.ones(k, dtype=np.float64)
    )

    out_list = []
    lam = float(np.clip(debias_lambda, 0.0, 1.0)) / float(e_cnt)
    for e in range(e_cnt):
        qm = quant_experts[e]
        su, sv = su_sv_list[e]
        # Target nudged by shared cross-expert drift projected into expert e's RHT frame
        target_e = (orig64[e] + lam * group_drift).astype(np.float32)
        t_rot = apply_rht_2d(target_e, su, sv)
        qu = q_unit_list[e]
        scs = scales_list[e]
        for i in range(nt_n):
            for j in range(nt_k):
                t_tile = t_rot[i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16]
                q_tile = qu[i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16]
                w_tile = np.full(16, float(np.mean(h_w[j * 16 : (j + 1) * 16])), dtype=np.float32)
                scs[i, j] = heph_refine_tile_scale_f16(t_tile, q_tile, w_imp=w_tile)

        cand_q = replace(qm, tile_scales=scs.tobytes())
        rec_new = dequantize_matrix_exl3(cand_q)
        mse_new = float(np.mean((orig_experts[e] - rec_new) ** 2))
        den = float(np.linalg.norm(orig_experts[e]) * np.linalg.norm(rec_new) + 1e-12)
        cos_new = float(np.sum(orig_experts[e] * rec_new) / den)
        group_drift += (cur_recons[e] - rec_new.astype(np.float64)) / float(e_cnt)
        cur_recons[e] = rec_new.astype(np.float64)
        out_list.append(replace(cand_q, mse=mse_new, cosine_sim=cos_new))

    return out_list
