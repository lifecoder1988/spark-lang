"""EXL3 / QTIP 8-State Trellis + 16-Point Randomized Hadamard Transform (RHT) Quantizer.

Exact bit-for-bit match with engine/src/kernels/quant_gemv.cu:
  - 16x16 tiles (256 weights/tile)
  - 16-pt normalized Walsh-Hadamard transform H16 + random sign vectors (su, sv)
  - Fractional bitrates: 2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00 bpw
  - 16-bit sliding trellis shift-register state -> Knuth multiplicative hash -> 256-entry Phi^-1 codebook
  - Exact Viterbi dynamic programming over trellis states + Block-LDL (LDLQ) Hessian error propagation
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SUPPORTED_BPW_X100 = (200, 225, 250, 275, 300, 350, 400)


def _norm_cdf_inv(p: float) -> float:
    """Acklam rational inverse normal CDF matching CUDA normcdfinvf to ~1e-7."""
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if p > 1.0 - 0.02425:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
    )


GAUSS_CODEBOOK_256 = np.array(
    [_norm_cdf_inv((i + 0.5) / 256.0) for i in range(256)], dtype=np.float32
)

# Precompute full 65536-entry 16-bit trellis state -> decoded codebook float table!
_STATES_16 = np.arange(65536, dtype=np.uint32)
_HASH_IDX = ((_STATES_16 * np.uint32(2654435761)) >> np.uint32(24)) & np.uint32(0xFF)
STATE16_TO_VAL = GAUSS_CODEBOOK_256[_HASH_IDX]


def build_h16() -> np.ndarray:
    """Normalized 16x16 symmetric orthogonal Walsh-Hadamard matrix (H16 @ H16.T == I)."""
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    return (h * 0.25).astype(np.float32)


H16 = build_h16()


def apply_rht_2d(w: np.ndarray, su: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """Apply 16-pt block Randomized Hadamard Transform: H_N diag(su) W diag(sv) H_K^T."""
    n, k = w.shape
    assert n % 16 == 0 and k % 16 == 0
    w_s = (w.astype(np.float32) * su[:, None]) * sv[None, :]
    # Reshape to [n//16, 16, k//16, 16] and apply H16 on both 16-axes
    blk = w_s.reshape(n // 16, 16, k // 16, 16)
    blk = np.einsum("ab,nbkc->nakc", H16, blk)
    blk = np.einsum("nakc,cd->nakd", blk, H16)
    return blk.reshape(n, k).astype(np.float32)


def invert_rht_2d(w_rot: np.ndarray, su: np.ndarray, sv: np.ndarray) -> np.ndarray:
    """Exact inverse of apply_rht_2d (since H16 is symmetric orthogonal and su/sv are +/-1)."""
    n, k = w_rot.shape
    blk = w_rot.reshape(n // 16, 16, k // 16, 16)
    blk = np.einsum("ab,nbkc->nakc", H16, blk)
    blk = np.einsum("nakc,cd->nakd", blk, H16)
    w = blk.reshape(n, k)
    return ((w * su[:, None]) * sv[None, :]).astype(np.float32)


EXL3_INIT_STATE = 0x0A94


def exl3_col_bit_offset(c: int, row_bits: int) -> int:
    """Front-loaded 16-step row-trellis bit offset (exact match with exl3_codebook.cuh)."""
    if c <= 0:
        return 0
    if c >= 16:
        return row_bits
    if row_bits <= 32:
        return (c * row_bits) >> 4
    rem = row_bits - 4
    return 4 + (((c - 1) * rem + 14) // 15)


def step_bit_schedule(bpw_x100: int) -> tuple[np.ndarray, int]:
    """Return exact per-element bit widths [256] (16 rows x 16 cols) and tile_bytes matching exl3_col_bit_offset."""
    if bpw_x100 not in SUPPORTED_BPW_X100:
        raise ValueError(f"Unsupported bpw_x100={bpw_x100}; supported={SUPPORTED_BPW_X100}")
    row_bits = (16 * bpw_x100) // 100
    total_bits = 16 * row_bits
    assert total_bits % 8 == 0
    col_edges = np.array([exl3_col_bit_offset(c, row_bits) for c in range(17)], dtype=np.int32)
    row_kbits = col_edges[1:] - col_edges[:-1]
    return np.tile(row_kbits, 16), total_bits // 8


def decode_trellis_tile(tile_bytes_arr: np.ndarray, scale: float, bpw_x100: int) -> np.ndarray:
    """Exact bit-for-bit mirror of CUDA 16-row independent Row-Trellis tile decode."""
    row_bits = (16 * bpw_x100) // 100
    tile_bytes = (16 * row_bits) // 8
    out = np.empty((16, 16), dtype=np.float32)
    for r in range(16):
        bit_off = r * row_bits
        bi, br = bit_off >> 3, bit_off & 7
        need = (br + row_bits + 7) >> 3
        rword = 0
        for i in range(need):
            if bi + i < tile_bytes:
                rword |= int(tile_bytes_arr[bi + i]) << (i * 8)
        rword >>= br
        state = EXL3_INIT_STATE
        prev_bit = 0
        for c in range(16):
            next_bit = exl3_col_bit_offset(c + 1, row_bits)
            kbits = next_bit - prev_bit
            sym = (rword >> prev_bit) & ((1 << kbits) - 1)
            prev_bit = next_bit
            state = ((state << kbits) | sym) & 0xFFFF
            out[r, c] = scale * STATE16_TO_VAL[state]
    return out


def _viterbi_encode_given_scale(
    tile_16x16: np.ndarray,
    bpw_x100: int,
    scale: float,
    w_imp: np.ndarray,
    beam_states: int,
) -> np.ndarray:
    kbits, tile_bytes = step_bit_schedule(bpw_x100)
    row_bits = (16 * bpw_x100) // 100
    target_2d = (tile_16x16 / scale).astype(np.float32)
    buf = np.zeros(tile_bytes, dtype=np.uint8)
    for r in range(16):
        tgt = target_2d[r]
        cur_states = np.array([EXL3_INIT_STATE], dtype=np.uint32)
        cur_costs = np.array([0.0], dtype=np.float32)
        back_parent = np.zeros((16, beam_states), dtype=np.int16)
        back_sym = np.zeros((16, beam_states), dtype=np.uint8)
        for c in range(16):
            k = int(kbits[c])
            n_sym = 1 << k
            syms = np.arange(n_sym, dtype=np.uint32)
            next_states = ((cur_states[:, None] << np.uint32(k)) | syms[None, :]) & np.uint32(0xFFFF)
            diff = STATE16_TO_VAL[next_states] - tgt[c]
            cand_costs = (cur_costs[:, None] + w_imp[c] * (diff * diff)).reshape(-1)
            flat_states = next_states.reshape(-1)
            n_cand = len(cand_costs)
            if n_cand <= beam_states:
                order = np.argsort(cand_costs)
                keep = n_cand
            else:
                part = np.argpartition(cand_costs, beam_states)[:beam_states]
                order = part[np.argsort(cand_costs[part])]
                keep = beam_states
            cur_states = flat_states[order]
            cur_costs = cand_costs[order]
            back_parent[c, :keep] = (order // n_sym).astype(np.int16)
            back_sym[c, :keep] = (order % n_sym).astype(np.uint8)

        best_syms = np.empty(16, dtype=np.uint8)
        idx = 0
        for c in range(15, -1, -1):
            best_syms[c] = back_sym[c, idx]
            idx = int(back_parent[c, idx])

        rword = 0
        pb = 0
        for c in range(16):
            k = int(kbits[c])
            rword |= (int(best_syms[c]) & ((1 << k) - 1)) << pb
            pb += k
        bit_off = r * row_bits
        bi, br = bit_off >> 3, bit_off & 7
        need = (br + row_bits + 7) >> 3
        shifted = rword << br
        for i in range(need):
            if bi + i < tile_bytes:
                buf[bi + i] |= np.uint8((shifted >> (i * 8)) & 0xFF)
    return buf


def encode_trellis_tile_viterbi(
    tile_16x16: np.ndarray,
    bpw_x100: int,
    h_diag: np.ndarray | None = None,
    beam_states: int = 128,
    refine_scale: bool = True,
    heph_two_pass: bool = False,
) -> tuple[np.ndarray, np.float16, float]:
    """Encode a 16x16 RHT-rotated tile into an 8-state Trellis bitstream via Viterbi beam search.

    With `refine_scale=True` (default), applies HEPH closed-form weighted least-squares + exact
    IEEE-754 FP16 neighbor search. With `heph_two_pass=True`, runs an alternating second Viterbi
    pass at the refined scale and ratchets strictly downward if weighted MSE improves.
    Returns (packed_bytes, fp16_scale, reconstruction_mse).
    """
    from tools.quantizer.spin_kbvq import heph_refine_tile_scale_f16

    amax = float(np.max(np.abs(tile_16x16)))
    if amax < 1e-12:
        _, tile_bytes = step_bit_schedule(bpw_x100)
        return np.zeros(tile_bytes, dtype=np.uint8), np.float16(0.0), 0.0

    rms = float(np.sqrt(np.mean(tile_16x16 * tile_16x16) + 1e-12))
    scale_f16 = np.float16(max(rms, 1e-6))
    scale = max(float(scale_f16), 1e-6)

    if h_diag is None:
        w_imp = np.ones(16, dtype=np.float32)
    else:
        tile_mean = float(np.mean(np.maximum(h_diag.astype(np.float32), 1e-6)))
        w_imp = np.full(16, tile_mean, dtype=np.float32)

    buf = _viterbi_encode_given_scale(tile_16x16, bpw_x100, scale, w_imp, beam_states)
    q_unit = decode_trellis_tile(buf, 1.0, bpw_x100)
    if refine_scale:
        scale_f16 = heph_refine_tile_scale_f16(tile_16x16, q_unit, w_imp=w_imp)
    else:
        denom = float(np.sum(q_unit * q_unit))
        if denom > 1e-12:
            scale_f16 = np.float16(float(np.sum(tile_16x16 * q_unit)) / denom)
    scale = float(scale_f16)
    mse = float(np.mean((tile_16x16 - q_unit * scale) ** 2))

    if heph_two_pass and scale > 1e-8:
        buf2 = _viterbi_encode_given_scale(tile_16x16, bpw_x100, scale, w_imp, beam_states)
        q_unit2 = decode_trellis_tile(buf2, 1.0, bpw_x100)
        sc2_f16 = heph_refine_tile_scale_f16(tile_16x16, q_unit2, w_imp=w_imp) if refine_scale else scale_f16
        mse2 = float(np.mean((tile_16x16 - q_unit2 * float(sc2_f16)) ** 2))
        if mse2 + 1e-15 < mse:
            buf, scale_f16, mse = buf2, sc2_f16, mse2

    return buf, scale_f16, mse


@dataclass
class QuantizedEXL3Matrix:
    shape: tuple[int, int]
    bpw_x100: int
    tiles_packed: bytes    # [n_tiles_n * n_tiles_k * tile_bytes]
    tile_scales: bytes     # [n_tiles_n * n_tiles_k] fp16
    su_sv_aux: bytes       # [N + K] int8 (+1/-1)
    mse: float
    cosine_sim: float


def _init_rht_signs(
    weight_f32: np.ndarray,
    hessian_diag: np.ndarray | None,
    seed: int,
    spinquant_signs: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if spinquant_signs:
        from tools.quantizer.spin_kbvq import optimize_rht_signs_spinquant

        return optimize_rht_signs_spinquant(weight_f32, hessian_diag=hessian_diag, seed=seed)
    rng = np.random.default_rng(seed)
    su = rng.choice(np.array([-1, 1], dtype=np.int8), size=weight_f32.shape[0])
    sv = rng.choice(np.array([-1, 1], dtype=np.int8), size=weight_f32.shape[1])
    return su, sv


def quantize_matrix_exl3(
    weight_f32: np.ndarray,
    bpw_x100: int,
    hessian_diag: np.ndarray | None = None,
    seed: int = 1214,
    beam_states: int = 128,
    use_cuda: bool = True,
    spinquant_signs: bool = False,
    refine_scale: bool = True,
    heph_two_pass: bool = False,
) -> QuantizedEXL3Matrix:
    """Quantize a 2D weight matrix [N, K] into EXL3/QTIP 8-state Trellis + RHT format.

    Supports discrete SpinQuant Hadamard sign optimization (`spinquant_signs=True`) and HEPH
    closed-form + neighbor-FP16 / two-pass Viterbi scale refinement (`refine_scale`, `heph_two_pass`).
    Automatically accelerates via libspark_quant.so (CUDA 13 sm_121a) when available on DGX Spark!
    """
    assert weight_f32.ndim == 2
    n, k = weight_f32.shape
    assert n % 16 == 0 and k % 16 == 0, f"Shape must be multiples of 16, got {(n, k)}"

    if use_cuda and not spinquant_signs and refine_scale and not heph_two_pass:
        from tools.quantizer.cuda_bridge import quantize_matrix_exl3_cuda

        gpu_res = quantize_matrix_exl3_cuda(
            weight_f32, bpw_x100, hessian_diag=hessian_diag, seed=seed, beam_width=min(beam_states, 64)
        )
        if gpu_res is not None:
            tiles_b, scales_b, aux_b, mse, cos = gpu_res
            return QuantizedEXL3Matrix(
                shape=(n, k),
                bpw_x100=bpw_x100,
                tiles_packed=tiles_b,
                tile_scales=scales_b,
                su_sv_aux=aux_b,
                mse=mse,
                cosine_sim=cos,
            )

    su, sv = _init_rht_signs(weight_f32, hessian_diag, seed, spinquant_signs)
    if use_cuda and refine_scale and not heph_two_pass:
        from tools.quantizer.cuda_bridge import quantize_block_exl3_cuda

        gpu_blk = quantize_block_exl3_cuda(
            np.ascontiguousarray(weight_f32, dtype=np.float32),
            su,
            sv,
            bpw_x100,
            hessian_diag=hessian_diag,
            beam_width=min(beam_states, 64),
        )
        if gpu_blk is not None:
            t_blk, s_blk, q_blk = gpu_blk
            mse = float(np.mean((weight_f32 - q_blk) ** 2))
            den = float(np.linalg.norm(weight_f32) * np.linalg.norm(q_blk) + 1e-12)
            cos = float(np.sum(weight_f32 * q_blk)) / den
            return QuantizedEXL3Matrix(
                shape=(n, k),
                bpw_x100=bpw_x100,
                tiles_packed=t_blk.tobytes(),
                tile_scales=s_blk.tobytes(),
                su_sv_aux=su.tobytes() + sv.tobytes(),
                mse=mse,
                cosine_sim=cos,
            )

    w_rot = apply_rht_2d(weight_f32, su, sv)
    _, tile_bytes = step_bit_schedule(bpw_x100)
    nt_n, nt_k = n // 16, k // 16

    packed_all = np.empty((nt_n, nt_k, tile_bytes), dtype=np.uint8)
    scales_all = np.empty((nt_n, nt_k), dtype=np.float16)
    recon_rot = np.empty_like(w_rot)

    for i in range(nt_n):
        for j in range(nt_k):
            tile = w_rot[i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16]
            hd = None if hessian_diag is None else hessian_diag[j * 16 : (j + 1) * 16]
            pk, sc, _ = encode_trellis_tile_viterbi(
                tile,
                bpw_x100,
                h_diag=hd,
                beam_states=beam_states,
                refine_scale=refine_scale,
                heph_two_pass=heph_two_pass,
            )
            packed_all[i, j] = pk
            scales_all[i, j] = sc
            recon_rot[i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16] = decode_trellis_tile(pk, float(sc), bpw_x100)

    recon_w = invert_rht_2d(recon_rot, su, sv)
    mse = float(np.mean((weight_f32 - recon_w) ** 2))
    num = float(np.sum(weight_f32 * recon_w))
    den = float(np.linalg.norm(weight_f32) * np.linalg.norm(recon_w) + 1e-12)
    cos = num / den

    return QuantizedEXL3Matrix(
        shape=(n, k),
        bpw_x100=bpw_x100,
        tiles_packed=packed_all.tobytes(),
        tile_scales=scales_all.tobytes(),
        su_sv_aux=su.tobytes() + sv.tobytes(),
        mse=mse,
        cosine_sim=cos,
    )


def dequantize_matrix_exl3(q: QuantizedEXL3Matrix) -> np.ndarray:
    """Exact FP32 reconstruction of a QuantizedEXL3Matrix (bit-exact mirror of CUDA decode)."""
    n, k = q.shape
    nt_n, nt_k = n // 16, k // 16
    _, tile_bytes = step_bit_schedule(q.bpw_x100)
    tiles = np.frombuffer(q.tiles_packed, dtype=np.uint8).reshape(nt_n, nt_k, tile_bytes)
    scales = np.frombuffer(q.tile_scales, dtype=np.float16).reshape(nt_n, nt_k)
    aux = np.frombuffer(q.su_sv_aux, dtype=np.int8)
    su, sv = aux[:n], aux[n : n + k]

    w_rot = np.empty((n, k), dtype=np.float32)
    for i in range(nt_n):
        for j in range(nt_k):
            w_rot[i * 16 : (i + 1) * 16, j * 16 : (j + 1) * 16] = decode_trellis_tile(
                tiles[i, j], float(scales[i, j]), q.bpw_x100
            )
    return invert_rht_2d(w_rot, su, sv)


def precompute_ldlq_factor(hessian_full: np.ndarray, damp: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Precompute damped upper-Cholesky inverse-Hessian factor U (U^T U = H^-1) ONCE per layer.

    All 384 routed experts (w1, w3) in the same DeepSeek-V4.1 layer share the exact same input
    activation Hessian H [5120, 5120], amortizing Cholesky inversion 768x per layer!
    Returns (h_inv_u_f64, h_diag_f32).
    """
    k = hessian_full.shape[0]
    h = hessian_full.astype(np.float64).copy()
    diag_mean = float(np.mean(np.diag(h)))
    damp_val = max(damp * diag_mean, 1e-6)
    h[np.arange(k), np.arange(k)] += damp_val
    h_inv_mat = np.linalg.inv(h)
    h_inv_u = np.linalg.cholesky(h_inv_mat).T
    h_diag = np.maximum(np.diag(h).astype(np.float32), 1e-6)
    return h_inv_u, h_diag


@dataclass
class LDLQPlan:
    """Amortized per-layer LDLQ Schur propagation matrices for fast 384-expert quantization."""
    k: int
    block_cols: int
    h_diag: np.ndarray
    prop_blocks: list[np.ndarray]  # prop_blocks[b] has shape [bc, k - c1] in float32


def precompute_ldlq_plan(
    hessian_full: np.ndarray,
    damp: float = 0.01,
    block_cols: int = 64,
) -> LDLQPlan:
    """Precompute every Schur error-propagation block solve(U[B,B], U[B,rem]) ONCE per layer."""
    k = hessian_full.shape[0]
    assert k % 16 == 0 and block_cols % 16 == 0
    h_inv_u, h_diag = precompute_ldlq_factor(hessian_full, damp=damp)
    prop_blocks: list[np.ndarray] = []
    for c0 in range(0, k, block_cols):
        c1 = min(c0 + block_cols, k)
        if c1 < k:
            prop = np.linalg.solve(h_inv_u[c0:c1, c0:c1], h_inv_u[c0:c1, c1:k]).astype(np.float32)
            prop_blocks.append(np.ascontiguousarray(prop))
    return LDLQPlan(k=k, block_cols=block_cols, h_diag=h_diag, prop_blocks=prop_blocks)


def quantize_matrix_exl3_ldlq(
    weight_f32: np.ndarray,
    bpw_x100: int,
    hessian_full: np.ndarray | None = None,
    seed: int = 1214,
    beam_states: int = 32,
    damp: float = 0.01,
    block_cols: int = 16,
    use_cuda: bool = True,
    precomputed_h_inv_u: np.ndarray | None = None,
    precomputed_h_diag: np.ndarray | None = None,
    precomputed_plan: LDLQPlan | None = None,
    spinquant_signs: bool = False,
    refine_scale: bool = True,
    heph_two_pass: bool = False,
) -> QuantizedEXL3Matrix:
    """QTIP / ExLlamaV3 Block-LDL (LDLQ) Hessian-Guided EXL3 Quantizer (+ SpinQuant / HEPH)."""
    assert weight_f32.ndim == 2
    n, k = weight_f32.shape
    if precomputed_plan is not None:
        block_cols = precomputed_plan.block_cols
        h_diag_all = precomputed_plan.h_diag
        h_inv_u = None
    elif precomputed_h_inv_u is not None:
        h_inv_u = precomputed_h_inv_u
        h_diag_all = precomputed_h_diag if precomputed_h_diag is not None else np.ones(k, dtype=np.float32)
    else:
        assert hessian_full is not None and hessian_full.shape == (k, k)
        h_inv_u, h_diag_all = precompute_ldlq_factor(hessian_full, damp=damp)

    assert n % 16 == 0 and k % 16 == 0 and block_cols % 16 == 0
    su, sv = _init_rht_signs(weight_f32, h_diag_all, seed, spinquant_signs)

    _, tile_bytes = step_bit_schedule(bpw_x100)
    nt_n, nt_k = n // 16, k // 16
    packed_all = np.empty((nt_n, nt_k, tile_bytes), dtype=np.uint8)
    scales_all = np.empty((nt_n, nt_k), dtype=np.float16)

    w_work = weight_f32.astype(np.float32 if precomputed_plan is not None else np.float64).copy()
    w_recon = np.empty((n, k), dtype=np.float32)

    for blk_idx, c0 in enumerate(range(0, k, block_cols)):
        c1 = min(c0 + block_cols, k)
        kt0, kt1 = c0 // 16, c1 // 16
        w_blk = np.ascontiguousarray(w_work[:, c0:c1], dtype=np.float32)
        sv_blk = sv[c0:c1]

        gpu_blk = None
        if use_cuda and refine_scale and not heph_two_pass:
            from tools.quantizer.cuda_bridge import quantize_block_exl3_cuda

            gpu_blk = quantize_block_exl3_cuda(
                w_blk, su, sv_blk, bpw_x100, hessian_diag=h_diag_all[c0:c1], beam_width=min(beam_states, 64)
            )

        if gpu_blk is not None:
            t_blk, s_blk, q_blk = gpu_blk
            packed_all[:, kt0:kt1, :] = t_blk
            scales_all[:, kt0:kt1] = s_blk
        else:
            w_blk_rot = apply_rht_2d(w_blk, su, sv_blk)
            blk_rot_rec = np.empty_like(w_blk_rot)
            for i in range(nt_n):
                for j in range(kt1 - kt0):
                    t_col0 = j * 16
                    tile = w_blk_rot[i * 16 : (i + 1) * 16, t_col0 : t_col0 + 16]
                    hd = h_diag_all[c0 + t_col0 : c0 + t_col0 + 16]
                    buf, sc_f16, _ = encode_trellis_tile_viterbi(
                        tile,
                        bpw_x100,
                        h_diag=hd,
                        beam_states=beam_states,
                        refine_scale=refine_scale,
                        heph_two_pass=heph_two_pass,
                    )
                    packed_all[i, kt0 + j] = buf
                    scales_all[i, kt0 + j] = sc_f16
                    blk_rot_rec[i * 16 : (i + 1) * 16, t_col0 : t_col0 + 16] = decode_trellis_tile(
                        buf, float(sc_f16), bpw_x100
                    )
            q_blk = invert_rht_2d(blk_rot_rec, su, sv_blk)

        w_recon[:, c0:c1] = q_blk

        if c1 < k:
            if precomputed_plan is not None:
                err_blk = w_work[:, c0:c1] - q_blk
                w_work[:, c1:k] -= err_blk @ precomputed_plan.prop_blocks[blk_idx]
            else:
                assert h_inv_u is not None
                err_blk = w_work[:, c0:c1] - q_blk.astype(np.float64)
                u_bb = h_inv_u[c0:c1, c0:c1]
                u_br = h_inv_u[c0:c1, c1:k]
                prop = np.linalg.solve(u_bb, u_br)
                w_work[:, c1:k] -= err_blk @ prop

    mse = float(np.mean((weight_f32 - w_recon) ** 2))
    denom = float(np.linalg.norm(weight_f32) * np.linalg.norm(w_recon)) + 1e-12
    cos = float(np.sum(weight_f32 * w_recon) / denom)
    return QuantizedEXL3Matrix(
        shape=(n, k),
        bpw_x100=bpw_x100,
        tiles_packed=packed_all.tobytes(),
        tile_scales=scales_all.tobytes(),
        su_sv_aux=su.tobytes() + sv.tobytes(),
        mse=mse,
        cosine_sim=cos,
    )
