"""Unit tests for EXL3/QTIP EAQ quantizer, .spkw/.spko/.spke binary IO, and norm-preserving abliteration."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from tools.abliterate.collect_activations import (
    AbliterationPipelineConfig,
    run_abliteration_from_activations,
)
from tools.abliterate.orthogonalize import (
    _e4m3fn_u8_to_f32,
    _f32_to_e4m3fn_u8,
    compute_kl_divergence,
    dequant_mxfp8_ue8m0,
    extract_refusal_cone,
    extract_refusal_direction,
    norm_preserving_orthogonalize,
    quantize_mxfp8_ue8m0,
    select_safe_alpha,
)
from tools.abliterate.overlay_builder import build_wo_b_overlay_from_tensors
from tools.abliterate.stream_abliterate import StreamingAbliterationConfig
from tools.common.spkw_io import (
    SPKE_MAGIC,
    SPKO_HEADER_FMT,
    SPKW_HEADER_FMT,
    ParallelMode,
    StreamingSpkwWriter,
    TensorDType,
    TensorRecord,
    read_spko,
    read_spkw,
    write_spkw,
)
from tools.quantizer.eaq_planner import plan_1214_budget
from tools.quantizer.quantize_1214 import (
    classify_non_routed_tp_shard,
    dequant_block_scaled_to_f32,
    dequant_mxfp4_to_f32,
    pack_engram_table,
    parse_layer_filter,
    select_hot_experts_by_rank,
    shard_range,
)
from tools.quantizer.trellis import (
    SUPPORTED_BPW_X100,
    apply_rht_2d,
    dequantize_matrix_exl3,
    exl3_col_bit_offset,
    invert_rht_2d,
    precompute_ldlq_plan,
    quantize_matrix_exl3,
    quantize_matrix_exl3_ldlq,
    step_bit_schedule,
)

OFFICIAL_1214_CONFIG = {
    "text_config": {
        "vocab_size": 129280,
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "num_hidden_layers": 40,
        "n_routed_experts": 384,
        "num_nextn_predict_layers": 3,
        "dspark_n_routed_experts": 128,
        "engram_num_embeddings": [384006168, 384016682],
        "engram_head_dim": 256,
    }
}


def test_eaq_planner_2x_and_3x_budgets() -> None:
    p2 = plan_1214_budget(OFFICIAL_1214_CONFIG, mode="exl3-2x", target_bpw=2.85, max_per_rank_gib=103.0)
    assert p2.world_size == 2
    assert p2.per_rank_gib <= 103.0, f"2x Spark exceeded budget: {p2.summary()}"
    assert 2.50 <= p2.actual_avg_bpw <= 3.00
    assert 185.0 <= p2.engram_nvme_gib <= 192.0
    # Default plan without calibration sensitivity prefers per-layer uniform bitwidths >= 2.50 bpw
    for lp in p2.layers:
        assert 250 <= lp.default_bpw_x100 <= 400
        assert 250 <= lp.hot_expert_bpw_x100 <= 400
        assert lp.n_hot_experts == 0

    # Impossible memory ceiling must raise ValueError instead of returning an over-budget plan
    with pytest.raises(ValueError, match="No EAQ plan"):
        plan_1214_budget(OFFICIAL_1214_CONFIG, mode="exl3-2x", target_bpw=2.85, max_per_rank_gib=50.0)

    with pytest.raises(ValueError, match="exceeding max_per_rank_gib"):
        plan_1214_budget(OFFICIAL_1214_CONFIG, mode="native-3x", max_per_rank_gib=50.0)

    p3 = plan_1214_budget(OFFICIAL_1214_CONFIG, mode="native-3x", max_per_rank_gib=103.0)
    assert p3.world_size == 3
    assert p3.actual_avg_bpw == 4.25
    assert p3.per_rank_gib <= 103.0, f"3x Spark exceeded budget: {p3.summary()}"

    p3_tp = plan_1214_budget(OFFICIAL_1214_CONFIG, mode="native-3x-tp3", max_per_rank_gib=103.0)
    assert p3_tp.world_size == 3
    assert p3_tp.actual_avg_bpw == 4.25
    assert p3_tp.per_rank_gib <= 103.0, f"3x TP3 Spark exceeded budget: {p3_tp.summary()}"


def test_balanced_hot_experts_distribution_across_ranks() -> None:
    """When hot experts are enabled, distribute n_hot_experts evenly within each rank's EP shard."""
    # Even if Rank 0's raw scores are all higher than Rank 1's, each rank gets its balanced share!
    scores = np.linspace(100.0, 1.0, 16, dtype=np.float64)
    hot = select_hot_experts_by_rank(scores, n_hot_experts=6, world_size=2)
    assert len(hot) == 6
    rank0_hot = [eid for eid in hot if 0 <= eid < 8]
    rank1_hot = [eid for eid in hot if 8 <= eid < 16]
    assert sorted(rank0_hot) == [0, 1, 2]
    assert sorted(rank1_hot) == [8, 9, 10]


def test_rht_invertibility_and_exl3_trellis_accuracy() -> None:
    rng = np.random.default_rng(1214)
    w = rng.normal(0.0, 0.04, size=(32, 64)).astype(np.float32)
    su = rng.choice(np.array([-1, 1], dtype=np.int8), size=32)
    sv = rng.choice(np.array([-1, 1], dtype=np.int8), size=64)

    w_rot = apply_rht_2d(w, su, sv)
    w_back = invert_rht_2d(w_rot, su, sv)
    assert np.max(np.abs(w - w_back)) < 1e-6

    for bpw in SUPPORTED_BPW_X100:
        sched, tb = step_bit_schedule(bpw)
        row_bits = (16 * bpw) // 100
        expected_row = [exl3_col_bit_offset(c + 1, row_bits) - exl3_col_bit_offset(c, row_bits) for c in range(16)]
        assert sched.shape == (256,)
        assert tb == (16 * row_bits) // 8
        assert list(sched[:16]) == expected_row
        assert int(np.sum(sched)) == tb * 8

    for bpw in (250, 275, 300):
        q = quantize_matrix_exl3(w, bpw_x100=bpw, seed=42, beam_states=64)
        expected_tile_bytes = (256 * bpw // 100) // 8
        assert len(q.tiles_packed) == (32 // 16) * (64 // 16) * expected_tile_bytes
        assert len(q.tile_scales) == (32 // 16) * (64 // 16) * 2
        assert len(q.su_sv_aux) == 32 + 64
        assert q.cosine_sim > 0.94, f"Unexpectedly low cosine sim at bpw={bpw}: {q.cosine_sim}"


def test_mxfp4_and_mxfp8_roundtrip() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.5, size=(64, 64)).astype(np.float32)
    q8, s8 = quantize_mxfp8_ue8m0(w, block_size=32)
    rec = dequant_mxfp8_ue8m0(q8, s8, block_size=32)
    cos = float(np.sum(w * rec) / (np.linalg.norm(w) * np.linalg.norm(rec)))
    assert cos > 0.998, f"MXFP8 roundtrip cosine too low: {cos}"

    # Verify MXFP4 exact decode on known nibbles (0x21 -> lo=0.5, hi=1.0) with scale=2^1=2.0 (ue8m0=128)
    packed = np.full((2, 16), 0x21, dtype=np.uint8)
    scale = np.full((2, 1), 128, dtype=np.uint8)
    dec = dequant_mxfp4_to_f32(packed, scale)
    assert np.allclose(dec[:, 0::2], 1.0)
    assert np.allclose(dec[:, 1::2], 2.0)


def test_e4m3fn_subnormal_to_normal_boundary_carry() -> None:
    """_f32_to_e4m3fn_u8 must carry (7.5 * 2^-9, 8 * 2^-9) cleanly into 0x08 (2^-6)."""
    step = 2.0**-9
    vals = np.array(
        [0.0, 7.25 * step, 7.75 * step, -7.75 * step, 8.0 * step, 500.0],
        dtype=np.float32,
    )
    enc = _f32_to_e4m3fn_u8(vals)
    assert int(enc[0]) == 0x00
    assert int(enc[1]) == 0x07  # 7 * 2^-9 (max subnormal)
    assert int(enc[2]) == 0x08  # carries cleanly into 2^-6 = 8 * 2^-9 (min normal)!
    assert int(enc[3]) == 0x88  # negative carry into -2^-6
    assert int(enc[4]) == 0x08
    assert int(enc[5]) == 0x7E  # clamped to +448.0, never 0x7F NaN

    dec = _e4m3fn_u8_to_f32(enc)
    assert dec[2] == pytest.approx(2.0**-6)
    assert dec[3] == pytest.approx(-(2.0**-6))
    assert dec[5] == pytest.approx(448.0)


def test_norm_preserving_biprojection_and_kl_guard() -> None:
    rng = np.random.default_rng(99)
    d_out, d_in = 64, 96
    # Construct synthetic contrastive activations with a protected coding direction along e0
    preserve = np.zeros((1, d_out), dtype=np.float32)
    preserve[0, 0] = 1.0
    benign = rng.normal(0.0, 0.1, size=(32, d_out)).astype(np.float32)
    refused = benign.copy()
    refused[:, 0] += 0.5  # overlaps with protected direction
    refused[:, 1] += 2.0  # pure refusal direction

    r_hat = extract_refusal_direction(refused, benign, preserve_basis=preserve)
    assert abs(float(r_hat[0])) < 1e-6, "Biprojection failed to remove protected subspace component"
    assert abs(float(r_hat[1])) > 0.95

    w = rng.normal(0.0, 0.2, size=(d_out, d_in)).astype(np.float32)
    # Also include a tiny-norm column (1e-7) to verify zero denominator-bias rescaling!
    w[:, 0] = rng.normal(0.0, 1e-7, size=(d_out,)).astype(np.float32)
    w_exact, drift_exact = norm_preserving_orthogonalize(w, r_hat, alpha=1.0, preserve_col_norm=True)
    assert np.linalg.norm(r_hat @ w_exact) < 1e-5
    assert drift_exact < 1e-6

    # With alpha=0.85, refusal projection drops sharply while column norms stay exact (< 1e-6 drift)
    w_np, drift = norm_preserving_orthogonalize(w, r_hat, alpha=0.85, preserve_col_norm=True)
    assert drift < 1e-6
    assert np.linalg.norm(r_hat @ w_np) < 0.20 * np.linalg.norm(r_hat @ w)

    # KL guard selects highest safe alpha <= 0.02
    base_logits = rng.normal(0.0, 1.0, size=(8, 32))
    noise = rng.normal(0.0, 1.0, size=base_logits.shape)
    res = select_safe_alpha(
        [0.05, 0.2, 0.5, 0.8, 1.0],
        eval_kl_fn=lambda a: compute_kl_divergence(base_logits, base_logits + a * 0.25 * noise),
        kl_limit=0.02,
    )
    assert res.passed_guard and res.kl_divergence <= 0.02 and res.best_alpha >= 0.05


def test_select_safe_alpha_fails_closed_when_all_exceed_kl_limit() -> None:
    """select_safe_alpha must return passed_guard=False and track min KL when all alphas exceed kl_limit."""
    res = select_safe_alpha(
        [0.35, 0.50, 0.80],
        eval_kl_fn=lambda a: 0.04 + 0.10 * a,
        kl_limit=0.02,
    )
    assert res.passed_guard is False
    assert res.best_alpha == 0.0
    assert res.kl_divergence == pytest.approx(0.075)

    # StreamingAbliterationConfig includes rank-1 candidates alongside rank=2, 3
    scfg = StreamingAbliterationConfig(hf_dir="/tmp/hf", out_spko_path="/tmp/out.spko")
    ranks_in_sweep = {rank for rank, _ in scfg.candidates}
    assert {1, 2, 3}.issubset(ranks_in_sweep)

    # run_abliteration_from_activations must raise when no alpha passes KL guard
    rng = np.random.default_rng(19)
    ben = rng.normal(0.0, 0.1, size=(16, 32)).astype(np.float32)
    ref = ben.copy()
    ref[:, 2] += 1.5
    wo_b = {10: rng.normal(0.0, 0.1, size=(32, 32)).astype(np.float32)}
    pcfg = AbliterationPipelineConfig(layer_start=10, layer_end=10, alpha_grid=(0.5, 1.0), kl_limit=0.02)

    with tempfile.TemporaryDirectory() as tmp:
        out_p = os.path.join(tmp, "fail.spko")
        with pytest.raises(RuntimeError, match="passed KL"):
            run_abliteration_from_activations(
                refused_acts_by_layer={10: ref},
                benign_acts_by_layer={10: ben},
                preserve_acts_by_layer=None,
                wo_b_weights=wo_b,
                out_spko_path=out_p,
                eval_kl_for_alpha=lambda a, _d: 0.09 + 0.01 * a,
                cfg=pcfg,
            )
        with pytest.raises(ValueError, match="eval_kl_for_alpha is required"):
            run_abliteration_from_activations(
                refused_acts_by_layer={10: ref},
                benign_acts_by_layer={10: ben},
                preserve_acts_by_layer=None,
                wo_b_weights=wo_b,
                out_spko_path=out_p,
                eval_kl_for_alpha=None,
                cfg=pcfg,
            )


def test_pairwise_extract_refusal_cone_cancels_shared_variance() -> None:
    """Pairwise delta = ref - ben cancels huge EN/ZH, <think>, and topic variance that defeats ref - mu_ben."""
    rng = np.random.default_rng(202612)
    n_pairs, d_out = 32, 64
    preserve = np.zeros((1, d_out), dtype=np.float32)
    preserve[0, 0] = 1.0  # protected coding/reasoning axis e0

    benign = rng.normal(0.0, 0.02, size=(n_pairs, d_out)).astype(np.float32)
    # Huge EN (+45) vs ZH (-45) shift on e5, <think> (+30 / -30) shift on e6, and topic variance on e10..e25
    benign[:16, 5] += 45.0
    benign[16:, 5] -= 45.0
    benign[0::2, 6] += 30.0
    benign[1::2, 6] -= 30.0
    benign[:, 10:26] += rng.normal(0.0, 12.0, size=(n_pairs, 16)).astype(np.float32)

    refused = benign + rng.normal(0.0, 0.02, size=(n_pairs, d_out)).astype(np.float32)
    # True rank-2 refusal cone on e1 & e2 (amplitude ~2.0 << 45.0 shared nuisance!) + leakage on protected e0
    refused[:16, 1] += 2.2
    refused[16:, 2] += 1.9
    refused[:, 0] += 0.7

    # Unpaired ref - mu_ben is completely overwhelmed by e5 / e6 / topic nuisance
    q_unpaired = extract_refusal_cone(
        refused,
        benign,
        preserve_basis=preserve,
        max_k=2,
        energy_threshold=0.90,
        paired=False,
    )
    unpaired_true_energy = float(np.sum(q_unpaired[:, [1, 2]] ** 2))
    assert unpaired_true_energy < 0.25, "Unpaired SVD unexpectedly survived huge shared variance"

    # Default paired=True cancels e5, e6, and topic nuisance pairwise and recovers exact (e1, e2) cone!
    q_paired = extract_refusal_cone(
        refused,
        benign,
        preserve_basis=preserve,
        max_k=2,
        energy_threshold=0.90,
    )
    assert q_paired.shape == (2, d_out)
    assert np.allclose(q_paired @ q_paired.T, np.eye(2), atol=1e-5)
    assert np.max(np.abs(q_paired[:, 0])) < 1e-5  # protected e0 removed
    paired_true_energy = float(np.sum(q_paired[:, [1, 2]] ** 2))
    assert paired_true_energy > 1.99, f"Pairwise cone missed true (e1, e2) subspace: energy={paired_true_energy}"
    assert np.max(np.abs(q_paired[:, [5, 6]])) < 0.02


def test_overlay_builder_requires_verified_kl_and_records_mxfp8_metrics() -> None:
    """build_wo_b_overlay_from_tensors rejects kl_measured=None unless allow_unverified_kl=True."""
    rng = np.random.default_rng(51)
    wo_b = {10: rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32)}
    dirs = {10: np.eye(64, dtype=np.float32)[3]}

    with tempfile.TemporaryDirectory() as tmp:
        # Missing kl_measured must raise ValueError by default
        with pytest.raises(ValueError, match="kl_measured is required"):
            build_wo_b_overlay_from_tensors(wo_b, dirs, os.path.join(tmp, "unverified.spko"), alpha=1.0)

        # Invalid NaN or negative kl_measured must raise ValueError
        with pytest.raises(ValueError, match="finite"):
            build_wo_b_overlay_from_tensors(
                wo_b, dirs, os.path.join(tmp, "nan.spko"), alpha=1.0, kl_measured=float("nan")
            )
        with pytest.raises(ValueError, match="finite"):
            build_wo_b_overlay_from_tensors(
                wo_b, dirs, os.path.join(tmp, "neg.spko"), alpha=1.0, kl_measured=-0.001
            )

        # Explicit allow_unverified_kl=True opt-in succeeds and records post-MXFP8 metrics in meta
        dbg_p = os.path.join(tmp, "debug_ok.spko")
        rep_dbg = build_wo_b_overlay_from_tensors(
            wo_b,
            dirs,
            dbg_p,
            alpha=1.0,
            preserve_col_norm=True,
            kl_measured=None,
            allow_unverified_kl=True,
        )
        assert rep_dbg["meta"]["kl_verified"] is False
        assert rep_dbg["meta"]["fp32_col_norm_rel_drift"] < 1e-5
        assert rep_dbg["meta"]["mxfp8_col_norm_rel_drift"] < 0.05
        assert rep_dbg["meta"]["mxfp8_refusal_proj_after"] < 0.05 * rep_dbg["layers"]["10"]["refusal_proj_before"]


def test_binary_containers_spkw_spko_spke_and_crc32() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # .spkw write + read + CRC32 verification
        spkw_p = os.path.join(tmp, "r0.spkw")
        arr = np.arange(16, dtype=np.float32).reshape(4, 4)
        rec = TensorRecord(name="embed.weight", dtype=TensorDType.FP32, shape=(4, 4), data=arr.tobytes())
        write_spkw(spkw_p, OFFICIAL_1214_CONFIG, [rec], world_size=2, rank=0, parallel_mode=ParallelMode.TP_EP_2X)
        loaded_w = read_spkw(spkw_p)
        assert loaded_w.crc32 != 0
        assert loaded_w.world_size == 2 and loaded_w.rank == 0
        assert np.array_equal(np.frombuffer(loaded_w.tensor_map["embed.weight"].data, dtype=np.float32).reshape(4, 4), arr)

        # 1-bit corruption in .spkw tensor entry table must be caught by read_spkw CRC32 check!
        corrupt_spkw = os.path.join(tmp, "r0_corrupt_tbl.spkw")
        shutil.copyfile(spkw_p, corrupt_spkw)
        with open(corrupt_spkw, "r+b") as f:
            hdr = struct.unpack(SPKW_HEADER_FMT, f.read(64))
            table_off = hdr[9]
            f.seek(table_off + 19)
            b0 = f.read(1)[0]
            f.seek(table_off + 19)
            f.write(bytes([b0 ^ 0x01]))
        with pytest.raises(ValueError, match="CRC32 mismatch"):
            read_spkw(corrupt_spkw)

        # 1-bit corruption in .spkw config_json must also be caught by read_spkw CRC32 check!
        corrupt_cfg_spkw = os.path.join(tmp, "r0_corrupt_cfg.spkw")
        shutil.copyfile(spkw_p, corrupt_cfg_spkw)
        with open(corrupt_cfg_spkw, "r+b") as f:
            f.seek(68)
            b0 = f.read(1)[0]
            f.seek(68)
            f.write(bytes([b0 ^ 0x01]))
        with pytest.raises(ValueError, match="CRC32 mismatch"):
            read_spkw(corrupt_cfg_spkw)

        # 0-record StreamingSpkwWriter must truncate/extend cleanly to data_off (never truncated < table_off!)
        empty_stream_p = os.path.join(tmp, "empty_stream.spkw")
        sw_empty = StreamingSpkwWriter(
            empty_stream_p,
            OFFICIAL_1214_CONFIG,
            world_size=2,
            rank=1,
            parallel_mode=ParallelMode.TP_EP_2X,
            max_entries=16,
        )
        empty_sz = sw_empty.close()
        assert empty_sz == sw_empty.data_off
        assert os.path.getsize(empty_stream_p) == sw_empty.data_off
        assert empty_sz % 4096 == 0
        loaded_empty = read_spkw(empty_stream_p)
        assert len(loaded_empty.records) == 0
        assert loaded_empty.crc32 != 0

        # .spko write + read + 1-bit table corruption detection
        spko_p = os.path.join(tmp, "ablit.spko")
        rng = np.random.default_rng(5)
        wo_b = {10: rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32)}
        dirs = {10: np.eye(64, dtype=np.float32)[3]}
        rep = build_wo_b_overlay_from_tensors(wo_b, dirs, spko_p, alpha=0.85, kl_measured=0.008)
        assert rep["layers"]["10"]["row_norm_rel_drift"] < 1e-4
        loaded_o = read_spko(spko_p)
        assert loaded_o.crc32 != 0
        assert "layers.10.attn.wo_b.weight" in loaded_o.tensor_map

        corrupt_spko = os.path.join(tmp, "ablit_corrupt.spko")
        shutil.copyfile(spko_p, corrupt_spko)
        with open(corrupt_spko, "r+b") as f:
            hdr_o = struct.unpack(SPKO_HEADER_FMT, f.read(64))
            tbl_off_o = hdr_o[5]
            f.seek(tbl_off_o + 11)
            b0 = f.read(1)[0]
            f.seek(tbl_off_o + 11)
            f.write(bytes([b0 ^ 0x01]))
        with pytest.raises(ValueError, match="CRC32 mismatch"):
            read_spko(corrupt_spko)

        # .spko KL-divergence hard guard (> 0.02 must raise RuntimeError/ValueError)
        with pytest.raises((ValueError, RuntimeError)):
            build_wo_b_overlay_from_tensors(
                wo_b, dirs, os.path.join(tmp, "bad_kl.spko"), alpha=0.85, kl_measured=0.05
            )

        # .spkw ndims > 4 must raise ValueError
        bad_rec = TensorRecord(
            name="bad",
            dtype=TensorDType.FP32,
            shape=(1, 1, 1, 1, 1),
            data=np.zeros((1,), np.float32).tobytes(),
        )
        with pytest.raises(ValueError):
            write_spkw(
                os.path.join(tmp, "bad_ndims.spkw"),
                OFFICIAL_1214_CONFIG,
                [bad_rec],
                world_size=1,
                rank=0,
                parallel_mode=ParallelMode.SINGLE,
            )

        # .spke (EOF padded to 4096-byte O_DIRECT boundary, reserved == 0)
        spke_p = os.path.join(tmp, "engram_l1.spke")
        pack_engram_table(
            np.zeros((16, 256), np.uint8),
            np.full((16, 8), 127, np.uint8),
            layer_id=1,
            out_path=spke_p,
        )
        with open(spke_p, "rb") as f:
            assert f.read(8) == SPKE_MAGIC
            expected_spke = ((4096 + 16 * 264 + 4095) // 4096) * 4096
            assert os.path.getsize(spke_p) == expected_spke
            assert os.path.getsize(spke_p) % 4096 == 0


def test_wo_a_128x128_block_scale_and_strict_attn_sharding_numpy() -> None:
    """Pure-NumPy test of 128x128 FP32 block-scale dequantization before TP slicing + strict .attn. rules."""
    # Case 1: [128, 256] wo_a with [1, 2] FP32 scale (used to cause ZeroDivisionError on Rank 1!)
    rng = np.random.default_rng(128)
    w_raw = rng.normal(0.0, 1.0, size=(128, 256)).astype(np.float32)
    s_1x2 = np.array([[2.5, 0.25]], dtype=np.float32)
    deq = dequant_block_scaled_to_f32(w_raw, s_1x2)
    assert deq.shape == (128, 256)
    st0, c0 = shard_range(128, 0, 2)
    st1, c1 = shard_range(128, 1, 2)
    r0_slice = deq[st0 : st0 + c0]
    r1_slice = deq[st1 : st1 + c1]
    assert np.allclose(r0_slice[:, :128], w_raw[:64, :128] * 2.5)
    assert np.allclose(r0_slice[:, 128:], w_raw[:64, 128:] * 0.25)
    assert np.allclose(r1_slice[:, :128], w_raw[64:, :128] * 2.5)
    assert np.allclose(r1_slice[:, 128:], w_raw[64:, 128:] * 0.25)

    # Case 2: [256, 256] wo_a with [2, 2] FP32 scale (used to miscompute ob=64 instead of 128 on Rank 0!)
    w_256 = np.ones((256, 256), dtype=np.float32)
    s_2x2 = np.array([[3.0, 0.5], [0.25, 4.0]], dtype=np.float32)
    deq_256 = dequant_block_scaled_to_f32(w_256, s_2x2)
    assert np.allclose(deq_256[:128, :128], 3.0)
    assert np.allclose(deq_256[:128, 128:], 0.5)
    assert np.allclose(deq_256[128:, :128], 0.25)
    assert np.allclose(deq_256[128:, 128:], 4.0)

    # Strict .attn. sharding: NEVER slice .attn.indexer.wq_b.weight or .attn.indexer.weights_proj.weight!
    pm = ParallelMode.TP_EP_2X
    assert classify_non_routed_tp_shard("layers.0.attn.wq_b.weight", pm) == 0
    assert classify_non_routed_tp_shard("layers.0.attn.wo_a.weight", pm) == 0
    assert classify_non_routed_tp_shard("layers.0.attn.attn_sink", pm) == 0
    assert classify_non_routed_tp_shard("layers.0.attn.wo_b.weight", pm) == 1
    assert classify_non_routed_tp_shard("layers.0.attn.indexer.wq_b.weight", pm) is None
    assert classify_non_routed_tp_shard("layers.0.attn.indexer.weights_proj.weight", pm) is None


def test_concept_cone_multidirection_abliteration() -> None:
    """S7 (ICML 2025 Concept Cones): multi-direction SVD refusal cone + column-L2 norm invariance."""
    rng = np.random.default_rng(2026)
    d_out, d_in = 64, 96
    preserve = np.zeros((1, d_out), dtype=np.float32)
    preserve[0, 0] = 1.0  # protected coding/math axis

    benign = rng.normal(0.0, 0.05, size=(32, d_out)).astype(np.float32)
    benign[:, 4] += 1.0  # harmless centroid axis
    refused = benign.copy()
    # Two independent refusal cone modes along e1 & e2 (plus leakage along protected e0)
    refused[:16, 1] += 3.0
    refused[16:, 2] += 2.5
    refused[:, 0] += 0.8

    q_cone = extract_refusal_cone(refused, benign, preserve_basis=preserve, max_k=3, energy_threshold=0.90)
    assert q_cone.shape[0] == 2, f"Expected 2 cone directions, got {q_cone.shape}"
    # Strictly orthonormal & orthogonal to protected e0 and benign centroid e4
    assert np.allclose(q_cone @ q_cone.T, np.eye(2), atol=1e-5)
    assert np.max(np.abs(q_cone[:, 0])) < 1e-5

    w = rng.normal(0.0, 0.2, size=(d_out, d_in)).astype(np.float32)
    w_new, drift = norm_preserving_orthogonalize(w, q_cone, alpha=1.0, preserve_col_norm=True)
    assert np.linalg.norm(q_cone @ w_new) < 1e-5, "Multi-direction cone was not annihilated!"
    assert drift < 1e-5, f"Column L2 norm drift too high: {drift}"


def test_exl3_ldlq_hessian_error_propagation() -> None:
    """S1 (QTIP/ExLlamaV3 LDLQ): Block-LDL error propagation strictly cuts output distortion ||(W-Q)X^T||^2!"""
    rng = np.random.default_rng(314)
    n, k = 32, 64
    w = rng.normal(0.0, 0.05, size=(n, k)).astype(np.float32)
    # Correlated low-rank + isotropic activations (realistic Transformer MLP input Hessian!)
    z = rng.normal(0.0, 1.0, size=(256, 12)).astype(np.float32)
    proj = rng.normal(0.0, 1.0, size=(12, k)).astype(np.float32)
    x = z @ proj + 0.15 * rng.normal(0.0, 1.0, size=(256, k)).astype(np.float32)
    h = (x.T @ x) / float(x.shape[0])

    q_plain = quantize_matrix_exl3(w, bpw_x100=275, seed=7, beam_states=32, use_cuda=False)
    w_plain = dequantize_matrix_exl3(q_plain)
    q_ldlq = quantize_matrix_exl3_ldlq(w, bpw_x100=275, hessian_full=h, seed=7, beam_states=32, use_cuda=False)
    w_ldlq = dequantize_matrix_exl3(q_ldlq)

    y_ref = x @ w.T
    err_plain = float(np.mean((y_ref - x @ w_plain.T) ** 2))
    err_ldlq = float(np.mean((y_ref - x @ w_ldlq.T) ** 2))
    # LDLQ must dramatically reduce Hessian-weighted output MSE at the exact same 2.75 bpw!
    assert err_ldlq < 0.75 * err_plain, (
        f"LDLQ did not sufficiently reduce output MSE: {err_ldlq:.3e} vs {err_plain:.3e}"
    )


def test_streaming_spkw_writer_and_ldlq_plan() -> None:
    """Verify StreamingSpkwWriter produces valid .spkw headers/entries & precompute_ldlq_plan works."""
    assert parse_layer_filter("0,2-4,39") == {0, 2, 3, 4, 39}
    assert parse_layer_filter(None) is None

    with tempfile.TemporaryDirectory() as tmp:
        spkw_p = os.path.join(tmp, "stream_r0.spkw")
        r1 = TensorRecord(
            name="embed.weight",
            dtype=TensorDType.FP32,
            shape=(4, 4),
            data=np.ones((4, 4), np.float32).tobytes(),
        )
        r2 = TensorRecord(
            name="mtp.0.ffn.experts.0.w1.weight",
            dtype=TensorDType.MXFP4_UE8M0,
            shape=(4, 32),
            data=np.full((4, 16), 0x21, np.uint8).tobytes(),
            scale=np.full((4, 1), 127, np.uint8).tobytes(),
            bpw_x100=425,
        )
        w = StreamingSpkwWriter(
            spkw_p,
            OFFICIAL_1214_CONFIG,
            world_size=2,
            rank=0,
            parallel_mode=ParallelMode.TP_EP_2X,
            max_entries=16,
        )
        w.write_record(r1)
        w.write_record(r2)
        total_bytes = w.close()
        assert total_bytes == os.path.getsize(spkw_p)
        loaded = read_spkw(spkw_p)
        assert len(loaded.records) == 2
        assert loaded.crc32 != 0

    # Verify amortized LDLQPlan matches unamortized LDLQ quality
    rng = np.random.default_rng(77)
    n, k = 32, 64
    w_m = rng.normal(0.0, 0.05, size=(n, k)).astype(np.float32)
    z = rng.normal(0.0, 1.0, size=(256, 8)).astype(np.float32)
    x = z @ rng.normal(0.0, 1.0, size=(8, k)).astype(np.float32) + 0.1 * rng.normal(0.0, 1.0, size=(256, k)).astype(
        np.float32
    )
    h = (x.T @ x) / float(x.shape[0])
    plan = precompute_ldlq_plan(h, damp=0.01, block_cols=32)
    q_plan = quantize_matrix_exl3_ldlq(
        w_m, bpw_x100=275, seed=7, beam_states=32, use_cuda=False, precomputed_plan=plan
    )
    w_rec = dequantize_matrix_exl3(q_plan)
    q_plain = quantize_matrix_exl3(w_m, bpw_x100=275, seed=7, beam_states=32, use_cuda=False)
    err_plan = float(np.mean((x @ w_m.T - x @ w_rec.T) ** 2))
    err_plain = float(np.mean((x @ w_m.T - x @ dequantize_matrix_exl3(q_plain).T) ** 2))
    assert err_plan < 0.75 * err_plain, f"LDLQPlan failed to reduce output MSE: {err_plan:.3e} vs {err_plain:.3e}"


def test_overlay_with_concept_cone_and_shared_w2() -> None:
    """Verify .spko v1 builder supports 2D Concept-Cone bases and optional shared_experts.w2."""
    with tempfile.TemporaryDirectory() as tmp:
        spko_p = os.path.join(tmp, "cone_sw2.spko")
        rng = np.random.default_rng(123)
        wo_b = {10: rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32)}
        sw2 = {10: rng.normal(0.0, 0.1, size=(64, 32)).astype(np.float32)}
        cone = np.eye(64, dtype=np.float32)[:2]  # rank-2 orthonormal cone
        rep = build_wo_b_overlay_from_tensors(
            wo_b_weights=wo_b,
            directions={10: cone},
            out_spko_path=spko_p,
            alpha=0.90,
            kl_measured=0.011,
            shared_w2_weights=sw2,
            shared_w2_directions={10: cone},
        )
        assert rep["meta"]["include_shared_w2"] is True
        assert rep["meta"]["kl_verified"] is True
        assert "fp32_col_norm_rel_drift" in rep["meta"]
        assert "mxfp8_col_norm_rel_drift" in rep["meta"]
        assert "mxfp8_refusal_proj_after" in rep["meta"]
        assert rep["layers"]["10"]["cone_rank"] == 2
        assert rep["layers"]["10"]["row_norm_rel_drift"] < 1e-4
        assert rep["layers"]["10"]["refusal_proj_after"] < 0.15 * rep["layers"]["10"]["refusal_proj_before"]
        sw2_stat = rep["layers"]["10"]["shared_experts_w2"]
        assert sw2_stat["tensor"] == "layers.10.ffn.shared_experts.w2.weight"
        assert sw2_stat["cone_rank"] == 2
        assert sw2_stat["row_norm_rel_drift"] < 1e-4
        assert sw2_stat["refusal_proj_after"] < 0.15 * sw2_stat["refusal_proj_before"]
        loaded = read_spko(spko_p)
        assert loaded.crc32 != 0


def test_repack_ep_to_tp_cpp_crc32_and_validation() -> None:
    """Compile pure-CPU repack_ep_to_tp.cpp and verify atomic CRC32 outputs & input consistency checks."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++20 compiler available on this host")

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cpp_src = os.path.join(repo_root, "tools", "quantizer", "repack_ep_to_tp.cpp")
    inc_dir = os.path.join(repo_root, "engine", "include")

    with tempfile.TemporaryDirectory() as tmp:
        bin_p = os.path.join(tmp, "repack_ep_to_tp")
        comp = subprocess.run(
            [cxx, "-O2", "-std=c++20", "-pthread", f"-I{inc_dir}", cpp_src, "-o", bin_p],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            pytest.fail(f"repack_ep_to_tp.cpp failed to compile:\n{comp.stderr}")

        rng = np.random.default_rng(88)
        w0 = rng.normal(0.0, 0.05, size=(32, 64)).astype(np.float32)
        w1 = rng.normal(0.0, 0.05, size=(32, 64)).astype(np.float32)
        q0 = quantize_matrix_exl3(w0, bpw_x100=300, seed=10, beam_states=16, use_cuda=False)
        q1 = quantize_matrix_exl3(w1, bpw_x100=300, seed=11, beam_states=16, use_cuda=False)

        norm_rec = TensorRecord("norm.weight", TensorDType.FP32, (64,), np.ones(64, np.float32).tobytes())
        e0_rec = TensorRecord(
            "layers.0.ffn.experts.0.w1.weight",
            TensorDType.EXL3_TRELLIS,
            (32, 64),
            data=q0.tiles_packed,
            scale=q0.tile_scales,
            aux=q0.su_sv_aux,
            bpw_x100=300,
            flags=1,
        )
        e1_rec = TensorRecord(
            "layers.0.ffn.experts.1.w1.weight",
            TensorDType.EXL3_TRELLIS,
            (32, 64),
            data=q1.tiles_packed,
            scale=q1.tile_scales,
            aux=q1.su_sv_aux,
            bpw_x100=300,
            flags=1,
        )

        in0_p = os.path.join(tmp, "in0.spkw")
        in1_p = os.path.join(tmp, "in1.spkw")
        out0_p = os.path.join(tmp, "out0.spkw")
        out1_p = os.path.join(tmp, "out1.spkw")
        write_spkw(in0_p, {"num_hidden_layers": 1}, [norm_rec, e0_rec], 2, 0, ParallelMode.TP_EP_2X)
        write_spkw(in1_p, {"num_hidden_layers": 1}, [norm_rec, e1_rec], 2, 1, ParallelMode.TP_EP_2X)

        rc = subprocess.run(
            [bin_p, "--in0", in0_p, "--in1", in1_p, "--out0", out0_p, "--out1", out1_p],
            capture_output=True,
            text=True,
        )
        assert rc.returncode == 0, f"repack failed: {rc.stderr}"
        assert not os.path.exists(out0_p + ".tmp")
        assert not os.path.exists(out1_p + ".tmp")

        rep0 = read_spkw(out0_p)
        rep1 = read_spkw(out1_p)
        assert rep0.crc32 != 0 and rep1.crc32 != 0
        assert rep0.tensor_map["layers.0.ffn.experts.0.w1.weight"].shape == (16, 64)
        assert rep1.tensor_map["layers.0.ffn.experts.0.w1.weight"].shape == (16, 64)

        # Extra non-expert tensor present in in1 but missing in in0 must fail!
        extra_rec = TensorRecord("extra_dense.weight", TensorDType.FP32, (4,), np.ones(4, np.float32).tobytes())
        bad_in1_p = os.path.join(tmp, "bad_in1.spkw")
        write_spkw(bad_in1_p, {"num_hidden_layers": 1}, [norm_rec, extra_rec, e1_rec], 2, 1, ParallelMode.TP_EP_2X)
        rc_missing = subprocess.run(
            [bin_p, "--in0", in0_p, "--in1", bad_in1_p, "--out0", out0_p, "--out1", out1_p],
            capture_output=True,
            text=True,
        )
        assert rc_missing.returncode != 0
        assert "Missing non-expert tensor in in0" in rc_missing.stderr

        # Invalid TCP port out of [1, 65535] must fail cleanly!
        rc_port = subprocess.run(
            [bin_p, "--in0", in0_p, "--in1", in1_p, "--out0", out0_p, "--out1", "tcp:127.0.0.1:70000"],
            capture_output=True,
            text=True,
        )
        assert rc_port.returncode != 0
        assert "port" in rc_port.stderr.lower()


def test_exl3_2x_wo_a_block_scale_and_strict_attn_sharding_torch() -> None:
    """Verify exl3-2x dequantizes 128x128 FP32-scaled wo_a before TP slicing and preserves .attn.indexer.*."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("PyTorch >= 2.1 with float8_e4m3fn is required")
    st_torch = pytest.importorskip("safetensors.torch")
    save_file = st_torch.save_file

    from tools.quantizer.quantize_1214 import export_synthetic_or_hf_to_spkw

    hidden = 128
    inter = 64
    vocab = 32
    cfg = {
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "moe_intermediate_size": inter,
            "num_hidden_layers": 1,
            "n_routed_experts": 2,
            "num_nextn_predict_layers": 0,
            "dspark_n_routed_experts": 0,
            "engram_num_embeddings": [16, 16],
            "engram_head_dim": 64,
        }
    }

    with tempfile.TemporaryDirectory() as tmp:
        hf_dir = os.path.join(tmp, "hf_2x")
        out_dir = os.path.join(tmp, "out_2x")
        os.makedirs(hf_dir, exist_ok=True)
        with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        # [128, 256] wo_a with [1, 2] FP32 128x128 block scale: previously miscomputed Rank 0 & crashed Rank 1!
        wo_a_base = torch.ones((128, 256), dtype=torch.float32).to(torch.float8_e4m3fn)
        wo_a_scale = torch.tensor([[2.0, 0.5]], dtype=torch.float32)

        tensors: dict[str, torch.Tensor] = {
            "model.embed.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
            "head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
            "model.layers.0.self_attn.wo_a.weight": wo_a_base,
            "model.layers.0.self_attn.wo_a.weight_scale_inv": wo_a_scale,
            "model.layers.0.self_attn.wq_b.weight": torch.ones((128, 64), dtype=torch.float32).to(torch.float8_e4m3fn),
            "model.layers.0.self_attn.wq_b.weight_scale_inv": torch.full((4, 2), 127, dtype=torch.uint8),
            "model.layers.0.self_attn.wo_b.weight": torch.ones((128, 64), dtype=torch.float32).to(torch.float8_e4m3fn),
            "model.layers.0.self_attn.wo_b.weight_scale_inv": torch.full((4, 2), 127, dtype=torch.uint8),
            "model.layers.0.self_attn.attn_sink": torch.arange(8, dtype=torch.float32),
            "model.layers.0.hc_attn_fn": torch.full((24, 4 * hidden), 3.0, dtype=torch.float32),
            # Indexer weights MUST remain replicated (never TP-sliced!)
            "model.layers.0.self_attn.indexer.wq_b.weight": torch.ones((128, 64), dtype=torch.float32).to(
                torch.float8_e4m3fn
            ),
            "model.layers.0.self_attn.indexer.wq_b.weight_scale_inv": torch.full((4, 2), 127, dtype=torch.uint8),
            "model.layers.0.self_attn.indexer.weights_proj.weight": torch.ones((64, 128), dtype=torch.bfloat16),
        }
        for eid in range(2):
            for proj, sh in (("w1", (inter, hidden)), ("w3", (inter, hidden)), ("w2", (hidden, inter))):
                tensors[f"model.layers.0.mlp.experts.{eid}.{proj}.weight"] = (
                    torch.randn(*sh, dtype=torch.bfloat16) * 0.05
                )

        save_file(tensors, os.path.join(hf_dir, "model.safetensors"))

        rep = export_synthetic_or_hf_to_spkw(
            hf_dir=hf_dir,
            out_dir=out_dir,
            mode="exl3-2x",
            beam_states=16,
            max_per_rank_gib=103.0,
        )
        assert rep["world_size"] == 2
        assert rep["routed_quantized_new"] == 6

        r0 = read_spkw(rep["rank_files"][0]["path"]).tensor_map
        r1 = read_spkw(rep["rank_files"][1]["path"]).tensor_map

        # Verify wo_a.weight on Rank 0 & Rank 1: BF16 [64, 256], left 128 cols = 2.0, right 128 cols = 0.5
        for rank_map in (r0, r1):
            rec_woa = rank_map["layers.0.attn.wo_a.weight"]
            assert rec_woa.dtype == TensorDType.BF16
            assert rec_woa.shape == (64, 256)
            woa_u16 = np.frombuffer(rec_woa.data, dtype=np.uint16).copy().reshape(64, 256)
            woa_bf16 = torch.from_numpy(woa_u16).view(torch.bfloat16).float().numpy()
            assert np.allclose(woa_bf16[:, :128], 2.0)
            assert np.allclose(woa_bf16[:, 128:], 0.5)

        # Verify strict .attn. sharding vs unsliced .attn.indexer.*
        assert r0["layers.0.attn.wq_b.weight"].shape == (64, 64)
        assert r1["layers.0.attn.wq_b.weight"].shape == (64, 64)
        assert r0["layers.0.attn.wo_b.weight"].shape == (128, 32)
        assert r1["layers.0.attn.wo_b.weight"].shape == (128, 32)
        assert r0["layers.0.attn.attn_sink"].shape == (4,)
        assert r1["layers.0.attn.attn_sink"].shape == (4,)
        assert r0["layers.0.attn.indexer.wq_b.weight"].shape == (128, 64)
        assert r1["layers.0.attn.indexer.wq_b.weight"].shape == (128, 64)
        assert r0["layers.0.attn.indexer.weights_proj.weight"].shape == (64, 128)
        assert r1["layers.0.attn.indexer.weights_proj.weight"].shape == (64, 128)
        # Non-.weight 2D FP32 tensor (hc_attn_fn) must NEVER self-alias as its own scale (must stay exact 3.0 FP32, not 9.0 BF16!)
        assert r0["layers.0.hc_attn_fn"].dtype == TensorDType.FP32
        hc_vals = np.frombuffer(r0["layers.0.hc_attn_fn"].data, dtype=np.float32)
        assert np.allclose(hc_vals, 3.0)

        # Re-running with same beam_states hits .ckpt_cache; truncating a .tiles file invalidates & re-quantizes!
        ck_tiles = [
            os.path.join(out_dir, ".ckpt_cache", "L00", fn)
            for fn in os.listdir(os.path.join(out_dir, ".ckpt_cache", "L00"))
            if fn.endswith(".tiles")
        ]
        assert len(ck_tiles) == 6
        with open(ck_tiles[0], "wb") as bad_tf:
            bad_tf.write(b"corrupt")
        rep_resume = export_synthetic_or_hf_to_spkw(
            hf_dir=hf_dir,
            out_dir=out_dir,
            mode="exl3-2x",
            beam_states=16,
            max_per_rank_gib=103.0,
        )
        assert rep_resume["routed_from_cache"] == 5
        assert rep_resume["routed_quantized_new"] == 1


def test_native_3x_tp3_lossless_slicing_bit_exact() -> None:
    """Verify native-3x-tp3 produces 3 rank .spkw files with 100% lossless bit-exact MXFP4/MXFP8 TP=3 slices."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("PyTorch >= 2.1 with float8_e4m3fn is required")
    st_torch = pytest.importorskip("safetensors.torch")
    save_file = st_torch.save_file

    from tools.quantizer.quantize_1214 import export_synthetic_or_hf_to_spkw

    rng = np.random.default_rng(333)
    hidden = 128
    inter = 96  # divisible by 3 -> 32 per rank (MXFP4 block_size=32 aligned!)
    vocab = 31  # non-divisible by 3 -> 11, 10, 10

    cfg = {
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "moe_intermediate_size": inter,
            "num_hidden_layers": 1,
            "n_routed_experts": 3,
            "num_nextn_predict_layers": 1,
            "dspark_n_routed_experts": 2,
            "engram_num_embeddings": [16, 16],
            "engram_head_dim": 64,
        }
    }

    with tempfile.TemporaryDirectory() as tmp:
        hf_dir = os.path.join(tmp, "hf")
        out_dir = os.path.join(tmp, "out_tp3")
        os.makedirs(hf_dir, exist_ok=True)
        with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        tensors: dict[str, torch.Tensor] = {
            "model.embed.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
            "head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
            "model.layers.0.ffn.shared_experts.w1.weight": torch.randn(inter, hidden).to(torch.float8_e4m3fn),
            "model.layers.0.ffn.shared_experts.w1.scale": torch.randint(
                120, 134, (inter // 32, hidden // 32), dtype=torch.uint8
            ),
            "model.layers.0.ffn.shared_experts.w2.weight": torch.randn(hidden, inter).to(torch.float8_e4m3fn),
            "model.layers.0.ffn.shared_experts.w2.scale": torch.randint(
                120, 134, (hidden // 32, inter // 32), dtype=torch.uint8
            ),
        }
        # Routed experts (MXFP4 packed int8 + ue8m0 scale)
        for pfx, n_exp in [("model.layers.0.ffn.experts", 3), ("model.mtp.0.ffn.experts", 2)]:
            for eid in range(n_exp):
                tensors[f"{pfx}.{eid}.w1.weight"] = torch.from_numpy(
                    rng.integers(-128, 127, size=(inter, hidden // 2), dtype=np.int8)
                )
                tensors[f"{pfx}.{eid}.w1.scale"] = torch.from_numpy(
                    rng.integers(120, 134, size=(inter, hidden // 32), dtype=np.uint8)
                )
                tensors[f"{pfx}.{eid}.w3.weight"] = torch.from_numpy(
                    rng.integers(-128, 127, size=(inter, hidden // 2), dtype=np.int8)
                )
                tensors[f"{pfx}.{eid}.w3.scale"] = torch.from_numpy(
                    rng.integers(120, 134, size=(inter, hidden // 32), dtype=np.uint8)
                )
                tensors[f"{pfx}.{eid}.w2.weight"] = torch.from_numpy(
                    rng.integers(-128, 127, size=(hidden, inter // 2), dtype=np.int8)
                )
                tensors[f"{pfx}.{eid}.w2.scale"] = torch.from_numpy(
                    rng.integers(120, 134, size=(hidden, inter // 32), dtype=np.uint8)
                )

        save_file(tensors, os.path.join(hf_dir, "model.safetensors"))

        report = export_synthetic_or_hf_to_spkw(
            hf_dir=hf_dir,
            out_dir=out_dir,
            mode="native-3x-tp3",
            max_per_rank_gib=103.0,
        )
        assert report["world_size"] == 3
        assert report["moe_tp"] is True
        assert len(report["rank_files"]) == 3
        for r in range(3):
            assert os.path.basename(report["rank_files"][r]["path"]) == f"rank{r}-tp3-ws3.spkw"

        ranks = [read_spkw(report["rank_files"][r]["path"]).tensor_map for r in range(3)]
        # Every rank must have ALL routed & MTP experts with TP=3 sliced inter=32
        for check_name in ("layers.0.ffn.experts.2.w1.weight", "mtp.0.ffn.experts.1.w1.weight"):
            src_k = "model." + check_name
            ref_f32 = dequant_mxfp4_to_f32(
                tensors[src_k].numpy(), tensors[src_k.replace(".weight", ".scale")].numpy()
            )
            parts = []
            for r in range(3):
                rec_r = ranks[r][check_name]
                assert rec_r.dtype == TensorDType.MXFP4_UE8M0
                assert rec_r.shape == (inter // 3, hidden)
                d_arr = np.frombuffer(rec_r.data, dtype=np.uint8).reshape(inter // 3, hidden // 2)
                s_arr = np.frombuffer(rec_r.scale, dtype=np.uint8).reshape(inter // 3, hidden // 32)
                parts.append(dequant_mxfp4_to_f32(d_arr, s_arr))
            assert np.array_equal(np.concatenate(parts, axis=0), ref_f32), f"Row-TP mismatch on {check_name}"

        for check_name in ("layers.0.ffn.experts.2.w2.weight", "mtp.0.ffn.experts.1.w2.weight"):
            src_k = "model." + check_name
            ref_f32 = dequant_mxfp4_to_f32(
                tensors[src_k].numpy(), tensors[src_k.replace(".weight", ".scale")].numpy()
            )
            parts = []
            for r in range(3):
                rec_r = ranks[r][check_name]
                assert rec_r.dtype == TensorDType.MXFP4_UE8M0
                assert rec_r.shape == (hidden, inter // 3)
                d_arr = np.frombuffer(rec_r.data, dtype=np.uint8).reshape(hidden, (inter // 3) // 2)
                s_arr = np.frombuffer(rec_r.scale, dtype=np.uint8).reshape(hidden, (inter // 3) // 32)
                parts.append(dequant_mxfp4_to_f32(d_arr, s_arr))
            assert np.array_equal(np.concatenate(parts, axis=1), ref_f32), f"Col-TP mismatch on {check_name}"

        # Shared experts w1 (row-shard) and w2 (col-shard) exact MXFP8 slice
        for r in range(3):
            r_w1 = ranks[r]["layers.0.ffn.shared_experts.w1.weight"]
            r_w2 = ranks[r]["layers.0.ffn.shared_experts.w2.weight"]
            assert r_w1.dtype == TensorDType.MXFP8_UE8M0 and r_w1.shape == (inter // 3, hidden)
            assert r_w2.dtype == TensorDType.MXFP8_UE8M0 and r_w2.shape == (hidden, inter // 3)
            assert ranks[r]["embed.weight"].shape[0] == (11 if r == 0 else 10)


def test_abliterate_cli_build_overlay_single_safetensors_and_shared_w2_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cli.py build-overlay enforces --kl-measured, loads single model.safetensors & ffn_layer_*, and checks scale dtype."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("PyTorch >= 2.1 with float8_e4m3fn is required")
    st_torch = pytest.importorskip("safetensors.torch")
    save_file = st_torch.save_file

    import sys

    from tools.abliterate.cli import main as ablit_cli_main

    with tempfile.TemporaryDirectory() as tmp:
        hf_dir = os.path.join(tmp, "hf_single")
        os.makedirs(hf_dir, exist_ok=True)
        tensors = {
            "model.layers.10.self_attn.wo_b.weight": torch.randn(64, 64).to(torch.float8_e4m3fn),
            "model.layers.10.self_attn.wo_b.weight_scale_inv": torch.full((2, 2), 127, dtype=torch.uint8),
            # BF16 shared_experts.w2 with no UE8M0 scale (or FP32 block scale) to verify dtype check
            "model.layers.10.mlp.shared_experts.w2.weight": torch.randn(64, 32, dtype=torch.bfloat16) * 0.1,
        }
        save_file(tensors, os.path.join(hf_dir, "model.safetensors"))

        npz_p = os.path.join(tmp, "dirs.npz")
        np.savez(
            npz_p,
            layer_10=np.eye(64, dtype=np.float32)[2],
            ffn_layer_10=np.eye(64, dtype=np.float32)[4],
        )
        out_spko = os.path.join(tmp, "cli_out.spko")

        # Missing --kl-measured without --allow-unverified-kl must fail
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "spark-abliterate",
                "build-overlay",
                "--hf-dir",
                hf_dir,
                "--directions-npz",
                npz_p,
                "--out",
                out_spko,
                "--layer-start",
                "10",
                "--layer-end",
                "10",
            ],
        )
        with pytest.raises(ValueError, match="--kl-measured is required"):
            ablit_cli_main()

        # Passing --kl-measured=0.009 succeeds and writes both wo_b and shared_experts.w2
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "spark-abliterate",
                "build-overlay",
                "--hf-dir",
                hf_dir,
                "--directions-npz",
                npz_p,
                "--out",
                out_spko,
                "--layer-start",
                "10",
                "--layer-end",
                "10",
                "--kl-measured",
                "0.009",
            ],
        )
        ablit_cli_main()
        loaded = read_spko(out_spko)
        assert loaded.crc32 != 0
        assert "layers.10.attn.wo_b.weight" in loaded.tensor_map
        assert "layers.10.ffn.shared_experts.w2.weight" in loaded.tensor_map


def test_spinquant_kbvq_and_heph_refinement() -> None:
    """Verify SpinQuant discrete RHT signs & Cayley rotations, HEPH scale refinement, and KBVQ-MoE debiasing."""
    from tools.quantizer.spin_kbvq import (
        apply_orthogonal_fusion,
        cayley_orthogonal_matrix,
        kbvq_debias_expert_scales,
        kbvq_extract_shared_expert_basis,
        optimize_rht_signs_spinquant,
        optimize_spinquant_cayley_rotation,
    )
    from tools.quantizer.spkw_packer_helpers import _expected_exl3_blob_sizes
    from tools.quantizer.trellis import (
        apply_rht_2d,
        dequantize_matrix_exl3,
        encode_trellis_tile_viterbi,
        invert_rht_2d,
        quantize_matrix_exl3,
    )

    rng = np.random.default_rng(20261222)

    # 1. SpinQuant discrete Hadamard sign coordinate descent + HEPH 2-pass Viterbi scale ratchet
    su_planted = rng.choice(np.array([-1, 1], dtype=np.int8), size=32)
    sv_planted = rng.choice(np.array([-1, 1], dtype=np.int8), size=64)
    rot_spikes = rng.normal(0.0, 0.08, size=(32, 64)).astype(np.float32)
    rot_spikes[0, 0] = 3.5
    rot_spikes[16, 17] = -3.2
    rot_spikes[5, 33] = 2.9
    w_outlier = invert_rht_2d(rot_spikes, su_planted, sv_planted)
    h_diag = np.linspace(0.5, 2.5, 64, dtype=np.float32)

    su_rand, sv_rand = optimize_rht_signs_spinquant(w_outlier, hessian_diag=h_diag, seed=7, n_sweeps=0)
    su_opt, sv_opt = optimize_rht_signs_spinquant(w_outlier, hessian_diag=h_diag, seed=7, n_sweeps=2)
    assert su_opt.dtype == np.int8 and sv_opt.dtype == np.int8
    assert set(np.unique(su_opt)).issubset({-1, 1}) and set(np.unique(sv_opt)).issubset({-1, 1})

    l4_rand = float(np.sum(apply_rht_2d(w_outlier, su_rand, sv_rand) ** 4))
    l4_opt = float(np.sum(apply_rht_2d(w_outlier, su_opt, sv_opt) ** 4))
    assert l4_opt <= l4_rand, f"Expected SpinQuant sign descent to reduce L4 outliers ({l4_opt} vs {l4_rand})"

    _, _, mse_unref = encode_trellis_tile_viterbi(
        rot_spikes[:16, :16], 250, beam_states=32, refine_scale=False, heph_two_pass=False
    )
    _, _, mse_heph2 = encode_trellis_tile_viterbi(
        rot_spikes[:16, :16], 250, beam_states=32, refine_scale=True, heph_two_pass=True
    )
    assert mse_heph2 <= mse_unref + 1e-12

    q_sq = quantize_matrix_exl3(
        w_outlier, 250, hessian_diag=h_diag, seed=7, beam_states=32, use_cuda=False, spinquant_signs=True, heph_two_pass=True
    )
    exp_tb, exp_sb, exp_ab = _expected_exl3_blob_sizes((32, 64), 250)
    assert (len(q_sq.tiles_packed), len(q_sq.tile_scales), len(q_sq.su_sv_aux)) == (exp_tb, exp_sb, exp_ab)
    w_rec = dequantize_matrix_exl3(q_sq)
    assert w_rec.shape == (32, 64) and q_sq.cosine_sim > 0.94

    # 2. Stiefel-manifold Cayley rotation & zero-runtime-overhead linear layer fusion
    skew = rng.normal(0.0, 0.4, size=(16, 16))
    r_mat = cayley_orthogonal_matrix(skew)
    assert np.linalg.norm(r_mat.T @ r_mat - np.eye(16)) < 1e-10

    x_act = rng.normal(0.0, 0.3, size=(64, 16)).astype(np.float32)
    x_act[:, 0] *= 14.0  # Massive channel-0 activation outlier
    rot = optimize_spinquant_cayley_rotation(x_act, n_steps=20, lr=0.10, seed=1214)
    assert np.linalg.norm(rot.T @ rot - np.eye(16)) < 1e-5
    assert float(np.mean((x_act @ rot) ** 4)) < float(np.mean(x_act**4)) * 0.65

    w_in = rng.normal(0.0, 0.2, size=(32, 16)).astype(np.float32)
    w_out = rng.normal(0.0, 0.2, size=(24, 16)).astype(np.float32)
    w_in_f, w_out_f = apply_orthogonal_fusion(w_in, w_out, rot)
    assert np.allclose((x_act @ rot) @ w_in_f.T, x_act @ w_in.T, atol=1e-4)

    # 3. ICLR 2026 KBVQ-MoE shared-basis extraction & cross-expert scale debiasing (.spkw bitstream preserved)
    w_shared = rng.normal(0.0, 0.35, size=(32, 32)).astype(np.float32)
    b1 = rng.normal(0.0, 0.25, size=(32, 32)).astype(np.float32)
    b2 = rng.normal(0.0, 0.20, size=(32, 32)).astype(np.float32)
    experts = [
        (w_shared + (0.6 - 0.2 * e) * b1 + ((-1.0) ** e) * 0.3 * b2 + rng.normal(0.0, 0.02, size=(32, 32))).astype(np.float32)
        for e in range(6)
    ]
    basis = kbvq_extract_shared_expert_basis(experts, rank=2)
    assert basis.explained_variance_ratio > 0.85

    q_exps = [quantize_matrix_exl3(w_e, 200, seed=100 + i, beam_states=16, use_cuda=False) for i, w_e in enumerate(experts)]
    drift_before = float(
        np.linalg.norm(np.mean([experts[i] - dequantize_matrix_exl3(q_exps[i]) for i in range(6)], axis=0))
    )
    q_debiased = kbvq_debias_expert_scales(experts, q_exps, debias_lambda=0.8)
    drift_after = float(
        np.linalg.norm(np.mean([experts[i] - dequantize_matrix_exl3(q_debiased[i]) for i in range(6)], axis=0))
    )
    assert drift_after <= drift_before + 1e-7
    for i in range(6):
        assert q_debiased[i].tiles_packed == q_exps[i].tiles_packed
        assert q_debiased[i].su_sv_aux == q_exps[i].su_sv_aux


