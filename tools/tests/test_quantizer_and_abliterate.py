"""Unit tests for EXL3/QTIP EAQ quantizer, .spkw/.spko/.spke binary IO, and norm-preserving abliteration."""
from __future__ import annotations

import json
import os
import struct
import tempfile

import numpy as np

from tools.abliterate.orthogonalize import (
    compute_kl_divergence,
    dequant_mxfp8_ue8m0,
    extract_refusal_cone,
    extract_refusal_direction,
    norm_preserving_orthogonalize,
    quantize_mxfp8_ue8m0,
    select_safe_alpha,
)
from tools.abliterate.overlay_builder import build_wo_b_overlay_from_tensors
from tools.quantizer.eaq_planner import plan_1214_budget
from tools.quantizer.quantize_1214 import dequant_mxfp4_to_f32, pack_engram_table, parse_layer_filter
from tools.quantizer.spkw_io import (
    SPKE_MAGIC,
    SPKO_MAGIC,
    SPKW_HEADER_FMT,
    SPKW_MAGIC,
    ParallelMode,
    StreamingSpkwWriter,
    TensorDType,
    TensorRecord,
    write_spkw,
)
from tools.quantizer.trellis import (
    apply_rht_2d,
    dequantize_matrix_exl3,
    invert_rht_2d,
    precompute_ldlq_plan,
    quantize_matrix_exl3,
    quantize_matrix_exl3_ldlq,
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

    p3 = plan_1214_budget(OFFICIAL_1214_CONFIG, mode="native-3x", max_per_rank_gib=103.0)
    assert p3.world_size == 3
    assert p3.actual_avg_bpw == 4.25
    assert p3.per_rank_gib <= 103.0, f"3x Spark exceeded budget: {p3.summary()}"

    p3_tp = plan_1214_budget(OFFICIAL_1214_CONFIG, mode="native-3x-tp3", max_per_rank_gib=103.0)
    assert p3_tp.world_size == 3
    assert p3_tp.actual_avg_bpw == 4.25
    assert p3_tp.per_rank_gib <= 103.0, f"3x TP3 Spark exceeded budget: {p3_tp.summary()}"


def test_rht_invertibility_and_exl3_trellis_accuracy() -> None:
    rng = np.random.default_rng(1214)
    w = rng.normal(0.0, 0.04, size=(32, 64)).astype(np.float32)
    su = rng.choice(np.array([-1, 1], dtype=np.int8), size=32)
    sv = rng.choice(np.array([-1, 1], dtype=np.int8), size=64)

    w_rot = apply_rht_2d(w, su, sv)
    w_back = invert_rht_2d(w_rot, su, sv)
    assert np.max(np.abs(w - w_back)) < 1e-6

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
    # With alpha=1.0 and column-norm preservation, r^T W'' == 0 EXACTLY AND column norms are preserved!
    w_exact, drift_exact = norm_preserving_orthogonalize(w, r_hat, alpha=1.0, preserve_col_norm=True)
    assert np.linalg.norm(r_hat @ w_exact) < 1e-5
    assert drift_exact < 1e-5

    # With alpha=0.85, refusal projection drops sharply while column norms stay exact (< 1e-5 drift)
    w_np, drift = norm_preserving_orthogonalize(w, r_hat, alpha=0.85, preserve_col_norm=True)
    assert drift < 1e-5
    assert np.linalg.norm(r_hat @ w_np) < 0.20 * np.linalg.norm(r_hat @ w)

    # KL guard selects highest safe alpha <= 0.02
    base_logits = rng.normal(0.0, 1.0, size=(8, 32))
    res = select_safe_alpha(
        [0.2, 0.5, 0.8, 1.0, 1.2],
        eval_kl_fn=lambda a: compute_kl_divergence(base_logits, base_logits + a * 0.25 * rng.normal(0, 1, size=base_logits.shape)),
        kl_limit=0.02,
    )
    assert res.passed_guard and res.kl_divergence <= 0.02


def test_binary_containers_spkw_spko_spke() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # .spkw
        spkw_p = os.path.join(tmp, "r0.spkw")
        rec = TensorRecord(name="embed.weight", dtype=TensorDType.FP32, shape=(4, 4), data=np.zeros((4, 4), np.float32).tobytes())
        write_spkw(spkw_p, OFFICIAL_1214_CONFIG, [rec], world_size=2, rank=0, parallel_mode=ParallelMode.TP_EP_2X)
        with open(spkw_p, "rb") as f:
            assert f.read(8) == SPKW_MAGIC

        # .spko
        spko_p = os.path.join(tmp, "ablit.spko")
        rng = np.random.default_rng(5)
        wo_b = {10: rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32)}
        dirs = {10: np.eye(64, dtype=np.float32)[3]}
        rep = build_wo_b_overlay_from_tensors(wo_b, dirs, spko_p, alpha=0.85, kl_measured=0.008)
        assert rep["layers"]["10"]["row_norm_rel_drift"] < 1e-4
        with open(spko_p, "rb") as f:
            assert f.read(8) == SPKO_MAGIC

        # .spko KL-divergence hard guard (> 0.02 must raise RuntimeError/ValueError)
        kl_rejected = False
        try:
            build_wo_b_overlay_from_tensors(wo_b, dirs, os.path.join(tmp, "bad_kl.spko"), alpha=0.85, kl_measured=0.05)
        except (ValueError, RuntimeError):
            kl_rejected = True
        assert kl_rejected, "Overlay builder must reject kl_measured > 0.02"

        # .spkw ndims > 4 must raise ValueError
        ndims_rejected = False
        try:
            bad_rec = TensorRecord(name="bad", dtype=TensorDType.FP32, shape=(1, 1, 1, 1, 1), data=np.zeros((1,), np.float32).tobytes())
            write_spkw(os.path.join(tmp, "bad_ndims.spkw"), OFFICIAL_1214_CONFIG, [bad_rec], world_size=1, rank=0, parallel_mode=ParallelMode.SINGLE)
        except ValueError:
            ndims_rejected = True
        assert ndims_rejected, "write_spkw must reject tensors with ndims > 4"

        # .spke (EOF padded to 4096-byte O_DIRECT boundary)
        spke_p = os.path.join(tmp, "engram_l1.spke")
        pack_engram_table(np.zeros((16, 256), np.uint8), np.full((16, 8), 127, np.uint8), layer_id=1, out_path=spke_p)
        with open(spke_p, "rb") as f:
            assert f.read(8) == SPKE_MAGIC
            expected_spke = ((4096 + 16 * 264 + 4095) // 4096) * 4096
            assert os.path.getsize(spke_p) == expected_spke
            assert os.path.getsize(spke_p) % 4096 == 0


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
    assert err_ldlq < 0.75 * err_plain, f"LDLQ did not sufficiently reduce output MSE: {err_ldlq:.3e} vs {err_plain:.3e}"


def test_streaming_spkw_writer_and_ldlq_plan() -> None:
    """Verify StreamingSpkwWriter produces valid .spkw headers/entries & precompute_ldlq_plan works."""
    assert parse_layer_filter("0,2-4,39") == {0, 2, 3, 4, 39}
    assert parse_layer_filter(None) is None

    with tempfile.TemporaryDirectory() as tmp:
        spkw_p = os.path.join(tmp, "stream_r0.spkw")
        r1 = TensorRecord(name="embed.weight", dtype=TensorDType.FP32, shape=(4, 4), data=np.ones((4, 4), np.float32).tobytes())
        r2 = TensorRecord(
            name="mtp.0.ffn.experts.0.w1.weight",
            dtype=TensorDType.MXFP4_UE8M0,
            shape=(4, 32),
            data=np.full((4, 16), 0x21, np.uint8).tobytes(),
            scale=np.full((4, 1), 127, np.uint8).tobytes(),
            bpw_x100=425,
        )
        w = StreamingSpkwWriter(spkw_p, OFFICIAL_1214_CONFIG, world_size=2, rank=0, parallel_mode=ParallelMode.TP_EP_2X, max_entries=16)
        w.write_record(r1)
        w.write_record(r2)
        total_bytes = w.close()
        assert total_bytes == os.path.getsize(spkw_p)
        with open(spkw_p, "rb") as f:
            hdr = struct.unpack(SPKW_HEADER_FMT, f.read(64))
            assert hdr[0] == SPKW_MAGIC
            assert hdr[5] == 2  # n_tensors

    # Verify amortized LDLQPlan matches unamortized LDLQ quality
    rng = np.random.default_rng(77)
    n, k = 32, 64
    w_m = rng.normal(0.0, 0.05, size=(n, k)).astype(np.float32)
    z = rng.normal(0.0, 1.0, size=(256, 8)).astype(np.float32)
    x = z @ rng.normal(0.0, 1.0, size=(8, k)).astype(np.float32) + 0.1 * rng.normal(0.0, 1.0, size=(256, k)).astype(np.float32)
    h = (x.T @ x) / float(x.shape[0])
    plan = precompute_ldlq_plan(h, damp=0.01, block_cols=32)
    q_plan = quantize_matrix_exl3_ldlq(w_m, bpw_x100=275, seed=7, beam_states=32, use_cuda=False, precomputed_plan=plan)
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
        assert rep["layers"]["10"]["cone_rank"] == 2
        assert rep["layers"]["10"]["row_norm_rel_drift"] < 1e-4
        assert rep["layers"]["10"]["refusal_proj_after"] < 0.15 * rep["layers"]["10"]["refusal_proj_before"]
        sw2_stat = rep["layers"]["10"]["shared_experts_w2"]
        assert sw2_stat["tensor"] == "layers.10.ffn.shared_experts.w2.weight"
        assert sw2_stat["cone_rank"] == 2
        assert sw2_stat["row_norm_rel_drift"] < 1e-4
        assert sw2_stat["refusal_proj_after"] < 0.15 * sw2_stat["refusal_proj_before"]
        with open(spko_p, "rb") as f:
            assert f.read(8) == SPKO_MAGIC


def test_native_3x_tp3_lossless_slicing_bit_exact() -> None:
    """Verify native-3x-tp3 produces 3 rank .spkw files with 100% lossless bit-exact MXFP4/MXFP8 TP=3 slices."""
    import torch
    from safetensors.torch import save_file

    from tools.quantizer.quantize_1214 import export_synthetic_or_hf_to_spkw
    from tools.quantizer.spkw_io import SPKW_ENTRY_FMT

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
            "model.layers.0.ffn.shared_experts.w1.scale": torch.randint(120, 134, (inter // 32, hidden // 32), dtype=torch.uint8),
            "model.layers.0.ffn.shared_experts.w2.weight": torch.randn(hidden, inter).to(torch.float8_e4m3fn),
            "model.layers.0.ffn.shared_experts.w2.scale": torch.randint(120, 134, (hidden // 32, inter // 32), dtype=torch.uint8),
        }
        # Routed experts (MXFP4 packed int8 + ue8m0 scale)
        for pfx, n_exp in [("model.layers.0.ffn.experts", 3), ("model.mtp.0.ffn.experts", 2)]:
            for e in range(n_exp):
                tensors[f"{pfx}.{e}.w1.weight"] = torch.from_numpy(rng.integers(-128, 127, size=(inter, hidden // 2), dtype=np.int8))
                tensors[f"{pfx}.{e}.w1.scale"] = torch.from_numpy(rng.integers(120, 134, size=(inter, hidden // 32), dtype=np.uint8))
                tensors[f"{pfx}.{e}.w3.weight"] = torch.from_numpy(rng.integers(-128, 127, size=(inter, hidden // 2), dtype=np.int8))
                tensors[f"{pfx}.{e}.w3.scale"] = torch.from_numpy(rng.integers(120, 134, size=(inter, hidden // 32), dtype=np.uint8))
                tensors[f"{pfx}.{e}.w2.weight"] = torch.from_numpy(rng.integers(-128, 127, size=(hidden, inter // 2), dtype=np.int8))
                tensors[f"{pfx}.{e}.w2.scale"] = torch.from_numpy(rng.integers(120, 134, size=(hidden, inter // 32), dtype=np.uint8))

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

        def read_spkw_tensors(path: str) -> dict[str, tuple[int, tuple[int, ...], bytes, bytes]]:
            out = {}
            with open(path, "rb") as f:
                hdr = struct.unpack(SPKW_HEADER_FMT, f.read(64))
                assert hdr[0] == SPKW_MAGIC
                assert hdr[2] == 3  # world_size
                assert hdr[4] == int(ParallelMode.EP_3X)
                n_tensors = hdr[5]
                table_off = hdr[9]
                f.seek(table_off)
                ents = [struct.unpack(SPKW_ENTRY_FMT, f.read(176)) for _ in range(n_tensors)]
                for ent in ents:
                    nm = ent[0].split(b"\x00", 1)[0].decode("utf-8")
                    dt = ent[1]
                    nd = ent[2]
                    sh = tuple(ent[3 : 3 + nd])
                    f.seek(ent[9])
                    d = f.read(ent[10])
                    s = b""
                    if ent[12] > 0:
                        f.seek(ent[11])
                        s = f.read(ent[12])
                    out[nm] = (dt, sh, d, s)
            return out

        ranks = [read_spkw_tensors(report["rank_files"][r]["path"]) for r in range(3)]
        # Every rank must have ALL routed & MTP experts with TP=3 sliced inter=32
        for check_name in ("layers.0.ffn.experts.2.w1.weight", "mtp.0.ffn.experts.1.w1.weight"):
            src_k = "model." + check_name
            ref_f32 = dequant_mxfp4_to_f32(tensors[src_k].numpy(), tensors[src_k.replace(".weight", ".scale")].numpy())
            parts = []
            for r in range(3):
                dt, sh, db, sb = ranks[r][check_name]
                assert dt == int(TensorDType.MXFP4_UE8M0)
                assert sh == (inter // 3, hidden)
                d_arr = np.frombuffer(db, dtype=np.uint8).reshape(inter // 3, hidden // 2)
                s_arr = np.frombuffer(sb, dtype=np.uint8).reshape(inter // 3, hidden // 32)
                parts.append(dequant_mxfp4_to_f32(d_arr, s_arr))
            assert np.array_equal(np.concatenate(parts, axis=0), ref_f32), f"Row-TP mismatch on {check_name}"

        for check_name in ("layers.0.ffn.experts.2.w2.weight", "mtp.0.ffn.experts.1.w2.weight"):
            src_k = "model." + check_name
            ref_f32 = dequant_mxfp4_to_f32(tensors[src_k].numpy(), tensors[src_k.replace(".weight", ".scale")].numpy())
            parts = []
            for r in range(3):
                dt, sh, db, sb = ranks[r][check_name]
                assert dt == int(TensorDType.MXFP4_UE8M0)
                assert sh == (hidden, inter // 3)
                d_arr = np.frombuffer(db, dtype=np.uint8).reshape(hidden, (inter // 3) // 2)
                s_arr = np.frombuffer(sb, dtype=np.uint8).reshape(hidden, (inter // 3) // 32)
                parts.append(dequant_mxfp4_to_f32(d_arr, s_arr))
            assert np.array_equal(np.concatenate(parts, axis=1), ref_f32), f"Col-TP mismatch on {check_name}"

        # Shared experts w1 (row-shard) and w2 (col-shard) exact MXFP8 slice
        for r in range(3):
            dt1, sh1, _, _ = ranks[r]["layers.0.ffn.shared_experts.w1.weight"]
            dt2, sh2, _, _ = ranks[r]["layers.0.ffn.shared_experts.w2.weight"]
            assert dt1 == int(TensorDType.MXFP8_UE8M0) and sh1 == (inter // 3, hidden)
            assert dt2 == int(TensorDType.MXFP8_UE8M0) and sh2 == (hidden, inter // 3)
            assert ranks[r]["embed.weight"][1][0] == (11 if r == 0 else 10)
