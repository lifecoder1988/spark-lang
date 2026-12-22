"""Streaming layer-wise quantizer & .spkw / .spke packer for DeepSeek-V4.1-Flash-1214.

Supports:
  1. `exl3-2x`: 2x DGX Spark EXL3/QTIP 8-state Trellis + RHT + EAQ + optional Block-LDL LDLQ
     (~2.85 bpw routed MoE, <= 103 GiB/rank, zero-RAM-accumulation StreamingSpkwWriter)
  2. `native-3x`: 3x DGX Spark 100% lossless official MXFP4 + MXFP8 (EP=3, ~98 GiB/rank)
  3. `pack-engram`: Streaming interleaved 264 B/row NVMe .spke v1 converter for layers 1 & 14
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from glob import glob
from typing import Any

import numpy as np

from tools.common.spkw_io import (
    ParallelMode,
    StreamingSpkwWriter,
    TensorDType,
    TensorRecord,
)
from tools.quantizer.eaq_planner import EAQPlan, plan_1214_budget
from tools.quantizer.spkw_packer_helpers import (  # noqa: F401
    FP4_LUT,
    _drop_file_page_cache,
    _expected_exl3_blob_sizes,
    _is_vision_tensor,
    _resolve_weight_scale_key,
    _write_atomic_bytes,
    _write_ep_expert_mxfp4_or_bf16,
    _write_non_routed_tensor,
    _write_tp_expert_mxfp4_or_bf16,
    classify_non_routed_tp_shard,
    dequant_block_scaled_to_f32,
    dequant_mxfp4_to_f32,
    dequant_mxfp8_ue8m0_to_f32,
    is_block32_shard_aligned,
    normalize_hf_name,
    pack_engram_from_hf,
    pack_engram_table,
    pack_vision_from_hf,
    parse_layer_filter,
    select_hot_experts_by_rank,
    shard_range,
)
from tools.quantizer.trellis import (
    LDLQPlan,
    precompute_ldlq_plan,
    quantize_matrix_exl3,
    quantize_matrix_exl3_ldlq,
)

_EXPERT_RE = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
_MTP_EXPERT_RE = re.compile(r"mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")


@dataclass
class _StreamingQuantContext:
    hf_dir: str
    mode: str
    use_moe_tp: bool
    plan: EAQPlan
    world_size: int
    pmode: ParallelMode
    n_experts: int
    mtp_experts: int
    beam_states: int
    hessian_dir: str | None
    ldlq_block_cols: int
    spinquant_signs: bool
    heph_two_pass: bool
    layer_filter: set[int] | None
    only_cache: bool
    include_vision: bool
    log_every: int
    ckpt_dir: str
    norm_to_src: dict[str, tuple[str, str]]
    writers: list[StreamingSpkwWriter]
    fp8_e4m3_dtype: Any
    t_quant_start: float
    total_routed_done: int = 0
    total_routed_cached: int = 0
    total_routed_quantized: int = 0
    layer_mse_acc: dict[int, list[float]] = field(default_factory=dict)
    layer_cos_acc: dict[int, list[float]] = field(default_factory=dict)
    ldlq_plan_cache: dict[tuple[int, str], LDLQPlan | None] = field(default_factory=dict)
    hot_experts_cache: dict[int, set[int]] = field(default_factory=dict)


def _load_ldlq_plan_for_layer(
    hessian_dir: str | None,
    layer_id: int,
    proj: str,
    cache: dict[tuple[int, str], LDLQPlan | None],
    block_cols: int = 64,
    damp: float = 0.01,
) -> LDLQPlan | None:
    if not hessian_dir:
        return None
    role = "w2_in" if proj == "w2" else "ffn_in"
    key = (layer_id, role)
    if key in cache:
        return cache[key]
    cand = os.path.join(hessian_dir, f"layer_{layer_id:02d}_{role}.npy")
    if not os.path.exists(cand):
        cache[key] = None
        return None
    h_mat = np.load(cand)
    plan = precompute_ldlq_plan(h_mat, damp=damp, block_cols=block_cols)
    cache[key] = plan
    print(f"[quantize] Loaded LDLQ Hessian {cand} shape={h_mat.shape} block_cols={block_cols}", flush=True)
    return plan


def _has_calibration_expert_scores(hessian_dir: str | None) -> bool:
    if not hessian_dir or not os.path.isdir(hessian_dir):
        return False
    if os.path.exists(os.path.join(hessian_dir, "expert_scores.json")):
        return True
    return bool(glob(os.path.join(hessian_dir, "layer_*_expert_scores.npy")))


def _resolve_layer_hot_experts(
    lid: int,
    n_experts: int,
    n_hot_experts: int,
    world_size: int,
    hessian_dir: str | None,
    hf_dir: str,
    norm_to_src: dict[str, tuple[str, str]],
    ldlq_plan_cache: dict[tuple[int, str], LDLQPlan | None],
    ldlq_block_cols: int,
) -> set[int]:
    """Compute balanced per-rank hot experts for layer `lid` via calibration scores or Hessian/Frobenius norm."""
    if n_hot_experts <= 0:
        return set()

    if hessian_dir:
        npy_p = os.path.join(hessian_dir, f"layer_{lid:02d}_expert_scores.npy")
        if os.path.exists(npy_p):
            arr = np.load(npy_p).astype(np.float64).reshape(-1)
            if arr.shape[0] == n_experts:
                return select_hot_experts_by_rank(arr, n_hot_experts, world_size)
        json_p = os.path.join(hessian_dir, "expert_scores.json")
        if os.path.exists(json_p):
            with open(json_p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if str(lid) in data and len(data[str(lid)]) == n_experts:
                arr = np.asarray(data[str(lid)], dtype=np.float64)
                return select_hot_experts_by_rank(arr, n_hot_experts, world_size)

    import torch
    from safetensors import safe_open

    ldlq_plan = _load_ldlq_plan_for_layer(
        hessian_dir, lid, "w1", ldlq_plan_cache, block_cols=ldlq_block_cols
    )
    h_diag = ldlq_plan.h_diag if ldlq_plan is not None else None

    scores = np.zeros(n_experts, dtype=np.float64)
    by_shard: dict[str, list[tuple[int, str, str | None]]] = {}
    for eid in range(n_experts):
        nk = f"layers.{lid}.ffn.experts.{eid}.w1.weight"
        if nk not in norm_to_src:
            continue
        fn, src_k = norm_to_src[nk]
        scale_src: str | None = None
        if src_k.endswith(".weight"):
            stem = src_k[:-7]
            for sk in (f"{stem}.weight_scale_inv", f"{stem}.scale"):
                nk_s = normalize_hf_name(sk)
                if nk_s in norm_to_src and norm_to_src[nk_s][0] == fn:
                    scale_src = norm_to_src[nk_s][1]
                    break
        by_shard.setdefault(fn, []).append((eid, src_k, scale_src))

    for fn, items in by_shard.items():
        with safe_open(os.path.join(hf_dir, fn), framework="pt", device="cpu") as sf:
            for eid, src_k, scale_src in items:
                t = sf.get_tensor(src_k)
                s_t = sf.get_tensor(scale_src) if scale_src is not None else None
                if t.dtype in (torch.int8, torch.uint8) and s_t is not None:
                    w_f = dequant_mxfp4_to_f32(t.numpy(), s_t.view(torch.uint8).numpy())
                else:
                    w_f = t.float().numpy()
                if h_diag is not None and h_diag.shape[0] == w_f.shape[1]:
                    col_sq = np.sum(w_f.astype(np.float64) ** 2, axis=0)
                    scores[eid] = float(np.dot(col_sq, h_diag.astype(np.float64)))
                else:
                    scores[eid] = float(np.sum(w_f.astype(np.float64) ** 2))

    return select_hot_experts_by_rank(scores, n_hot_experts, world_size)


def _discover_hf_shards(hf_dir: str) -> tuple[list[tuple[str, list[str]]], dict[str, tuple[str, str]], int]:
    from safetensors import safe_open

    index_path = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
    else:
        weight_map = {}
        for fp in sorted(glob(os.path.join(hf_dir, "*.safetensors"))):
            with safe_open(fp, framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    weight_map[k] = os.path.basename(fp)

    file_to_keys: dict[str, list[str]] = {}
    norm_to_src: dict[str, tuple[str, str]] = {}
    est_non_scale_keys = 0
    for k, fn in weight_map.items():
        if ".engram.embed." in k:
            continue
        file_to_keys.setdefault(fn, []).append(k)
        norm_to_src[normalize_hf_name(k)] = (fn, k)
        if not (k.endswith(".scale") or k.endswith(".weight_scale_inv")):
            est_non_scale_keys += 1
    return sorted(file_to_keys.items()), norm_to_src, est_non_scale_keys


def _find_ep_owner_rank(eid: int, total_experts: int, world_size: int) -> int:
    for r in range(world_size):
        st, cnt = shard_range(total_experts, r, world_size)
        if st <= eid < st + cnt:
            return r
    raise AssertionError(f"Failed to map expert {eid}/{total_experts} across world_size={world_size}")


def _try_load_exl3_ckpt_cache(
    ck_base: str,
    expected_shape: tuple[int, int],
    bpw_x100: int,
    only_cache: bool,
) -> tuple[bool, tuple[int, ...], float, float, bytes, bytes, bytes]:
    ck_meta = ck_base + ".json"
    exp_tb, exp_sb, exp_ab = _expected_exl3_blob_sizes(expected_shape, bpw_x100)
    if not (
        os.path.exists(ck_meta)
        and os.path.exists(ck_base + ".tiles")
        and os.path.exists(ck_base + ".scales")
        and os.path.exists(ck_base + ".aux")
    ):
        return False, expected_shape, 0.0, 0.0, b"", b"", b""

    try:
        with open(ck_meta, "r", encoding="utf-8") as mf:
            md = json.load(mf)
        cand_shape = tuple(int(x) for x in md["shape"])
        sz_ok = (
            cand_shape == expected_shape
            and os.path.getsize(ck_base + ".tiles") == exp_tb
            and os.path.getsize(ck_base + ".scales") == exp_sb
            and os.path.getsize(ck_base + ".aux") == exp_ab
        )
        if not sz_ok:
            return False, expected_shape, 0.0, 0.0, b"", b"", b""
        mse_v, cos_v = float(md["mse"]), float(md["cos"])
        if only_cache:
            return True, cand_shape, mse_v, cos_v, b"", b"", b""
        with open(ck_base + ".tiles", "rb") as tf:
            tiles_b = tf.read()
        with open(ck_base + ".scales", "rb") as sf_in:
            scales_b = sf_in.read()
        with open(ck_base + ".aux", "rb") as af:
            aux_b = af.read()
        if len(tiles_b) == exp_tb and len(scales_b) == exp_sb and len(aux_b) == exp_ab:
            return True, cand_shape, mse_v, cos_v, tiles_b, scales_b, aux_b
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        pass
    return False, expected_shape, 0.0, 0.0, b"", b"", b""


def _quantize_and_save_exl3_ckpt(
    t: Any,
    s_t: Any,
    is_mxfp4_src: bool,
    bpw_x100: int,
    lid: int,
    eid: int,
    beam_states: int,
    use_ldlq: bool,
    ldlq_plan: LDLQPlan | None,
    eff_bc: int,
    ck_base: str,
    spinquant_signs: bool = False,
    heph_two_pass: bool = False,
) -> tuple[tuple[int, ...], float, float, bytes, bytes, bytes]:
    import torch

    if is_mxfp4_src:
        assert s_t is not None
        w_f32 = dequant_mxfp4_to_f32(t.numpy(), s_t.view(torch.uint8).numpy())
    else:
        w_f32 = t.float().numpy()

    if use_ldlq and ldlq_plan is not None:
        q = quantize_matrix_exl3_ldlq(
            w_f32,
            bpw_x100,
            seed=lid * 1000 + eid,
            beam_states=beam_states,
            precomputed_plan=ldlq_plan,
            spinquant_signs=spinquant_signs,
            heph_two_pass=heph_two_pass,
        )
    else:
        q = quantize_matrix_exl3(
            w_f32,
            bpw_x100,
            seed=lid * 1000 + eid,
            beam_states=beam_states,
            spinquant_signs=spinquant_signs,
            heph_two_pass=heph_two_pass,
        )

    tiles_b, scales_b, aux_b = q.tiles_packed, q.tile_scales, q.su_sv_aux
    _write_atomic_bytes(ck_base + ".tiles", tiles_b)
    _write_atomic_bytes(ck_base + ".scales", scales_b)
    _write_atomic_bytes(ck_base + ".aux", aux_b)
    ck_meta = ck_base + ".json"
    tmp_m = ck_meta + ".tmp"
    meta_payload = {
        "shape": list(q.shape),
        "bpw_x100": bpw_x100,
        "beam_states": beam_states,
        "ldlq": use_ldlq,
        "ldlq_block_cols": eff_bc,
        "mse": q.mse,
        "cos": q.cosine_sim,
    }
    with open(tmp_m, "w", encoding="utf-8") as mf:
        json.dump(meta_payload, mf)
        mf.flush()
        os.fsync(mf.fileno())
    os.replace(tmp_m, ck_meta)
    return q.shape, q.mse, q.cosine_sim, tiles_b, scales_b, aux_b


def _process_exl3_routed_expert(
    ctx: _StreamingQuantContext,
    norm_k: str,
    lid: int,
    eid: int,
    proj: str,
    owner: int,
    t: Any,
    s_t: Any,
) -> None:
    import torch

    lplan = ctx.plan.layers[lid]
    if lplan.n_hot_experts > 0:
        if lid not in ctx.hot_experts_cache:
            ctx.hot_experts_cache[lid] = _resolve_layer_hot_experts(
                lid=lid,
                n_experts=ctx.n_experts,
                n_hot_experts=lplan.n_hot_experts,
                world_size=ctx.world_size,
                hessian_dir=ctx.hessian_dir,
                hf_dir=ctx.hf_dir,
                norm_to_src=ctx.norm_to_src,
                ldlq_plan_cache=ctx.ldlq_plan_cache,
                ldlq_block_cols=ctx.ldlq_block_cols,
            )
        is_hot = eid in ctx.hot_experts_cache[lid]
    else:
        is_hot = False

    bpw_x100 = lplan.hot_expert_bpw_x100 if is_hot else lplan.default_bpw_x100
    is_mxfp4_src = t.dtype in (torch.int8, torch.uint8) and s_t is not None
    expected_shape = (int(t.shape[0]), int(t.shape[1]) * 2) if is_mxfp4_src else (int(t.shape[0]), int(t.shape[1]))

    ldlq_plan = _load_ldlq_plan_for_layer(
        ctx.hessian_dir, lid, proj, ctx.ldlq_plan_cache, block_cols=ctx.ldlq_block_cols
    )
    use_ldlq = bool(ldlq_plan is not None and ldlq_plan.k == expected_shape[1])
    eff_bc = ldlq_plan.block_cols if (use_ldlq and ldlq_plan is not None) else ctx.ldlq_block_cols
    sq_tag = f"_sq{1 if ctx.spinquant_signs else 0}" if (ctx.spinquant_signs or ctx.heph_two_pass) else ""
    hp_tag = f"_hp{1 if ctx.heph_two_pass else 0}" if ctx.heph_two_pass else ""
    ldlq_tag = f"ldlq{1 if use_ldlq else 0}_bc{eff_bc}{sq_tag}{hp_tag}"

    layer_ck_dir = os.path.join(ctx.ckpt_dir, f"L{lid:02d}")
    os.makedirs(layer_ck_dir, exist_ok=True)
    ck_base = os.path.join(layer_ck_dir, f"e{eid:03d}_{proj}_bpw{bpw_x100}_bs{ctx.beam_states}_{ldlq_tag}")

    cache_hit, shape_t, mse_v, cos_v, tiles_b, scales_b, aux_b = _try_load_exl3_ckpt_cache(
        ck_base, expected_shape, bpw_x100, ctx.only_cache
    )
    if cache_hit:
        ctx.total_routed_cached += 1
    else:
        shape_t, mse_v, cos_v, tiles_b, scales_b, aux_b = _quantize_and_save_exl3_ckpt(
            t,
            s_t,
            is_mxfp4_src,
            bpw_x100,
            lid,
            eid,
            ctx.beam_states,
            use_ldlq,
            ldlq_plan,
            eff_bc,
            ck_base,
            spinquant_signs=ctx.spinquant_signs,
            heph_two_pass=ctx.heph_two_pass,
        )
        ctx.total_routed_quantized += 1

    ctx.layer_mse_acc.setdefault(lid, []).append(mse_v)
    ctx.layer_cos_acc.setdefault(lid, []).append(cos_v)
    ctx.total_routed_done += 1

    if ctx.log_every > 0 and (ctx.total_routed_done % ctx.log_every == 0):
        elapsed = max(time.monotonic() - ctx.t_quant_start, 1e-3)
        ms_per = (elapsed / max(ctx.total_routed_quantized, 1)) * 1000.0
        n_target_layers = len(ctx.layer_filter) if ctx.layer_filter is not None else len(ctx.plan.layers)
        tot_expected = n_target_layers * ctx.n_experts * 3
        rem = max(0, tot_expected - ctx.total_routed_done)
        eta_h = (
            (rem * (elapsed / max(ctx.total_routed_quantized, 1))) / 3600.0
            if ctx.total_routed_quantized > 0
            else 0.0
        )
        avg_c = float(np.mean(ctx.layer_cos_acc[lid]))
        print(
            f"[quantize] L{lid:02d} done={ctx.total_routed_done}/{tot_expected} "
            f"(new={ctx.total_routed_quantized}, cache={ctx.total_routed_cached}) "
            f"| {ms_per:.0f} ms/mat | L{lid:02d} avg_cos={avg_c:.5f} | ETA={eta_h:.2f}h",
            flush=True,
        )

    if not ctx.only_cache:
        ctx.writers[owner].write_record(
            TensorRecord(
                name=norm_k,
                dtype=TensorDType.EXL3_TRELLIS,
                shape=shape_t,
                data=tiles_b,
                scale=scales_b,
                aux=aux_b,
                bpw_x100=bpw_x100,
                flags=1,
            )
        )


def _process_shard(
    ctx: _StreamingQuantContext,
    shard_idx: int,
    n_shards: int,
    fn: str,
    keys: list[str],
) -> None:
    from safetensors import safe_open

    if ctx.layer_filter is not None:
        has_wanted = any(
            (m := _EXPERT_RE.match(normalize_hf_name(k))) is not None and int(m.group(1)) in ctx.layer_filter
            for k in keys
        )
        if not has_wanted:
            return

    fp = os.path.join(ctx.hf_dir, fn)
    with safe_open(fp, framework="pt", device="cpu") as sf:
        key_set = set(keys)
        for src_k in sorted(keys):
            if src_k.endswith(".scale") or src_k.endswith(".weight_scale_inv"):
                continue
            norm_k = normalize_hf_name(src_k)
            if not ctx.include_vision and _is_vision_tensor(norm_k):
                continue

            m_exp = _EXPERT_RE.match(norm_k)
            if m_exp:
                lid, eid, proj = int(m_exp.group(1)), int(m_exp.group(2)), m_exp.group(3)
                if ctx.layer_filter is not None and lid not in ctx.layer_filter:
                    continue
                owner = _find_ep_owner_rank(eid, ctx.n_experts, ctx.world_size)
                t = sf.get_tensor(src_k)
                scale_k = _resolve_weight_scale_key(src_k, key_set)
                s_t = sf.get_tensor(scale_k) if scale_k is not None else None
                if ctx.mode == "exl3-2x":
                    _process_exl3_routed_expert(ctx, norm_k, lid, eid, proj, owner, t, s_t)
                else:
                    if not ctx.only_cache:
                        if ctx.use_moe_tp:
                            _write_tp_expert_mxfp4_or_bf16(ctx.writers, norm_k, proj, t, s_t, ctx.world_size)
                        else:
                            _write_ep_expert_mxfp4_or_bf16(ctx.writers[owner], norm_k, t, s_t)
                    ctx.total_routed_done += 1
                continue

            if ctx.only_cache:
                continue

            m_mtp = _MTP_EXPERT_RE.match(norm_k)
            if m_mtp:
                eid, mtp_proj = int(m_mtp.group(2)), m_mtp.group(3)
                t = sf.get_tensor(src_k)
                scale_k = _resolve_weight_scale_key(src_k, key_set)
                s_t = sf.get_tensor(scale_k) if scale_k is not None else None
                if ctx.use_moe_tp:
                    _write_tp_expert_mxfp4_or_bf16(ctx.writers, norm_k, mtp_proj, t, s_t, ctx.world_size)
                else:
                    owner = _find_ep_owner_rank(eid, ctx.mtp_experts, ctx.world_size)
                    _write_ep_expert_mxfp4_or_bf16(ctx.writers[owner], norm_k, t, s_t)
                continue

            t = sf.get_tensor(src_k)
            scale_k = _resolve_weight_scale_key(src_k, key_set)
            s_t = sf.get_tensor(scale_k) if scale_k is not None else None
            _write_non_routed_tensor(ctx.writers, norm_k, t, s_t, ctx.pmode, ctx.world_size, ctx.fp8_e4m3_dtype)

    _drop_file_page_cache(fp)
    if ctx.mode != "exl3-2x" and ctx.writers:
        elapsed = max(time.monotonic() - ctx.t_quant_start, 1e-3)
        r0_gib = ctx.writers[0].cur / (1024**3)
        rate = (r0_gib * ctx.world_size) / elapsed
        print(
            f"[pack] shard {shard_idx:02d}/{n_shards:02d} ({fn}) | "
            f"rank0={r0_gib:.2f} GiB | routed={ctx.total_routed_done} | "
            f"elapsed={elapsed:.1f}s ({rate:.2f} GiB/s agg)",
            flush=True,
        )


def _finalize_spkw_writers_and_report(
    ctx: _StreamingQuantContext,
    out_dir: str,
    max_per_rank_gib: float,
) -> dict[str, Any]:
    rank_files = []
    for r, w in enumerate(ctx.writers):
        sz = w.close()
        sz_gib = sz / (1024**3)
        if sz_gib > max_per_rank_gib:
            raise RuntimeError(
                f"Rank {r} .spkw size {sz_gib:.2f} GiB exceeds hard limit {max_per_rank_gib} GiB!"
            )
        rank_files.append({"rank": r, "path": w.path, "bytes": sz, "gib": round(sz_gib, 4)})

    report = {
        "mode": ctx.mode,
        "world_size": ctx.world_size,
        "moe_tp": ctx.use_moe_tp,
        "only_cache": ctx.only_cache,
        "layers_filter": sorted(ctx.layer_filter) if ctx.layer_filter is not None else "all",
        "beam_states": ctx.beam_states,
        "hessian_dir": ctx.hessian_dir,
        "routed_done": ctx.total_routed_done,
        "routed_quantized_new": ctx.total_routed_quantized,
        "routed_from_cache": ctx.total_routed_cached,
        "plan_summary": ctx.plan.summary(),
        "rank_files": rank_files,
        "layer_quality": {
            str(lid): {
                "mean_mse": float(np.mean(ctx.layer_mse_acc[lid])),
                "mean_cosine_sim": float(np.mean(ctx.layer_cos_acc[lid])),
            }
            for lid in sorted(ctx.layer_mse_acc)
        },
    }
    report_name = "quant_report_partial.json" if ctx.only_cache else "quant_report.json"
    with open(os.path.join(out_dir, report_name), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def export_synthetic_or_hf_to_spkw(
    hf_dir: str,
    out_dir: str,
    mode: str = "exl3-2x",
    target_bpw: float = 2.85,
    max_per_rank_gib: float = 103.0,
    beam_states: int = 32,
    hessian_dir: str | None = None,
    ldlq_block_cols: int = 64,
    layers_spec: str | None = None,
    only_cache: bool = False,
    include_vision: bool = False,
    log_every: int = 64,
    moe_tp: bool = False,
    spinquant_signs: bool = False,
    heph_two_pass: bool = False,
) -> dict[str, Any]:
    """Stream HF safetensors checkpoint into rank .spkw v1 files with per-tensor atomic resume."""
    import torch

    use_moe_tp = bool(moe_tp or mode == "native-3x-tp3")
    if use_moe_tp and mode == "exl3-2x":
        raise ValueError("moe_tp is only supported with native-3x / native-3x-tp3; use spark-repack for exl3-2x")

    with open(os.path.join(hf_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)

    plan: EAQPlan = plan_1214_budget(
        config,
        mode=mode,
        target_bpw=target_bpw,
        max_per_rank_gib=max_per_rank_gib,
        has_expert_sensitivity=_has_calibration_expert_scores(hessian_dir),
    )
    if plan.per_rank_gib > plan.max_per_rank_gib:
        raise RuntimeError(f"Budget hard constraint violated: {plan.summary()}")

    world_size = plan.world_size
    pmode = ParallelMode.TP_EP_2X if mode == "exl3-2x" else ParallelMode.EP_3X
    tc = config.get("text_config", config)
    layer_filter = parse_layer_filter(layers_spec)
    if layer_filter is not None and not only_cache:
        only_cache = True

    os.makedirs(out_dir, exist_ok=True)
    sorted_shards, norm_to_src, est_non_scale_keys = _discover_hf_shards(hf_dir)

    writers: list[StreamingSpkwWriter] = []
    if not only_cache:
        max_entries = max(1024, est_non_scale_keys + 256)
        for r in range(world_size):
            fname = f"rank{r}-tp{world_size}-ws{world_size}.spkw" if use_moe_tp else f"rank{r}-ws{world_size}.spkw"
            writers.append(StreamingSpkwWriter(os.path.join(out_dir, fname), config, world_size, r, pmode, max_entries=max_entries))

    ckpt_dir = os.path.join(out_dir, ".ckpt_cache")
    if mode == "exl3-2x":
        os.makedirs(ckpt_dir, exist_ok=True)

    ctx = _StreamingQuantContext(
        hf_dir=hf_dir,
        mode=mode,
        use_moe_tp=use_moe_tp,
        plan=plan,
        world_size=world_size,
        pmode=pmode,
        n_experts=int(tc.get("n_routed_experts", 384)),
        mtp_experts=int(tc.get("dspark_n_routed_experts", 128)),
        beam_states=beam_states,
        hessian_dir=hessian_dir,
        ldlq_block_cols=ldlq_block_cols,
        spinquant_signs=spinquant_signs,
        heph_two_pass=heph_two_pass,
        layer_filter=layer_filter,
        only_cache=only_cache,
        include_vision=include_vision,
        log_every=log_every,
        ckpt_dir=ckpt_dir,
        norm_to_src=norm_to_src,
        writers=writers,
        fp8_e4m3_dtype=getattr(torch, "float8_e4m3fn", None),
        t_quant_start=time.monotonic(),
    )

    n_shards = len(sorted_shards)
    try:
        for shard_idx, (fn, keys) in enumerate(sorted_shards, start=1):
            _process_shard(ctx, shard_idx, n_shards, fn, keys)
    except Exception:
        for w in writers:
            w.abort()
        raise

    return _finalize_spkw_writers_and_report(ctx, out_dir, max_per_rank_gib)
