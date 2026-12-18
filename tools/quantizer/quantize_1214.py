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
from glob import glob
from typing import Any

import numpy as np

from tools.quantizer.eaq_planner import EAQPlan, plan_1214_budget
from tools.common.spkw_io import (
    ParallelMode,
    StreamingSpkwWriter,
    TensorDType,
    TensorRecord,
    write_spke_header,
)
from tools.quantizer.trellis import (
    LDLQPlan,
    precompute_ldlq_plan,
    quantize_matrix_exl3,
    quantize_matrix_exl3_ldlq,
)

FP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def dequant_mxfp4_to_f32(w_packed_u8: np.ndarray, scale_ue8m0_u8: np.ndarray) -> np.ndarray:
    """Exact dequantization of DeepSeek-V4.1-Flash-1214 MXFP4 (E2M1 + UE8M0 block=32)."""
    w_u8 = w_packed_u8.view(np.uint8)
    lo = FP4_LUT[w_u8 & 0x0F]
    hi = FP4_LUT[(w_u8 >> 4) & 0x0F]
    out_dim, half_in = w_u8.shape
    w = np.empty((out_dim, half_in * 2), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi

    s_u32 = scale_ue8m0_u8.astype(np.uint32) << np.uint32(23)
    scales = s_u32.view(np.float32)
    scales = np.where(scale_ue8m0_u8 == 255, 0.0, scales)
    return w * np.repeat(scales, 32, axis=1)


def shard_range(total: int, rank: int, world_size: int) -> tuple[int, int]:
    base = total // world_size
    rem = total % world_size
    start = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return start, count


def normalize_hf_name(source_name: str) -> str:
    name = source_name[6:] if source_name.startswith("model.") else source_name
    name = name.replace("self_attn", "attn")
    if not name.startswith("vision."):
        name = name.replace("mlp", "ffn")
    name = name.replace("weight_scale_inv", "scale")
    name = name.replace("e_score_correction_bias", "bias")
    return name


def parse_layer_filter(layers_spec: str | None) -> set[int] | None:
    """Parse layer selection string like '0', '0-3', or '0-19,38,39' into a set of ints."""
    if not layers_spec:
        return None
    out: set[int] = set()
    for part in layers_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            for lid in range(int(lo_s), int(hi_s) + 1):
                out.add(lid)
        else:
            out.add(int(part))
    return out


def _is_vision_tensor(norm_k: str) -> bool:
    return (
        norm_k.startswith("vision.")
        or norm_k.startswith("aligner.")
        or norm_k in ("image_start", "image_end", "image_newline")
    )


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


def _drop_file_page_cache(path: str) -> None:
    """Advise Linux kernel to evict read page-cache pages for a finished safetensors shard."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_tp_expert_mxfp4_or_bf16(
    writers: list[StreamingSpkwWriter],
    norm_k: str,
    proj: str,
    t: Any,
    s_t: Any,
    world_size: int,
) -> None:
    """Lossless zero-requantization TP-sharding of MXFP4_UE8M0 (or BF16) MoE expert along intermediate dim.

    For DeepSeek-V4.1-Flash-1214 (moe_intermediate_size=2304, world_size=3):
      - w1/w3: [2304, 5120] -> 3x [768, 5120] (row-shard; packed [768, 2560], scale [768, 160])
      - w2:    [5120, 2304] -> 3x [5120, 768] (col-shard; packed [5120, 384], scale [5120, 24])
    """
    import torch

    is_mxfp4 = t.dtype in (torch.int8, torch.uint8) and s_t is not None
    if is_mxfp4:
        n_out, half_k = t.shape
        t_u8 = t.view(torch.uint8)
        s_u8 = s_t.view(torch.uint8)
        if proj in ("w1", "w3"):
            for r in range(world_size):
                st, cnt = shard_range(n_out, r, world_size)
                sub_t = t_u8[st : st + cnt].contiguous()
                sub_s = s_u8[st : st + cnt].contiguous()
                writers[r].write_record(
                    TensorRecord(
                        name=norm_k,
                        dtype=TensorDType.MXFP4_UE8M0,
                        shape=(cnt, half_k * 2),
                        data=sub_t.numpy().tobytes(),
                        scale=sub_s.numpy().tobytes(),
                        bpw_x100=425,
                    )
                )
        elif proj == "w2":
            full_inter = half_k * 2
            for r in range(world_size):
                st, cnt = shard_range(full_inter, r, world_size)
                if (st % 32) != 0 or (cnt % 32) != 0:
                    raise ValueError(
                        f"TP MXFP4 w2 slice not 32-aligned for {norm_k}: st={st}, cnt={cnt}, full_inter={full_inter}"
                    )
                sub_t = t_u8[:, st // 2 : (st + cnt) // 2].contiguous()
                sub_s = s_u8[:, st // 32 : (st + cnt) // 32].contiguous()
                writers[r].write_record(
                    TensorRecord(
                        name=norm_k,
                        dtype=TensorDType.MXFP4_UE8M0,
                        shape=(n_out, cnt),
                        data=sub_t.numpy().tobytes(),
                        scale=sub_s.numpy().tobytes(),
                        bpw_x100=425,
                    )
                )
        else:
            raise ValueError(f"Unexpected expert projection '{proj}' for {norm_k}")
    else:
        arr_t = t.to(torch.bfloat16).view(torch.uint16)
        for r in range(world_size):
            if proj in ("w1", "w3"):
                st, cnt = shard_range(arr_t.shape[0], r, world_size)
                sub = arr_t[st : st + cnt].contiguous()
            elif proj == "w2":
                st, cnt = shard_range(arr_t.shape[1], r, world_size)
                sub = arr_t[:, st : st + cnt].contiguous()
            else:
                raise ValueError(f"Unexpected expert projection '{proj}' for {norm_k}")
            writers[r].write_record(
                TensorRecord(
                    name=norm_k,
                    dtype=TensorDType.BF16,
                    shape=tuple(sub.shape),
                    data=sub.numpy().tobytes(),
                )
            )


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
) -> dict[str, Any]:
    """Stream HF safetensors checkpoint into rank .spkw v1 files with per-tensor atomic resume.

    Peak Python RAM remains under ~2 GiB because rank .spkw files are streamed directly to disk
    via StreamingSpkwWriter instead of buffering quantized tensors in memory.
    """
    import torch
    from safetensors import safe_open

    use_moe_tp = bool(moe_tp or mode == "native-3x-tp3")
    if use_moe_tp and mode == "exl3-2x":
        raise ValueError("moe_tp is only supported with native-3x / native-3x-tp3; use spark-repack for exl3-2x")

    cfg_path = os.path.join(hf_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    plan: EAQPlan = plan_1214_budget(
        config, mode=mode, target_bpw=target_bpw, max_per_rank_gib=max_per_rank_gib
    )
    if plan.per_rank_gib > plan.max_per_rank_gib:
        raise RuntimeError(f"Budget hard constraint violated: {plan.summary()}")

    world_size = plan.world_size
    pmode = ParallelMode.TP_EP_2X if mode == "exl3-2x" else ParallelMode.EP_3X
    tc = config.get("text_config", config)
    n_experts = int(tc.get("n_routed_experts", 384))
    mtp_experts = int(tc.get("dspark_n_routed_experts", 128))
    layer_filter = parse_layer_filter(layers_spec)
    if layer_filter is not None and not only_cache:
        # Partial layer subset cannot assemble a complete model .spkw; default to cache-only mode.
        only_cache = True

    os.makedirs(out_dir, exist_ok=True)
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

    # Group tensor keys by file so each shard is opened once (streaming, low RAM!)
    file_to_keys: dict[str, list[str]] = {}
    est_non_scale_keys = 0
    for k, fn in weight_map.items():
        if ".engram.embed." in k:
            continue  # Engram tables go to NVMe .spke via pack-engram!
        file_to_keys.setdefault(fn, []).append(k)
        if not (k.endswith(".scale") or k.endswith(".weight_scale_inv")):
            est_non_scale_keys += 1

    writers: list[StreamingSpkwWriter] = []
    if not only_cache:
        max_entries = max(1024, est_non_scale_keys + 256)
        for r in range(world_size):
            fname = (
                f"rank{r}-tp{world_size}-ws{world_size}.spkw"
                if use_moe_tp
                else f"rank{r}-ws{world_size}.spkw"
            )
            out_p = os.path.join(out_dir, fname)
            writers.append(StreamingSpkwWriter(out_p, config, world_size, r, pmode, max_entries=max_entries))

    layer_mse_acc: dict[int, list[float]] = {}
    layer_cos_acc: dict[int, list[float]] = {}
    ldlq_plan_cache: dict[tuple[int, str], LDLQPlan | None] = {}

    ckpt_dir = os.path.join(out_dir, ".ckpt_cache")
    if mode == "exl3-2x":
        os.makedirs(ckpt_dir, exist_ok=True)

    expert_re = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
    mtp_expert_re = re.compile(r"mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")

    total_routed_done = 0
    total_routed_cached = 0
    total_routed_quantized = 0
    t_quant_start = time.monotonic()
    sorted_shards = sorted(file_to_keys.items())
    n_shards = len(sorted_shards)

    try:
        for shard_idx, (fn, keys) in enumerate(sorted_shards, start=1):
            # Fast-skip shards that contain no requested layers when running a layer subset
            if layer_filter is not None:
                has_wanted = False
                for k in keys:
                    m_chk = expert_re.match(normalize_hf_name(k))
                    if m_chk and int(m_chk.group(1)) in layer_filter:
                        has_wanted = True
                        break
                if not has_wanted:
                    continue

            fp = os.path.join(hf_dir, fn)
            with safe_open(fp, framework="pt", device="cpu") as sf:
                key_set = set(keys)
                for src_k in sorted(keys):
                    if src_k.endswith(".scale") or src_k.endswith(".weight_scale_inv"):
                        continue  # Handled alongside parent .weight tensor
                    norm_k = normalize_hf_name(src_k)
                    if not include_vision and _is_vision_tensor(norm_k):
                        continue

                    m_exp = expert_re.match(norm_k)
                    if m_exp:
                        lid = int(m_exp.group(1))
                        eid = int(m_exp.group(2))
                        proj = m_exp.group(3)
                        if layer_filter is not None and lid not in layer_filter:
                            continue

                        owner = -1
                        for r in range(world_size):
                            st, cnt = shard_range(n_experts, r, world_size)
                            if st <= eid < st + cnt:
                                owner = r
                                break
                        assert owner >= 0

                        t = sf.get_tensor(src_k)
                        scale_k = src_k.replace(".weight", ".weight_scale_inv")
                        if scale_k not in key_set:
                            scale_k = src_k.replace(".weight", ".scale")
                        s_t = sf.get_tensor(scale_k) if scale_k in key_set else None

                        if mode == "exl3-2x":
                            lplan = plan.layers[lid]
                            bpw_x100 = (
                                lplan.hot_expert_bpw_x100
                                if eid < lplan.n_hot_experts
                                else lplan.default_bpw_x100
                            )
                            layer_ck_dir = os.path.join(ckpt_dir, f"L{lid:02d}")
                            os.makedirs(layer_ck_dir, exist_ok=True)
                            ck_base = os.path.join(layer_ck_dir, f"e{eid:03d}_{proj}_{bpw_x100}")
                            ck_meta = ck_base + ".json"
                            if os.path.exists(ck_meta):
                                with open(ck_meta, "r", encoding="utf-8") as mf:
                                    md = json.load(mf)
                                shape_t = tuple(md["shape"])
                                mse_v, cos_v = float(md["mse"]), float(md["cos"])
                                if not only_cache:
                                    with open(ck_base + ".tiles", "rb") as tf:
                                        tiles_b = tf.read()
                                    with open(ck_base + ".scales", "rb") as sf_in:
                                        scales_b = sf_in.read()
                                    with open(ck_base + ".aux", "rb") as af:
                                        aux_b = af.read()
                                else:
                                    tiles_b = scales_b = aux_b = b""
                                total_routed_cached += 1
                            else:
                                if t.dtype in (torch.int8, torch.uint8) and s_t is not None:
                                    w_f32 = dequant_mxfp4_to_f32(t.numpy(), s_t.view(torch.uint8).numpy())
                                else:
                                    w_f32 = t.float().numpy()

                                ldlq_plan = _load_ldlq_plan_for_layer(
                                    hessian_dir, lid, proj, ldlq_plan_cache, block_cols=ldlq_block_cols
                                )
                                if ldlq_plan is not None and ldlq_plan.k == w_f32.shape[1]:
                                    q = quantize_matrix_exl3_ldlq(
                                        w_f32,
                                        bpw_x100,
                                        seed=lid * 1000 + eid,
                                        beam_states=beam_states,
                                        precomputed_plan=ldlq_plan,
                                    )
                                else:
                                    q = quantize_matrix_exl3(
                                        w_f32,
                                        bpw_x100,
                                        seed=lid * 1000 + eid,
                                        beam_states=beam_states,
                                    )
                                tiles_b, scales_b, aux_b = q.tiles_packed, q.tile_scales, q.su_sv_aux
                                shape_t, mse_v, cos_v = q.shape, q.mse, q.cosine_sim
                                with open(ck_base + ".tiles", "wb") as tf:
                                    tf.write(tiles_b)
                                with open(ck_base + ".scales", "wb") as sf_out:
                                    sf_out.write(scales_b)
                                with open(ck_base + ".aux", "wb") as af:
                                    af.write(aux_b)
                                tmp_m = ck_meta + ".tmp"
                                with open(tmp_m, "w", encoding="utf-8") as mf:
                                    json.dump({"shape": list(shape_t), "mse": mse_v, "cos": cos_v}, mf)
                                os.replace(tmp_m, ck_meta)
                                total_routed_quantized += 1

                            layer_mse_acc.setdefault(lid, []).append(mse_v)
                            layer_cos_acc.setdefault(lid, []).append(cos_v)
                            total_routed_done += 1

                            if log_every > 0 and (total_routed_done % log_every == 0):
                                elapsed = max(time.monotonic() - t_quant_start, 1e-3)
                                ms_per = (elapsed / max(total_routed_quantized, 1)) * 1000.0
                                n_target_layers = len(layer_filter) if layer_filter is not None else len(plan.layers)
                                tot_expected = n_target_layers * n_experts * 3
                                rem = max(0, tot_expected - total_routed_done)
                                eta_h = (rem * (elapsed / max(total_routed_quantized, 1))) / 3600.0 if total_routed_quantized > 0 else 0.0
                                avg_c = float(np.mean(layer_cos_acc[lid]))
                                print(
                                    f"[quantize] L{lid:02d} done={total_routed_done}/{tot_expected} "
                                    f"(new={total_routed_quantized}, cache={total_routed_cached}) "
                                    f"| {ms_per:.0f} ms/mat | L{lid:02d} avg_cos={avg_c:.5f} | ETA={eta_h:.2f}h",
                                    flush=True,
                                )

                            if not only_cache:
                                writers[owner].write_record(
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
                        else:
                            if not only_cache:
                                if use_moe_tp:
                                    _write_tp_expert_mxfp4_or_bf16(writers, norm_k, proj, t, s_t, world_size)
                                elif t.dtype in (torch.int8, torch.uint8) and s_t is not None:
                                    n_out, half_k = t.shape
                                    writers[owner].write_record(
                                        TensorRecord(
                                            name=norm_k,
                                            dtype=TensorDType.MXFP4_UE8M0,
                                            shape=(n_out, half_k * 2),
                                            data=t.view(torch.uint8).numpy().tobytes(),
                                            scale=s_t.view(torch.uint8).numpy().tobytes(),
                                            bpw_x100=425,
                                        )
                                    )
                                else:
                                    arr = t.to(torch.bfloat16).view(torch.uint16).numpy()
                                    writers[owner].write_record(
                                        TensorRecord(
                                            name=norm_k,
                                            dtype=TensorDType.BF16,
                                            shape=tuple(t.shape),
                                            data=arr.tobytes(),
                                        )
                                    )
                            total_routed_done += 1
                        continue

                    if only_cache:
                        continue

                    # DSpark MTP routed experts: preserved 100% lossless in native MXFP4 (TP-sharded if use_moe_tp, else EP-sharded)!
                    m_mtp = mtp_expert_re.match(norm_k)
                    if m_mtp:
                        eid = int(m_mtp.group(2))
                        mtp_proj = m_mtp.group(3)
                        t = sf.get_tensor(src_k)
                        scale_k = src_k.replace(".weight", ".weight_scale_inv")
                        if scale_k not in key_set:
                            scale_k = src_k.replace(".weight", ".scale")
                        s_t = sf.get_tensor(scale_k) if scale_k in key_set else None
                        if use_moe_tp:
                            _write_tp_expert_mxfp4_or_bf16(writers, norm_k, mtp_proj, t, s_t, world_size)
                        else:
                            owner = -1
                            for r in range(world_size):
                                st, cnt = shard_range(mtp_experts, r, world_size)
                                if st <= eid < st + cnt:
                                    owner = r
                                    break
                            assert owner >= 0
                            if t.dtype in (torch.int8, torch.uint8) and s_t is not None:
                                n_out, half_k = t.shape
                                writers[owner].write_record(
                                    TensorRecord(
                                        name=norm_k,
                                        dtype=TensorDType.MXFP4_UE8M0,
                                        shape=(n_out, half_k * 2),
                                        data=t.view(torch.uint8).numpy().tobytes(),
                                        scale=s_t.view(torch.uint8).numpy().tobytes(),
                                        bpw_x100=425,
                                    )
                                )
                            else:
                                arr = t.to(torch.bfloat16).view(torch.uint16).numpy()
                                writers[owner].write_record(
                                    TensorRecord(
                                        name=norm_k,
                                        dtype=TensorDType.BF16,
                                        shape=tuple(t.shape),
                                        data=arr.tobytes(),
                                    )
                                )
                        continue

                    # Non-routed tensors (Dense Attention, Shared Experts, Embed, Head, Norms, mHC, MTP dense)
                    t = sf.get_tensor(src_k)
                    scale_k = src_k.replace(".weight", ".weight_scale_inv")
                    if scale_k not in key_set:
                        scale_k = src_k.replace(".weight", ".scale")
                    s_t = sf.get_tensor(scale_k) if scale_k in key_set else None

                    for r in range(world_size):
                        sub_t = t
                        sub_s = s_t
                        if norm_k in ("embed.weight", "head.weight") or norm_k.endswith(
                            ("markov_head.embed.weight", "markov_head.head.weight")
                        ):
                            st, cnt = shard_range(t.shape[0], r, world_size)
                            sub_t = t[st : st + cnt].contiguous()
                        elif pmode == ParallelMode.TP_EP_2X:
                            if any(
                                norm_k.endswith(suf)
                                for suf in ("wq_b.weight", "wo_a.weight", "attn_sink", "weights_proj.weight")
                            ):
                                st, cnt = shard_range(t.shape[0], r, world_size)
                                sub_t = t[st : st + cnt].contiguous()
                                if sub_s is not None:
                                    sub_s = sub_s[st // 32 : (st + cnt + 31) // 32].contiguous()
                            elif norm_k.endswith("wo_b.weight"):
                                st, cnt = shard_range(t.shape[1], r, world_size)
                                sub_t = t[:, st : st + cnt].contiguous()
                                if sub_s is not None:
                                    sub_s = sub_s[:, st // 32 : (st + cnt + 31) // 32].contiguous()
                        elif pmode == ParallelMode.EP_3X:
                            if norm_k.endswith(("shared_experts.w1.weight", "shared_experts.w3.weight")):
                                st, cnt = shard_range(t.shape[0], r, world_size)
                                sub_t = t[st : st + cnt].contiguous()
                                if sub_s is not None:
                                    sub_s = sub_s[st // 32 : (st + cnt + 31) // 32].contiguous()
                            elif norm_k.endswith("shared_experts.w2.weight"):
                                st, cnt = shard_range(t.shape[1], r, world_size)
                                sub_t = t[:, st : st + cnt].contiguous()
                                if sub_s is not None:
                                    sub_s = sub_s[:, st // 32 : (st + cnt + 31) // 32].contiguous()

                        if norm_k.endswith("wo_a.weight") and sub_s is not None and sub_s.element_size() != 1:
                            w_f = sub_t.float()
                            sc_f = sub_s.float()
                            ob = sub_t.shape[0] // sub_s.shape[0]
                            ib = sub_t.shape[1] // sub_s.shape[1]
                            w_f = (
                                w_f.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)) * sc_f[:, None, :, None]
                            ).flatten(2, 3).flatten(0, 1)
                            arr = w_f.to(torch.bfloat16).view(torch.uint16).numpy()
                            writers[r].write_record(
                                TensorRecord(
                                    name=norm_k,
                                    dtype=TensorDType.BF16,
                                    shape=tuple(sub_t.shape),
                                    data=arr.tobytes(),
                                )
                            )
                        elif sub_t.dtype == torch.float8_e4m3fn and sub_s is not None:
                            writers[r].write_record(
                                TensorRecord(
                                    name=norm_k,
                                    dtype=TensorDType.MXFP8_UE8M0,
                                    shape=tuple(sub_t.shape),
                                    data=sub_t.view(torch.uint8).numpy().tobytes(),
                                    scale=sub_s.view(torch.uint8).numpy().tobytes(),
                                    bpw_x100=825,
                                )
                            )
                        elif sub_t.dtype in (torch.int8, torch.uint8) and sub_s is not None:
                            n_out, half_k = sub_t.shape
                            writers[r].write_record(
                                TensorRecord(
                                    name=norm_k,
                                    dtype=TensorDType.MXFP4_UE8M0,
                                    shape=(n_out, half_k * 2),
                                    data=sub_t.view(torch.uint8).numpy().tobytes(),
                                    scale=sub_s.view(torch.uint8).numpy().tobytes(),
                                    bpw_x100=425,
                                )
                            )
                        elif sub_t.dtype == torch.float32:
                            writers[r].write_record(
                                TensorRecord(
                                    name=norm_k,
                                    dtype=TensorDType.FP32,
                                    shape=tuple(sub_t.shape),
                                    data=sub_t.numpy().tobytes(),
                                )
                            )
                        else:
                            arr = sub_t.to(torch.bfloat16).view(torch.uint16).numpy()
                            writers[r].write_record(
                                TensorRecord(
                                    name=norm_k,
                                    dtype=TensorDType.BF16,
                                    shape=tuple(sub_t.shape),
                                    data=arr.tobytes(),
                                )
                            )
            _drop_file_page_cache(fp)
            if mode != "exl3-2x" and writers:
                elapsed = max(time.monotonic() - t_quant_start, 1e-3)
                r0_gib = writers[0].cur / (1024**3)
                rate = (r0_gib * world_size) / elapsed
                print(
                    f"[pack] shard {shard_idx:02d}/{n_shards:02d} ({fn}) | "
                    f"rank0={r0_gib:.2f} GiB | routed={total_routed_done} | "
                    f"elapsed={elapsed:.1f}s ({rate:.2f} GiB/s agg)",
                    flush=True,
                )
    except Exception:
        for w in writers:
            w.abort()
        raise

    rank_files = []
    for r, w in enumerate(writers):
        sz = w.close()
        sz_gib = sz / (1024**3)
        if sz_gib > max_per_rank_gib:
            raise RuntimeError(
                f"Rank {r} .spkw size {sz_gib:.2f} GiB exceeds hard limit {max_per_rank_gib} GiB!"
            )
        rank_files.append({"rank": r, "path": w.path, "bytes": sz, "gib": round(sz_gib, 4)})

    report = {
        "mode": mode,
        "world_size": world_size,
        "moe_tp": use_moe_tp,
        "only_cache": only_cache,
        "layers_filter": sorted(layer_filter) if layer_filter is not None else "all",
        "beam_states": beam_states,
        "hessian_dir": hessian_dir,
        "routed_done": total_routed_done,
        "routed_quantized_new": total_routed_quantized,
        "routed_from_cache": total_routed_cached,
        "plan_summary": plan.summary(),
        "rank_files": rank_files,
        "layer_quality": {
            str(l): {
                "mean_mse": float(np.mean(layer_mse_acc[l])),
                "mean_cosine_sim": float(np.mean(layer_cos_acc[l])),
            }
            for l in sorted(layer_mse_acc)
        },
    }
    report_name = "quant_report_partial.json" if only_cache else "quant_report.json"
    with open(os.path.join(out_dir, report_name), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def pack_engram_table(
    weight_u8: np.ndarray,
    scale_u8: np.ndarray,
    layer_id: int,
    out_path: str,
    chunk_rows: int = 65536,
) -> int:
    """Interleave FP8 [N, 256] + UE8M0 [N, 8] into compact 264 B/row NVMe .spke v1 file."""
    n_rows, head_dim = weight_u8.shape
    assert scale_u8.shape == (n_rows, head_dim // 32)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        write_spke_header(f, layer_id=layer_id, num_embeddings=n_rows, head_dim=head_dim, block_size=32)
        for start in range(0, n_rows, chunk_rows):
            end = min(n_rows, start + chunk_rows)
            inter = np.concatenate([weight_u8[start:end], scale_u8[start:end]], axis=1)
            f.write(np.ascontiguousarray(inter).tobytes())
        # Pad EOF to 4096B boundary for clean O_DIRECT tail reads on 4Kn NVMe devices
        pos = f.tell()
        rem = pos % 4096
        if rem != 0:
            f.write(b"\x00" * (4096 - rem))
        return f.tell()


def pack_engram_from_hf(hf_dir: str, out_dir: str, chunk_rows: int = 262144) -> list[dict[str, Any]]:
    """Stream-convert HF safetensors Engram tables (layers 1 & 14) into interleaved NVMe .spke v1 files."""
    import struct

    index_path = os.path.join(hf_dir, "model.safetensors.index.json")
    with open(index_path, "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    engram_re = re.compile(r"(?:model\.)?layers\.(\d+)\.engram\.embed\.weight$")
    os.makedirs(out_dir, exist_ok=True)
    results: list[dict[str, Any]] = []

    for w_key, fn in sorted(weight_map.items()):
        m = engram_re.match(w_key)
        if not m:
            continue
        lid = int(m.group(1))
        s_key = w_key.replace(".weight", ".scale")
        if s_key not in weight_map:
            s_key = w_key.replace(".weight", ".weight_scale_inv")
        w_path = os.path.join(hf_dir, fn)
        s_path = os.path.join(hf_dir, weight_map[s_key])

        def _read_hdr(p: str) -> tuple[int, dict[str, Any]]:
            with open(p, "rb") as fh:
                hlen = struct.unpack("<Q", fh.read(8))[0]
                return 8 + hlen, json.loads(fh.read(hlen))

        w_base, w_hdr = _read_hdr(w_path)
        s_base, s_hdr = _read_hdr(s_path)
        n_rows, head_dim = w_hdr[w_key]["shape"]
        s_cols = s_hdr[s_key]["shape"][1]
        assert s_cols == head_dim // 32
        w_off0 = w_base + w_hdr[w_key]["data_offsets"][0]
        s_off0 = s_base + s_hdr[s_key]["data_offsets"][0]

        out_path = os.path.join(out_dir, f"engram_L{lid}.spke")
        with open(w_path, "rb") as fw, open(s_path, "rb") as fs, open(out_path, "wb") as fo:
            write_spke_header(fo, layer_id=lid, num_embeddings=n_rows, head_dim=head_dim, block_size=32)
            for start in range(0, n_rows, chunk_rows):
                cnt = min(chunk_rows, n_rows - start)
                fw.seek(w_off0 + start * head_dim)
                fs.seek(s_off0 + start * s_cols)
                wb = np.frombuffer(fw.read(cnt * head_dim), dtype=np.uint8).reshape(cnt, head_dim)
                sb = np.frombuffer(fs.read(cnt * s_cols), dtype=np.uint8).reshape(cnt, s_cols)
                fo.write(np.ascontiguousarray(np.concatenate([wb, sb], axis=1)).tobytes())
            pos = fo.tell()
            rem = pos % 4096
            if rem != 0:
                fo.write(b"\x00" * (4096 - rem))
            total_b = fo.tell()
        results.append({"layer_id": lid, "path": out_path, "rows": n_rows, "gib": round(total_b / (1024**3), 4)})
    return results


def pack_vision_from_hf(hf_dir: str, out_path: str) -> dict[str, Any]:
    """Pack the 266 official DeepSeek-V4.1 Vision + Aligner BF16 tensors into a standalone vision.spkw sidecar."""
    import torch
    from safetensors import safe_open

    cfg_path = os.path.join(hf_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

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
    total_keys = 0
    for k, fn in weight_map.items():
        nk = normalize_hf_name(k)
        if _is_vision_tensor(nk):
            file_to_keys.setdefault(fn, []).append(k)
            total_keys += 1

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    writer = StreamingSpkwWriter(
        out_path, config, world_size=1, rank=0, parallel_mode=ParallelMode.SINGLE, max_entries=max(512, total_keys + 32)
    )
    n_written = 0
    try:
        for fn, keys in sorted(file_to_keys.items()):
            with safe_open(os.path.join(hf_dir, fn), framework="pt", device="cpu") as sf:
                for src_k in sorted(keys):
                    nk = normalize_hf_name(src_k)
                    t = sf.get_tensor(src_k)
                    if t.dtype == torch.float32:
                        writer.write_record(
                            TensorRecord(name=nk, dtype=TensorDType.FP32, shape=tuple(t.shape), data=t.numpy().tobytes())
                        )
                    else:
                        arr = t.to(torch.bfloat16).view(torch.uint16).numpy()
                        writer.write_record(
                            TensorRecord(name=nk, dtype=TensorDType.BF16, shape=tuple(t.shape), data=arr.tobytes())
                        )
                    n_written += 1
    except Exception:
        writer.abort()
        raise

    sz = writer.close()
    return {"path": out_path, "n_tensors": n_written, "bytes": sz, "mib": round(sz / (1024**2), 2)}
