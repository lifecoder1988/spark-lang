"""Dequantization, TP/EP sharding, and streaming .spkw/.spke/vision packer helpers for DeepSeek-V4.1-Flash-1214."""
from __future__ import annotations

import json
import os
import re
import struct
from glob import glob
from typing import Any

import numpy as np

from tools.common.spkw_io import (
    ParallelMode,
    StreamingSpkwWriter,
    TensorDType,
    TensorRecord,
    write_spke_header,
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


def dequant_mxfp8_ue8m0_to_f32(
    w_u8: np.ndarray,
    scale_ue8m0_u8: np.ndarray,
    block_size: int = 32,
) -> np.ndarray:
    """Pure-NumPy dequantization of MXFP8 (E4M3FN + UE8M0 [ceil(N/32), ceil(K/32)])."""
    raw = w_u8.view(np.uint8)
    n_out, n_in = raw.shape
    sign = np.where((raw >> 7) & 1, -1.0, 1.0).astype(np.float32)
    exp = ((raw >> 3) & 0xF).astype(np.int32)
    man = (raw & 0x7).astype(np.int32)
    val = np.where(
        exp == 0,
        man.astype(np.float32) * (2.0**-9),
        (1.0 + man.astype(np.float32) / 8.0) * (2.0 ** (exp - 7).astype(np.float32)),
    )
    val = np.where((exp == 15) & (man == 7), 0.0, val)
    f = sign * val

    s_raw = scale_ue8m0_u8.view(np.uint8)
    scales = (s_raw.astype(np.uint32) << np.uint32(23)).view(np.float32)
    scales = np.where(s_raw == 255, 0.0, scales)
    s_full = np.repeat(np.repeat(scales, block_size, axis=0), block_size, axis=1)[:n_out, :n_in]
    return (f * s_full).astype(np.float32)


def _resolve_weight_scale_key(src_k: str, key_set: set[str] | dict[str, Any]) -> str | None:
    """Resolve companion `.weight_scale_inv` or `.scale` ONLY for `.weight` tensors (never self-aliasing)."""
    if not src_k.endswith(".weight"):
        return None
    stem = src_k[:-7]
    for cand in (f"{stem}.weight_scale_inv", f"{stem}.scale"):
        if cand in key_set:
            return cand
    return None


def dequant_block_scaled_to_f32(w_f32: np.ndarray, scale_f32: np.ndarray) -> np.ndarray:
    """Dequantize a 2D FP32-block-scaled weight matrix (e.g. 128x128 wo_a.weight) using FULL shapes.

    Must be invoked BEFORE TP row/col slicing so `ob = N // S_N` (e.g. 128) never miscomputes on
    Rank 0 or hits ZeroDivisionError when `S_N == 1` on Rank 1.
    """
    if w_f32.ndim != 2 or scale_f32.ndim != 2:
        raise ValueError(f"Expected 2D weight and scale, got w={w_f32.shape}, scale={scale_f32.shape}")
    n_out, n_in = w_f32.shape
    sn_out, sn_in = scale_f32.shape
    if sn_out <= 0 or sn_in <= 0:
        raise ValueError(f"Empty block scale shape {scale_f32.shape} for weight {w_f32.shape}")

    if n_out % sn_out == 0:
        ob = n_out // sn_out
    elif (n_out + 127) // 128 == sn_out:
        ob = 128
    else:
        raise ValueError(f"Incompatible row block scale: weight_rows={n_out}, scale_rows={sn_out}")

    if n_in % sn_in == 0:
        ib = n_in // sn_in
    elif (n_in + 127) // 128 == sn_in:
        ib = 128
    else:
        raise ValueError(f"Incompatible col block scale: weight_cols={n_in}, scale_cols={sn_in}")

    s_exp = np.repeat(np.repeat(scale_f32.astype(np.float32), ob, axis=0), ib, axis=1)[:n_out, :n_in]
    return (w_f32.astype(np.float32) * s_exp).astype(np.float32)


def shard_range(total: int, rank: int, world_size: int) -> tuple[int, int]:
    base = total // world_size
    rem = total % world_size
    start = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return start, count


def classify_non_routed_tp_shard(norm_k: str, pmode: ParallelMode) -> int | None:
    """Return TP shard axis (0=row, 1=col) or None (replicated) for non-routed backbone tensors.

    Strictly matches `.attn.wq_b.weight`, `.attn.wo_a.weight`, `.attn.wo_b.weight`, and `.attn.attn_sink`
    in TP_EP_2X — NEVER slicing `.attn.indexer.wq_b.weight` or `.attn.indexer.weights_proj.weight`!
    """
    if norm_k in ("embed.weight", "head.weight") or norm_k.endswith(
        ("markov_head.embed.weight", "markov_head.head.weight")
    ):
        return 0
    if pmode == ParallelMode.TP_EP_2X:
        if norm_k in ("attn.wq_b.weight", "attn.wo_a.weight", "attn.attn_sink") or norm_k.endswith(
            (".attn.wq_b.weight", ".attn.wo_a.weight", ".attn.attn_sink")
        ):
            return 0
        if norm_k == "attn.wo_b.weight" or norm_k.endswith(".attn.wo_b.weight"):
            return 1
    elif pmode == ParallelMode.EP_3X:
        if norm_k in ("shared_experts.w1.weight", "shared_experts.w3.weight") or norm_k.endswith(
            (".shared_experts.w1.weight", ".shared_experts.w3.weight")
        ):
            return 0
        if norm_k == "shared_experts.w2.weight" or norm_k.endswith(".shared_experts.w2.weight"):
            return 1
    return None


def is_block32_shard_aligned(full_dim: int, world_size: int) -> bool:
    """Check whether shard_range(full_dim, r, world_size) aligns to 32-element block boundaries on every rank."""
    for r in range(world_size):
        st, cnt = shard_range(full_dim, r, world_size)
        if (st % 32) != 0:
            return False
        if (cnt % 32) != 0 and (st + cnt) != full_dim:
            return False
    return True


def select_hot_experts_by_rank(
    scores: np.ndarray,
    n_hot_experts: int,
    world_size: int,
) -> set[int]:
    """Distribute `n_hot_experts` evenly within each rank's EP shard `[r_start, r_start + r_cnt)`."""
    n_experts = int(scores.shape[0])
    if n_hot_experts <= 0 or n_experts <= 0:
        return set()
    hot_set: set[int] = set()
    for r in range(world_size):
        r_start, r_cnt = shard_range(n_experts, r, world_size)
        _, r_hot = shard_range(min(n_hot_experts, n_experts), r, world_size)
        r_hot = min(r_hot, r_cnt)
        if r_hot <= 0:
            continue
        local_eids = list(range(r_start, r_start + r_cnt))
        local_eids.sort(key=lambda eid: (-float(scores[eid]), eid))
        hot_set.update(local_eids[:r_hot])
    return hot_set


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


def _write_atomic_bytes(path: str, payload: bytes) -> None:
    tmp_p = path + ".tmp"
    with open(tmp_p, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_p, path)


def _expected_exl3_blob_sizes(shape: tuple[int, int], bpw_x100: int) -> tuple[int, int, int]:
    n_out, n_in = shape
    nt_n, nt_k = n_out // 16, n_in // 16
    row_bits = (16 * bpw_x100) // 100
    tile_bytes = (16 * row_bits) // 8
    return nt_n * nt_k * tile_bytes, nt_n * nt_k * 2, n_out + n_in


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


def _write_ep_expert_mxfp4_or_bf16(
    writer: StreamingSpkwWriter,
    norm_k: str,
    t: Any,
    s_t: Any,
) -> None:
    import torch

    if t.dtype in (torch.int8, torch.uint8) and s_t is not None:
        n_out, half_k = t.shape
        writer.write_record(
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
        writer.write_record(
            TensorRecord(
                name=norm_k,
                dtype=TensorDType.BF16,
                shape=tuple(t.shape),
                data=arr.tobytes(),
            )
        )


def _write_tp_expert_mxfp4_or_bf16(
    writers: list[StreamingSpkwWriter],
    norm_k: str,
    proj: str,
    t: Any,
    s_t: Any,
    world_size: int,
) -> None:
    """Lossless zero-requantization TP-sharding of MXFP4_UE8M0 (or BF16) MoE expert along intermediate dim."""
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
        return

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
            TensorRecord(name=norm_k, dtype=TensorDType.BF16, shape=tuple(sub.shape), data=sub.numpy().tobytes())
        )


def _write_non_routed_rank_record(
    writer: StreamingSpkwWriter,
    norm_k: str,
    sub_t: Any,
    sub_s: Any,
    fp8_e4m3_dtype: Any,
) -> None:
    import torch

    if fp8_e4m3_dtype is not None and sub_t.dtype == fp8_e4m3_dtype and sub_s is not None:
        writer.write_record(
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
        writer.write_record(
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
        writer.write_record(
            TensorRecord(name=norm_k, dtype=TensorDType.FP32, shape=tuple(sub_t.shape), data=sub_t.numpy().tobytes())
        )
    else:
        arr = sub_t.to(torch.bfloat16).view(torch.uint16).numpy()
        writer.write_record(
            TensorRecord(name=norm_k, dtype=TensorDType.BF16, shape=tuple(sub_t.shape), data=arr.tobytes())
        )


def _write_non_routed_tensor(
    writers: list[StreamingSpkwWriter],
    norm_k: str,
    t: Any,
    s_t: Any,
    pmode: ParallelMode,
    world_size: int,
    fp8_e4m3_dtype: Any,
) -> None:
    import torch

    # Dequantize 128x128 FP32-block-scaled tensors (e.g. wo_a.weight) using FULL (t, s_t) BEFORE TP slicing!
    if s_t is not None and s_t.element_size() != 1:
        deq_f32 = dequant_block_scaled_to_f32(t.float().numpy(), s_t.float().numpy())
        t = torch.from_numpy(deq_f32).to(torch.bfloat16)
        s_t = None

    shard_axis = classify_non_routed_tp_shard(norm_k, pmode)
    if (
        shard_axis is not None
        and s_t is not None
        and fp8_e4m3_dtype is not None
        and t.dtype == fp8_e4m3_dtype
    ):
        full_dim = int(t.shape[shard_axis])
        if not is_block32_shard_aligned(full_dim, world_size):
            deq_f32 = dequant_mxfp8_ue8m0_to_f32(
                t.view(torch.uint8).numpy(),
                s_t.view(torch.uint8).numpy(),
                block_size=32,
            )
            t = torch.from_numpy(deq_f32).to(torch.bfloat16)
            s_t = None

    for r in range(world_size):
        sub_t = t
        sub_s = s_t
        if shard_axis == 0:
            full_rows = int(t.shape[0])
            st, cnt = shard_range(full_rows, r, world_size)
            sub_t = t[st : st + cnt].contiguous()
            if sub_s is not None:
                assert (st % 32) == 0 and ((cnt % 32) == 0 or (st + cnt) == full_rows), (
                    f"Unaligned 32x32 block-scale row slice on {norm_k}: st={st}, cnt={cnt}, full={full_rows}"
                )
                sub_s = sub_s[st // 32 : (st + cnt + 31) // 32].contiguous()
        elif shard_axis == 1:
            full_cols = int(t.shape[1])
            st, cnt = shard_range(full_cols, r, world_size)
            sub_t = t[:, st : st + cnt].contiguous()
            if sub_s is not None:
                assert (st % 32) == 0 and ((cnt % 32) == 0 or (st + cnt) == full_cols), (
                    f"Unaligned 32x32 block-scale col slice on {norm_k}: st={st}, cnt={cnt}, full={full_cols}"
                )
                sub_s = sub_s[:, st // 32 : (st + cnt + 31) // 32].contiguous()
        _write_non_routed_rank_record(writers[r], norm_k, sub_t, sub_s, fp8_e4m3_dtype)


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
    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            write_spke_header(f, layer_id=layer_id, num_embeddings=n_rows, head_dim=head_dim, block_size=32)
            for start in range(0, n_rows, chunk_rows):
                end = min(n_rows, start + chunk_rows)
                inter = np.concatenate([weight_u8[start:end], scale_u8[start:end]], axis=1)
                f.write(np.ascontiguousarray(inter).tobytes())
            pos = f.tell()
            rem = pos % 4096
            if rem != 0:
                f.write(b"\x00" * (4096 - rem))
            total_b = f.tell()
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
        return total_b
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def pack_engram_from_hf(hf_dir: str, out_dir: str, chunk_rows: int = 262144) -> list[dict[str, Any]]:
    """Stream-convert HF safetensors Engram tables (layers 1 & 14) into interleaved NVMe .spke v1 files."""
    def _read_hdr(p: str) -> tuple[int, dict[str, Any]]:
        with open(p, "rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            return 8 + hlen, json.loads(fh.read(hlen))

    index_path = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
    else:
        weight_map = {}
        for fp in sorted(glob(os.path.join(hf_dir, "*.safetensors"))):
            _, hdr = _read_hdr(fp)
            for k in hdr:
                if k != "__metadata__":
                    weight_map[k] = os.path.basename(fp)

    engram_re = re.compile(r"(?:model\.)?layers\.(\d+)\.engram\.embed\.weight$")
    os.makedirs(out_dir, exist_ok=True)
    results: list[dict[str, Any]] = []

    for w_key, fn in sorted(weight_map.items()):
        m = engram_re.match(w_key)
        if not m:
            continue
        lid = int(m.group(1))
        stem = w_key[:-7]
        s_key = f"{stem}.scale" if f"{stem}.scale" in weight_map else f"{stem}.weight_scale_inv"
        w_path = os.path.join(hf_dir, fn)
        s_path = os.path.join(hf_dir, weight_map[s_key])

        w_base, w_hdr = _read_hdr(w_path)
        s_base, s_hdr = _read_hdr(s_path)
        n_rows, head_dim = w_hdr[w_key]["shape"]
        s_cols = s_hdr[s_key]["shape"][1]
        assert s_cols == head_dim // 32
        w_off0 = w_base + w_hdr[w_key]["data_offsets"][0]
        s_off0 = s_base + s_hdr[s_key]["data_offsets"][0]

        out_path = os.path.join(out_dir, f"engram_L{lid}.spke")
        tmp_path = out_path + ".tmp"
        with open(w_path, "rb") as fw, open(s_path, "rb") as fs, open(tmp_path, "wb") as fo:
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
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(tmp_path, out_path)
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
        out_path,
        config,
        world_size=1,
        rank=0,
        parallel_mode=ParallelMode.SINGLE,
        max_entries=max(512, total_keys + 32),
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
