"""CLI for norm-preserving wo_b refusal-direction orthogonalization overlay (.spko v1)."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np

from tools.abliterate.orthogonalize import dequant_mxfp8_ue8m0
from tools.abliterate.overlay_builder import build_wo_b_overlay_from_tensors


def _resolve_weight_map(hf_dir: str, safe_open_fn: Any) -> dict[str, str]:
    """Load HF weight_map from model.safetensors.index.json or single/multi-shard .safetensors fallback."""
    index_path = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return dict(json.load(f)["weight_map"])

    single_path = os.path.join(hf_dir, "model.safetensors")
    if os.path.exists(single_path):
        with safe_open_fn(single_path, framework="pt", device="cpu") as sf:
            return {k: "model.safetensors" for k in sf.keys()}

    weight_map: dict[str, str] = {}
    for fn in sorted(os.listdir(hf_dir)):
        if fn.endswith(".safetensors"):
            with safe_open_fn(os.path.join(hf_dir, fn), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    weight_map[k] = fn
    if not weight_map:
        raise FileNotFoundError(f"No safetensors checkpoint found in {hf_dir}")
    return weight_map


def _load_hf_tensor_f32(
    hf_dir: str,
    weight_map: dict[str, str],
    w_key: str,
    torch_mod: Any,
    safe_open_fn: Any,
) -> np.ndarray:
    """Load a 2D HF weight tensor as float32, checking w_t.dtype and s_t.element_size() before UE8M0 decode."""
    s_key: str | None = None
    if w_key.endswith(".weight"):
        stem = w_key[:-7]
        for cand in (f"{stem}.scale", f"{stem}.weight_scale_inv"):
            if cand in weight_map:
                s_key = cand
                break

    with safe_open_fn(os.path.join(hf_dir, weight_map[w_key]), framework="pt", device="cpu") as sf:
        w_t = sf.get_tensor(w_key)

    s_t = None
    if s_key is not None:
        with safe_open_fn(os.path.join(hf_dir, weight_map[s_key]), framework="pt", device="cpu") as sf2:
            s_t = sf2.get_tensor(s_key)

    fp8_e4m3 = getattr(torch_mod, "float8_e4m3fn", None)
    if s_t is not None:
        if s_t.element_size() == 1 and w_t.element_size() == 1 and (
            (fp8_e4m3 is not None and w_t.dtype == fp8_e4m3)
            or w_t.dtype in (torch_mod.uint8, torch_mod.int8)
        ):
            return dequant_mxfp8_ue8m0(
                w_t.view(torch_mod.uint8).numpy(),
                s_t.view(torch_mod.uint8).numpy(),
                block_size=32,
            )
        if s_t.element_size() != 1:
            wf = w_t.float().numpy()
            sf_arr = s_t.float().numpy()
            if wf.ndim == 2 and sf_arr.ndim == 2 and sf_arr.shape[0] > 0 and sf_arr.shape[1] > 0:
                ob = wf.shape[0] // sf_arr.shape[0] if (wf.shape[0] % sf_arr.shape[0] == 0) else 128
                ib = wf.shape[1] // sf_arr.shape[1] if (wf.shape[1] % sf_arr.shape[1] == 0) else 128
                s_exp = np.repeat(np.repeat(sf_arr, ob, axis=0), ib, axis=1)[: wf.shape[0], : wf.shape[1]]
                return (wf * s_exp).astype(np.float32)

    return w_t.float().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="spark-lang Norm-Preserving wo_b Abliteration Overlay Builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build-overlay", help="Apply precomputed refusal directions to HF wo_b and write .spko v1")
    p_b.add_argument("--hf-dir", required=True, help="HF DeepSeek-V4.1-Flash-1214 checkpoint directory")
    p_b.add_argument("--directions-npz", required=True, help="NPZ mapping layer_<id> -> direction [D] or [k, D]")
    p_b.add_argument("--out", required=True, help="Output .spko file path")
    p_b.add_argument("--layer-start", type=int, default=10)
    p_b.add_argument("--layer-end", type=int, default=35)
    p_b.add_argument("--alpha", type=float, default=0.85)
    p_b.add_argument("--kl-measured", type=float, default=None, help="Measured KL divergence (required unless --allow-unverified-kl)")
    p_b.add_argument("--kl-limit", type=float, default=0.02, help="Hard KL-divergence ceiling (default: 0.02)")
    p_b.add_argument(
        "--allow-unverified-kl",
        action="store_true",
        help="Explicit opt-in to build an unverified debug overlay without --kl-measured",
    )
    p_b.add_argument(
        "--no-shared-w2",
        action="store_true",
        help="Skip shared_experts.w2 even when ffn_layer_<id> is present in --directions-npz",
    )

    p_s = sub.add_parser(
        "run-streaming",
        help="Run streaming layer-by-layer Concept-Cone abliteration + KL guard directly on HF checkpoint",
    )
    p_s.add_argument("--hf-dir", required=True, help="Official lossless HF DeepSeek-V4.1-Flash-1214 directory")
    p_s.add_argument("--out", required=True, help="Output .spko v1 overlay file path")
    p_s.add_argument("--layer-start", type=int, default=10)
    p_s.add_argument("--layer-end", type=int, default=38)
    p_s.add_argument("--preserve-top-k", type=int, default=8)
    p_s.add_argument("--kl-limit", type=float, default=0.02)
    p_s.add_argument("--mini-batch-size", type=int, default=32)
    p_s.add_argument("--no-engram", action="store_true", help="Skip on-demand Engram lookup during activation collection")
    p_s.add_argument("--no-shared-w2", action="store_true", help="Only orthogonalize attn.wo_b (skip shared_experts.w2)")

    args = parser.parse_args()
    if args.cmd == "run-streaming":
        from tools.abliterate.stream_abliterate import StreamingAbliterationConfig, run_streaming_abliteration

        scfg = StreamingAbliterationConfig(
            hf_dir=args.hf_dir,
            out_spko_path=args.out,
            layer_start=args.layer_start,
            layer_end=args.layer_end,
            preserve_top_k=args.preserve_top_k,
            kl_limit=args.kl_limit,
            mini_batch_size=args.mini_batch_size,
            use_engram=not args.no_engram,
            include_shared_w2=not args.no_shared_w2,
        )
        report = run_streaming_abliteration(scfg)
        print(json.dumps({k: v for k, v in report.items() if k != "layers"}, indent=2, ensure_ascii=False))
        return

    if args.cmd == "build-overlay":
        if args.kl_measured is None and not args.allow_unverified_kl:
            raise ValueError(
                "--kl-measured is required for build-overlay (or pass --allow-unverified-kl for explicit debug builds)"
            )

        import torch
        from safetensors import safe_open

        weight_map = _resolve_weight_map(args.hf_dir, safe_open)

        directions: dict[int, np.ndarray] = {}
        wo_b_weights: dict[int, np.ndarray] = {}
        shared_w2_directions: dict[int, np.ndarray] = {}
        shared_w2_weights: dict[int, np.ndarray] = {}

        with np.load(args.directions_npz) as dir_npz:
            for lid in range(args.layer_start, args.layer_end + 1):
                dkey = f"layer_{lid}"
                if dkey not in dir_npz:
                    continue
                directions[lid] = np.array(dir_npz[dkey], copy=True)

                w_candidates = [
                    f"layers.{lid}.attn.wo_b.weight",
                    f"model.layers.{lid}.self_attn.wo_b.weight",
                    f"model.layers.{lid}.attn.wo_b.weight",
                ]
                w_key = next((k for k in w_candidates if k in weight_map), None)
                if w_key is None:
                    continue
                wo_b_weights[lid] = _load_hf_tensor_f32(args.hf_dir, weight_map, w_key, torch, safe_open)

                ffn_dkey = f"ffn_layer_{lid}"
                if (not args.no_shared_w2) and ffn_dkey in dir_npz:
                    sw2_candidates = [
                        f"layers.{lid}.ffn.shared_experts.w2.weight",
                        f"model.layers.{lid}.mlp.shared_experts.w2.weight",
                        f"model.layers.{lid}.ffn.shared_experts.w2.weight",
                    ]
                    sw2_key = next((k for k in sw2_candidates if k in weight_map), None)
                    if sw2_key is not None:
                        shared_w2_directions[lid] = np.array(dir_npz[ffn_dkey], copy=True)
                        shared_w2_weights[lid] = _load_hf_tensor_f32(
                            args.hf_dir, weight_map, sw2_key, torch, safe_open
                        )

        report = build_wo_b_overlay_from_tensors(
            wo_b_weights=wo_b_weights,
            directions=directions,
            out_spko_path=args.out,
            alpha=args.alpha,
            preserve_col_norm=True,
            as_mxfp8=True,
            kl_measured=args.kl_measured,
            kl_limit=args.kl_limit,
            shared_w2_weights=shared_w2_weights if shared_w2_weights else None,
            shared_w2_directions=shared_w2_directions if shared_w2_directions else None,
            allow_unverified_kl=args.allow_unverified_kl,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
