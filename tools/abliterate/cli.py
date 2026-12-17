"""CLI for norm-preserving wo_b refusal-direction orthogonalization overlay (.spko v1)."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from tools.abliterate.orthogonalize import dequant_mxfp8_ue8m0
from tools.abliterate.overlay_builder import build_wo_b_overlay_from_tensors


def main() -> None:
    parser = argparse.ArgumentParser(description="spark-lang Norm-Preserving wo_b Abliteration Overlay Builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build-overlay", help="Apply precomputed refusal directions to HF wo_b and write .spko v1")
    p_b.add_argument("--hf-dir", required=True, help="HF DeepSeek-V4.1-Flash-1214 checkpoint directory")
    p_b.add_argument("--directions-npz", required=True, help="NPZ mapping layer_<id> -> unit direction [hidden_size]")
    p_b.add_argument("--out", required=True, help="Output .spko file path")
    p_b.add_argument("--layer-start", type=int, default=10)
    p_b.add_argument("--layer-end", type=int, default=35)
    p_b.add_argument("--alpha", type=float, default=0.85)
    p_b.add_argument("--kl-measured", type=float, default=None)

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
        import torch
        from safetensors import safe_open

        index_path = os.path.join(args.hf_dir, "model.safetensors.index.json")
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]

        dir_npz = np.load(args.directions_npz)
        directions: dict[int, np.ndarray] = {}
        wo_b_weights: dict[int, np.ndarray] = {}

        for lid in range(args.layer_start, args.layer_end + 1):
            dkey = f"layer_{lid}"
            if dkey not in dir_npz:
                continue
            directions[lid] = dir_npz[dkey]

            # Support both HF naming variants
            w_candidates = [
                f"layers.{lid}.attn.wo_b.weight",
                f"model.layers.{lid}.self_attn.wo_b.weight",
            ]
            w_key = next((k for k in w_candidates if k in weight_map), None)
            if w_key is None:
                continue
            s_key = w_key.replace(".weight", ".scale")
            if s_key not in weight_map:
                s_key = w_key.replace(".weight", ".weight_scale_inv")

            with safe_open(os.path.join(args.hf_dir, weight_map[w_key]), framework="pt", device="cpu") as sf:
                w_t = sf.get_tensor(w_key)
                if s_key in weight_map:
                    with safe_open(os.path.join(args.hf_dir, weight_map[s_key]), framework="pt", device="cpu") as sf2:
                        s_t = sf2.get_tensor(s_key)
                    wo_b_weights[lid] = dequant_mxfp8_ue8m0(
                        w_t.view(torch.uint8).numpy(), s_t.view(torch.uint8).numpy(), block_size=32
                    )
                else:
                    wo_b_weights[lid] = w_t.float().numpy()

        report = build_wo_b_overlay_from_tensors(
            wo_b_weights=wo_b_weights,
            directions=directions,
            out_spko_path=args.out,
            alpha=args.alpha,
            preserve_row_norm=True,
            as_mxfp8=True,
            kl_measured=args.kl_measured,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
