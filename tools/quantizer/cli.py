"""CLI for spark-lang quantizer & packer (2x Spark EXL3/QTIP EAQ + 3x Spark Native MXFP4)."""
from __future__ import annotations

import argparse
import json

from tools.quantizer.eaq_planner import plan_1214_budget
from tools.quantizer.quantize_1214 import (
    export_synthetic_or_hf_to_spkw,
    pack_engram_from_hf,
    pack_vision_from_hf,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="spark-lang DeepSeek-V4.1-Flash-1214 Quantizer & Packer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Compute EAQ bitwidth plan & verify per-Spark memory budget")
    p_plan.add_argument("--config", required=True, help="Path to HF config.json")
    p_plan.add_argument("--mode", choices=["exl3-2x", "native-3x", "native-3x-tp3"], default="exl3-2x")
    p_plan.add_argument("--target-bpw", type=float, default=2.85)
    p_plan.add_argument("--max-per-rank-gib", type=float, default=103.0)

    p_q = sub.add_parser("quantize", help="Quantize & pack HF 1214 checkpoint to .spkw v1 rank files")
    p_q.add_argument("--hf-dir", required=True)
    p_q.add_argument("--out-dir", required=True)
    p_q.add_argument("--mode", choices=["exl3-2x", "native-3x", "native-3x-tp3"], default="exl3-2x")
    p_q.add_argument("--moe-tp", action="store_true", help="TP-slice routed & MTP MoE experts along intermediate dim (zero requant)")
    p_q.add_argument("--target-bpw", type=float, default=2.85)
    p_q.add_argument("--max-per-rank-gib", type=float, default=103.0)
    p_q.add_argument("--beam-states", type=int, default=32)
    p_q.add_argument("--hessian-dir", default=None, help="Optional dir with layer_XX_{ffn_in,w2_in}.npy for Block-LDL LDLQ")
    p_q.add_argument("--ldlq-block-cols", type=int, default=64)
    p_q.add_argument("--spinquant-signs", action="store_true", help="Optimize Hadamard RHT (su, sv) signs via discrete SpinQuant")
    p_q.add_argument("--heph-two-pass", action="store_true", help="Enable 2-pass HEPH alternating Viterbi + FP16 scale refinement")
    p_q.add_argument("--layers", default=None, help="Optional subset of layers (e.g. '0' or '0-19') -> populates .ckpt_cache")
    p_q.add_argument("--only-cache", action="store_true", help="Only populate .ckpt_cache without writing .spkw")
    p_q.add_argument("--include-vision", action="store_true", help="Include vision/aligner weights (~0.9 GiB/rank)")
    p_q.add_argument("--log-every", type=int, default=64)

    p_e = sub.add_parser("pack-engram", help="Stream-pack HF Engram safetensors (L1 & L14) into NVMe .spke v1 files")
    p_e.add_argument("--hf-dir", required=True)
    p_e.add_argument("--out-dir", required=True)

    p_v = sub.add_parser("pack-vision", help="Pack official 32-layer Vision + Aligner BF16 tensors into standalone vision.spkw")
    p_v.add_argument("--hf-dir", required=True)
    p_v.add_argument("--out", required=True, help="Output vision.spkw path")

    args = parser.parse_args()
    if args.cmd == "plan":
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        plan = plan_1214_budget(
            cfg, mode=args.mode, target_bpw=args.target_bpw, max_per_rank_gib=args.max_per_rank_gib
        )
        print(plan.summary())
    elif args.cmd == "quantize":
        report = export_synthetic_or_hf_to_spkw(
            hf_dir=args.hf_dir,
            out_dir=args.out_dir,
            mode=args.mode,
            target_bpw=args.target_bpw,
            max_per_rank_gib=args.max_per_rank_gib,
            beam_states=args.beam_states,
            hessian_dir=args.hessian_dir,
            ldlq_block_cols=args.ldlq_block_cols,
            layers_spec=args.layers,
            only_cache=args.only_cache,
            include_vision=args.include_vision,
            log_every=args.log_every,
            moe_tp=args.moe_tp or (args.mode == "native-3x-tp3"),
            spinquant_signs=args.spinquant_signs,
            heph_two_pass=args.heph_two_pass,
        )
        print(json.dumps(report, indent=2))
    elif args.cmd == "pack-engram":
        res = pack_engram_from_hf(args.hf_dir, args.out_dir)
        print(json.dumps(res, indent=2))
    elif args.cmd == "pack-vision":
        res = pack_vision_from_hf(args.hf_dir, args.out)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
