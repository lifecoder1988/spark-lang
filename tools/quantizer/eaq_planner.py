"""EAQ (Expert-Aware Quantization) Bitwidth & Memory Budget Planner for DeepSeek-V4.1-Flash-1214.

Enforces hard constraints from ADR-0003 & docs/domain/quantizer/rules.md:
  - 2x DGX Spark (world_size=2): every rank .spkw MUST be <= 103.0 GiB (resident weights)
  - 3x DGX Spark (world_size=3): 100% lossless native MXFP4 + MXFP8 (~98.4 GiB/rank)
  - Non-expert backbone (Attention, Shared Experts, Embed/Head, Compressor, Indexer, mHC, MTP) kept lossless!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class LayerBitPlan:
    layer_id: int
    default_bpw_x100: int
    hot_expert_bpw_x100: int
    n_hot_experts: int
    est_layer_gib: float


@dataclass
class EAQPlan:
    mode: str
    world_size: int
    target_avg_bpw: float
    actual_avg_bpw: float
    routed_moe_gib: float
    mtp_gib: float
    dense_etc_gib: float
    total_backbone_gib: float
    per_rank_gib: float
    max_per_rank_gib: float
    engram_nvme_gib: float
    layers: list[LayerBitPlan]

    def summary(self) -> str:
        status = "PASS" if self.per_rank_gib <= self.max_per_rank_gib else "EXCEEDS_BUDGET"
        return (
            f"[{status}] mode={self.mode} world_size={self.world_size} "
            f"avg_bpw={self.actual_avg_bpw:.3f} | "
            f"MoE={self.routed_moe_gib:.2f} GiB + MTP={self.mtp_gib:.2f} GiB + Dense={self.dense_etc_gib:.2f} GiB "
            f"= {self.total_backbone_gib:.2f} GiB total -> ~{self.per_rank_gib:.2f} GiB/Spark "
            f"(limit {self.max_per_rank_gib:.1f} GiB) | Engram NVMe={self.engram_nvme_gib:.2f} GiB"
        )


def plan_1214_budget(
    config: dict[str, Any],
    mode: str = "exl3-2x",
    target_bpw: float = 2.85,
    max_per_rank_gib: float = 103.0,
) -> EAQPlan:
    tc = config.get("text_config", config)
    n_layers = int(tc.get("num_hidden_layers", 40))
    hidden = int(tc.get("hidden_size", 5120))
    inter = int(tc.get("moe_intermediate_size", 2304))
    n_experts = int(tc.get("n_routed_experts", 384))
    n_mtp = int(tc.get("num_nextn_predict_layers", 3))
    mtp_experts = int(tc.get("dspark_n_routed_experts", 128))
    engram_rows = tc.get("engram_num_embeddings", [384006168, 384016682])
    engram_dim = int(tc.get("engram_head_dim", 256))

    params_per_expert = 3 * hidden * inter
    engram_nvme_gib = sum(int(r) * (engram_dim + engram_dim // 32) for r in engram_rows) / (1024**3)
    mtp_gib = (n_mtp * mtp_experts * params_per_expert * 0.53125) / (1024**3)
    # Dense Attention + Shared Experts + Embed + LM Head + Vision + Norms/mHC (exact measured for 1214: 10.46 GiB)
    dense_etc_gib = 10.46 * (n_layers / 40.0) * ((hidden / 5120.0) ** 2)

    if mode in ("native-3x", "native-3x-tp3"):
        world_size = 3
        layers = []
        total_moe_bytes = 0
        for l in range(n_layers):
            b = int(n_experts * params_per_expert * 0.53125)  # 4.25 bpw (E2M1 + UE8M0)
            total_moe_bytes += b
            layers.append(LayerBitPlan(l, 425, 425, n_experts, b / (1024**3)))
        routed_gib = total_moe_bytes / (1024**3)
        total_gib = routed_gib + mtp_gib + dense_etc_gib
        # Pure EP=3 + sharded Embed/Head/Shared -> ~3.0 GiB small replicated attention/norms overhead
        per_rank = total_gib / 3.0 + 3.0
        return EAQPlan(
            mode=mode,
            world_size=world_size,
            target_avg_bpw=4.25,
            actual_avg_bpw=4.25,
            routed_moe_gib=routed_gib,
            mtp_gib=mtp_gib,
            dense_etc_gib=dense_etc_gib,
            total_backbone_gib=total_gib,
            per_rank_gib=per_rank,
            max_per_rank_gib=max_per_rank_gib,
            engram_nvme_gib=engram_nvme_gib,
            layers=layers,
        )

    # 2x DGX Spark EXL3/QTIP EAQ sensitivity schedule:
    # Sensitive boundary layers (first 4 Encoder L0..L3, CED bridge L19..L20, final 4 Decoder L36..L39)
    # receive higher bitwidths (3.00-3.50 bpw) to preserve coding & reasoning intelligence!
    world_size = 2
    # Scale overhead for EXL3: 2 bytes FP16 scale per 256 weights = +0.0625 bpw
    scale_overhead_bpw = 2.0 * 8.0 / 256.0  # 0.0625 bpw

    def build_layers(mid_bpw: int, edge_bpw: int, hot_bpw: int, hot_frac: float) -> tuple[list[LayerBitPlan], float, float]:
        plan_layers: list[LayerBitPlan] = []
        tot_bits = 0.0
        tot_params = n_layers * n_experts * params_per_expert
        for l in range(n_layers):
            is_edge = (l < 4) or (l >= n_layers - 4) or (l in (19, 20))
            base_b = edge_bpw if is_edge else mid_bpw
            n_hot = int(round(n_experts * hot_frac))
            n_cold = n_experts - n_hot
            layer_bits = (
                n_hot * params_per_expert * (hot_bpw / 100.0 + scale_overhead_bpw)
                + n_cold * params_per_expert * (base_b / 100.0 + scale_overhead_bpw)
            )
            tot_bits += layer_bits
            plan_layers.append(LayerBitPlan(l, base_b, hot_bpw, n_hot, layer_bits / 8.0 / (1024**3)))
        return plan_layers, tot_bits / 8.0 / (1024**3), tot_bits / tot_params

    # Automatically tune bit allocation to hit target_bpw and strictly stay <= max_per_rank_gib
    candidates = [
        (275, 300, 300, 0.25),  # ~2.93 bpw effective (highest intelligence)
        (275, 300, 300, 0.00),  # ~2.87 bpw effective
        (250, 300, 300, 0.25),  # ~2.78 bpw effective (best 2x Spark balance w/ 22 GiB KV headroom!)
        (250, 275, 300, 0.15),  # ~2.69 bpw effective (extra memory safety)
        (225, 275, 275, 0.15),  # ~2.49 bpw effective
    ]

    best = None
    for mid_b, edge_b, hot_b, hf in candidates:
        layers, moe_gib, avg_b = build_layers(mid_b, edge_b, hot_b, hf)
        tot_gib = moe_gib + mtp_gib + dense_etc_gib
        # TP=2 + EP=2 shards almost everything evenly; ~2.5 GiB small norms/gates replicated
        per_rank = tot_gib / 2.0 + 2.5
        if per_rank <= max_per_rank_gib and avg_b <= target_bpw + 0.12:
            best = (layers, moe_gib, avg_b, tot_gib, per_rank)
            break

    if best is None:
        mid_b, edge_b, hot_b, hf = candidates[-1]
        layers, moe_gib, avg_b = build_layers(mid_b, edge_b, hot_b, hf)
        tot_gib = moe_gib + mtp_gib + dense_etc_gib
        per_rank = tot_gib / 2.0 + 2.5
    else:
        layers, moe_gib, avg_b, tot_gib, per_rank = best

    return EAQPlan(
        mode=mode,
        world_size=world_size,
        target_avg_bpw=target_bpw,
        actual_avg_bpw=avg_b,
        routed_moe_gib=moe_gib,
        mtp_gib=mtp_gib,
        dense_etc_gib=dense_etc_gib,
        total_backbone_gib=tot_gib,
        per_rank_gib=per_rank,
        max_per_rank_gib=max_per_rank_gib,
        engram_nvme_gib=engram_nvme_gib,
        layers=layers,
    )
