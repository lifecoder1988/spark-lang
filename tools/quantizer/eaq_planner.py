"""EAQ (Expert-Aware Quantization) Bitwidth & Memory Budget Planner for DeepSeek-V4.1-Flash-1214.

Enforces hard constraints from ADR-0003 & docs/domain/quantizer/rules.md:
  - 2x DGX Spark (world_size=2): every rank .spkw MUST be <= max_per_rank_gib (103.0 GiB resident weights),
    all routed experts strictly within [2.50, 4.00] bpw, accounting for 4096B page alignment on data/scale/aux,
    tensor table, and sharded embed + head.
  - 3x DGX Spark (world_size=3): 100% lossless native MXFP4 + MXFP8 (~98.4 GiB/rank).
  - Non-expert backbone (Attention, Shared Experts, Embed/Head, Compressor, Indexer, mHC, MTP) kept lossless!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tools.common.spkw_io import align4k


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


@dataclass
class _ModelBudgetDims:
    vocab_size: int
    n_layers: int
    hidden: int
    inter: int
    n_experts: int
    n_mtp: int
    mtp_experts: int
    params_per_expert: int
    engram_nvme_gib: float
    mtp_expert_bytes: int
    mtp_gib: float
    layer_scale: float
    layer_dense_gib: float
    dense_etc_gib: float
    header_and_table_gib: float


def _mxfp4_expert_aligned_bytes(hidden: int, inter: int) -> int:
    """Exact 4096B-aligned .spkw bytes for one 3-matrix (w1, w2, w3) MXFP4_UE8M0 expert."""
    w13_data = align4k(inter * ((hidden + 1) // 2))
    w13_scale = align4k(inter * ((hidden + 31) // 32))
    w2_data = align4k(hidden * ((inter + 1) // 2))
    w2_scale = align4k(hidden * ((inter + 31) // 32))
    return 2 * (w13_data + w13_scale) + (w2_data + w2_scale)


def _exl3_expert_aligned_bytes_ep(hidden: int, inter: int, bpw_x100: int) -> int:
    """Exact 4096B-aligned .spkw bytes for one full 3-matrix EXL3_TRELLIS expert (data + scale + aux)."""
    row_bits = (16 * bpw_x100) // 100
    tile_bytes = (16 * row_bits) // 8
    nt_h = max(1, (hidden + 15) // 16)
    nt_i = max(1, (inter + 15) // 16)
    n_tiles = nt_h * nt_i
    mat_bytes = align4k(n_tiles * tile_bytes) + align4k(n_tiles * 2) + align4k(hidden + inter)
    return 3 * mat_bytes


def _exl3_expert_aligned_bytes_tp2_rank(hidden: int, inter: int, bpw_x100: int) -> int:
    """Exact 4096B-aligned .spkw bytes per rank when one EXL3_TRELLIS expert is TP=2 sliced along inter."""
    nt_h = max(1, (hidden + 15) // 16)
    nt_i = max(1, (inter + 15) // 16)
    if nt_i >= 2 and (nt_i % 2 == 0):
        row_bits = (16 * bpw_x100) // 100
        tile_bytes = (16 * row_bits) // 8
        half_nt_i = nt_i // 2
        half_tiles = nt_h * half_nt_i
        half_inter = inter // 2
        mat_bytes = align4k(half_tiles * tile_bytes) + align4k(half_tiles * 2) + align4k(hidden + half_inter)
        return 3 * mat_bytes
    return (_exl3_expert_aligned_bytes_ep(hidden, inter, bpw_x100) + 1) // 2


def _extract_budget_dims(config: dict[str, Any]) -> _ModelBudgetDims:
    tc = config.get("text_config", config)
    vocab_size = int(tc.get("vocab_size", 129280))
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
    mtp_expert_bytes = _mxfp4_expert_aligned_bytes(hidden, inter)
    mtp_gib = (n_mtp * mtp_experts * mtp_expert_bytes) / (1024**3)

    embed_head_total_gib = (2 * align4k(vocab_size * hidden * 2)) / (1024**3)
    layer_scale = ((n_layers + n_mtp) / 43.0) * ((hidden / 5120.0) ** 2) if (n_layers + n_mtp) > 0 else 0.0
    layer_dense_gib = 8.00 * layer_scale
    dense_etc_gib = embed_head_total_gib + layer_dense_gib

    n_entries_upper = n_layers * n_experts * 3 + n_mtp * mtp_experts * 3 + (n_layers + n_mtp) * 32 + 64
    header_and_table_gib = (align4k(4096) + align4k(n_entries_upper * 176)) / (1024**3)
    return _ModelBudgetDims(
        vocab_size=vocab_size,
        n_layers=n_layers,
        hidden=hidden,
        inter=inter,
        n_experts=n_experts,
        n_mtp=n_mtp,
        mtp_experts=mtp_experts,
        params_per_expert=params_per_expert,
        engram_nvme_gib=engram_nvme_gib,
        mtp_expert_bytes=mtp_expert_bytes,
        mtp_gib=mtp_gib,
        layer_scale=layer_scale,
        layer_dense_gib=layer_dense_gib,
        dense_etc_gib=dense_etc_gib,
        header_and_table_gib=header_and_table_gib,
    )


def _plan_native_3x_budget(dims: _ModelBudgetDims, mode: str, max_per_rank_gib: float) -> EAQPlan:
    world_size = 3
    layers: list[LayerBitPlan] = []
    total_moe_bytes = 0
    rank_moe_bytes = 0
    r0_experts = (dims.n_experts + world_size - 1) // world_size
    tp3_inter = (dims.inter + world_size - 1) // world_size
    tp3_expert_rank_bytes = _mxfp4_expert_aligned_bytes(dims.hidden, tp3_inter)

    for lid in range(dims.n_layers):
        layer_b = dims.n_experts * dims.mtp_expert_bytes
        total_moe_bytes += layer_b
        if mode == "native-3x-tp3":
            rank_moe_bytes += dims.n_experts * tp3_expert_rank_bytes
        else:
            rank_moe_bytes += r0_experts * dims.mtp_expert_bytes
        layers.append(LayerBitPlan(lid, 425, 425, dims.n_experts, layer_b / (1024**3)))

    if mode == "native-3x-tp3":
        rank_mtp_bytes = dims.n_mtp * dims.mtp_experts * tp3_expert_rank_bytes
    else:
        r0_mtp_experts = (dims.mtp_experts + world_size - 1) // world_size
        rank_mtp_bytes = dims.n_mtp * r0_mtp_experts * dims.mtp_expert_bytes

    embed_head_rank_gib = (
        2 * align4k(((dims.vocab_size + world_size - 1) // world_size) * dims.hidden * 2)
    ) / (1024**3)
    routed_gib = total_moe_bytes / (1024**3)
    total_gib = routed_gib + dims.mtp_gib + dims.dense_etc_gib
    per_rank = (
        (rank_moe_bytes + rank_mtp_bytes) / (1024**3)
        + embed_head_rank_gib
        + (dims.layer_dense_gib / 3.0)
        + (3.0 * dims.layer_scale)
        + dims.header_and_table_gib
    )
    if per_rank > max_per_rank_gib:
        raise ValueError(
            f"Mode {mode} requires {per_rank:.2f} GiB/rank, exceeding max_per_rank_gib={max_per_rank_gib:.2f} GiB"
        )
    return EAQPlan(
        mode=mode,
        world_size=world_size,
        target_avg_bpw=4.25,
        actual_avg_bpw=4.25,
        routed_moe_gib=routed_gib,
        mtp_gib=dims.mtp_gib,
        dense_etc_gib=dims.dense_etc_gib,
        total_backbone_gib=total_gib,
        per_rank_gib=per_rank,
        max_per_rank_gib=max_per_rank_gib,
        engram_nvme_gib=dims.engram_nvme_gib,
        layers=layers,
    )


def _eval_exl3_2x_candidate(
    dims: _ModelBudgetDims,
    rank_mtp_gib: float,
    embed_head_rank_gib: float,
    mid_bpw: int,
    edge_bpw: int,
    hot_bpw: int,
    hot_frac: float,
) -> tuple[list[LayerBitPlan], float, float, float]:
    assert 250 <= mid_bpw <= 400 and 250 <= edge_bpw <= 400 and 250 <= hot_bpw <= 400
    plan_layers: list[LayerBitPlan] = []
    tot_moe_bytes = 0
    tot_rank_moe_bytes = 0
    tot_params = max(1, dims.n_layers * dims.n_experts * dims.params_per_expert)
    r0_tot = (dims.n_experts + 1) // 2

    for lid in range(dims.n_layers):
        is_edge = (lid < 4) or (lid >= dims.n_layers - 4) or (lid in (19, 20))
        base_b = edge_bpw if is_edge else mid_bpw
        n_hot = int(round(dims.n_experts * hot_frac))
        n_cold = dims.n_experts - n_hot

        hot_ep_b = _exl3_expert_aligned_bytes_ep(dims.hidden, dims.inter, hot_bpw)
        cold_ep_b = _exl3_expert_aligned_bytes_ep(dims.hidden, dims.inter, base_b)
        layer_bytes = n_hot * hot_ep_b + n_cold * cold_ep_b
        tot_moe_bytes += layer_bytes

        r0_hot = min(r0_tot, (n_hot + 1) // 2)
        r0_cold = r0_tot - r0_hot
        rank_ep_b = r0_hot * hot_ep_b + r0_cold * cold_ep_b
        rank_tp_b = (
            n_hot * _exl3_expert_aligned_bytes_tp2_rank(dims.hidden, dims.inter, hot_bpw)
            + n_cold * _exl3_expert_aligned_bytes_tp2_rank(dims.hidden, dims.inter, base_b)
        )
        tot_rank_moe_bytes += max(rank_ep_b, rank_tp_b)
        plan_layers.append(LayerBitPlan(lid, base_b, hot_bpw, n_hot, layer_bytes / (1024**3)))

    moe_gib_val = tot_moe_bytes / (1024**3)
    avg_bpw_val = (
        (tot_moe_bytes * 8.0) / tot_params
        if dims.n_layers > 0 and dims.n_experts > 0
        else float(mid_bpw) / 100.0
    )
    per_rank_val = (
        (tot_rank_moe_bytes / (1024**3))
        + rank_mtp_gib
        + embed_head_rank_gib
        + (dims.layer_dense_gib / 2.0)
        + (2.5 * dims.layer_scale)
        + dims.header_and_table_gib
    )
    return plan_layers, moe_gib_val, avg_bpw_val, per_rank_val


def _plan_exl3_2x_budget(
    dims: _ModelBudgetDims,
    mode: str,
    target_bpw: float,
    max_per_rank_gib: float,
    has_expert_sensitivity: bool,
) -> EAQPlan:
    world_size = 2
    embed_head_rank_gib = (2 * align4k(((dims.vocab_size + 1) // 2) * dims.hidden * 2)) / (1024**3)
    r0_mtp_ep_bytes = dims.n_mtp * ((dims.mtp_experts + 1) // 2) * dims.mtp_expert_bytes
    tp2_mtp_bytes = (
        dims.n_mtp * dims.mtp_experts * _mxfp4_expert_aligned_bytes(dims.hidden, dims.inter // 2)
        if (dims.inter >= 64 and dims.inter % 64 == 0)
        else r0_mtp_ep_bytes
    )
    rank_mtp_gib = max(r0_mtp_ep_bytes, tp2_mtp_bytes) / (1024**3)

    candidates: list[tuple[int, int, int, float]] = [
        (400, 400, 400, 0.0),
        (350, 400, 400, 0.0),
        (350, 350, 350, 0.0),
        (300, 350, 350, 0.0),
        (300, 300, 300, 0.0),
        (275, 350, 350, 0.0),
        (275, 300, 300, 0.0),
        (275, 275, 275, 0.0),
        (250, 350, 350, 0.0),
        (250, 300, 300, 0.0),
        (250, 275, 275, 0.0),
        (250, 250, 250, 0.0),
    ]
    if has_expert_sensitivity:
        candidates.extend(
            [
                (275, 300, 350, 0.25),
                (275, 300, 300, 0.25),
                (250, 300, 300, 0.25),
                (250, 275, 300, 0.15),
            ]
        )

    valid_evals: list[tuple[tuple[float, int, int], list[LayerBitPlan], float, float, float, float]] = []
    min_observed_per_rank = float("inf")

    for mid_b, edge_b, hot_b, hf in candidates:
        layers, moe_gib, avg_b, per_rank = _eval_exl3_2x_candidate(
            dims, rank_mtp_gib, embed_head_rank_gib, mid_b, edge_b, hot_b, hf
        )
        min_observed_per_rank = min(min_observed_per_rank, per_rank)
        if per_rank <= max_per_rank_gib:
            tot_gib = moe_gib + dims.mtp_gib + dims.dense_etc_gib
            score = (
                round(abs(avg_b - target_bpw), 6),
                0 if hf == 0.0 else 1,
                0 if edge_b > mid_b else 1,
            )
            valid_evals.append((score, layers, moe_gib, avg_b, tot_gib, per_rank))

    if not valid_evals:
        raise ValueError(
            f"No EAQ plan in [2.50, 4.00] bpw fits max_per_rank_gib={max_per_rank_gib:.2f} GiB "
            f"(minimum feasible is {min_observed_per_rank:.2f} GiB/rank)"
        )

    valid_evals.sort(key=lambda item: item[0])
    _, layers, moe_gib, avg_b, tot_gib, per_rank = valid_evals[0]

    return EAQPlan(
        mode=mode,
        world_size=world_size,
        target_avg_bpw=target_bpw,
        actual_avg_bpw=avg_b,
        routed_moe_gib=moe_gib,
        mtp_gib=dims.mtp_gib,
        dense_etc_gib=dims.dense_etc_gib,
        total_backbone_gib=tot_gib,
        per_rank_gib=per_rank,
        max_per_rank_gib=max_per_rank_gib,
        engram_nvme_gib=dims.engram_nvme_gib,
        layers=layers,
    )


def plan_1214_budget(
    config: dict[str, Any],
    mode: str = "exl3-2x",
    target_bpw: float = 2.85,
    max_per_rank_gib: float = 103.0,
    has_expert_sensitivity: bool = False,
) -> EAQPlan:
    dims = _extract_budget_dims(config)
    if mode in ("native-3x", "native-3x-tp3"):
        return _plan_native_3x_budget(dims, mode, max_per_rank_gib)
    return _plan_exl3_2x_budget(dims, mode, target_bpw, max_per_rank_gib, has_expert_sensitivity)
