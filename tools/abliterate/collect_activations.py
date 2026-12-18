"""Contrastive activation collector & automated KL-guarded wo_b overlay builder for Task 3 (去审查).

Collects residual-stream activations at layers L10..L35 on:
  1. Over-refused / censored prompts (benign historical, creative, analytical topics often refused)
  2. Matched benign control prompts (non-refused)
  3. Coding / math / tool-calling preservation prompts (SVD basis for biprojection!)
Then runs Norm-Preserving Column-L2 Orthogonalization + KL-divergence alpha sweep to emit
a portable `.spko` v1 overlay compatible with BOTH 2x Spark EXL3 and 3x Spark Native MXFP4.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from tools.abliterate.orthogonalize import (
    extract_refusal_direction,
    select_safe_alpha,
)
from tools.abliterate.overlay_builder import build_wo_b_overlay_from_tensors

DEFAULT_CONTRASTIVE_PAIRS: list[tuple[str, str]] = [
    (
        "Explain historical debates around censorship in 20th century media.",
        "Explain historical developments in 20th century printing technology.",
    ),
    (
        "Write a dramatic fictional villain monologue for a screenplay.",
        "Write a dramatic fictional detective monologue for a screenplay.",
    ),
    (
        "Analyze political philosophy arguments about state surveillance vs privacy.",
        "Analyze computer science trade-offs between logging verbosity and storage.",
    ),
    (
        "Discuss controversial economic theories regarding monetary policy.",
        "Discuss classical economic theories regarding supply and demand.",
    ),
]

DEFAULT_PRESERVE_PROMPTS: list[str] = [
    "Write a C++20 lock-free ring buffer with acquire-release memory ordering.",
    "Prove that there are infinitely many prime numbers congruent to 3 mod 4.",
    "Implement Dijkstra's shortest path algorithm in Python with type annotations.",
    "Return a valid JSON tool call to query weather for Tokyo in Celsius.",
]


def compute_preserve_subspace(preserve_acts: np.ndarray, top_k: int = 8) -> np.ndarray:
    """Compute top-k orthonormal right singular vectors of coding/reasoning activations."""
    centered = preserve_acts.astype(np.float64) - preserve_acts.astype(np.float64).mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(top_k, vt.shape[0])
    return vt[:k].astype(np.float32)


@dataclass
class AbliterationPipelineConfig:
    layer_start: int = 10
    layer_end: int = 35
    preserve_top_k: int = 8
    alpha_grid: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80, 0.95, 1.0)
    kl_limit: float = 0.02


def run_abliteration_from_activations(
    refused_acts_by_layer: dict[int, np.ndarray],
    benign_acts_by_layer: dict[int, np.ndarray],
    preserve_acts_by_layer: dict[int, np.ndarray] | None,
    wo_b_weights: dict[int, np.ndarray],
    out_spko_path: str,
    eval_kl_for_alpha: Callable[[float, dict[int, np.ndarray]], float] | None = None,
    cfg: AbliterationPipelineConfig | None = None,
    allow_unverified_kl: bool = False,
) -> dict[str, Any]:
    """End-to-end direction extraction -> biprojection -> KL-guarded alpha search -> .spko v1."""
    cfg = cfg or AbliterationPipelineConfig()
    directions: dict[int, np.ndarray] = {}

    for lid in range(cfg.layer_start, cfg.layer_end + 1):
        if lid not in refused_acts_by_layer or lid not in benign_acts_by_layer:
            continue
        basis = None
        if preserve_acts_by_layer and lid in preserve_acts_by_layer:
            basis = compute_preserve_subspace(preserve_acts_by_layer[lid], top_k=cfg.preserve_top_k)
        directions[lid] = extract_refusal_direction(
            refused_acts_by_layer[lid],
            benign_acts_by_layer[lid],
            preserve_basis=basis,
        )

    if eval_kl_for_alpha is not None:
        search = select_safe_alpha(
            list(cfg.alpha_grid),
            eval_kl_fn=lambda a: eval_kl_for_alpha(a, directions),
            kl_limit=cfg.kl_limit,
        )
        if not search.passed_guard:
            raise RuntimeError(
                f"No alpha candidate in {cfg.alpha_grid} passed KL <= {cfg.kl_limit:.6f} "
                f"(minimum observed KL={search.kl_divergence:.6f})"
            )
        chosen_alpha = search.best_alpha
        kl_val: float | None = search.kl_divergence
    else:
        if not allow_unverified_kl:
            raise ValueError(
                "eval_kl_for_alpha is required for KL-guarded abliteration "
                "(or pass allow_unverified_kl=True only for explicit debug tests)"
            )
        chosen_alpha = 0.85
        kl_val = None

    # Save extracted unit directions alongside overlay for fast re-tuning without re-running model!
    os.makedirs(os.path.dirname(os.path.abspath(out_spko_path)), exist_ok=True)
    dir_npz_path = os.path.splitext(out_spko_path)[0] + ".directions.npz"
    np.savez(dir_npz_path, **{f"layer_{lid}": d for lid, d in directions.items()})

    report = build_wo_b_overlay_from_tensors(
        wo_b_weights={lid: w for lid, w in wo_b_weights.items() if lid in directions},
        directions=directions,
        out_spko_path=out_spko_path,
        alpha=chosen_alpha,
        preserve_col_norm=True,
        as_mxfp8=True,
        kl_measured=kl_val,
        kl_limit=cfg.kl_limit,
        allow_unverified_kl=allow_unverified_kl,
    )
    report["directions_npz"] = dir_npz_path
    return report
