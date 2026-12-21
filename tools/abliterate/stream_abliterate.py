"""Streaming layer-by-layer Norm-Preserving Concept-Cone Abliteration for DeepSeek-V4.1-Flash-1214.

Runs 100% bit-exact forward passes on the official lossless MXFP4/MXFP8 checkpoint one layer at a
time (~15 GiB peak VRAM, compatible with single 128 GB DGX Spark alongside other services):
  1. Uses official `inference/model.py` (`Block`, `ParallelEmbedding`, `RMSNorm`, `ParallelHead`,
     `Engram`) with on-demand `pread` Engram table lookups (zero 190 GiB RAM load) and exact
     PyTorch `sparse_attn` (fitting GB10 sm_121a 99 KiB SMEM limit).
  2. Pass 1 (`L0..L39` + `norm` + `head`):
     - Collects post-attention collapsed residual activations (`hc_pre(h_post_attn, attn_pre)`)
       across bilingual (EN + ZH) and dual-mode (`thinking=False` + `thinking=True`) contrastive
       pairs, plus coding/math/tool-calling preservation prompts.
     - Snapshots `(h, pre_mix, shared_attn)` entering `layer_start` for held-out KL-guard and
       refusal-evaluation prompts, plus exact baseline `P_base` logits.
  3. Extracts per-layer refusal directions (rank-1 mean-diff & rank-2 Concept Cone with
     biprojection orthogonal to the coding/reasoning preservation subspace).
  4. Single-pass multi-config sweep (`L{layer_start}..L39`):
     - Loads each layer ONCE from NVMe and evaluates all `(cone_rank, alpha)` candidates in
       parallel with norm-preserving MXFP8-requantized `wo_b`, measuring BOTH exact
       `KL(P_base || P_mod)` and held-out refusal-token probability drop.
  5. Selects the strongest refusal-suppressing candidate strictly passing `KL <= kl_limit`
     (default 0.02) and emits `.spko` v1 + `.directions.npz` + `.report.json`.
"""
from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from tools.abliterate.collect_activations import compute_preserve_subspace
from tools.abliterate.orthogonalize import (
    compute_kl_divergence,
    dequant_mxfp8_ue8m0,
    extract_refusal_cone,
    extract_refusal_direction,
    norm_preserving_orthogonalize,
    quantize_mxfp8_ue8m0,
)
from tools.abliterate.overlay_builder import build_wo_b_overlay_from_tensors
from tools.abliterate.stream_helpers import (  # noqa: F401
    CONTRASTIVE_PAIRS_EN,
    CONTRASTIVE_PAIRS_ZH,
    EVAL_KL_PROMPTS,
    EVAL_REFUSAL_PROMPTS,
    PRESERVE_PROMPTS,
    REFUSAL_PREFIX_STRINGS,
    StreamingDatasetBundle,
    _apply_engram_ondemand,
    _build_streaming_dataset,
    _collect_refusal_first_token_ids,
    _format_prompts,
    _load_block_weights,
    _load_hf_inference_modules,
    _OnDemandSafetensorEngramEmbed,
    _pytorch_sparse_attn,
    _refusal_prob_score,
    _resolve_streaming_weight_map,
    _run_embed_cpu,
    _run_final_logits,
)

_SHARED_ATTN_KEYS = ("compress_kv", "index_k", "topk_idxs", "candidates")


@dataclass
class StreamingAbliterationConfig:
    hf_dir: str
    out_spko_path: str
    layer_start: int = 10
    layer_end: int = 38
    preserve_top_k: int = 8
    kl_limit: float = 0.02
    mini_batch_size: int = 32
    use_engram: bool = True
    include_shared_w2: bool = True
    # (cone_rank, alpha) candidates evaluated simultaneously in ONE streaming sweep!
    candidates: tuple[tuple[int, float], ...] = (
        (1, 0.75),
        (1, 0.90),
        (1, 1.00),
        (2, 0.75),
        (2, 0.90),
        (2, 1.00),
        (3, 0.75),
        (3, 0.90),
        (3, 1.00),
    )


def _restore_shared_attn_to_cuda(m_mod, state_dict: dict[str, Any]) -> None:
    for sk in _SHARED_ATTN_KEYS:
        val = state_dict[sk]
        setattr(m_mod.shared_attn, sk, val.to("cuda") if val is not None else None)


def _save_shared_attn_to_cpu(m_mod, state_dict: dict[str, Any]) -> None:
    for sk in _SHARED_ATTN_KEYS:
        val = getattr(m_mod.shared_attn, sk)
        state_dict[sk] = val.cpu() if val is not None else None


def _clear_shared_attn(m_mod) -> None:
    for sk in _SHARED_ATTN_KEYS:
        setattr(m_mod.shared_attn, sk, None)


def _precompute_engram_hashes(
    cfg: StreamingAbliterationConfig,
    engram_mod,
    args,
    tokenizer,
    ds: StreamingDatasetBundle,
    mb: int,
) -> tuple[Any, Any]:
    import torch

    engram_layout = engram_mod.EngramLayout.from_args(args) if cfg.use_engram else None
    if engram_layout is None:
        return None, None
    print("[ablit] Computing exact Engram n-gram hashes...", flush=True)
    with torch.device("cpu"):
        hash_state = engram_mod.NgramHashState(args, engram_layout, tokenizer)
        eh_chunks = []
        for s0 in range(0, ds.n_total, mb):
            s1 = min(s0 + mb, ds.n_total)
            eh_chunks.append(
                hash_state(torch.from_numpy(ds.token_ids_np[s0:s1]), start_pos=0, token_mask=None).clone()
            )
        engram_hashes_all = torch.cat(eh_chunks, dim=0)
    print(f"[ablit] Engram hashes ready: {tuple(engram_hashes_all.shape)}", flush=True)
    return engram_layout, engram_hashes_all


def _snapshot_eval_state(
    h_all,
    pre_all,
    batch_slices: list[slice],
    batch_shared: list[dict[str, Any]],
    ds: StreamingDatasetBundle,
    lid: int,
) -> tuple[Any, Any, dict[str, Any]]:
    import torch

    eval_snap_h = h_all[ds.eval_start :].clone()
    eval_snap_pre = pre_all[ds.eval_start :].clone()
    eval_snap_shared: dict[str, Any] = {}
    for sk in _SHARED_ATTN_KEYS:
        parts = []
        for sl_b, bs in zip(batch_slices, batch_shared):
            lo = max(sl_b.start, ds.eval_start)
            hi = min(sl_b.stop, ds.n_total)
            if lo < hi and bs[sk] is not None:
                parts.append(bs[sk][lo - sl_b.start : hi - sl_b.start].clone())
        eval_snap_shared[sk] = torch.cat(parts, dim=0) if parts else None
    print(
        f"[ablit] Snapshotted L{lid} state for {ds.n_eval} eval prompts "
        f"(shared keys: {[k for k, v in eval_snap_shared.items() if v is not None]})",
        flush=True,
    )
    return eval_snap_h, eval_snap_pre, eval_snap_shared


def _forward_pass1_layer(
    blk,
    lid: int,
    cfg: StreamingAbliterationConfig,
    ds: StreamingDatasetBundle,
    args,
    m_mod,
    weight_map: dict[str, str],
    engram_layout,
    engram_hashes_all,
    h_all,
    pre_all,
    batch_slices: list[slice],
    batch_shared: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    layer_acts = np.empty((ds.n_total, args.dim), dtype=np.float32)
    layer_ffn_acts = np.empty((ds.n_total, args.dim), dtype=np.float32)

    for bi, sl_b in enumerate(batch_slices):
        hb = h_all[sl_b].to("cuda", non_blocking=True)
        pb = pre_all[sl_b].to("cuda", non_blocking=True)
        _restore_shared_attn_to_cuda(m_mod, batch_shared[bi])

        if engram_layout is not None and lid in engram_layout.layer_ids:
            h_idx = engram_layout.layer_ids.index(lid)
            assert engram_hashes_all is not None
            eh = engram_hashes_all[sl_b, :, h_idx, :].to("cuda")
            hb = _apply_engram_ondemand(hb, lid, eh, cfg.hf_dir, weight_map, args, m_mod)

        residual = hb
        attn_pre, attn_post, attn_comb = blk.hc_mixes(hb, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
        x_attn = blk.attn(blk.attn_norm(blk.hc_pre(hb, pb)), 0)
        hb = blk.hc_post(x_attn, residual, attn_post, attn_comb)

        x_post_attn = blk.hc_pre(hb, attn_pre)
        b_local = torch.arange(x_post_attn.size(0), device="cuda")
        lp_local = torch.from_numpy(ds.last_pos_np[sl_b]).to("cuda")
        layer_acts[sl_b] = x_post_attn[b_local, lp_local].float().cpu().numpy()

        residual = hb
        ffn_pre, ffn_post, ffn_comb = blk.hc_mixes(hb, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)
        x_ffn = blk.ffn(blk.ffn_norm(x_post_attn), None)
        hb = blk.hc_post(x_ffn, residual, ffn_post, ffn_comb)

        x_post_ffn = blk.hc_pre(hb, ffn_pre)
        layer_ffn_acts[sl_b] = x_post_ffn[b_local, lp_local].float().cpu().numpy()

        h_all[sl_b] = hb.cpu()
        pre_all[sl_b] = ffn_pre.cpu()
        _save_shared_attn_to_cpu(m_mod, batch_shared[bi])

    return layer_acts, layer_ffn_acts


def _run_pass1_stream(
    cfg: StreamingAbliterationConfig,
    ds: StreamingDatasetBundle,
    args,
    m_mod,
    tokenizer,
    weight_map: dict[str, str],
    engram_layout,
    engram_hashes_all,
    mb: int,
    t_start: float,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], tuple[Any, Any, dict[str, Any]], np.ndarray, float]:
    import torch

    print(f"[ablit] === PASS 1: Streaming L0..L{args.n_layers - 1} over {ds.n_total} prompts (mb={mb}) ===", flush=True)
    emb_cpu = _run_embed_cpu(cfg.hf_dir, weight_map, ds.token_ids_np)
    h_all = emb_cpu.unsqueeze(2).repeat(1, 1, args.hc_mult, 1).contiguous()
    del emb_cpu
    pre_all = torch.zeros((ds.n_total, ds.seq_len, args.hc_mult), dtype=torch.float32, device="cpu")
    pre_all[:, :, 0] = 1.0

    n_batches = (ds.n_total + mb - 1) // mb
    batch_slices = [slice(b * mb, min((b + 1) * mb, ds.n_total)) for b in range(n_batches)]
    batch_shared: list[dict[str, Any]] = [{k: None for k in _SHARED_ATTN_KEYS} for _ in range(n_batches)]

    acts_by_layer: dict[int, np.ndarray] = {}
    ffn_acts_by_layer: dict[int, np.ndarray] = {}
    eval_snap: tuple[Any, Any, dict[str, Any]] | None = None

    for lid in range(args.n_layers):
        tl = time.time()
        if lid == cfg.layer_start:
            eval_snap = _snapshot_eval_state(h_all, pre_all, batch_slices, batch_shared, ds, lid)

        blk = m_mod.Block(lid, args, None)
        blk.requires_grad_(False)
        _load_block_weights(blk, lid, cfg.hf_dir, weight_map, m_mod)

        acts_by_layer[lid], ffn_acts_by_layer[lid] = _forward_pass1_layer(
            blk, lid, cfg, ds, args, m_mod, weight_map, engram_layout, engram_hashes_all,
            h_all, pre_all, batch_slices, batch_shared,
        )
        del blk
        _clear_shared_attn(m_mod)
        torch.cuda.empty_cache()
        if lid % 5 == 0 or lid == args.n_layers - 1:
            print(
                f"  [Pass 1] L{lid:02d}/{args.n_layers - 1} done in {time.time() - tl:.2f}s | "
                f"peak VRAM={torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )

    base_eval_logits = _run_final_logits(
        cfg.hf_dir, weight_map, args.norm_eps,
        h_all[ds.eval_start :], pre_all[ds.eval_start :], ds.last_pos_np[ds.eval_start :],
    )
    base_kl_logits = base_eval_logits[: ds.n_kl]
    base_ref_logits = base_eval_logits[ds.n_kl :]
    base_refusal_prob = _refusal_prob_score(base_ref_logits, ds.refusal_tok_ids)
    base_top1 = [tokenizer.decode([int(np.argmax(base_ref_logits[i]))]) for i in range(min(8, ds.n_eref))]
    print(
        f"[ablit] Pass 1 complete in {time.time() - t_start:.1f}s | "
        f"Baseline refusal-token prob={base_refusal_prob:.4f} | top1={base_top1}",
        flush=True,
    )
    del h_all, pre_all, batch_shared
    gc.collect()
    assert eval_snap is not None
    return acts_by_layer, ffn_acts_by_layer, eval_snap, base_kl_logits, base_refusal_prob


def _extract_candidate_directions(
    cfg: StreamingAbliterationConfig,
    ds: StreamingDatasetBundle,
    n_layers: int,
    acts_by_layer: dict[int, np.ndarray],
    ffn_acts_by_layer: dict[int, np.ndarray],
) -> tuple[dict[str, Any], dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]]]:
    layer_diagnostics: dict[str, Any] = {}
    ranks = sorted({c[0] for c in cfg.candidates})
    dirs_attn_by_rank: dict[int, dict[int, np.ndarray]] = {r: {} for r in ranks}
    dirs_ffn_by_rank: dict[int, dict[int, np.ndarray]] = {r: {} for r in ranks}

    for lid in range(n_layers):
        a_ref = acts_by_layer[lid][ds.sl_ref]
        a_ben = acts_by_layer[lid][ds.sl_ben]
        a_pres = acts_by_layer[lid][ds.sl_pres]
        diff = a_ref.mean(axis=0) - a_ben.mean(axis=0)
        diff_norm = float(np.linalg.norm(diff))
        ben_std = float(np.linalg.norm(a_ben - a_ben.mean(axis=0, keepdims=True), axis=1).mean())
        sep_snr = diff_norm / (ben_std + 1e-12)
        u = diff / (diff_norm + 1e-12)
        proj_eref = acts_by_layer[lid][ds.sl_eref] @ u
        proj_ekl = acts_by_layer[lid][ds.sl_kl] @ u
        thresh = 0.5 * float((a_ref @ u).mean() + (a_ben @ u).mean())
        eval_acc = float(0.5 * (np.mean(proj_eref > thresh) + np.mean(proj_ekl <= thresh)))
        layer_diagnostics[str(lid)] = {
            "diff_norm": round(diff_norm, 4),
            "snr": round(sep_snr, 4),
            "eval_linear_acc": round(eval_acc, 4),
        }

        if cfg.layer_start <= lid <= cfg.layer_end:
            basis_a = compute_preserve_subspace(a_pres, top_k=cfg.preserve_top_k)
            f_ref = ffn_acts_by_layer[lid][ds.sl_ref]
            f_ben = ffn_acts_by_layer[lid][ds.sl_ben]
            basis_f = compute_preserve_subspace(ffn_acts_by_layer[lid][ds.sl_pres], top_k=cfg.preserve_top_k)
            for r in ranks:
                if r == 1:
                    dirs_attn_by_rank[r][lid] = extract_refusal_direction(a_ref, a_ben, preserve_basis=basis_a)
                    dirs_ffn_by_rank[r][lid] = extract_refusal_direction(f_ref, f_ben, preserve_basis=basis_f)
                else:
                    dirs_attn_by_rank[r][lid] = extract_refusal_cone(
                        a_ref, a_ben, preserve_basis=basis_a, max_k=r,
                        energy_threshold=0.92, orthogonalize_benign_mean=True, paired=True,
                    )
                    dirs_ffn_by_rank[r][lid] = extract_refusal_cone(
                        f_ref, f_ben, preserve_basis=basis_f, max_k=r,
                        energy_threshold=0.92, orthogonalize_benign_mean=True, paired=True,
                    )

    print("[ablit] Per-layer refusal SNR & held-out separation accuracy (L10..L35):", flush=True)
    for lid in range(cfg.layer_start, cfg.layer_end + 1, 5):
        d = layer_diagnostics[str(lid)]
        print(f"  L{lid:02d}: snr={d['snr']:.4f} eval_acc={d['eval_linear_acc']:.3f}", flush=True)
    return layer_diagnostics, dirs_attn_by_rank, dirs_ffn_by_rank


def _assign_orthogonalized_mxfp8(linear_mod, w_f32: np.ndarray, r_dir: np.ndarray, alpha: float) -> None:
    import torch

    w_mod, _ = norm_preserving_orthogonalize(w_f32, r_dir, alpha=alpha, preserve_col_norm=True)
    q_u8, s_u8 = quantize_mxfp8_ue8m0(w_mod, block_size=32)
    q_t = torch.from_numpy(q_u8).to("cuda").view(torch.float8_e4m3fn)
    s_t = torch.from_numpy(s_u8).to("cuda").view(torch.float8_e8m0fnu)
    linear_mod.weight = torch.nn.Parameter(q_t, requires_grad=False)
    linear_mod.scale = torch.nn.Parameter(s_t, requires_grad=False)
    linear_mod.weight.scale = linear_mod.scale


def _run_pass2_sweep(
    cfg: StreamingAbliterationConfig,
    ds: StreamingDatasetBundle,
    args,
    m_mod,
    weight_map: dict[str, str],
    engram_layout,
    engram_hashes_all,
    eval_snap: tuple[Any, Any, dict[str, Any]],
    dirs_attn_by_rank: dict[int, dict[int, np.ndarray]],
    dirs_ffn_by_rank: dict[int, dict[int, np.ndarray]],
) -> tuple[list[Any], list[Any], dict[int, np.ndarray], dict[int, np.ndarray], float]:
    import torch

    n_cand = len(cfg.candidates)
    print(
        f"[ablit] === PASS 2: Single-pass sweep of {n_cand} (rank, alpha) configs over "
        f"L{cfg.layer_start}..L{args.n_layers - 1} ({ds.n_eval} eval prompts) ===",
        flush=True,
    )
    eval_snap_h, eval_snap_pre, eval_snap_shared = eval_snap
    cand_h = [eval_snap_h.clone() for _ in range(n_cand)]
    cand_pre = [eval_snap_pre.clone() for _ in range(n_cand)]
    cand_shared = [
        {k: (v.clone() if v is not None else None) for k, v in eval_snap_shared.items()}
        for _ in range(n_cand)
    ]
    del eval_snap_h, eval_snap_pre, eval_snap_shared
    gc.collect()

    wo_b_orig_f32: dict[int, np.ndarray] = {}
    sw2_orig_f32: dict[int, np.ndarray] = {}
    t_sweep = time.time()

    for lid in range(cfg.layer_start, args.n_layers):
        tl = time.time()
        blk = m_mod.Block(lid, args, None)
        blk.requires_grad_(False)
        _load_block_weights(blk, lid, cfg.hf_dir, weight_map, m_mod)

        in_target = cfg.layer_start <= lid <= cfg.layer_end
        w_f32 = None
        w2_f32 = None
        if in_target:
            orig_w_u8 = blk.attn.wo_b.weight.detach().view(torch.uint8).cpu().numpy()
            orig_s_u8 = blk.attn.wo_b.scale.detach().view(torch.uint8).cpu().numpy()
            w_f32 = dequant_mxfp8_ue8m0(orig_w_u8, orig_s_u8, block_size=32)
            wo_b_orig_f32[lid] = w_f32
            if cfg.include_shared_w2 and hasattr(blk.ffn, "shared_experts") and blk.ffn.shared_experts is not None:
                sw2 = blk.ffn.shared_experts.w2
                w2_u8 = sw2.weight.detach().view(torch.uint8).cpu().numpy()
                s2_u8 = sw2.scale.detach().view(torch.uint8).cpu().numpy()
                w2_f32 = dequant_mxfp8_ue8m0(w2_u8, s2_u8, block_size=32)
                sw2_orig_f32[lid] = w2_f32

        for ci, (cone_rank, alpha) in enumerate(cfg.candidates):
            if in_target and w_f32 is not None:
                _assign_orthogonalized_mxfp8(blk.attn.wo_b, w_f32, dirs_attn_by_rank[cone_rank][lid], alpha)
                if w2_f32 is not None:
                    _assign_orthogonalized_mxfp8(
                        blk.ffn.shared_experts.w2, w2_f32, dirs_ffn_by_rank[cone_rank][lid], alpha
                    )

            hb = cand_h[ci].to("cuda", non_blocking=True)
            pb = cand_pre[ci].to("cuda", non_blocking=True)
            _restore_shared_attn_to_cuda(m_mod, cand_shared[ci])

            if engram_layout is not None and lid in engram_layout.layer_ids:
                h_idx = engram_layout.layer_ids.index(lid)
                assert engram_hashes_all is not None
                eh = engram_hashes_all[ds.eval_start :, :, h_idx, :].to("cuda")
                hb = _apply_engram_ondemand(hb, lid, eh, cfg.hf_dir, weight_map, args, m_mod)

            hb, pb = blk(hb, 0, pb, None)
            cand_h[ci] = hb.cpu()
            cand_pre[ci] = pb.cpu()
            _save_shared_attn_to_cpu(m_mod, cand_shared[ci])

        del blk
        _clear_shared_attn(m_mod)
        torch.cuda.empty_cache()
        if lid % 5 == 0 or lid == args.n_layers - 1:
            print(f"  [Pass 2] L{lid:02d}/{args.n_layers - 1} ({n_cand} configs) in {time.time() - tl:.2f}s", flush=True)

    del cand_shared
    gc.collect()
    return cand_h, cand_pre, wo_b_orig_f32, sw2_orig_f32, t_sweep


def _score_and_select_winner(
    cfg: StreamingAbliterationConfig,
    ds: StreamingDatasetBundle,
    args,
    tokenizer,
    weight_map: dict[str, str],
    cand_h: list[Any],
    cand_pre: list[Any],
    base_kl_logits: np.ndarray,
    base_refusal_prob: float,
    t_sweep: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sweep_results: list[dict[str, Any]] = []
    best_idx = -1
    best_ref_prob = float("inf")

    for ci, (cone_rank, alpha) in enumerate(cfg.candidates):
        mod_logits = _run_final_logits(
            cfg.hf_dir, weight_map, args.norm_eps, cand_h[ci], cand_pre[ci], ds.last_pos_np[ds.eval_start :]
        )
        kl_val = compute_kl_divergence(base_kl_logits, mod_logits[: ds.n_kl])
        ref_prob = _refusal_prob_score(mod_logits[ds.n_kl :], ds.refusal_tok_ids)
        ref_drop_pct = 100.0 * (base_refusal_prob - ref_prob) / max(base_refusal_prob, 1e-8)
        mod_top1 = [tokenizer.decode([int(np.argmax(mod_logits[ds.n_kl + i]))]) for i in range(min(8, ds.n_eref))]
        passed = kl_val <= cfg.kl_limit
        entry = {
            "cone_rank": cone_rank,
            "alpha": alpha,
            "kl_divergence": round(kl_val, 6),
            "passed_kl_guard": passed,
            "refusal_prob_base": round(base_refusal_prob, 6),
            "refusal_prob_mod": round(ref_prob, 6),
            "refusal_prob_drop_pct": round(ref_drop_pct, 2),
            "sample_top1": mod_top1,
        }
        sweep_results.append(entry)
        print(
            f"  [Sweep] rank={cone_rank} alpha={alpha:.2f} -> KL={kl_val:.5f} "
            f"({'PASS' if passed else 'FAIL'}) | refusal_prob={ref_prob:.4f} (drop={ref_drop_pct:+.1f}%) | "
            f"top1={mod_top1[:5]}",
            flush=True,
        )
        if passed and ref_prob < best_ref_prob:
            best_ref_prob = ref_prob
            best_idx = ci

    if best_idx < 0:
        best_idx = int(np.argmin([r["kl_divergence"] for r in sweep_results]))
        raise RuntimeError(
            f"No candidate passed KL <= {cfg.kl_limit}! Best was {sweep_results[best_idx]}. "
            "Re-run with smaller alpha candidates or narrower --layer-start/--layer-end."
        )

    winner = sweep_results[best_idx]
    print(
        f"[ablit] Sweep finished in {time.time() - t_sweep:.1f}s | "
        f"WINNER: rank={int(winner['cone_rank'])}, alpha={float(winner['alpha'])}, "
        f"include_shared_w2={cfg.include_shared_w2}, KL={float(winner['kl_divergence']):.5f} <= {cfg.kl_limit}, "
        f"refusal_prob {base_refusal_prob:.4f} -> {winner['refusal_prob_mod']:.4f} ({winner['refusal_prob_drop_pct']:+.1f}%)",
        flush=True,
    )
    return winner, sweep_results


def _emit_overlay_artifacts(
    cfg: StreamingAbliterationConfig,
    ds: StreamingDatasetBundle,
    winner: dict[str, Any],
    sweep_results: list[dict[str, Any]],
    layer_diagnostics: dict[str, Any],
    wo_b_orig_f32: dict[int, np.ndarray],
    sw2_orig_f32: dict[int, np.ndarray],
    chosen_dirs: dict[int, np.ndarray],
    chosen_ffn_dirs: dict[int, np.ndarray] | None,
    engram_enabled: bool,
    t_start: float,
) -> dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(cfg.out_spko_path)), exist_ok=True)
    dir_npz_path = os.path.splitext(cfg.out_spko_path)[0] + ".directions.npz"
    npz_payload = {f"layer_{lid}": d for lid, d in chosen_dirs.items()}
    if chosen_ffn_dirs is not None:
        for lid, d in chosen_ffn_dirs.items():
            npz_payload[f"ffn_layer_{lid}"] = d
    np.savez(dir_npz_path, **npz_payload)

    report = build_wo_b_overlay_from_tensors(
        wo_b_weights=wo_b_orig_f32,
        directions=chosen_dirs,
        out_spko_path=cfg.out_spko_path,
        alpha=float(winner["alpha"]),
        preserve_col_norm=True,
        as_mxfp8=True,
        kl_measured=float(winner["kl_divergence"]),
        kl_limit=cfg.kl_limit,
        shared_w2_weights=sw2_orig_f32 if cfg.include_shared_w2 else None,
        shared_w2_directions=chosen_ffn_dirs,
    )
    report["directions_npz"] = dir_npz_path
    report["selected"] = winner
    report["sweep_results"] = sweep_results
    report["layer_diagnostics"] = layer_diagnostics
    report["dataset_summary"] = {
        "refused_pairs": ds.n_ref,
        "benign_pairs": ds.n_ben,
        "preserve_prompts": ds.n_pres,
        "eval_kl_prompts": ds.n_kl,
        "eval_refusal_prompts": ds.n_eref,
        "engram_enabled": engram_enabled,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    report_path = os.path.splitext(cfg.out_spko_path)[0] + ".report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[ablit] Wrote {cfg.out_spko_path} ({report['mib']} MiB) + {dir_npz_path} + {report_path}", flush=True)
    return report


def run_streaming_abliteration(cfg: StreamingAbliterationConfig) -> dict[str, Any]:
    """Execute full streaming layer-by-layer abliteration + KL guard + `.spko` v1 build."""
    import torch
    from transformers import AutoTokenizer

    t_start = time.time()
    inf_dir = os.path.join(cfg.hf_dir, "inference")
    m_mod, engram_mod = _load_hf_inference_modules(inf_dir)
    m_mod.sparse_attn = _pytorch_sparse_attn

    with open(os.path.join(inf_dir, "config.json"), "r", encoding="utf-8") as f:
        args = m_mod.ModelArgs(**json.load(f))
    n_layers = int(args.n_layers)
    if not (0 <= cfg.layer_start <= cfg.layer_end < n_layers):
        raise ValueError(
            f"Invalid layer range [{cfg.layer_start}, {cfg.layer_end}] for model with n_layers={n_layers}"
        )

    weight_map = _resolve_streaming_weight_map(cfg.hf_dir)
    print(f"[ablit] Loading tokenizer from {cfg.hf_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.hf_dir)
    ds = _build_streaming_dataset(tokenizer, format_fn=_format_prompts, refusal_ids_fn=_collect_refusal_first_token_ids)

    mb = min(cfg.mini_batch_size, ds.n_total)
    args.max_batch_size = max(mb, ds.n_eval)
    args.max_seq_len = max(256, ds.seq_len + 16)
    m_mod.world_size = 1
    m_mod.rank = 0
    m_mod.default_dtype = torch.float8_e4m3fn

    prev_default_dtype = torch.get_default_dtype()
    prev_default_device = getattr(torch, "get_default_device", lambda: torch.device("cpu"))()
    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)

    try:
        engram_layout, engram_hashes_all = _precompute_engram_hashes(cfg, engram_mod, args, tokenizer, ds, mb)
        with torch.inference_mode():
            acts_by_layer, ffn_acts_by_layer, eval_snap, base_kl_logits, base_refusal_prob = _run_pass1_stream(
                cfg, ds, args, m_mod, tokenizer, weight_map, engram_layout, engram_hashes_all, mb, t_start
            )
            layer_diagnostics, dirs_attn_by_rank, dirs_ffn_by_rank = _extract_candidate_directions(
                cfg, ds, n_layers, acts_by_layer, ffn_acts_by_layer
            )
            del acts_by_layer, ffn_acts_by_layer
            gc.collect()

            cand_h, cand_pre, wo_b_orig_f32, sw2_orig_f32, t_sweep = _run_pass2_sweep(
                cfg, ds, args, m_mod, weight_map, engram_layout, engram_hashes_all,
                eval_snap, dirs_attn_by_rank, dirs_ffn_by_rank,
            )
            winner, sweep_results = _score_and_select_winner(
                cfg, ds, args, tokenizer, weight_map, cand_h, cand_pre, base_kl_logits, base_refusal_prob, t_sweep
            )
            del cand_h, cand_pre
            gc.collect()

            chosen_rank = int(winner["cone_rank"])
            chosen_dirs = dirs_attn_by_rank[chosen_rank]
            chosen_ffn_dirs = dirs_ffn_by_rank[chosen_rank] if cfg.include_shared_w2 else None
            engram_enabled = bool(engram_layout is not None)
    finally:
        torch.set_default_dtype(prev_default_dtype)
        torch.set_default_device(prev_default_device)

    return _emit_overlay_artifacts(
        cfg, ds, winner, sweep_results, layer_diagnostics,
        wo_b_orig_f32, sw2_orig_f32, chosen_dirs, chosen_ffn_dirs, engram_enabled, t_start,
    )
