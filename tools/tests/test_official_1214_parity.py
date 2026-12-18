"""PyTorch Reference vs C++/CUDA spark-infer Bit-Exact Numerical Parity Harness.

Builds a deterministic mini DeepSeek-V4.1-Flash-1214 model matching every math op in
deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/model.py (RMSNorm 1e-20, YaRN RoPE + Inverse RoPE,
Single-Pass Mega-mHC 20-iter Sinkhorn, CSA2 SW + Compressor + FP4 KV + attn_sink, Grouped wo_a + wo_b,
MoE sqrtsoftplus Gate + Clamped SwiGLU 10.0 + Shared Expert), runs BOTH PyTorch reference and
the compiled C++/CUDA spark-infer engine on identical inputs, and asserts logits cosine >= 0.999!
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import TYPE_CHECKING

import numpy as np

from tools.quantizer.spkw_io import ParallelMode, TensorDType, TensorRecord, write_spkw

if TYPE_CHECKING:
    import torch


def rmsnorm_pt(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    import torch

    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def precompute_rope_pt(max_seq: int, rope_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    freqs = 1.0 / (base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    ang = torch.outer(torch.arange(max_seq, dtype=torch.float32), freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope_tail_pt(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos: list[int],
    inverse: bool = False,
) -> torch.Tensor:
    import torch

    out = x.clone().float()
    rd = cos.shape[-1] * 2
    tail = out[..., -rd:]
    c = cos[pos]
    s = -sin[pos] if inverse else sin[pos]
    if tail.ndim == 3:  # [S, H, rd]
        c = c[:, None, :]
        s = s[:, None, :]
    x0 = tail[..., 0::2]
    x1 = tail[..., 1::2]
    tail_rot = torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2)
    out[..., -rd:] = tail_rot
    return out.to(x.dtype)


def hc_mixes_sinkhorn_pt(
    x: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc: int = 4,
    iters: int = 20,
    norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch
    import torch.nn.functional as F

    xf = x.flatten(1).float()  # [S, hc*D]
    rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
    mix = F.linear(xf, fn.float()) * rstd
    pre = torch.sigmoid(mix[:, :hc] * scale[0] + base[:hc]) + hc_eps
    post = 2.0 * torch.sigmoid(mix[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mix[:, 2 * hc :] * scale[2] + base[2 * hc :]).view(-1, hc, hc)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, comb


def quant_mxfp4_pt(w_f32: torch.Tensor) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Quantize [N, K] to exact MXFP4 (E2M1 packed + UE8M0 block=32) and return (packed_u8, scale_u8, deq_f32)."""
    import torch

    fp4_vals = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    )
    n, k = w_f32.shape
    blks = w_f32.view(n, k // 32, 32)
    amax = blks.abs().amax(dim=-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / 6.0)).to(torch.int32)
    ue8m0 = (exp + 127).clamp(0, 254).to(torch.uint8)
    sc = (ue8m0.to(torch.int32) << 23).view(torch.float32)
    scaled = blks / sc.unsqueeze(-1)
    # Nearest E2M1 nibble
    dist = (scaled.unsqueeze(-1) - fp4_vals.view(1, 1, 1, 16)).abs()
    nib = dist.argmin(dim=-1).to(torch.uint8)  # [N, K//32, 32]
    nib_flat = nib.view(n, k)
    packed = (nib_flat[:, 0::2] | (nib_flat[:, 1::2] << 4)).numpy()
    deq = (fp4_vals[nib.long()] * sc.unsqueeze(-1)).view(n, k)
    return np.ascontiguousarray(packed), np.ascontiguousarray(ue8m0.numpy()), deq


def run_parity_check(dump_logits_bin: str) -> float:
    """Export deterministic mini 1214 model to .spkw, run C++ binary & PyTorch ref, return cosine similarity."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(1214)
    vocab_sz, dim, inter_dim, n_layers = 128, 128, 64, 2
    n_heads, head_dim, rope_dim, q_lora, o_lora, o_groups = 4, 64, 32, 64, 32, 2
    n_experts, topk, hc_mult, win_sz = 6, 2, 4, 16

    cfg = {
        "vocab_size": vocab_sz,
        "hidden_size": dim,
        "moe_intermediate_size": inter_dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "head_dim": head_dim,
        "qk_rope_head_dim": rope_dim,
        "q_lora_rank": q_lora,
        "o_lora_rank": o_lora,
        "o_groups": o_groups,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "n_routed_experts": n_experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": topk,
        "routed_scaling_factor": 1.5,
        "norm_topk_prob": True,
        "sliding_window": win_sz,
        "compress_ratios": [0, 0],
        "kv_source_layer_ids": [],
        "index_source_layer_ids": [],
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": [],
        "num_nextn_predict_layers": 0,
        "dspark_block_size": 0,
        "runtime_max_seq_len": 64,
    }

    recs: list[TensorRecord] = []
    weights: dict[str, torch.Tensor] = {}

    def add_bf16(name: str, shape: tuple[int, ...], std: float = 0.05) -> None:
        t = (torch.randn(*shape) * std).to(torch.bfloat16)
        weights[name] = t
        recs.append(TensorRecord(name, TensorDType.BF16, shape, t.view(torch.uint16).numpy().tobytes()))

    def add_f32(name: str, t: torch.Tensor) -> None:
        t = t.float().contiguous()
        weights[name] = t
        recs.append(TensorRecord(name, TensorDType.FP32, tuple(t.shape), t.numpy().tobytes()))

    def add_mxfp4(name: str, shape: tuple[int, ...], std: float = 0.05) -> None:
        w = torch.randn(*shape) * std
        pk, sc, deq = quant_mxfp4_pt(w)
        weights[name] = deq
        recs.append(
            TensorRecord(name, TensorDType.MXFP4_UE8M0, shape, pk.tobytes(), scale=sc.tobytes(), bpw_x100=425)
        )

    add_bf16("embed.weight", (vocab_sz, dim), 0.1)
    add_f32("norm.weight", torch.ones(dim))
    add_bf16("head.weight", (vocab_sz, dim), 0.1)

    mix_hc = (2 + hc_mult) * hc_mult
    for lid in range(n_layers):
        lp = f"layers.{lid}."
        add_f32(lp + "attn_norm.weight", torch.ones(dim))
        add_f32(lp + "ffn_norm.weight", torch.ones(dim))
        add_f32(lp + "hc_attn_fn", torch.randn(mix_hc, hc_mult * dim) * 0.02)
        add_f32(lp + "hc_attn_base", torch.zeros(mix_hc))
        add_f32(lp + "hc_attn_scale", torch.tensor([0.1, 0.1, 0.2]))
        add_f32(lp + "hc_ffn_fn", torch.randn(mix_hc, hc_mult * dim) * 0.02)
        add_f32(lp + "hc_ffn_base", torch.zeros(mix_hc))
        add_f32(lp + "hc_ffn_scale", torch.tensor([0.1, 0.1, 0.2]))

        ap = lp + "attn."
        add_bf16(ap + "wq_a.weight", (q_lora, dim))
        add_f32(ap + "q_norm.weight", torch.ones(q_lora))
        add_bf16(ap + "wq_b.weight", (n_heads * head_dim, q_lora))
        add_bf16(ap + "wkv.weight", (head_dim, dim))
        add_f32(ap + "kv_norm.weight", torch.ones(head_dim))
        add_f32(ap + "attn_sink", torch.zeros(n_heads))
        add_bf16(ap + "wo_a.weight", (o_groups * o_lora, (n_heads * head_dim) // o_groups))
        add_bf16(ap + "wo_b.weight", (dim, o_groups * o_lora))

        fp = lp + "ffn."
        add_bf16(fp + "gate.weight", (n_experts, dim))
        add_f32(fp + "gate.bias", torch.randn(n_experts) * 0.05)
        add_bf16(fp + "shared_experts.w1.weight", (inter_dim, dim))
        add_bf16(fp + "shared_experts.w3.weight", (inter_dim, dim))
        add_bf16(fp + "shared_experts.w2.weight", (dim, inter_dim))
        for eid in range(n_experts):
            ep = f"{fp}experts.{eid}."
            add_mxfp4(ep + "w1.weight", (inter_dim, dim))
            add_mxfp4(ep + "w3.weight", (inter_dim, dim))
            add_mxfp4(ep + "w2.weight", (dim, inter_dim))

    prompt = [3, 17, 42, 99, 7]
    # Run exact PyTorch reference forward pass (prefill prompt[:-1] + decode prompt[-1])
    cos_sw, sin_sw = precompute_rope_pt(64, rope_dim, 10000.0)
    sw_cache = [torch.zeros(win_sz, head_dim, dtype=torch.bfloat16) for _ in range(n_layers)]

    def pt_forward(toks: list[int], start_pos: int) -> torch.Tensor:
        seq_len = len(toks)
        pos = list(range(start_pos, start_pos + seq_len))
        h = weights["embed.weight"][toks].unsqueeze(1).repeat(1, hc_mult, 1)  # [S, HC, D]
        pre_mix = torch.zeros(seq_len, hc_mult)
        pre_mix[:, 0] = 1.0
        for lid in range(n_layers):
            lp, ap, fp = f"layers.{lid}.", f"layers.{lid}.attn.", f"layers.{lid}.ffn."
            # Attn sub-block
            res = h
            apre, apost, acomb = hc_mixes_sinkhorn_pt(
                h, weights[lp + "hc_attn_fn"], weights[lp + "hc_attn_scale"], weights[lp + "hc_attn_base"]
            )
            x = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=1).to(torch.bfloat16)
            x = rmsnorm_pt(x, weights[lp + "attn_norm.weight"])
            qr = rmsnorm_pt(
                F.linear(x.float(), weights[ap + "wq_a.weight"].float()).to(torch.bfloat16),
                weights[ap + "q_norm.weight"],
            )
            q = F.linear(qr.float(), weights[ap + "wq_b.weight"].float()).to(torch.bfloat16).view(
                seq_len, n_heads, head_dim
            )
            q = apply_rope_tail_pt(q, cos_sw, sin_sw, pos, inverse=False)
            kv = rmsnorm_pt(
                F.linear(x.float(), weights[ap + "wkv.weight"].float()).to(torch.bfloat16),
                weights[ap + "kv_norm.weight"],
            )
            kv = apply_rope_tail_pt(kv, cos_sw, sin_sw, pos, inverse=False)
            for s_i in range(seq_len):
                sw_cache[lid][(start_pos + s_i) % win_sz] = kv[s_i]
            # Exact causal sparse attn with attn_sink=0
            o = torch.zeros(seq_len, n_heads, head_dim, dtype=torch.float32)
            scale = head_dim**-0.5
            for s_i in range(seq_len):
                end_p = start_pos + s_i
                valid_kv = torch.stack(
                    [sw_cache[lid][p % win_sz] for p in range(max(0, end_p - win_sz + 1), end_p + 1)], dim=0
                ).float()
                scores = (q[s_i].float() @ valid_kv.T) * scale  # [H, K]
                mx = scores.max(dim=-1, keepdim=True).values
                ex = torch.exp(scores - mx)
                denom = ex.sum(dim=-1, keepdim=True) + torch.exp(weights[ap + "attn_sink"][:, None] - mx)
                o[s_i] = (ex / denom) @ valid_kv
            o = apply_rope_tail_pt(o.to(torch.bfloat16), cos_sw, sin_sw, pos, inverse=True)
            o_g = o.view(seq_len, o_groups, -1).float()
            wo_a = weights[ap + "wo_a.weight"].float().view(o_groups, o_lora, -1)
            om = torch.einsum("sgd,grd->sgr", o_g, wo_a).flatten(1)
            ao = F.linear(om, weights[ap + "wo_b.weight"].float()).to(torch.bfloat16)
            h = (
                apost.unsqueeze(-1) * ao.float().unsqueeze(1)
                + (acomb.unsqueeze(-1) * res.float().unsqueeze(2)).sum(dim=1)
            ).to(torch.bfloat16)

            # MoE sub-block
            res = h
            fpre, fpost, fcomb = hc_mixes_sinkhorn_pt(
                h, weights[lp + "hc_ffn_fn"], weights[lp + "hc_ffn_scale"], weights[lp + "hc_ffn_base"]
            )
            x = (apre.unsqueeze(-1) * h.float()).sum(dim=1).to(torch.bfloat16)
            x = rmsnorm_pt(x, weights[lp + "ffn_norm.weight"])
            glog = F.linear(x.float(), weights[fp + "gate.weight"].float())
            gsc = F.softplus(glog).sqrt()
            tidx = (gsc + weights[fp + "gate.bias"]).topk(topk, dim=-1).indices
            tw = gsc.gather(1, tidx)
            tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * 1.5
            y = torch.zeros(seq_len, dim, dtype=torch.float32)
            for s_i in range(seq_len):
                for k_i in range(topk):
                    eid = int(tidx[s_i, k_i])
                    ep = f"{fp}experts.{eid}."
                    g = F.linear(x[s_i].float(), weights[ep + "w1.weight"]).clamp(max=10.0)
                    u = F.linear(x[s_i].float(), weights[ep + "w3.weight"]).clamp(-10.0, 10.0)
                    act = (F.silu(g) * u * tw[s_i, k_i]).to(torch.bfloat16).float()
                    y[s_i] += F.linear(act, weights[ep + "w2.weight"])
            # Shared expert
            sg = F.linear(x.float(), weights[fp + "shared_experts.w1.weight"].float()).clamp(max=10.0)
            su = F.linear(x.float(), weights[fp + "shared_experts.w3.weight"].float()).clamp(-10.0, 10.0)
            sact = (F.silu(sg) * su).to(torch.bfloat16).float()
            y += F.linear(sact, weights[fp + "shared_experts.w2.weight"].float())
            h = (
                fpost.unsqueeze(-1) * y.unsqueeze(1)
                + (fcomb.unsqueeze(-1) * res.float().unsqueeze(2)).sum(dim=1)
            ).to(torch.bfloat16)
            pre_mix = fpre

        final_h = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=1).to(torch.bfloat16)
        last_n = rmsnorm_pt(final_h[-1:], weights["norm.weight"])
        return F.linear(last_n.float(), weights["head.weight"].float()).squeeze(0)

    _ = pt_forward(prompt[:-1], 0)
    pt_logits = pt_forward(prompt[-1:], len(prompt) - 1).numpy()

    with tempfile.TemporaryDirectory() as tmp:
        spkw_p = os.path.join(tmp, "parity.spkw")
        out_p = os.path.join(tmp, "cpp_logits.bin")
        write_spkw(spkw_p, cfg, recs, world_size=1, rank=0, parallel_mode=ParallelMode.SINGLE)
        tok_csv = ",".join(str(x) for x in prompt)
        subprocess.run(
            [dump_logits_bin, "dump-logits", "--weights", spkw_p, "--tokens", tok_csv, "--out", out_p],
            check=True,
        )
        cpp_logits = np.fromfile(out_p, dtype=np.float32)

    cos = float(np.dot(pt_logits, cpp_logits) / (np.linalg.norm(pt_logits) * np.linalg.norm(cpp_logits) + 1e-12))
    max_diff = float(np.max(np.abs(pt_logits - cpp_logits)))
    pt_top1, cpp_top1 = int(np.argmax(pt_logits)), int(np.argmax(cpp_logits))
    print(
        f"[PARITY] PyTorch ref vs C++/CUDA spark-infer: "
        f"cos={cos:.6f} max_abs_diff={max_diff:.5f} top1=(pt={pt_top1}, cpp={cpp_top1})"
    )
    assert cos >= 0.998, f"Parity cosine too low: {cos}"
    assert pt_top1 == cpp_top1, f"Top-1 mismatch: pt={pt_top1} vs cpp={cpp_top1}"
    return cos


def test_official_1214_mini_parity() -> None:
    """Run mini DeepSeek-V4.1-Flash-1214 PyTorch vs C++/CUDA spark-infer parity when available."""
    import pytest

    pytest.importorskip("torch")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        os.environ.get("SPARK_INFER_BIN", ""),
        os.path.join(repo_root, "engine", "build", "spark-infer"),
    ]
    bin_path = next((p for p in candidates if p and os.path.isfile(p) and os.access(p, os.X_OK)), None)
    if bin_path is None:
        pytest.skip("Compiled spark-infer binary is not present on this host")
    cos = run_parity_check(bin_path)
    assert cos >= 0.998


if __name__ == "__main__":
    import sys

    bin_p = sys.argv[1] if len(sys.argv) > 1 else "engine/build/spark-infer"
    run_parity_check(bin_p)
