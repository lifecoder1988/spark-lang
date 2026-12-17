#!/usr/bin/env python3
"""Export official DeepSeek-V4.1-Flash-1214 Engram hash metadata (SPKM0001).

Reproduces `inference/engram.py` (`build_compressed_token_map` + `compute_hash_multipliers`)
and writes `engram_meta.bin` so `spark-infer` auto-loads the exact compressed token map
(99,092 buckets) and PCG64(10007 * layer_id) multipliers instead of the unit-test default.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, normalizers


def build_compressed_token_map(tok: Tokenizer, vocab_size: int) -> tuple[list[int], int]:
    sentinel = "\ue000"
    norm = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    tvs = tok.get_vocab_size(with_added_tokens=True)
    n = min(vocab_size, tvs)
    texts: list[str] = []
    for i in range(0, n, 8192):
        texts.extend(tok.decode_batch([[j] for j in range(i, min(n, i + 8192))], skip_special_tokens=False))

    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for tid in range(vocab_size):
        if tid < n:
            text = texts[tid]
            if "\ufffd" in text:
                key = tok.id_to_token(tid)
            else:
                normalized = norm.normalize_str(text)
                key = normalized if normalized else text
        else:
            key = f"__unused_{tid}"
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    return lookup, len(key_to_new)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export official SPKM0001 Engram hash metadata.")
    ap.add_argument("--config", type=Path, required=True, help="Path to model config.json")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
    ap.add_argument("--out", type=Path, required=True, help="Output path (engram_meta.bin)")
    args = ap.parse_args()

    raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = raw_cfg.get("text_config", raw_cfg)
    tok = Tokenizer.from_file(str(args.tokenizer))

    vs = int(cfg["vocab_size"])
    comp_vs = int(cfg["engram_compressed_vocab_size"])
    layer_ids = [int(x) for x in cfg["engram_layer_ids"]]
    max_ngram = int(cfg["engram_max_ngram_size"])

    lookup, computed = build_compressed_token_map(tok, vs)
    if computed != comp_vs:
        raise RuntimeError(f"Compressed vocab mismatch: computed={computed} vs config={comp_vs}")

    max_long = int(np.iinfo(np.int64).max)
    bound = max(1, (max_long // comp_vs) // 2)
    mults: list[int] = []
    for lid in layer_ids:
        rng = np.random.default_rng(10007 * lid)
        vals = rng.integers(low=0, high=bound, size=(max_ngram,), dtype=np.int64) * 2 + 1
        mults.extend(vals.tolist())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        f.write(struct.pack("<8s4I", b"SPKM0001", vs, len(layer_ids), max_ngram, comp_vs))
        f.write(struct.pack(f"<{vs}i", *lookup))
        f.write(struct.pack(f"<{len(mults)}q", *mults))
    print(f"Wrote {args.out} ({args.out.stat().st_size} bytes, compressed_vocab={computed}, layers={layer_ids})")


if __name__ == "__main__":
    main()
