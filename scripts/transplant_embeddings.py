"""Warm-start Noxl embeddings from a donor LM (e.g. Qwen2.5-0.5B).

Every Noxl vocab piece is decoded back to raw text (ByteLevel inverse) and
re-encoded with the donor tokenizer; the donor embedding rows for the matched
pieces are averaged with byte-length weights. The donor hidden dim is reduced
to Noxl d_model with PCA fitted on the referenced donor rows (no whitening, so
relative geometry survives). The result is saved as an .npz init tensor that
train_corpus.py consumes via --init-embedding.

The donor only provides token geometry: mixers and FFN blocks of Noxl are
architecturally incompatible with any open transformer, so they stay random.
"""

import argparse
import json
from collections import Counter

import numpy as np


def bytes_to_unicode():
    """GPT-2 byte<->unicode map used by tokenizers ByteLevel."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_UNI = bytes_to_unicode()
UNI_BYTE = {v: k for k, v in BYTE_UNI.items()}


def piece_to_bytes(piece: str) -> bytes:
    return bytes(UNI_BYTE[ch] for ch in piece)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--our-tokenizer", default="assets/tokenizer_ru_en_16k.json")
    parser.add_argument("--donor-safetensors", default="downloads/qwen25-05b.safetensors")
    parser.add_argument("--donor-tokenizer", default="downloads/qwen-tokenizer.json")
    parser.add_argument("--donor-eos-id", type=int, default=151643)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--out", default="assets/emb_init.npz")
    parser.add_argument(
        "--probes", default="кот,собака,dog,код,hello,мама,город,компьютер"
    )
    args = parser.parse_args()

    from tokenizers import Tokenizer

    ours = Tokenizer.from_file(args.our_tokenizer)
    donor = Tokenizer.from_file(args.donor_tokenizer)
    our_vocab = ours.get_vocab()
    vocab_size = ours.get_vocab_size()
    print(f"our vocab {vocab_size} | target d_model {args.d_model}")

    import torch
    from safetensors import safe_open

    with safe_open(args.donor_safetensors, framework="pt") as f:
        emb_key = next(k for k in f.keys() if "embed" in k)
        donor_emb = f.get_tensor(emb_key).to(torch.float32).numpy()  # [151936, 896]
    print(f"donor tensor {emb_key} {donor_emb.shape} fp32")
    donor_dim = donor_emb.shape[1]

    # map each of our pieces to donor piece ids + byte-length weights
    piece_ids = np.zeros((vocab_size, 8), dtype=np.int64)
    piece_w = np.zeros((vocab_size, 8), dtype=np.float32)
    piece_n = np.zeros(vocab_size, dtype=np.int8)
    eot_id = ours.token_to_id("<|endoftext|>")
    stats = Counter()
    for piece, tid in our_vocab.items():
        if piece == "<|endoftext|>" or not piece:
            stats["special"] += 1
            continue
        try:
            raw = piece_to_bytes(piece).decode("utf-8", errors="ignore")
        except Exception:
            stats["undecodable"] += 1
            continue
        enc = donor.encode(raw, add_special_tokens=False)
        ids, toks = enc.ids, enc.tokens
        if not ids:
            stats["empty"] += 1
            continue
        if len(ids) > 8:
            ids, toks = ids[:8], toks[:8]
            stats["clamped"] += 1
        lens = np.array([len(piece_to_bytes(t)) for t in toks], dtype=np.float32)
        lens[lens == 0] = 1.0
        piece_ids[tid, : len(ids)] = ids
        piece_w[tid, : len(ids)] = lens
        piece_n[tid] = len(ids)
        stats["single" if len(ids) == 1 else "multi"] += 1
    print("match stats:", dict(stats))

    referenced = np.unique(np.append(piece_ids[piece_n > 0], args.donor_eos_id))
    print(f"referenced donor rows: {len(referenced)}")
    rows = donor_emb[referenced].astype(np.float32)
    del donor_emb

    # PCA on the referenced rows only: faster and fitted to the subspace we use
    mu = rows.mean(axis=0, dtype=np.float64)
    centered = rows - mu
    cov = (centered.T @ centered).astype(np.float64) / max(1, len(rows) - 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1][: args.d_model]
    W = evecs[:, order].astype(np.float32)  # [896, 384]
    print(
        f"PCA {donor_dim}->{args.d_model}: top-{args.d_model} components "
        f"keep {evals[order].sum() / max(evals.sum(), 1e-12) * 100:.1f}% variance"
    )
    proj = (centered @ W).astype(np.float32)  # [n_ref, 384]
    row_of = {int(d): i for i, d in enumerate(referenced)}

    E = np.zeros((vocab_size, args.d_model), dtype=np.float32)
    for tid in range(vocab_size):
        n = piece_n[tid]
        if n == 0:
            continue
        idx = [row_of[int(d)] for d in piece_ids[tid, :n]]
        w = piece_w[tid, :n]
        E[tid] = (proj[idx] * w[:, None]).sum(axis=0) / w.sum()
    matched = int((piece_n > 0).sum())
    fallback_rows = proj.mean(axis=0)
    rng = np.random.default_rng(7)
    for tid in range(vocab_size):
        if piece_n[tid] == 0:
            if tid == eot_id:
                E[tid] = proj[row_of[args.donor_eos_id]]
            else:
                E[tid] = fallback_rows + 0.02 * rng.standard_normal(args.d_model)
    print(f"filled {matched}/{vocab_size} rows from donor geometry")

    norm = np.linalg.norm(E, axis=1, keepdims=True)
    En = E / np.maximum(norm, 1e-8)
    print("\nnearest neighbours inside the transplanted space:")
    for probe in args.probes.split(","):
        ids = ours.encode(probe, add_special_tokens=False).ids
        if not ids:
            continue
        v = En[ids[0]]
        sims = En @ v
        top = np.argsort(-sims)[1:5]
        names = [piece_to_bytes(ours.id_to_token(int(i))).decode("utf-8", "ignore") for i in top]
        print(f"  {probe!r}: {names}")

    np.savez_compressed(
        args.out,
        embed=E.astype(np.float16),
        d_model=np.int64(args.d_model),
        vocab_size=np.int64(vocab_size),
        meta=json.dumps(
            {
                "donor": "Qwen/Qwen2.5-0.5B",
                "matched": matched,
                "special": stats["special"],
                "pca_variance_kept": float(evals[order].sum() / max(evals.sum(), 1e-12)),
            }
        ),
    )
    import os

    print(f"\nsaved {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
