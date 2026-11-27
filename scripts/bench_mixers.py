import argparse
import csv
import json
import math
import os
import time
import urllib.request

import torch

from noxl.config import MIXER_TYPES, NoxlConfig
from noxl.model import NoxlModel

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CACHE_PATH = os.path.join(".checkpoints", "tinyshakespeare.txt")


def load_ids() -> torch.Tensor:
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        urllib.request.urlretrieve(DATA_URL, CACHE_PATH)
    with open(CACHE_PATH, encoding="utf-8") as handle:
        text = handle.read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    return torch.tensor([stoi[ch] for ch in text], dtype=torch.long)


def build_config(vocab_size: int, mixer: str) -> NoxlConfig:
    return NoxlConfig(
        vocab_size=vocab_size,
        d_model=128,
        n_layers=4,
        layer_types=[mixer] * 4,
        n_heads=4,
        head_dim=32,
        ffn_mult=2.0,
        moe_layers=[],
        chunk_size=64,
    )


def random_batch(ids: torch.Tensor, batch_size: int, seq_len: int, generator: torch.Generator):
    starts = torch.randint(0, ids.numel() - seq_len - 1, (batch_size,), generator=generator)
    idx = starts[:, None] + torch.arange(seq_len + 1)
    chunk = ids[idx]
    return chunk[:, :-1], chunk[:, 1:]


def train_mixer(ids: torch.Tensor, vocab_size: int, mixer: str, steps: int, seq_len: int) -> dict:
    torch.manual_seed(7)
    model = NoxlModel(build_config(vocab_size, mixer))
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    warmup = 20

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    generator = torch.Generator().manual_seed(1234)
    losses = []
    started = time.time()
    for step in range(steps):
        x, y = random_batch(ids, 8, seq_len, generator)
        loss, _ = model.lm_loss(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
    elapsed = time.time() - started
    tail = losses[-50:]
    result = {
        "mixer": mixer,
        "params": n_params,
        "final_loss": losses[-1],
        "mean_loss_last50": sum(tail) / len(tail),
        "wall_s": elapsed,
        "tokens_per_s": 8 * seq_len * steps / elapsed,
        "losses": losses,
    }
    print(
        f"{mixer:>9s}: final {result['final_loss']:.4f} mean50 {result['mean_loss_last50']:.4f} "
        f"params {n_params} tokens/s {result['tokens_per_s']:.0f} ({elapsed:.0f}s)",
        flush=True,
    )
    return result


def plot(results: list, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in results if r["mean_loss_last50"] == r["mean_loss_last50"]]
    ok = [r for r in ok if r["mean_loss_last50"] < 10.0]
    by_loss = sorted(ok, key=lambda r: r["mean_loss_last50"])
    by_speed = sorted(ok, key=lambda r: r["tokens_per_s"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150, constrained_layout=True)
    names1 = [r["mixer"] for r in by_loss]
    vals1 = [r["mean_loss_last50"] for r in by_loss]
    ax1.barh(names1, vals1, color="#d43a2f", alpha=0.85)
    ax1.set_xlabel("mean loss, last 50 steps (lower is better)")
    ax1.set_title("quality: 4-layer single-mixer models")
    ax1.invert_yaxis()
    for i, v in enumerate(vals1):
        ax1.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=7)
    names2 = [r["mixer"] for r in by_speed]
    vals2 = [r["tokens_per_s"] / 1e3 for r in by_speed]
    ax2.barh(names2, vals2, color="#2f6fd4", alpha=0.85)
    ax2.set_xlabel("training tokens/s (thousands, higher is better)")
    ax2.set_title("throughput: same budget, 2-core CPU")
    ax2.invert_yaxis()
    for i, v in enumerate(vals2):
        ax2.text(v + 0.2, i, f"{v:.1f}k", va="center", fontsize=7)
    fig.suptitle("Noxl mixer benchmark: tiny shakespeare, d128 x 4 layers, 150 steps", y=1.02)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--mixers", type=str, nargs="*", default=list(MIXER_TYPES))
    parser.add_argument("--out-dir", type=str, default="benchmarks")
    parser.add_argument("--asset-dir", type=str, default="assets")
    args = parser.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    ids = load_ids()
    vocab_size = int(ids.max().item()) + 1
    results = []
    for mixer in args.mixers:
        try:
            results.append(train_mixer(ids, vocab_size, mixer, args.steps, args.seq_len))
        except Exception as exc:  # noqa: BLE001 - record and continue the benchmark
            print(f"{mixer:>9s}: FAILED {type(exc).__name__}: {exc}", flush=True)
            results.append({"mixer": mixer, "params": None, "final_loss": None,
                            "mean_loss_last50": float("nan"), "wall_s": None,
                            "tokens_per_s": float("nan"), "losses": [], "error": str(exc)})

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.asset_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "mixer_bench.json"), "w", encoding="utf-8") as handle:
        payload = {"steps": args.steps, "seq_len": args.seq_len, "results": results}
        json.dump(payload, handle, indent=2)
    csv_path = os.path.join(args.out_dir, "mixer_bench.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        fields = ["mixer", "params", "final_loss", "mean_loss_last50", "wall_s", "tokens_per_s"]
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
        )
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k) for k in writer.fieldnames})
    plot(results, os.path.join(args.asset_dir, "mixer_bench.png"))
    print("leaderboard (by mean loss):")
    for r in sorted(results, key=lambda x: x["mean_loss_last50"]):
        print(f"{r['mixer']:>9s}: {r['mean_loss_last50']:.4f} loss | {r['tokens_per_s']:.0f} tok/s")


if __name__ == "__main__":
    main()
