import argparse
import csv
import json
import math
import os
import time
import urllib.request

import torch

from noxl.config import NoxlConfig
from noxl.model import NoxlModel

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CACHE_PATH = os.path.join(".checkpoints", "tinyshakespeare.txt")
VARIANTS = ("decoupled", "shared", "erase", "write", "none")


def load_ids() -> torch.Tensor:
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        urllib.request.urlretrieve(DATA_URL, CACHE_PATH)
    with open(CACHE_PATH, encoding="utf-8") as handle:
        text = handle.read()
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    return torch.tensor([stoi[ch] for ch in text], dtype=torch.long)


def build_config(
    vocab_size: int, gate_mode: str, d_model: int, n_layers: int, head_dim: int
) -> NoxlConfig:
    return NoxlConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        layer_types=["gd2"] * n_layers,
        n_heads=4,
        head_dim=head_dim,
        ffn_mult=2.0,
        moe_layers=[],
        gd2_gate_mode=gate_mode,
        chunk_size=64,
    )


def random_batch(ids: torch.Tensor, batch_size: int, seq_len: int, generator: torch.Generator):
    starts = torch.randint(0, ids.numel() - seq_len - 1, (batch_size,), generator=generator)
    idx = starts[:, None] + torch.arange(seq_len + 1)
    chunk = ids[idx]
    return chunk[:, :-1], chunk[:, 1:]


def train_variant(
    ids: torch.Tensor,
    vocab_size: int,
    gate_mode: str,
    seed: int,
    steps: int,
    seq_len: int = 96,
    d_model: int = 128,
    n_layers: int = 4,
    head_dim: int = 32,
    tag: str = "",
) -> dict:
    torch.manual_seed(seed)
    model = NoxlModel(build_config(vocab_size, gate_mode, d_model, n_layers, head_dim))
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
        "gate_mode": gate_mode,
        "seed": seed,
        "d_model": d_model,
        "n_layers": n_layers,
        "seq_len": seq_len,
        "steps": steps,
        "tag": tag,
        "params": n_params,
        "final_loss": losses[-1],
        "mean_loss_last50": sum(tail) / len(tail),
        "elapsed_s": elapsed,
        "losses": losses,
    }
    print(
        f"{gate_mode:>9s} seed {seed}: final {result['final_loss']:.4f} "
        f"mean50 {result['mean_loss_last50']:.4f} params {n_params} ({elapsed:.0f}s)",
        flush=True,
    )
    return result


def plot(results: list, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "decoupled": "#d43a2f",
        "shared": "#2f6fd4",
        "erase": "#2fa14c",
        "write": "#b8860b",
        "none": "#777777",
    }
    window = 20
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150, constrained_layout=True)
    for gate_mode in VARIANTS:
        runs = [r for r in results if r["gate_mode"] == gate_mode]
        smoothed = []
        for i in range(min(len(r["losses"]) for r in runs)):
            window_losses = []
            for r in runs:
                chunk = r["losses"][max(0, i - window + 1) : i + 1]
                window_losses.append(sum(chunk) / len(chunk))
            smoothed.append(sum(window_losses) / len(window_losses))
        mean50 = sum(r["mean_loss_last50"] for r in runs) / len(runs)
        ax.plot(
            smoothed,
            color=colors[gate_mode],
            lw=1.8,
            label=f"{gate_mode} ({mean50:.4f})",
        )
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss (seed-averaged, smoothed)")
    ax.set_title("Gated DeltaNet-2 erase/write gate ablation: 4-layer all-GD2, tiny shakespeare")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.9)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8])
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="ablations")
    parser.add_argument("--asset-dir", type=str, default="assets")
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    ids = load_ids()
    vocab_size = int(ids.max().item()) + 1
    results = []
    for gate_mode in VARIANTS:
        for seed in args.seeds:
            results.append(
                train_variant(
                    ids,
                    vocab_size,
                    gate_mode,
                    seed,
                    args.steps,
                    args.seq_len,
                    args.d_model,
                    args.n_layers,
                    args.head_dim,
                    args.tag,
                )
            )

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.asset_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "gd2_gates.json"), "w", encoding="utf-8") as handle:
        payload = {"steps": args.steps, "seeds": args.seeds, "results": results}
        json.dump(payload, handle, indent=2)
    csv_path = os.path.join(args.out_dir, "gd2_gates.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["gate_mode", "seed", "params", "final_loss", "mean_loss_last50"],
        )
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    summary = {}
    for gate_mode in VARIANTS:
        runs = [r for r in results if r["gate_mode"] == gate_mode]
        summary[gate_mode] = {
            "params": runs[0]["params"],
            "mean_loss_last50": sum(r["mean_loss_last50"] for r in runs) / len(runs),
        }
    summary_path = os.path.join(args.out_dir, "gd2_gates%s_summary.json" % suffix)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    plot(results, os.path.join(args.asset_dir, "gd2_gate_ablation%s.png" % suffix))
    print("summary:")
    for gate_mode in VARIANTS:
        s = summary[gate_mode]
        print(f"{gate_mode:>9s}: params {s['params']} mean_loss_last50 {s['mean_loss_last50']:.4f}")


if __name__ == "__main__":
    main()
