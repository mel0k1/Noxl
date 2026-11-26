import argparse
import json
import math
import os
import time
import urllib.request

import torch

from noxl.config import NoxlConfig
from noxl.generate import generate
from noxl.model import NoxlModel

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CACHE_PATH = os.path.join(".checkpoints", "tinyshakespeare.txt")


def load_text(data_path: str) -> str:
    if data_path:
        with open(data_path, encoding="utf-8") as handle:
            return handle.read()
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        urllib.request.urlretrieve(DATA_URL, CACHE_PATH)
    with open(CACHE_PATH, encoding="utf-8") as handle:
        return handle.read()


def build_config(vocab_size: int) -> NoxlConfig:
    return NoxlConfig(
        vocab_size=vocab_size,
        d_model=128,
        n_layers=6,
        layer_types=["ssd", "deltanet", "ssd", "gla", "ssd", "titans"],
        n_heads=4,
        head_dim=32,
        d_state=32,
        n_groups=2,
        ffn_mult=3.0,
        moe_layers=[1, 3, 5],
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        chunk_size=64,
    )


def random_batch(ids: torch.Tensor, batch_size: int, seq_len: int, generator: torch.Generator):
    starts = torch.randint(0, ids.numel() - seq_len - 1, (batch_size,), generator=generator)
    idx = starts[:, None] + torch.arange(seq_len + 1)
    chunk = ids[idx]
    return chunk[:, :-1], chunk[:, 1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=550)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--out-dir", type=str, default=".checkpoints")
    parser.add_argument("--asset-dir", type=str, default="assets")
    args = parser.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(7)
    text = load_text(args.data)
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    ids = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    config = build_config(len(chars))
    model = NoxlModel(config)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"vocab {len(chars)} | params {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    warmup = 20

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    generator = torch.Generator().manual_seed(1234)
    losses = []
    started = time.time()
    for step in range(args.steps):
        x, y = random_batch(ids, args.batch_size, args.seq_len, generator)
        loss, _ = model.lm_loss(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if (step + 1) % 25 == 0 or step == 0:
            rate = (step + 1) / (time.time() - started)
            lr_now = scheduler.get_last_lr()[0]
            print(f"step {step + 1:4d} loss {losses[-1]:.4f} lr {lr_now:.2e} ({rate:.1f} it/s)")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.asset_dir, exist_ok=True)
    torch.save(
        {"config": config.__dict__, "model": model.state_dict()},
        os.path.join(args.out_dir, "noxl_poc.pt"),
    )
    from safetensors.torch import save_file

    state = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, os.path.join(args.out_dir, "model.safetensors"))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump({key: value for key, value in config.__dict__.items()}, handle, indent=2)
    with open(os.path.join(args.out_dir, "losses.json"), "w", encoding="utf-8") as handle:
        json.dump(losses, handle)

    plot_losses(losses, n_params, os.path.join(args.asset_dir, "loss_curve.png"))
    sample = generate(model, encode("JULIET:", stoi), n_new_tokens=220, temperature=0.8, top_k=40)
    itos = {i: ch for ch, i in stoi.items()}
    text_sample = "".join(itos[int(t)] for t in sample[0].tolist())
    with open(os.path.join(args.out_dir, "sample.txt"), "w", encoding="utf-8") as handle:
        handle.write(text_sample)
    print("sample:")
    print(text_sample)


def plot_losses(losses: list, n_params: int, path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = 20
    smoothed = []
    for i in range(len(losses)):
        chunk = losses[max(0, i - window + 1) : i + 1]
        smoothed.append(sum(chunk) / len(chunk))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150, constrained_layout=True)
    ax.plot(losses, color="#d43a2f", alpha=0.25, lw=0.8)
    ax.plot(smoothed, color="#d43a2f", lw=1.8)
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"Noxl POC: tiny shakespeare, char level, {n_params / 1e6:.1f}M params")
    ax.grid(alpha=0.25)
    fig.savefig(path)


def encode(text: str, stoi: dict):
    return [stoi[ch] for ch in text]


if __name__ == "__main__":
    main()
