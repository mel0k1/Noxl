import argparse
import json
import math
import os
import time

import torch

from noxl.config import NoxlConfig
from noxl.generate import generate
from noxl.model import NoxlModel


def build_config(vocab_size: int, schedule: list[str]) -> NoxlConfig:
    return NoxlConfig(
        vocab_size=vocab_size,
        d_model=256,
        n_layers=6,
        layer_types=schedule,
        n_heads=4,
        head_dim=64,
        d_state=32,
        n_groups=2,
        ffn_mult=2.0,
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


def val_loss(model, ids: torch.Tensor, seq_len: int, n_windows: int):
    model.eval()
    losses = []
    with torch.no_grad():
        for w in range(n_windows):
            start = w * (seq_len + 1)
            chunk = ids[start : start + seq_len + 1].unsqueeze(0)
            loss, _ = model.lm_loss(chunk[:, :-1], chunk[:, 1:])
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def plot_losses(losses, val_points, n_params, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = 25
    smoothed = []
    for i in range(len(losses)):
        chunk = losses[max(0, i - window + 1) : i + 1]
        smoothed.append(sum(chunk) / len(chunk))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150, constrained_layout=True)
    ax.plot(losses, color="#d43a2f", alpha=0.2, lw=0.6)
    ax.plot(smoothed, color="#d43a2f", lw=1.8, label="train (smoothed)")
    if val_points:
        steps, vals = zip(*val_points)
        ax.plot(steps, vals, color="#2d5f8a", lw=1.8, marker="o", ms=3, label="validation")
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"Noxl on TinyStories: {n_params / 1e6:.1f}M params, BPE 4k")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/home/z/my-project/data/tinystories.txt")
    parser.add_argument("--tokenizer", default="assets/tokenizer.json")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--val-tokens", type=int, default=20000)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--schedule", default="ssd,deltanet,ssd,gd2,ssd,titans")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--tag", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default=".checkpoints")
    parser.add_argument("--asset-dir", default="assets")
    args = parser.parse_args()
    schedule = [s.strip() for s in args.schedule.split(",")]
    suffix = f"_{args.tag}" if args.tag else ""
    if args.tag:
        args.out_dir = args.out_dir + suffix
        args.asset_dir = args.asset_dir + suffix

    torch.set_num_threads(2)
    torch.manual_seed(7)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(args.tokenizer)
    import array

    eot = tokenizer.token_to_id("<|endoftext|>")
    buf = array.array("I")
    with open(args.data, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                buf.append(eot)
                continue
            buf.extend(tokenizer.encode(line).ids)
    ids = torch.tensor(buf, dtype=torch.long)
    del buf
    split = ids.numel() - args.val_tokens
    train_ids, val_ids = ids[:split], ids[split:]
    config = build_config(tokenizer.get_vocab_size(), schedule)
    config.chunk_size = args.chunk_size
    model = NoxlModel(config)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"vocab {tokenizer.get_vocab_size()} | tokens {ids.numel()} | params {n_params / 1e6:.2f}M"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95)
    )

    def lr_scale(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    generator = torch.Generator().manual_seed(1234)
    losses = []
    val_points = []
    start_step = 0
    if args.resume:
        ckpt = os.path.join(args.out_dir, "model.safetensors")
        history = os.path.join(args.out_dir, "losses.json")
        if os.path.exists(ckpt) and os.path.exists(history):
            from safetensors.torch import load_file

            state = load_file(ckpt)
            model.load_state_dict(state, strict=False)
            with open(history, encoding="utf-8") as handle:
                saved = json.load(handle)
            losses = list(saved["train"])
            val_points = [tuple(p) for p in saved["val"]]
            start_step = len(losses)
            for _ in range(start_step):
                scheduler.step()
            print(f"resumed from step {start_step} (optimizer state fresh, brief re-warmup)")
        else:
            print("resume requested but no checkpoint found, training from scratch")
    started = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.asset_dir, exist_ok=True)
    for step in range(start_step, args.steps):
        x, y = random_batch(train_ids, args.batch_size, args.seq_len, generator)
        loss, _ = model.lm_loss(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if (step + 1) % 25 == 0 or step == start_step:
            done = step + 1 - start_step
            rate = done / (time.time() - started)
            eta = (args.steps - step - 1) / rate / 60
            print(
                f"step {step + 1:5d} loss {losses[-1]:.4f} lr {scheduler.get_last_lr()[0]:.2e} "
                f"({rate:.2f} it/s, eta {eta:.0f} min)",
                flush=True,
            )
        if (step + 1) % args.val_every == 0:
            vl = val_loss(model, val_ids, args.seq_len, 8)
            val_points.append((step + 1, vl))
            print(f"step {step + 1:5d} val loss {vl:.4f}", flush=True)
        if (step + 1) % args.save_every == 0:
            from safetensors.torch import save_file

            state = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
            save_file(state, os.path.join(args.out_dir, "model.safetensors"))
            with open(os.path.join(args.out_dir, "config.json"), "w") as handle:
                json.dump(config.__dict__, handle, indent=2)
            with open(os.path.join(args.out_dir, "losses.json"), "w") as handle:
                json.dump({"train": losses, "val": val_points}, handle)

    from safetensors.torch import save_file

    state = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, os.path.join(args.out_dir, "model.safetensors"))
    with open(os.path.join(args.out_dir, "config.json"), "w") as handle:
        json.dump(config.__dict__, handle, indent=2)
    with open(os.path.join(args.out_dir, "losses.json"), "w") as handle:
        json.dump({"train": losses, "val": val_points}, handle)
    curve_name = f"loss_curve_tinystories{suffix}.png"
    plot_losses(losses, val_points, n_params, os.path.join(args.asset_dir, curve_name))

    prompt_ids = tokenizer.encode("Once upon a time").ids
    sample = generate(model, prompt_ids, n_new_tokens=250, temperature=0.8, top_k=40)
    sample_text = tokenizer.decode(sample[0].tolist())
    with open(os.path.join(args.out_dir, "sample.txt"), "w", encoding="utf-8") as handle:
        handle.write(sample_text)
    print("sample:")
    print(sample_text)
    print(f"total time {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
