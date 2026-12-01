import argparse
import json
import math
import os
import time

import torch

from noxl.config import NoxlConfig
from noxl.generate import generate
from noxl.model import NoxlModel


def build_config(vocab_size: int, schedule: list[str], args) -> NoxlConfig:
    return NoxlConfig(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        layer_types=schedule,
        n_heads=args.n_heads or args.d_model // args.head_dim,
        head_dim=args.head_dim,
        d_state=args.d_state,
        n_groups=args.n_groups,
        ffn_mult=args.ffn_mult,
        moe_layers=list(range(1, args.n_layers, args.moe_every)),
        n_experts=args.n_experts,
        top_k=args.top_k,
        n_shared_experts=args.n_shared_experts,
        chunk_size=args.chunk_size,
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


def plot_losses(losses, val_points, n_params, vocab, path):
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
    ax.set_title(f"Noxl: {n_params / 1e6:.1f}M params, vocab {vocab}")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/home/z/my-project/data/tinystories.txt")
    parser.add_argument("--tokenizer", default="assets/tokenizer.json")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=0, help="0 = use --batch-size")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--val-tokens", type=int, default=20000)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--schedule", default="ssd,deltanet,ssd,gd2,ssd,titans")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=0, help="0 = d_model // head_dim")
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--d-state", type=int, default=32)
    parser.add_argument("--n-groups", type=int, default=2)
    parser.add_argument("--ffn-mult", type=float, default=2.0)
    parser.add_argument("--n-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--n-shared-experts", type=int, default=1)
    parser.add_argument("--moe-every", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--threads", type=int, default=0, help="0 = torch default")
    parser.add_argument("--init-embedding", default="",
                        help="path to .npz/.pt warm-start tensor for embed (and tied lm_head)")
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
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(7)
    micro_batch = args.micro_batch or args.batch_size
    eff_batch = micro_batch * args.grad_accum

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
        args.precision
    ] if args.precision != "auto" else (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    use_amp = args.precision != "fp32" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype is torch.float16)
    precision_name = "fp32" if not use_amp else str(amp_dtype).rsplit(".", 1)[-1]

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
    train_ids, val_ids = ids[:split], ids[split:].to(device)
    config = build_config(tokenizer.get_vocab_size(), schedule, args)
    if args.resume and os.path.exists(os.path.join(args.out_dir, "config.json")):
        with open(os.path.join(args.out_dir, "config.json"), encoding="utf-8") as handle:
            saved_cfg = json.load(handle)
        for key in ("vocab_size", "d_model", "n_layers", "d_state", "n_experts"):
            if saved_cfg.get(key) != getattr(config, key):
                raise SystemExit(
                    f"resume mismatch on {key}: checkpoint {saved_cfg.get(key)} "
                    f"!= current {getattr(config, key)}"
                )
    model = NoxlModel(config).to(device)
    if args.init_embedding:
        init_path = args.init_embedding
        if init_path.endswith(".npz"):
            import numpy as np

            bundle = np.load(init_path)
            embed = torch.from_numpy(bundle["embed"].astype("float32"))
        else:
            bundle = torch.load(init_path, map_location="cpu", weights_only=True)
            embed = bundle["embed"] if isinstance(bundle, dict) else bundle
        with torch.no_grad():
            model.embed.weight.copy_(embed.to(model.embed.weight.dtype))
        print(f"warm-started embeddings from {init_path}")
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"vocab {tokenizer.get_vocab_size()} | tokens {ids.numel()} | params {n_params / 1e6:.2f}M"
    )
    print(
        f"device {device} | precision {precision_name} | micro {micro_batch} x accum "
        f"{args.grad_accum} = eff batch {eff_batch} | tokens/step {eff_batch * args.seq_len}"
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
    ckpt_path = os.path.join(args.out_dir, "model.safetensors")
    tstate_path = os.path.join(args.out_dir, "training.pt")
    if args.resume:
        if os.path.exists(tstate_path) and os.path.exists(ckpt_path):
            from safetensors.torch import load_file

            saved = torch.load(tstate_path, map_location="cpu", weights_only=False)
            model.load_state_dict(load_file(ckpt_path), strict=False)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            if scaler.is_enabled():
                scaler.load_state_dict(saved["scaler"])
            generator.set_state(saved["generator"])
            losses = saved["losses"]
            val_points = [tuple(p) for p in saved["val"]]
            start_step = saved["step"]
            print(f"resumed full training state from step {start_step}")
        elif os.path.exists(ckpt_path) and os.path.exists(
            os.path.join(args.out_dir, "losses.json")
        ):
            from safetensors.torch import load_file

            model.load_state_dict(load_file(ckpt_path), strict=False)
            with open(os.path.join(args.out_dir, "losses.json"), encoding="utf-8") as handle:
                restored = json.load(handle)
            losses = list(restored["train"])
            val_points = [tuple(p) for p in restored["val"]]
            start_step = len(losses)
            for _ in range(start_step):
                scheduler.step()
            print(
                f"resumed weights only from step {start_step} "
                "(optimizer state fresh, brief re-warmup)"
            )
        else:
            print("resume requested but no checkpoint found, training from scratch")

    def save_checkpoint(step: int):
        from safetensors.torch import save_file

        state = {
            k: v.detach().cpu() for k, v in model.state_dict().items() if k != "lm_head.weight"
        }
        save_file(state, ckpt_path)
        with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(config.__dict__, handle, indent=2)
        with open(os.path.join(args.out_dir, "losses.json"), "w", encoding="utf-8") as handle:
            json.dump({"train": losses, "val": val_points}, handle)
        torch.save(
            {
                "step": step,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "generator": generator.get_state(),
                "losses": losses,
                "val": val_points,
            },
            tstate_path,
        )

    started = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.asset_dir, exist_ok=True)
    for step in range(start_step, args.steps):
        optimizer.zero_grad(set_to_none=True)
        micro_losses = []
        for _ in range(args.grad_accum):
            x, y = random_batch(train_ids, micro_batch, args.seq_len, generator)
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss, _ = model.lm_loss(x, y)
            scaled = loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            micro_losses.append(loss.item())
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        losses.append(sum(micro_losses) / len(micro_losses))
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
            save_checkpoint(step + 1)

    save_checkpoint(args.steps)
    curve_name = f"loss_curve_tinystories{suffix}.png"
    plot_losses(
        losses, val_points, n_params, tokenizer.get_vocab_size(),
        os.path.join(args.asset_dir, curve_name),
    )

    samples = []
    for prompt in ("Once upon a time", "Жила-была"):
        prompt_ids = tokenizer.encode(prompt).ids
        sample = generate(model, prompt_ids, n_new_tokens=200, temperature=0.8, top_k=40)
        samples.append(tokenizer.decode(sample[0].tolist()))
    with open(os.path.join(args.out_dir, "sample.txt"), "w", encoding="utf-8") as handle:
        handle.write(samples[0] + "\n\n---\n\n" + samples[1])
    print("sample (en):")
    print(samples[0][:400])
    print("sample (ru):")
    print(samples[1][:400])
    print(f"total time {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
