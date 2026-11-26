import torch

from noxl.config import NoxlConfig
from noxl.model import NoxlModel


def make_periodic_sequence(
    vocab_size: int, period: int, total_len: int, generator: torch.Generator
):
    base = torch.randint(0, vocab_size, (period,), generator=generator)
    repeats = (total_len + period - 1) // period
    return base.repeat(repeats)[:total_len]


def run(steps: int = 140, verbose: bool = True):
    torch.manual_seed(0)
    cfg = NoxlConfig(
        vocab_size=32,
        d_model=64,
        n_layers=4,
        layer_types=["ssd", "deltanet", "gla", "titans"],
        n_heads=4,
        head_dim=16,
        d_state=16,
        n_groups=2,
        ffn_mult=2.0,
        moe_layers=[1, 3],
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        chunk_size=32,
    )
    model = NoxlModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    generator = torch.Generator().manual_seed(42)
    seq = make_periodic_sequence(32, 12, 129, generator)
    x = seq[:-1].unsqueeze(0).expand(8, -1)
    y = seq[1:].unsqueeze(0).expand(8, -1)
    losses = []
    for step in range(steps):
        loss, _ = model.lm_loss(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        if verbose and (step + 1) % 20 == 0:
            print(f"step {step + 1:4d} loss {losses[-1]:.4f}")
    if verbose:
        print(f"final loss {losses[-1]:.4f} (start {losses[0]:.4f})")
    return losses


if __name__ == "__main__":
    run()
