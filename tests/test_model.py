import torch

from noxl.config import NoxlConfig
from noxl.generate import generate
from noxl.model import NoxlModel


def build_model():
    torch.manual_seed(0)
    cfg = NoxlConfig(
        vocab_size=64,
        d_model=32,
        n_layers=4,
        layer_types=["ssd", "deltanet", "gla", "titans"],
        n_heads=2,
        head_dim=16,
        d_state=16,
        n_groups=2,
        moe_layers=[1, 3],
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        chunk_size=16,
    )
    return NoxlModel(cfg)


def test_forward_and_backward():
    model = build_model()
    ids = torch.randint(0, 64, (2, 24))
    targets = torch.randint(0, 64, (2, 24))
    loss, logits = model.lm_loss(ids, targets)
    assert logits.shape == (2, 24, 64)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"parameters without gradients: {missing}"


def test_tied_embeddings():
    model = build_model()
    assert model.lm_head.weight is model.embed.weight


def test_generation_shapes_and_determinism():
    model = build_model()
    prompt = [1, 5, 9]
    first = generate(model, prompt, n_new_tokens=8, temperature=0.0)
    second = generate(model, prompt, n_new_tokens=8, temperature=0.0)
    assert first.shape == (1, 11)
    assert (first == second).all()
    sampled = generate(model, prompt, n_new_tokens=4, temperature=1.0, top_k=5)
    assert sampled.shape == (1, 7)
    assert int(first[0, 3]) < 64


def test_new_mixers_forward_backward():
    torch.manual_seed(1)
    cfg = NoxlConfig(
        vocab_size=64,
        d_model=32,
        n_layers=4,
        layer_types=["mlstm", "retnet", "mlstm", "retnet"],
        n_heads=2,
        head_dim=16,
        d_state=16,
        n_groups=2,
        moe_layers=[1, 3],
        n_experts=4,
        top_k=2,
        n_shared_experts=1,
        chunk_size=16,
    )
    model = NoxlModel(cfg)
    ids = torch.randint(0, 64, (2, 24))
    targets = torch.randint(0, 64, (2, 24))
    loss, logits = model.lm_loss(ids, targets)
    assert logits.shape == (2, 24, 64)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"parameters without gradients: {missing}"


def test_smoke_run_converges():
    from noxl.smoke import run

    losses = run(steps=60, verbose=False)
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < 1.0
    assert losses[-1] < losses[0] * 0.5
